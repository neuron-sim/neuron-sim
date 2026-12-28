"""One device launch per mechanical frame over a frozen MPM stencil."""

from collections import namedtuple
from dataclasses import dataclass, field
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_thermal_boundary import kernel as boundary
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.kernel import _inverse, _material, _phase
from neuron_sim.mpm.thermal.mpm_thermal_boundary.kernel import _expand, _positive, _sum, _vector
from neuron_sim.types import Binding, make_data_class

_GRID = ('grid_temperature', 'conduction_heat', 'flux_heat', 'convection_heat', 'fixed_heat', 'boundary_heat')
_PARTICLE = ('particle_enthalpy', 'particle_temperature', 'liquid_fraction')
_TOTALS = ('frame_heat', 'power_heat', 'boundary_heat', 'enthalpy_change')
ThermalSteps = namedtuple('ThermalSteps', (*_TOTALS[:2], *_GRID, *_PARTICLE))
ThermalSubcycle = namedtuple('ThermalSubcycle', ('steps', *_TOTALS, *_PARTICLE, 'history'))
_STEPS = tuple('step_' + name for name in ThermalSteps._fields)
_FACES = boundary.BINDING.reads[-7:]
BINDING = Binding('mpm_thermal_subcycle', (
    'mass', 'specific_heat', 'solidus', 'liquidus', 'latent_heat', 'enthalpy', 'valid', 'node_index', 'weight',
    'neighbor_valid', 'conductance', 'substep_dt', 'source_heat', 'power', 'initial_history', *_FACES),
    (*_STEPS, *ThermalSubcycle._fields[1:]))
ThermalData = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Plan(boundary.Grid):
    nstep: int
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _reciprocal(cx, value):
    mask = _positive(cx, value)
    inverse = _inverse(cx, value, mask)
    cx.release(mask)
    return inverse


def _add(cx, state, delta):
    changed = cx.binary('mask_bits', delta, 0x7fffffff)
    updated = cx.binary('add', state, delta)
    cx.issue('copy_if', state, updated, changed)
    cx.release(changed)
    cx.release(updated)


def _scatter(cx, index, values, grid):
    match = cx.temp(*index.shape)
    for node in range(grid.shape[0]):
        _vector(cx, 'equal', match, index, node)
        cx.issue('mul', match, match, values)
        _vector(cx, 'sum_all', grid.rows(node, 1), match)
    cx.release(match)


def _gather(cx, index, grid):
    slots = cx.temp(*index.shape)
    cx.ops.append(('gather', slots.ref(), grid.ref(), index.ref()))
    cx.instructions['GpSimd'] += cx.G
    return slots


def _stencil(cx, active, capacity, nodes):
    fields = cx.fields
    weight = fields['weight']
    width = weight.shape[1]
    mask = _expand(cx, active, width)
    positive = _positive(cx, weight)
    cx.issue('mul', mask, mask, positive)
    cx.issue('mul', mask, mask, fields['neighbor_valid'])
    cx.release(positive)
    index = cx.temp(*weight.shape, nl.int32)
    cx.issue('fill', index, index, 0)
    cx.issue('copy_if', index, fields['node_index'], mask)
    share = cx.select(mask, weight, 0.)
    cx.release(mask)
    norm = _sum(cx, share)
    inverse = _reciprocal(cx, norm)
    cx.release(norm)
    amount = cx.temp(*weight.shape)
    for slot in range(width):
        part = share.cols(slot)
        cx.issue('mul', part, part, inverse)
        cx.issue('mul', amount.cols(slot), part, capacity)
    cx.release(inverse)
    grid = cx.temp(nodes, 1)
    _scatter(cx, index, amount, grid)
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf; it returns no heat (ratio 0)
    occupied = _positive(cx, grid, NODE_TINY)
    inv_grid = _inverse(cx, grid, occupied)
    cx.issue('mul', inv_grid, inv_grid, occupied)
    cx.release(grid)
    ratio = _gather(cx, index, inv_grid)
    cx.issue('mul', ratio, ratio, amount)
    return index, share, amount, occupied, inv_grid, ratio


def _clamp(cx, value, lower, upper):
    mask = cx.binary('greater', lower, value)
    cx.issue('copy_if', value, lower, mask)
    cx.issue('greater', mask, value, upper)
    cx.issue('copy_if', value, upper, mask)
    cx.release(mask)


def _fixed_delta(cx, target, state, capacity, material, inv_width, share):
    solid, width, latent, lower = material[:4]
    plateau = cx.binary('copy', state)
    maximum = cx.binary('add', lower, latent)
    _clamp(cx, plateau, lower, maximum)
    cx.release(maximum)
    zero = cx.binary('fill', state, 0.)
    one = cx.binary('fill', state, 1.)
    isothermal = cx.binary('le', width, 0.)
    for slot in range(target.shape[1]):
        desired = target.cols(slot)
        diff = cx.binary('sub', desired, solid)
        liquid = cx.binary('mul', diff, inv_width)
        _clamp(cx, liquid, zero, one)
        above = cx.binary('greater', diff, zero)
        cx.issue('copy_if', liquid, above, isothermal)
        cx.release(above)
        cx.issue('mul', liquid, liquid, latent)
        cx.issue('mul', desired, desired, capacity)
        cx.issue('add', desired, desired, liquid)
        cx.release(liquid)
        _vector(cx, 'equal', diff, diff, 0.)
        cx.issue('mul', diff, diff, isothermal)
        cx.issue('copy_if', desired, plateau, diff)
        cx.release(diff)
        cx.issue('sub', desired, desired, state)
    cx.issue('mul', target, target, share)
    for tile in (plateau, zero, one, isothermal):
        cx.release(tile)


def _exchange(cx, shape, stencil, state, capacity, material, inv_width, temperature):
    fields = cx.fields
    index, share, amount, occupied, inv_grid, ratio = stencil
    grid, internal, flux, convection, reaction, exchange = (fields[name] for name in _GRID)
    thermal = _expand(cx, temperature, share.shape[1])
    cx.issue('mul', thermal, thermal, amount)
    _scatter(cx, index, thermal, grid)
    cx.release(thermal)
    cx.issue('mul', grid, grid, inv_grid)
    pinned, source = boundary._faces(cx, shape, occupied)
    cx.issue('copy', grid, source)
    cx.release(source)
    boundary._conduct(cx, shape, grid, occupied)
    cx.issue('add', exchange, flux, convection)
    net = cx.binary('add', internal, exchange)
    received = _gather(cx, index, net)
    cx.issue('mul', received, received, ratio)
    target = _gather(cx, index, grid)
    _fixed_delta(cx, target, state, capacity, material, inv_width, share)
    clamp = _gather(cx, index, pinned)
    cx.issue('copy_if', received, target, clamp)
    cx.release(clamp)
    _scatter(cx, index, target, net)
    cx.release(target)
    cx.issue('sub', net, net, internal)
    cx.issue('copy_if', exchange, net, pinned)
    cx.issue('sub', net, net, flux)
    cx.issue('sub', net, net, convection)
    cx.issue('fill', reaction, reaction, 0.)
    cx.issue('copy_if', reaction, net, pinned)
    cx.release(net)
    cx.release(pinned)
    delta = _sum(cx, received)
    cx.release(received)
    _add(cx, state, delta)
    cx.release(delta)


def emit(cx, model):
    fields = cx.fields
    active = cx.binary('copy', fields['valid'])
    for name in ('mass', 'specific_heat'):
        positive = _positive(cx, fields[name])
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    mass, capacity, solid, width, latent, initial, energy, power = (
        cx.select(active, fields[name], 0.) for name in (*BINDING.reads[:6], 'source_heat', 'power'))
    cx.issue('mul', capacity, mass, capacity)
    cx.issue('mul', latent, mass, latent)
    cx.release(mass)
    cx.issue('sub', width, width, solid)
    lower = cx.binary('mul', capacity, solid)
    span = cx.binary('mul', capacity, width)
    cx.issue('add', span, span, latent)
    material = solid, width, latent, lower, span, *_material(cx, capacity, span)
    inv_width = _reciprocal(cx, width)
    stencil = _stencil(cx, active, capacity, prod(model.grid_shape))
    duration = _sum(cx, fields['substep_dt'])
    inv_time = _reciprocal(cx, duration)
    cx.release(duration)
    state = cx.binary('copy', initial)
    temperature, fraction = fields['particle_temperature'], fields['liquid_fraction']
    step = dict(fields)
    cx.fields = step
    for iteration in range(model.nstep):
        for name in ThermalSteps._fields:
            size = prod(model.grid_shape) if name in _GRID else model.nparticle
            step[name] = fields['step_' + name].rows(iteration * size, size)
        dt = step['dt'] = fields['substep_dt'].cols(iteration)
        portion = cx.binary('mul', dt, inv_time)
        cx.issue('mul_rows', step['frame_heat'], energy, portion)
        cx.release(portion)
        cx.issue('mul_rows', step['power_heat'], power, dt)
        injection = cx.binary('add', step['frame_heat'], step['power_heat'])
        _add(cx, state, injection)
        cx.release(injection)
        _phase(cx, state, temperature, fraction, *material)
        _exchange(cx, model.grid_shape, stencil, state, capacity, material, inv_width, temperature)
        _phase(cx, state, step['particle_temperature'], step['liquid_fraction'], *material)
        cx.issue('copy', step['particle_enthalpy'], fields['enthalpy'])
        cx.issue('copy_if', step['particle_enthalpy'], state, active)
    cx.fields = fields
    for name in _PARTICLE:
        cx.issue('copy', fields[name], step[name])
    for name in _TOTALS[:3]:
        _vector(cx, 'sum_all', fields[name], fields['step_' + name])
    cx.issue('sub', state, state, initial)
    _vector(cx, 'sum_all', fields['enthalpy_change'], state)
    cx.issue('copy', fields['history'], fields['initial_history'])
    _add(cx, fields['history'], state)
    for tile in (*stencil, *material, inv_width, active, capacity, initial, energy, power, state, inv_time):
        cx.release(tile)


def _outputs(model):
    for name in ThermalSteps._fields:
        yield model.nstep, prod(model.grid_shape) if name in _GRID else model.nparticle
    for name in ThermalSubcycle._fields[1:]:
        yield () if name in _TOTALS else (model.nparticle,)


def build(m, G=1):
    count, slots, nodes = m.nparticle, m.nneighbor, prod(m.grid_shape)
    if len(m.grid_shape) != 3 or min(count, slots, *m.grid_shape, m.nstep) < 1:
        raise ValueError('expected positive physical dimensions')
    cx = _conv.Context(G)
    sizes = ([(count, 1)] * 7 + [(count, slots)] * 3 + [(1, 3), (1, m.nstep)] + [(count, 1)] * 3
             + [(nodes, 6)] * 7 + [(prod(size), 1) for size in _outputs(m)])
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == 'node_index' else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(sizes)

    @nki.jit
    def kernel(mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, valid, node_index, weight,
               neighbor_valid, conductance, substep_dt, source_heat, power, initial_history, enabled, area,
               flux, convection, ambient, fixed, fixed_temperature):
        inputs = (mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, valid, node_index, weight,
                  neighbor_valid, conductance, substep_dt, source_heat, power, initial_history, enabled, area,
                  flux, convection, ambient, fixed, fixed_temperature)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, data in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=data)
        boundary.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'node_index' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def _validate_faces(data, shape, kept, node_index):
    occupied = np.zeros(data.grid_capacity.shape, bool)
    occupied[np.nonzero(kept)[0], node_index[kept]] = True
    exterior = np.zeros((*shape, 6), bool)
    for axis in range(3):
        sides = np.moveaxis(exterior, axis, 0)
        sides[0, ..., 2 * axis] = sides[-1, ..., 2 * axis + 1] = True
    active = occupied[..., None] & exterior.reshape(-1, 6) & data.enabled.astype(bool)
    fixed = active & data.fixed.astype(bool)
    exposed = active & (data.area > 0)
    for value, mask in ((data.area, active), (data.flux, exposed), (data.convection, exposed),
                        (data.ambient, exposed & (data.convection > 0)), (data.fixed_temperature, fixed)):
        if not np.isfinite(value[mask]).all():
            raise ValueError('missing or nonfinite active face data')
    if (data.area[active] < 0).any() or (data.convection[exposed] < 0).any():
        raise ValueError('negative area or convection coefficient')
    targets = data.fixed_temperature
    for face in range(1, 6):
        both = fixed[..., :face] & fixed[..., face:face + 1]
        if (both & (targets[..., :face] != targets[..., face:face + 1])).any():
            raise ValueError('conflicting fixed temperatures at one node')


def frame(mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, valid, node_index,
          weight, neighbor_valid, grid_shape, conductance, substep_dt, *, frame_heat=0, power=0,
          enabled=True, area=1, flux=0, convection=0, ambient=0, fixed=False, fixed_temperature=None,
          history=None):
    """Validate and pack raw frame inputs; no source or phase computation."""
    times = np.asarray(substep_dt, np.float32)
    if times.ndim not in (1, 2) or not times.shape[-1]:
        raise ValueError('expected a nonempty substep schedule')
    nenv = len(mass)
    times = np.broadcast_to(times, (nenv, times.shape[-1]))
    duration = times.sum(axis=1)
    if (times < 0).any() or (duration <= 0).any() or not np.isfinite(duration).all():
        raise ValueError('expected nonnegative substeps with positive finite duration')
    grid, data = boundary.frame(mass, specific_heat, enthalpy, valid, node_index, weight, neighbor_valid,
                                grid_shape, conductance, times[:, 0], enabled=enabled, area=area, flux=flux,
                                convection=convection, ambient=ambient, fixed=fixed,
                                fixed_temperature=fixed_temperature)
    model = Plan(grid.nparticle, grid.nneighbor, grid.grid_shape, times.shape[-1])
    if history is None:
        history = np.zeros_like(mass)
    for value in (solidus, liquidus, latent_heat, history):
        if value.dtype != np.float32:
            raise TypeError('expected float32 particle data')
        if value.shape != mass.shape:
            raise ValueError('expected matching particle arrays')
    active = valid & (mass > 0) & (specific_heat > 0)
    sources = tuple(np.broadcast_to(np.asarray(value, np.float32), mass.shape) for value in (frame_heat, power))
    for value in (mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, *sources):
        if not np.isfinite(value[active]).all():
            raise ValueError('nonfinite active particle data')
    if (solidus[active] > liquidus[active]).any() or (latent_heat[active] < 0).any():
        raise ValueError('invalid phase interval or latent heat')
    kept = active[..., None] & neighbor_valid & (weight > 0)
    if not np.isfinite(weight.sum(axis=2, where=kept)).all():
        raise ValueError('nonfinite slot weight sum')
    _validate_faces(data, grid.grid_shape, kept, node_index)
    faces = tuple(getattr(data, name) for name in _FACES)

    def pad(value):
        return value if mass.shape[1] else np.zeros_like(data.mass)

    outputs = [np.empty((nenv, *size), np.float32) for size in _outputs(model)]
    return model, ThermalData(nenv, np.float32, data.mass, data.specific_heat, pad(solidus), pad(liquidus),
                              pad(latent_heat), data.energy, data.valid, data.node_index, data.weight,
                              data.neighbor_valid, data.conductance, times, *map(pad, sources), pad(history),
                              *faces, *outputs)


def run(mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, valid, node_index,
        weight, neighbor_valid, grid_shape, conductance, substep_dt, **options):
    model, data = frame(mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, valid, node_index,
                        weight, neighbor_valid, grid_shape, conductance, substep_dt, **options)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    count, nodes = mass.shape[1], prod(grid_shape)
    steps = ThermalSteps(*(getattr(result, 'step_' + name)[..., :nodes if name in _GRID else count]
                           for name in ThermalSteps._fields))
    return ThermalSubcycle(steps, *(getattr(result, name) for name in _TOTALS),
                           *(getattr(result, name)[:, :count] for name in (*_PARTICLE, 'history')))
