"""Material-resolved MPM heat settlement in one resident NKI launch."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.kernel import _execute, _inverse, _phase
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_combined_heat_boundary', (
    'mass', 'material', 'enthalpy', 'valid', 'node_index', 'weight', 'neighbor_valid',
    'specific_heat', 'solidus', 'liquidus', 'latent_heat', 'heat', 'fixed', 'fixed_temperature',
), (
    'grid_mass', 'grid_enthalpy', 'grid_temperature', 'source_heat', 'fixed_heat', 'boundary_heat',
    'external_heat', 'conflict', 'env_conflict', 'grid_enthalpy_new', 'grid_temperature_new',
    'slot_heat', 'particle_heat', 'particle_enthalpy', 'particle_temperature', 'liquid_fraction',
))
CombinedHeatBoundary = namedtuple('CombinedHeatBoundary', BINDING.writes)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_MASKS = {'valid', 'neighbor_valid', 'fixed', 'conflict', 'env_conflict'}
_INT = _MASKS | {'material', 'node_index'}


@dataclass(frozen=True)
class Spec:
    particles: int
    slots: int
    nodes: int
    materials: int
    sources: int
    requests: int
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def bind(mass, material, enthalpy, valid, node_index, weight, neighbor_valid, specific_heat,
         solidus, liquidus, latent_heat, heat, *, fixed=None, fixed_temperature=None):
    """Pack empty request/source axes as one disabled/zero column."""
    envs, particles = mass.shape
    grid = heat.shape[:-1]
    if (fixed is None) != (fixed_temperature is None):
        raise ValueError('supply both fixed fields')
    if fixed is None:
        fixed = np.zeros((*grid, 0), bool)
        fixed_temperature = np.zeros(fixed.shape, np.float32)
    if (heat.ndim != 4 or heat.shape[0] != envs or fixed.ndim != 4 or fixed.shape[:-1] != grid
            or fixed_temperature.shape != fixed.shape or weight.ndim != 3 or weight.shape[:2] != mass.shape
            or node_index.shape != weight.shape or neighbor_valid.shape != weight.shape
            or any(value.shape != mass.shape for value in (material, enthalpy, valid))
            or any(value.shape != (envs, grid[2]) for value in (specific_heat, solidus, liquidus, latent_heat))):
        raise ValueError('inconsistent particle, slot, material or grid shapes')
    inputs = [mass, material, enthalpy, valid, node_index, weight, neighbor_valid, specific_heat,
              solidus, liquidus, latent_heat, heat, fixed, fixed_temperature]
    for index, (name, value) in enumerate(zip(BINDING.reads, inputs, strict=True)):
        if name in _MASKS:
            correct = value.dtype == np.bool_
        elif name in _INT:
            correct = value.dtype.kind in 'iu'
        else:
            correct = value.dtype == np.float32
        if not correct:
            raise TypeError(name)
        if value.ndim == 4 and not value.shape[-1]:
            inputs[index] = np.zeros((*grid, 1), value.dtype)
    spec = Spec(particles, weight.shape[2], *grid[1:], inputs[11].shape[-1], inputs[12].shape[-1])
    shapes = (grid,) * 6 + ((envs,), grid, (envs,), grid, grid, weight.shape) + (mass.shape,) * 4
    outputs = [np.empty(shape, bool if name in _MASKS else np.float32)
               for name, shape in zip(BINDING.writes, shapes, strict=True)]
    return spec, _Data(envs, np.float32, *inputs, *outputs)


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _gather(cx, table, keys):
    result = cx.temp(*keys.shape)
    cx.ops.append(('gather', result.ref(), table.ref(), keys.ref()))
    cx.instructions['GpSimd'] += cx.G
    return result


def _total(cx, dst, src):
    cx.ops.append(('sum_slots', dst.ref(), src.ref(), None))
    cx.instructions['Vector'] += 1


def _scatter(cx, spec, active, kinds):
    fields = cx.fields
    weight = fields['weight']
    positive = _positive(cx, weight)
    supported = cx.select(fields['neighbor_valid'], positive, 0.)
    cx.release(positive)
    for slot in range(spec.slots):
        cx.issue('mul', supported.cols(slot), supported.cols(slot), active)
    share = cx.select(supported, weight, 0.)
    keys = cx.temp(*weight.shape, nl.int32)
    cx.issue('fill', keys, keys, 0)
    cx.issue('copy_if', keys, fields['node_index'], supported)
    cx.release(supported)
    cx.issue('scale', keys, keys, spec.materials)
    total = cx.temp(spec.particles, 1)
    cx.issue('sum_cols', total, share)
    nonempty = _positive(cx, total)
    inverse = _inverse(cx, total, nonempty)
    _release(cx, total, nonempty)
    amount, history = cx.temp(*weight.shape), cx.temp(*weight.shape)
    energy = cx.select(active, fields['enthalpy'], 0.)
    mass = cx.select(active, fields['mass'], 0.)
    for slot in range(spec.slots):
        cx.issue('add', keys.cols(slot), keys.cols(slot), kinds)
        fraction = share.cols(slot)
        cx.issue('mul', fraction, fraction, inverse)
        cx.issue('mul', amount.cols(slot), fraction, mass)
        cx.issue('mul', history.cols(slot), fraction, energy)
    _release(cx, inverse, mass, energy)
    match = cx.temp(*weight.shape)
    for cell in range(spec.nodes * spec.materials):
        cx.ops.append(('match', match.ref(), keys.ref(), cell))
        cx.instructions['Vector'] += 1
        for values, name in ((amount, 'grid_mass'), (history, 'grid_enthalpy')):
            cx.issue('mul', share, values, match)
            _total(cx, fields[name].rows(cell, 1), share)
    _release(cx, match, history, share)
    return amount, keys


def _requests(cx, spec, occupied):
    fields = cx.fields
    source, conflict, rejected = (fields[name] for name in ('source_heat', 'conflict', 'env_conflict'))
    raw = cx.temp(*source.shape)
    cx.issue('sum_cols', raw, fields['heat'])
    cx.issue('fill', source, source, 0.)
    cx.issue('copy_if', source, raw, occupied)
    cx.release(raw)
    pinned, target, clashes = (cx.binary('fill', source, 0.) for _ in range(3))
    for request in range(spec.requests):
        enabled = cx.select(fields['fixed'].cols(request), occupied, 0.)
        value = fields['fixed_temperature'].cols(request)
        higher = cx.binary('greater', value, target)
        lower = cx.binary('greater', target, value)
        cx.issue('add', higher, higher, lower)
        cx.issue('mul', higher, higher, pinned)
        cx.issue('mul', higher, higher, enabled)
        cx.issue('copy_if', clashes, higher, higher)
        cx.issue('copy_if', target, value, enabled)
        cx.issue('copy_if', pinned, enabled, enabled)
        _release(cx, higher, lower, enabled)
    cx.issue('copy', conflict, clashes)
    count = cx.temp(1, 1)
    _total(cx, count, clashes)
    cx.issue('ge', rejected, count, 1.)
    cx.issue('lt', count, count, 1.)
    cx.issue('mul_rows', pinned, pinned, count)
    commit = cx.binary('mul_rows', occupied, count)
    _release(cx, clashes, count)
    return target, pinned, commit


def _phase_params(cx, mass, props, active):
    capacity, solid, width, latent = (cx.select(active, prop, 0.) for prop in props)
    cx.issue('sub', width, width, solid)
    for value in (capacity, latent):
        cx.issue('mul', value, value, mass)
    lower = cx.binary('mul', capacity, solid)
    span = cx.binary('mul', capacity, width)
    cx.issue('add', span, span, latent)
    positive = _positive(cx, span)
    inv_span = _inverse(cx, span, positive)
    cx.release(positive)
    return capacity, (solid, width, latent, lower, span, inv_span, _inverse(cx, capacity, active))


def _goal(cx, target, free, capacity, solid, width, latent):
    wide = _positive(cx, width)
    inverse = _inverse(cx, width, wide)
    difference = cx.binary('sub', target, solid)
    ratio = cx.binary('mul', difference, inverse)
    above = _positive(cx, difference)
    inside = cx.binary('greater', width, difference)
    fraction = cx.select(inside, ratio, 1.)
    cx.issue('mul', fraction, fraction, above)
    goal = cx.binary('mul', capacity, target)
    cx.issue('mul', fraction, fraction, latent)
    cx.issue('add', goal, goal, fraction)
    _release(cx, inverse, ratio, inside, fraction)
    below = cx.binary('lt', difference, 0.)
    cx.issue('add', above, above, below)
    cx.issue('add', above, above, wide)
    plateau = cx.binary('lt', above, 1.)
    ceiling = cx.binary('add', goal, latent)
    exceeds = cx.binary('greater', free, ceiling)
    clipped = cx.select(exceeds, ceiling, free)
    cx.issue('greater', exceeds, clipped, goal)
    cx.issue('mul', exceeds, exceeds, plateau)
    cx.issue('copy_if', goal, clipped, exceeds)
    _release(cx, wide, difference, above, below, plateau, ceiling, exceeds, clipped)
    return goal


def _settle(cx, spec):
    fields = cx.fields
    mass, initial, temperature, source, reaction, change, external = (fields[name] for name in BINDING.writes[:7])
    updated, final = fields['grid_enthalpy_new'], fields['grid_temperature_new']
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    occupied = _positive(cx, mass, NODE_TINY)
    target, pinned, commit = _requests(cx, spec, occupied)
    props = []
    for name in BINDING.reads[7:11]:
        table = cx.temp(*mass.shape)
        for node in range(spec.nodes):
            cx.issue('copy', table.rows(node * spec.materials, spec.materials), fields[name])
        props.append(table)
    capacity, phase = _phase_params(cx, mass, props, occupied)
    _release(cx, *props)
    fraction = cx.temp(*mass.shape)
    _phase(cx, initial, temperature, fraction, *phase)
    free = cx.binary('add', initial, source)
    goal = _goal(cx, target, free, capacity, *phase[:3])
    delta = cx.binary('sub', goal, initial)
    cx.issue('fill', change, change, 0.)
    cx.issue('copy_if', change, source, commit)
    cx.issue('copy_if', change, delta, pinned)
    cx.issue('sub', delta, change, source)
    cx.issue('fill', reaction, reaction, 0.)
    cx.issue('copy_if', reaction, delta, pinned)
    _total(cx, external, change)
    cx.issue('copy', updated, initial)
    cx.issue('copy_if', updated, free, commit)
    cx.issue('copy_if', updated, goal, pinned)
    _release(cx, free, delta, goal, capacity, commit)
    _phase(cx, updated, final, fraction, *phase)
    cx.issue('copy_if', final, target, pinned)
    _release(cx, fraction, *phase, target, pinned)
    inverse = _inverse(cx, mass, occupied)
    cx.release(occupied)
    return inverse


def emit(cx, spec):
    fields = cx.fields
    mass, enthalpy = fields['mass'], fields['enthalpy']
    positive = _positive(cx, mass)
    active = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    kinds = cx.temp(*mass.shape, nl.int32)
    cx.issue('fill', kinds, kinds, 0)
    cx.issue('copy_if', kinds, fields['material'], active)
    props = [_gather(cx, fields[name], kinds) for name in BINDING.reads[7:11]]
    thermal = _positive(cx, props[0])
    cx.issue('mul', active, active, thermal)
    cx.release(thermal)
    amount, keys = _scatter(cx, spec, active, kinds)
    cx.release(kinds)
    inverse = _settle(cx, spec)
    for table in (inverse, fields['boundary_heat']):
        values = _gather(cx, table, keys)
        cx.issue('mul', amount, amount, values)
        cx.release(values)
    _release(cx, keys, inverse)
    slots, received, result, temperature, fraction = (fields[name] for name in BINDING.writes[11:])
    nonzero = cx.binary('mask_bits', amount, 0x7fffffff)
    cx.issue('fill', slots, slots, 0.)
    cx.issue('copy_if', slots, amount, nonzero)
    _release(cx, amount, nonzero)
    cx.issue('sum_cols', received, slots)
    changed = cx.binary('mask_bits', received, 0x7fffffff)
    energy = cx.binary('add', enthalpy, received)
    cx.issue('copy', result, enthalpy)
    cx.issue('copy_if', result, energy, changed)
    cx.issue('fill', energy, energy, 0.)
    cx.issue('copy_if', energy, result, active)
    safe_mass = cx.select(active, mass, 0.)
    capacity, phase = _phase_params(cx, safe_mass, props, active)
    _release(cx, changed, active, safe_mass, capacity, *props)
    _phase(cx, energy, temperature, fraction, *phase)
    _release(cx, energy, *phase)


def build(m: Spec, G=1):
    cx = _conv.Context(G)
    particle, stencil = (m.particles, 1), (m.particles, m.slots)
    cells = m.nodes * m.materials
    grid, scalar = (cells, 1), (1, 1)
    inputs = (particle,) * 4 + (stencil,) * 3 + ((m.materials, 1),) * 4
    inputs += ((cells, m.sources),) + ((cells, m.requests),) * 2
    outputs = (grid,) * 6 + (scalar, grid, scalar, grid, grid, stencil) + (particle,) * 4
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        if min(shape) < 1:
            raise ValueError('expected positive physical dimensions')
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INT else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    start, stop = len(inputs), len(inputs) + len(outputs)
    cx.instructions['DMA'] += stop

    @nki.jit
    def kernel(mass, material, enthalpy, valid, node_index, weight, neighbor_valid, specific_heat,
               solidus, liquidus, latent_heat, heat, fixed, fixed_temperature):
        args = (mass, material, enthalpy, valid, node_index, weight, neighbor_valid, specific_heat,
                solidus, liquidus, latent_heat, heat, fixed, fixed_temperature)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(start):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        results = []
        for index in range(start, stop):
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:start], types)


def run(*args, **kwargs):
    """Simulate valid float32 inputs with in-range active indices and ordered phase lines."""
    spec, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(spec, data, BINDING.segment)
    return CombinedHeatBoundary(*(getattr(result, name) for name in BINDING.writes))
