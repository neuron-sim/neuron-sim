"""Single-launch convection from runtime nodal fields to particle enthalpy."""

from collections import namedtuple
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.kernel import _execute, _inverse, _material, _phase
from neuron_sim.mpm.thermal.mpm_thermal_boundary.kernel import Grid, _positive, _sum, _vector
from neuron_sim.pbd.material.pbd_volume_relaxation.kernel import _fraction
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_convective_heat', (
    'mass', 'specific_heat', 'enthalpy', 'valid', 'node_index', 'weight', 'neighbor_valid', 'dt',
    'area', 'ambient', 'convection', 'solidus', 'liquidus', 'latent_heat'), (
    'sampled_temperature', 'sampled_convection', 'convection_heat', 'grid_capacity', 'grid_enthalpy',
    'boundary_heat', 'external_heat', 'grid_enthalpy_new', 'slot_heat', 'particle_heat', 'particle_enthalpy',
    'particle_temperature', 'liquid_fraction'))
ConvectiveHeat = namedtuple('ConvectiveHeat', BINDING.writes)
HeatData = make_data_class(BINDING.reads + BINDING.writes)


def _gather(cx, table, keys):
    values = cx.temp(*keys.shape)
    cx.ops.append(('gather', values.ref(), table.ref(), keys.ref()))
    cx.instructions['GpSimd'] += cx.G
    return values


def _stencil(cx, active):
    fields = cx.fields
    weight = cx.select(fields['neighbor_valid'], fields['weight'], 0.)
    positive = _positive(cx, weight)
    clean = cx.select(positive, weight, 0.)
    cx.release(positive)
    share = weight
    cx.issue('fill', share, share, 0.)
    for slot in range(share.shape[1]):
        cx.issue('copy_if', share.cols(slot), clean.cols(slot), active)
    cx.release(clean)
    total = _sum(cx, share)
    supported = _positive(cx, total)
    scale = _inverse(cx, total, supported)
    cx.release(total)
    cx.release(supported)
    for slot in range(share.shape[1]):
        column = share.cols(slot)
        cx.issue('mul', column, column, scale)
    cx.release(scale)
    keys = cx.temp(*share.shape, dtype=nl.int32)
    cx.issue('fill', keys, keys, 0)
    cx.issue('copy_if', keys, fields['node_index'], share)
    return share, keys


def _supply(cx, share, keys, capacity, inverse, area, temperature):
    fields = cx.fields
    bath, coefficient, supplied = (fields[name] for name in BINDING.writes[:3])
    exposed = _positive(cx, area)
    mask = cx.temp(*share.shape)
    for slot in range(share.shape[1]):
        cx.issue('mul', mask.cols(slot), share.cols(slot), exposed)
    cx.release(exposed)
    for source, sample in (('ambient', bath), ('convection', coefficient)):
        values = _gather(cx, fields[source], keys)
        clean = cx.select(mask, values, 0.)
        cx.release(values)
        cx.issue('mul', clean, clean, share)
        cx.issue('sum_cols', sample, clean)
        cx.release(clean)
    cx.release(mask)
    rate = cx.binary('mul_rows', area, fields['dt'])
    cx.issue('mul', rate, rate, coefficient)
    cx.issue('mul', rate, rate, inverse)
    response = _fraction(cx, rate)
    cx.release(rate)
    cx.issue('sub', supplied, bath, temperature)
    cx.issue('mul', supplied, supplied, capacity)
    cx.issue('mul', supplied, supplied, response)
    cx.release(response)


def _exchange(cx, share, keys, capacity, energy):
    fields = cx.fields
    total, history, boundary = (fields[name] for name in BINDING.writes[3:6])
    amount, old, source = (cx.temp(*share.shape) for _ in range(3))
    for slot in range(share.shape[1]):
        for target, particle in ((amount, capacity), (old, energy), (source, fields['convection_heat'])):
            cx.issue('mul', target.cols(slot), share.cols(slot), particle)
    match = cx.temp(*share.shape)
    for node in range(total.shape[0]):
        _vector(cx, 'match', match, keys, node)
        for value, grid in ((amount, total), (old, history), (source, boundary)):
            cx.issue('mul', share, value, match)
            _vector(cx, 'sum_slots', grid.rows(node, 1), share)
    for tile in (match, share, old, source):
        cx.release(tile)
    _vector(cx, 'sum_slots', fields['external_heat'], boundary)
    cx.issue('add', fields['grid_enthalpy_new'], history, boundary)
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    occupied = _positive(cx, total, NODE_TINY)
    inverse = _inverse(cx, total, occupied)
    cx.release(occupied)
    for grid in (inverse, boundary):
        values = _gather(cx, grid, keys)
        cx.issue('mul', amount, amount, values)
        cx.release(values)
    cx.release(inverse)
    cx.release(keys)
    slots = fields['slot_heat']
    magnitude = cx.binary('mask_bits', amount, 0x7fffffff)
    cx.issue('fill', slots, slots, 0.)
    cx.issue('copy_if', slots, amount, magnitude)
    cx.release(magnitude)
    cx.release(amount)
    received, updated = fields['particle_heat'], fields['particle_enthalpy']
    cx.issue('sum_cols', received, slots)
    cx.issue('add', energy, energy, received)
    changed = cx.binary('mask_bits', received, 0x7fffffff)
    cx.issue('copy', updated, fields['enthalpy'])
    cx.issue('copy_if', updated, energy, changed)
    cx.release(changed)


def emit(cx):
    fields = cx.fields
    active = _positive(cx, fields['mass'])
    specific = _positive(cx, fields['specific_heat'])
    cx.issue('mul', active, active, specific)
    cx.release(specific)
    live = cx.select(fields['valid'], active, 0.)
    cx.release(active)
    mass, heat, energy, area, solid, width, latent = (cx.select(live, fields[name], 0.) for name in (
        'mass', 'specific_heat', 'enthalpy', 'area', 'solidus', 'liquidus', 'latent_heat'))
    capacity = cx.binary('mul', mass, heat)
    cx.issue('mul', latent, latent, mass)
    cx.release(mass)
    cx.release(heat)
    cx.issue('sub', width, width, solid)
    lower = cx.binary('mul', capacity, solid)
    span = cx.binary('mul', capacity, width)
    cx.issue('add', span, span, latent)
    material = solid, width, latent, lower, span, *_material(cx, capacity, span)
    temperature, fraction = fields['particle_temperature'], fields['liquid_fraction']
    _phase(cx, energy, temperature, fraction, *material)
    share, keys = _stencil(cx, live)
    cx.release(live)
    _supply(cx, share, keys, capacity, material[-1], area, temperature)
    cx.release(area)
    _exchange(cx, share, keys, capacity, energy)
    _phase(cx, energy, temperature, fraction, *material)
    for tile in (*material, capacity, energy):
        cx.release(tile)


def build(m=None, G=1, *, nparticle=None, nneighbor=None, grid_shape=None):
    if nparticle is None:
        nparticle, nneighbor, grid_shape = m.nparticle, m.nneighbor, m.grid_shape
    shape = tuple(grid_shape)
    if len(shape) != 3 or any(type(size) is not int or size < 1 for size in (*shape, nparticle, nneighbor)):
        raise ValueError('expected positive particle, slot and grid dimensions')
    if m is not None and hasattr(m, 'cache'):
        return m.cache((__name__, G, nparticle, nneighbor, shape),
                       lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor, grid_shape=shape))
    cx = _conv.Context(G)
    particle, stencil, grid, scalar = (nparticle, 1), (nparticle, nneighbor), (prod(shape), 1), (1, 1)
    reads = (particle,) * 4 + (stencil,) * 3 + (scalar, particle, grid, grid) + (particle,) * 3
    writes = (particle,) * 3 + (grid,) * 3 + (scalar, grid, stencil) + (particle,) * 4
    integers = ('valid', 'node_index', 'neighbor_valid')
    for name, tail in zip(BINDING.reads + BINDING.writes, reads + writes, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name in integers else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(reads) + len(writes)

    @nki.jit
    def kernel(mass, specific_heat, enthalpy, valid, node_index, weight, neighbor_valid, dt,
               area, ambient, convection, solidus, liquidus, latent_heat):
        inputs = (mass, specific_heat, enthalpy, valid, node_index, weight, neighbor_valid, dt,
                  area, ambient, convection, solidus, liquidus, latent_heat)
        slots = [nl.ndarray(size, dtype=dtypes[num], buffer=nl.sbuf) for num, size in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(reads)], types)


def frame(mass, specific_heat, enthalpy, valid, node_index, weight, neighbor_valid, grid_shape, dt,
          *, area, ambient, convection, solidus=0, liquidus=0, latent_heat=0):
    """Validate the convective heat domain and pack runtime inputs without computing any transfers."""
    if any(value.dtype != np.float32 for value in (mass, specific_heat, enthalpy, weight)):
        raise TypeError('expected float32 particle fields and weights')
    if valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_ or node_index.dtype.kind not in 'iu':
        raise TypeError('expected boolean masks and integer indices')
    if mass.ndim != 2 or not mass.shape == specific_heat.shape == enthalpy.shape == valid.shape:
        raise ValueError('expected matching particle arrays')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching stencil arrays')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0:
        raise ValueError('expected three nonnegative grid dimensions')
    shape = tuple(map(int, shape))
    nodes = prod(shape)
    nenv, count, width = weight.shape
    dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if not np.isfinite(dt).all() or (dt < 0).any():
        raise ValueError('expected finite nonnegative dt')
    active = valid & (mass > 0) & (specific_heat > 0)
    materials = tuple(np.broadcast_to(np.asarray(value, np.float32), mass.shape)
                      for value in (area, solidus, liquidus, latent_heat))
    area, solidus, liquidus, latent_heat = materials
    if any(not np.isfinite(value[active]).all() for value in (mass, specific_heat, enthalpy, *materials)):
        raise ValueError('nonfinite active particle data')
    if (area[active] < 0).any() or (latent_heat[active] < 0).any() or (solidus[active] > liquidus[active]).any():
        raise ValueError('expected nonnegative area and latent heat and ordered phase interval')
    used = active[..., None] & neighbor_valid & (weight > 0)
    keys = node_index[used]
    if (keys < 0).any() or (keys >= nodes).any():
        raise IndexError('active slot outside grid')
    if not np.isfinite(weight.sum(axis=2, where=used)).all():
        raise ValueError('nonfinite weight sum')
    exposed = used & (area[..., None] > 0)
    sources = np.nonzero(exposed)[0], node_index[exposed]
    flow = tuple(np.broadcast_to(np.asarray(value, np.float32), (nenv, nodes)) for value in (ambient, convection))
    if any(not np.isfinite(value[sources]).all() for value in flow) or (flow[1][sources] < 0).any():
        raise ValueError('expected finite sampled fields and nonnegative convection')
    model = Grid(max(count, 1), max(width, 1), shape if nodes else (1, 1, 1))
    particles = (nenv, model.nparticle)
    stencil = (*particles, model.nneighbor)
    grid = (nenv, max(nodes, 1))
    sizes = (particles,) * 3 + (grid,) * 3 + ((nenv,), grid, stencil) + (particles,) * 4
    outputs = [np.empty(size, np.float32) for size in sizes]
    if not count:
        mass, specific_heat, enthalpy, valid, *materials = (
            np.zeros(particles, value.dtype) for value in (mass, specific_heat, enthalpy, valid, *materials))
    if not count or not width:
        node_index, weight, neighbor_valid = (np.zeros(stencil, value.dtype)
                                              for value in (node_index, weight, neighbor_valid))
    if not nodes:
        flow = (np.zeros(grid, np.float32),) * 2
    return model, HeatData(nenv, np.float32, mass, specific_heat, enthalpy, valid, node_index, weight,
                           neighbor_valid, dt, materials[0], *flow, *materials[1:], *outputs)


def run(mass, specific_heat, enthalpy, valid, node_index, weight, neighbor_valid, grid_shape, dt,
        *, area, ambient, convection, solidus=0, liquidus=0, latent_heat=0):
    model, data = frame(mass, specific_heat, enthalpy, valid, node_index, weight, neighbor_valid, grid_shape, dt,
                        area=area, ambient=ambient, convection=convection, solidus=solidus, liquidus=liquidus,
                        latent_heat=latent_heat)
    result = build(model).simulate(data)
    nodes = prod(map(int, grid_shape))
    outputs = []
    for name in BINDING.writes:
        value = getattr(result, name)
        if name == 'slot_heat':
            value = value[:, :weight.shape[1], :weight.shape[2]]
        elif name == 'boundary_heat' or name.startswith('grid_'):
            value = value[:, :nodes]
        elif name != 'external_heat':
            value = value[:, :mass.shape[1]]
        outputs.append(value)
    return ConvectiveHeat(*outputs)
