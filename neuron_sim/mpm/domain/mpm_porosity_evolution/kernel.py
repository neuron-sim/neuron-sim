"""Environment-local porous MPM transfer and implicit two-phase exchange."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'mpm_porosity_evolution',
    ('mass', 'velocity', 'material', 'node_index', 'weight', 'reference_volume', 'volume_ratio',
     'reference_porosity', 'reference_permeability', 'porosity_min', 'porosity_max', 'viscosity',
     'dt', 'particle_valid', 'neighbor_valid'),
    ('porosity', 'clipped', 'permeability', 'grid_porosity', 'grid_permeability', 'grid_mass',
     'momentum', 'impulse', 'grid_velocity', 'dissipation', 'pic'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _release_except(cx, resident, *retained):
    keep = resident.union(tile.slot for tile in retained)
    for slot in set(range(len(cx.shapes))) - cx.free - keep:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    mask = cx.binary('greater', value, zero)
    cx.release(zero)
    return mask


def _held(cx, value):
    """Above the smallest normal float32 (mpm_grid_update.static.held): a node mass or bulk volume at or below it
    counts as none, as its reciprocal would be inf."""
    return _positive(cx, value, NODE_TINY)


def _pores(cx, solid):
    fields = cx.fields
    op = cx.binary
    ratio = cx.select(solid, fields['volume_ratio'], 1.)
    initial = cx.select(solid, fields['reference_porosity'], .5)
    lower = cx.select(solid, fields['porosity_min'], 0.)
    upper = cx.select(solid, fields['porosity_max'], 1.)
    raw = op('mul', op('add', op('offset', ratio, -1.), initial), emit_recip(cx, ratio))
    below = op('greater', lower, raw)
    above = op('greater', raw, upper)
    cx.issue('add', fields['clipped'], below, above)
    limited = cx.select(above, upper, cx.select(below, lower, raw))
    cx.issue('mul', fields['porosity'], limited, solid)
    one = op('fill', initial, 1.)
    pore = op('mul', limited, emit_recip(cx, initial))
    matrix = op('mul', op('sub', one, initial), emit_recip(cx, op('sub', one, limited)))
    cube = op('mul', op('mul', pore), pore)
    base = cx.select(solid, fields['reference_permeability'], 0.)
    cx.issue('mul', fields['permeability'], op('mul', base, cube), op('mul', matrix))
    return op('mul', cx.select(solid, fields['reference_volume'], 0.), ratio)


def _deposit(cx, live, solid, volume):
    fields = cx.fields
    op = cx.binary
    enabled = cx.select(fields['neighbor_valid'], fields['weight'], 0.)
    weight = op('fill', enabled, 0.)
    for slot in range(weight.shape[1]):
        cx.issue('copy_if', weight.cols(slot), enabled.cols(slot), live)
    weight = cx.select(_positive(cx, weight), weight, 0.)
    mass = cx.select(live, fields['mass'], 0.)
    velocity = [cx.select(live, fields['velocity'].cols(axis), 0.) for axis in range(3)]
    fluid = op('sub', live, solid)
    nodes = fields['grid_mass'].shape[0]
    bulk = cx.temp(nodes, 1)
    stencils = []
    for node in range(nodes):
        match = cx.temp(*weight.shape)
        cx.ops.append(('match', match.ref(), fields['node_index'].ref(), node))
        cx.instructions['Vector'] += 1
        cx.issue('mul', match, match, weight)
        total = cx.temp(*mass.shape)
        cx.issue('sum_cols', total, match)
        cx.release(match)
        share = op('mul', total, volume)
        _sum(cx, bulk.rows(node, 1), share)
        for name in ('porosity', 'permeability'):
            part = op('mul', share, fields[name])
            _sum(cx, fields['grid_' + name].rows(node, 1), part)
            cx.release(part)
        cx.release(share)
        for phase, mask in enumerate((solid, fluid)):
            stencil = op('mul', total, mask)
            stencils.append(stencil)
            deposited = op('mul', stencil, mass)
            _sum(cx, fields['grid_mass'].rows(node, 1).cols(phase), deposited)
            for axis, speed in enumerate(velocity):
                part = op('mul', deposited, speed)
                _sum(cx, fields['momentum'].rows(node, 1).cols(3 * phase + axis), part)
                cx.release(part)
            cx.release(deposited)
        cx.release(total)
    inverse = emit_recip_or(cx, bulk, _held(cx, bulk), 0.)
    for name in ('grid_porosity', 'grid_permeability'):
        cx.issue('mul', fields[name], fields[name], inverse)
    return bulk, stencils


def _sum(cx, dst, source):
    cx.ops.append(('particles', dst.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1


def _exchange(cx, bulk):
    fields = cx.fields
    op = cx.binary
    masses = [fields['grid_mass'].cols(phase) for phase in range(2)]
    occupied = [_held(cx, mass) for mass in masses]
    inverse = [emit_recip_or(cx, mass, mask, 0.) for mass, mask in zip(masses, occupied, strict=True)]
    heavier = op('greater', *masses)
    light = cx.select(heavier, masses[1], masses[0])
    inv_heavy = cx.select(heavier, *inverse)
    reduced = op('mul', light, emit_recip(cx, op('offset', op('mul', light, inv_heavy), 1.)))
    scale = op('mul_rows', fields['viscosity'], fields['dt'])
    strength = op('mul', op('mul', scale, bulk), op('mul', fields['grid_porosity']))
    denominator = op('add', strength, op('mul', reduced, fields['grid_permeability']))
    pair = op('mul', op('mul', *occupied), _positive(cx, scale))
    fraction = op('mul', strength, emit_recip_or(cx, denominator, pair, 0.))
    factor = op('mul', reduced, fraction)
    loss = fields['dissipation']
    cx.issue('fill', loss, loss, 0.)
    for axis in range(3):
        speeds = [op('mul', fields['momentum'].cols(3 * phase + axis), inv)
                  for phase, inv in enumerate(inverse)]
        relative = op('sub', speeds[1], speeds[0])
        transfer = fields['impulse'].cols(axis)
        cx.issue('mul', transfer, factor, relative)
        cx.issue('scale', fields['impulse'].cols(axis + 3), transfer, -1.)
        cx.issue('add', loss, loss, op('mul', transfer, relative))
        for phase, speed in enumerate(speeds):
            col = 3 * phase + axis
            change = op('mul', fields['impulse'].cols(col), inverse[phase])
            cx.issue('add', fields['grid_velocity'].cols(col), speed, change)
    cx.issue('mul', loss, loss, op('offset', op('scale', fraction, -.5), 1.))


def emit(cx):
    resident = set(range(len(cx.shapes))) - cx.free
    fields = cx.fields
    live = cx.select(fields['particle_valid'], _positive(cx, fields['mass']), 0.)
    solid = cx.binary('mul', live, cx.binary('lt', cx.binary('copy', fields['material']), 1.))
    volume = _pores(cx, solid)
    _release_except(cx, resident, live, solid, volume)
    bulk, stencils = _deposit(cx, live, solid, volume)
    _release_except(cx, resident, bulk, *stencils)
    _exchange(cx, bulk)
    _release_except(cx, resident, *stencils)
    pic = fields['pic']
    cx.issue('fill', pic, pic, 0.)
    for index, stencil in enumerate(stencils):
        node, phase = divmod(index, 2)
        for axis in range(3):
            speed = fields['grid_velocity'].rows(node, 1).cols(phase * 3 + axis)
            part = cx.binary('mul_rows', stencil, speed)
            cx.issue('add', pic.cols(axis), pic.cols(axis), part)
            cx.release(part)
        cx.release(stencil)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dst, source, value = instruction
        if op == 'particles':
            nisa.tensor_reduce(dst=_conv._view(slots, dst), data=_conv._view(slots, source),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif op == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dst), data=_conv._view(slots, source),
                               op0=nl.equal, operand0=value, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nnode, nneighbor):
    sizes = (nparticle, nnode, nneighbor)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive particle, node and stencil sizes')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nnode=nnode,
                                                           nneighbor=nneighbor))
    cx = _conv.Context(G)
    particle = (nparticle, 1)
    vector = (nparticle, 3)
    stencil = (nparticle, nneighbor)
    grid = (nnode, 1)
    inputs = (particle, vector, particle, stencil, stencil, *([particle] * 6), grid, (1, 1), particle, stencil)
    outputs = (particle, particle, particle, grid, grid, (nnode, 2), *([(nnode, 6)] * 3), grid, vector)
    integers = ('material', 'node_index', 'particle_valid', 'neighbor_valid', 'clipped')
    for name, tail in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name in integers else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(mass, velocity, material, node_index, weight, reference_volume, volume_ratio,
               reference_porosity, reference_permeability, porosity_min, porosity_max, viscosity,
               dt, particle_valid, neighbor_valid):
        args = (mass, velocity, material, node_index, weight, reference_volume, volume_ratio,
                reference_porosity, reference_permeability, porosity_min, porosity_max, viscosity,
                dt, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(args):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        results = [nl.ndarray(shapes[num], dtype=types[num], buffer=nl.shared_hbm) for num in destinations]
        for num, slot in enumerate(destinations):
            nisa.dma_copy(dst=results[num], src=slots[slot])
        return tuple(results)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], dtypes)


def run(mass, velocity, material, node_index, weight, node_count, reference_volume, volume_ratio,
        reference_porosity, reference_permeability, porosity_min, porosity_max, viscosity, dt,
        particle_valid, neighbor_valid, *, G=1):
    """Simulate valid reference inputs, broadcasting only raw parameters on the host."""
    if mass.dtype != np.float32 or material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise TypeError('expected float32 mass and integer phases and indices')
    nenv, count = mass.shape
    grid = (nenv, node_count)
    phase = (*grid, 2)
    vector = (*phase, 3)
    parameters = (reference_volume, volume_ratio, reference_porosity, reference_permeability,
                  porosity_min, porosity_max)
    shapes = (mass.shape, mass.shape, mass.shape, grid, grid, phase, vector, vector, vector, grid, (*mass.shape, 3))

    def pack(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    data = _Data(nenv, np.float32, mass, velocity, material, node_index, weight,
                 *(pack(value, mass.shape) for value in parameters),
                 pack(viscosity, grid), pack(dt, (nenv,)), particle_valid, neighbor_valid,
                 *(np.empty(shape, bool if name == 'clipped' else np.float32)
                   for name, shape in zip(BINDING.writes, shapes, strict=True)))
    program = build(G=G, nparticle=count, nnode=node_count, nneighbor=weight.shape[2])
    result = program.simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes)
