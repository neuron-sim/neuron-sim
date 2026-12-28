"""Plastic dissipation and capacity-weighted grid transfer on resident particle tiles."""

from collections import namedtuple
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('mpm_plastic_heat',
                  ('plastic_strain_old', 'plastic_strain', 'stress', 'volume', 'heat_fraction', 'mass',
                   'specific_heat', 'internal_energy', 'valid', 'node_index', 'weight', 'neighbor_valid'),
                  ('dissipation', 'generated_heat', 'grid_capacity', 'grid_heat', 'grid_energy', 'grid_temperature',
                   'slot_heat', 'particle_heat', 'particle_energy', 'particle_temperature', 'bad_env'))
PlasticHeat = namedtuple('PlasticHeat', BINDING.writes)


def _issue(cx, op, dst, source, other=None):
    cx.ops.append((op, dst.ref(), source.ref(), other.ref() if isinstance(other, _conv.Tile) else other))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if op in ('sum_all', 'min_all'):
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add if op == 'sum_all' else nl.min,
                               engine=nisa.vector_engine)
        elif op == 'match':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op in ('spread', 'commit'):
            value = _conv._view(slots, right)
            if op == 'commit':
                value = value.view(nl.uint32)
            if value.shape[2] != dst.shape[2]:
                value = value.broadcast(2, dst.shape[2])
            if value.shape[3] != dst.shape[3]:
                value = value.broadcast(3, dst.shape[3])
            if op == 'commit':
                nisa.tensor_copy_predicated(dst=dst, src=src, predicate=value)
            else:
                nisa.tensor_tensor(dst=dst, data1=src, data2=value, op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _finite(cx, field):
    exponent = cx.binary('mask_bits', field, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    return exponent


def _require_all(cx, good, condition):
    flag = cx.temp(1, 1)
    _issue(cx, 'min_all', flag, condition)
    cx.issue('mul', good, good, flag)
    cx.release(flag)
    cx.release(condition)


def _check(cx, good, field):
    _require_all(cx, good, _finite(cx, field))


def _positive(cx, field, floor=0.):
    mask = cx.binary('le', field, floor)
    cx.issue('lt', mask, mask, 1.)
    return mask


def _inverse(cx, field, positive):
    return emit_recip_or(cx, field, positive, 0., seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _work(cx, old, new, stress, volume, fraction, active, good):
    terms = cx.binary('sub', new, old)
    cx.issue('mul', terms, terms, stress)
    pairs = [cx.binary('add', terms.cols(col), terms.cols(col + 1)) for col in range(0, 8, 2)]
    for start in (0, 2):
        cx.issue('add', pairs[start], pairs[start], pairs[start + 1])
    density = cx.binary('add', pairs[0], pairs[2])
    cx.issue('add', density, density, terms.cols(8))
    for tile in (*pairs, terms):
        cx.release(tile)
    masked = cx.select(active, density, 0.)
    cx.release(density)
    _check(cx, good, masked)
    positive = cx.binary('ge', masked, 0.)
    cx.issue('mul', masked, masked, volume)
    work = cx.select(positive, masked, 0.)
    cx.release(masked)
    cx.release(positive)
    generated = cx.binary('mul', work, fraction)
    return work, generated


def _transfer(cx, nodes, index, weights, capacity, generated, energy, good):
    total = cx.temp(*capacity.shape)
    cx.issue('sum_cols', total, weights)
    _check(cx, good, total)
    supported = _positive(cx, total)
    inverse = _inverse(cx, total, supported)
    cx.release(total)
    share = cx.temp(*weights.shape)
    _issue(cx, 'spread', share, weights, inverse)
    cx.release(inverse)
    deposits = []
    for source in (capacity, generated, energy):
        deposit = cx.temp(*weights.shape)
        _issue(cx, 'spread', deposit, share, source)
        deposits.append(deposit)
    cx.release(share)
    grid_capacity, heat, grid_energy = grids = [cx.temp(max(nodes, 1), 1) for _ in deposits]
    if not nodes:
        for grid in grids:
            cx.issue('fill', grid, grid, 0.)
    match = cx.temp(*weights.shape)
    for node in range(nodes):
        _issue(cx, 'match', match, index, node)
        for grid, deposit in zip(grids, deposits, strict=True):
            contribution = cx.select(match, deposit, 0.)
            _issue(cx, 'sum_all', grid.rows(node, 1), contribution)
            cx.release(contribution)
    cx.issue('add', grid_energy, grid_energy, heat)
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    occupied = _positive(cx, grid_capacity, NODE_TINY)
    inverse = _inverse(cx, grid_capacity, occupied)
    cx.release(occupied)
    temperature = cx.binary('mul', grid_energy, inverse)
    rise = cx.binary('mul', heat, inverse)
    cx.release(inverse)
    slots = cx.binary('fill', weights, 0.)
    for node in range(nodes):
        _issue(cx, 'match', match, index, node)
        _issue(cx, 'spread', deposits[1], deposits[0], rise.rows(node, 1))
        cx.issue('copy_if', slots, deposits[1], match)
    for tile in (*deposits, match, rise):
        cx.release(tile)
    received = cx.binary('copy', generated)
    summed = cx.temp(*capacity.shape)
    cx.issue('sum_cols', summed, slots)
    cx.issue('copy_if', received, summed, supported)
    cx.release(summed)
    cx.release(supported)
    return *grids, temperature, slots, received


def emit(cx, nnode):
    """Read raw SBUF fields; return resident outputs in binding order."""
    old, new, stress, volume, fraction, mass, specific, initial, valid, index, weight, neighbors = (
        cx.fields[name] for name in BINDING.reads)
    active = cx.binary('copy', valid)
    for field in (mass, specific, volume):
        enabled = _positive(cx, field)
        cx.issue('mul', active, active, enabled)
        cx.release(enabled)
    good = cx.temp(1, 1)
    cx.issue('fill', good, good, 1.)
    clean_volume, clean_fraction, energy = [cx.select(active, field, 0.) for field in (volume, fraction, initial)]
    for field in (clean_volume, clean_fraction, energy):
        _check(cx, good, field)
    for op, bound in (('ge', 0.), ('le', 1.)):
        _require_all(cx, good, cx.binary(op, clean_fraction, bound))
    product = cx.binary('mul', mass, specific)
    capacity = cx.select(active, product, 0.)
    cx.release(product)
    _check(cx, good, capacity)
    nonzero = _positive(cx, capacity)
    _require_all(cx, good, cx.select(active, nonzero, 1.))
    cx.release(nonzero)
    work, generated = _work(cx, old, new, stress, clean_volume, clean_fraction, active, good)
    cx.release(clean_volume)
    cx.release(clean_fraction)
    allowed = cx.binary('copy', neighbors)
    _issue(cx, 'spread', allowed, allowed, active)
    masked = cx.select(allowed, weight, 0.)
    cx.release(allowed)
    finite = _finite(cx, masked)
    positive = _positive(cx, masked)
    cx.issue('mul', positive, positive, finite)
    _require_all(cx, good, finite)
    weights = cx.select(positive, masked, 0.)
    cx.release(masked)
    for op, bound in (('ge', 0), ('lt', nnode)):
        inside = cx.binary(op, index, bound)
        _require_all(cx, good, cx.select(positive, inside, 1.))
        cx.release(inside)
    cx.release(positive)
    transfer = _transfer(cx, nnode, index, weights, capacity, generated, energy, good)
    cx.release(weights)
    received = transfer[-1]
    updated = cx.binary('add', energy, received)
    cx.release(energy)
    _check(cx, good, updated)
    inverse = _inverse(cx, capacity, active)
    final = cx.binary('mul', updated, inverse)
    for tile in (active, capacity, inverse):
        cx.release(tile)
    outputs = (work, generated, *transfer, final)
    for tile in outputs:
        _check(cx, good, tile)
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('lt', bad, good, 1.)
    changed = cx.binary('mask_bits', received, 0x7fffffff)
    result = cx.select(changed, updated, initial)
    _issue(cx, 'commit', result, initial, bad)
    for tile in (good, changed, updated):
        cx.release(tile)
    for tile in outputs:
        zero = cx.binary('fill', tile, 0.)
        _issue(cx, 'commit', tile, zero, bad)
        cx.release(zero)
    return work, generated, *transfer, result, final, bad


def build(m=None, G=1, *, nparticle=1, nneighbor=1, nnode=1):
    sizes = (nparticle, nneighbor, nnode)
    if any(type(size) is not int or size < 0 for size in sizes) or not nparticle or not nneighbor:
        raise ValueError('expected positive particle and slot counts, nonnegative grid size')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor, nnode=nnode))
    cx = _conv.Context(G)
    widths = (9,) * 3 + (1,) * 6 + (nneighbor,) * 3
    types = tuple(np.int32 if name in ('valid', 'node_index', 'neighbor_valid') else np.float32
                  for name in BINDING.reads)
    for name, width, dtype in zip(BINDING.reads, widths, types, strict=True):
        cx.fields[name] = cx.temp(nparticle, width, nl.int32 if dtype == np.int32 else nl.float32)
    indices = tuple(tile.slot for tile in emit(cx, nnode))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(types) + len(indices)

    @nki.jit
    def kernel(old, new, stress, volume, fraction, mass, specific, energy, valid, index, weight, neighbors):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate((old, new, stress, volume, fraction, mass, specific, energy,
                                      valid, index, weight, neighbors)):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        outputs = []
        for num in indices:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def run(plastic_strain_old, plastic_strain, stress, volume, heat_fraction, mass, specific_heat,
        internal_energy, valid, node_index, weight, neighbor_valid, grid_shape, *, G=1):
    """Simulate the float32 array interface, padding empty axes with disabled entries."""
    tensors = (plastic_strain_old, plastic_strain, stress)
    scalars = (volume, mass, specific_heat, internal_energy)
    if any(field.dtype != np.float32 for field in (*tensors, *scalars, weight)):
        raise TypeError('expected float32 physical fields')
    if valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_ or node_index.dtype.kind not in 'iu':
        raise TypeError('expected boolean masks and integer indices')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (*scalars, valid)):
        raise ValueError('expected particle fields')
    if any(field.shape != (*mass.shape, 3, 3) for field in tensors):
        raise ValueError('expected 3x3 particle tensors')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching neighbor slots')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or any(size < 0 for size in shape):
        raise ValueError('expected three nonnegative node counts')
    nodes = prod(map(int, shape))
    nenv, count, width = weight.shape
    fraction = np.broadcast_to(np.asarray(heat_fraction, np.float32), mass.shape)
    inputs = (*tensors, volume, fraction, mass, specific_heat, internal_energy, valid,
              node_index, weight, neighbor_valid)
    data = SimpleNamespace(nenv=nenv)
    for name, field in zip(BINDING.reads, inputs, strict=True):
        padding = [(0, 0), (0, int(not count))] + [(0, 0)] * (field.ndim - 2)
        if field.ndim == 3:
            padding[2] = (0, int(not width))
        setattr(data, name, np.pad(field, padding) if not count or not width else field)
    program = build(G=G, nparticle=max(count, 1), nneighbor=max(width, 1), nnode=nodes)
    batches = [program.simulate_batch(*args) for args in program.batches(data)]
    shapes = [mass.shape] * 2 + [(nenv, nodes)] * 4 + [weight.shape] + [mass.shape] * 3 + [(nenv,)]
    outputs = []
    for num, target in enumerate(shapes):
        dtype = bool if len(target) == 1 else np.float32
        if not prod(target):
            outputs.append(np.empty(target, dtype))
        else:
            values = np.concatenate([batch[num] for batch in batches])
            outputs.append(values.reshape(-1, *target[1:])[:nenv].astype(dtype, copy=False))
    return PlasticHeat(*outputs)
