"""Single-step two-material species transport on resident particle and grid tiles."""

from collections import namedtuple
from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_species_transport',
                  ('mass', 'fraction', 'material', 'valid', 'node_index', 'weight', 'neighbor_valid',
                   'diffusivity', 'dt'),
                  ('grid_mass', 'grid_species', 'grid_fraction', 'grid_change', 'grid_species_new',
                   'particle_fraction'))
SpeciesTransport = namedtuple('SpeciesTransport', BINDING.writes)
TransportData = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Grid:
    nparticle: int
    nneighbor: int
    grid_shape: tuple
    exchange: bool = False


def _edges(model):
    source, target = [], []
    shape = model.grid_shape
    for axis, size in enumerate(shape):
        stride = prod(shape[axis + 1:])
        for flip in range(1 + int(model.exchange)):
            for node in range(prod(shape)):
                if node // stride % size + 1 < size:
                    for phase in (0, 1):
                        source.append(2 * node + phase)
                        target.append(2 * (node + stride) + (phase ^ flip))
    if model.exchange:
        for node in range(prod(shape)):
            source.append(2 * node)
            target.append(2 * node + 1)
    return source + target, target + source


def _vector(cx, op, left, right=None, dst=None):
    if dst is None:
        dst = cx.temp(*left.shape)
    cx.ops.append((op, dst.ref(), left.ref(), right.ref() if isinstance(right, _conv.Tile) else right))
    cx.instructions['Vector'] += 1
    return dst


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'reduce_particles':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif op == 'mul_cols':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right).broadcast(3, src.shape[3]),
                               op=nl.multiply, engine=nisa.vector_engine)
        elif op == 'minimum':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=nl.minimum,
                               engine=nisa.vector_engine)
        elif op in ('positive', 'equal', 'floor_zero', 'cap_one'):
            func = nl.greater if op == 'positive' else nl.equal
            if op in ('floor_zero', 'cap_one'):
                func = nl.maximum if op == 'floor_zero' else nl.minimum
            nisa.tensor_scalar(dst=dst, data=src, op0=func, operand0=right, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _exact_seed(cx, value):
    return cx.binary('recip_exact', value)


def _inverse(cx, value):
    """1 / value of a node mass, species stock, room or edge request total, 0 at or below the smallest normal float32
    (``mpm_grid_update.static.held``: the reciprocal of a subnormal value is inf)."""
    positive = _vector(cx, 'positive', value, NODE_TINY)
    inverse = emit_recip_or(cx, value, positive, 0., seed=_exact_seed, steps=0)
    cx.release(positive)
    return inverse


def _scatter(cx):
    fields = cx.fields
    mass, fraction, material, valid, index, weight, neighbor = (fields[key] for key in BINDING.reads[:7])
    active = _vector(cx, 'positive', mass, 0.)
    cx.issue('mul', active, active, valid)
    mask = _vector(cx, 'positive', weight, 0.)
    cx.issue('mul', mask, mask, neighbor)
    _vector(cx, 'mul_cols', mask, active, mask)
    cx.release(active)
    weights = cx.select(mask, weight, 0.)
    cx.release(mask)
    total = cx.temp(mass.shape[0], 1)
    cx.issue('sum_cols', total, weights)
    supported = _vector(cx, 'positive', total, 0.)
    clean_mass = cx.select(supported, mass, 0.)
    concentration = cx.select(supported, fraction, 0.)
    inverse = emit_recip_or(cx, total, supported, 0., seed=_exact_seed, steps=0)
    cx.release(total)
    cx.release(supported)
    _vector(cx, 'mul_cols', weights, inverse, weights)
    cx.release(inverse)
    shares = []
    for node in range(fields['grid_mass'].shape[0] // 2):
        matching = _vector(cx, 'equal', index, node)
        cx.issue('mul', matching, matching, weights)
        combined = cx.temp(*mass.shape)
        cx.issue('sum_cols', combined, matching)
        cx.release(matching)
        for phase in (0, 1):
            share = _vector(cx, 'equal', material, phase)
            cx.issue('mul', share, share, combined)
            shares.append(share)
            amount = cx.binary('mul', share, clean_mass)
            for name in ('grid_mass', 'grid_species'):
                if name == 'grid_species':
                    cx.issue('mul', amount, amount, concentration)
                _vector(cx, 'reduce_particles', amount, dst=fields[name].rows(2 * node + phase, 1))
            cx.release(amount)
        cx.release(combined)
    cx.release(clean_mass)
    cx.release(weights)
    return shares, concentration


def _edge_limit(cx, requested, endpoints, available):
    total = cx.temp(*available.shape)
    cx.issue('fill', total, total, 0.)
    _conv.scatter_add_static(cx, total, endpoints, requested)
    limit = _inverse(cx, total)
    cx.release(total)
    cx.issue('mul', limit, limit, available)
    _vector(cx, 'cap_one', limit, 1., limit)
    result = _conv.gather_static(cx, limit, endpoints)
    cx.release(limit)
    return result


def _exchange(cx, source, target, room):
    fields = cx.fields
    change = fields['grid_change']
    cx.issue('fill', change, change, 0.)
    if not source:
        return
    requested = _conv.gather_static(cx, fields['grid_fraction'], source)
    other = _conv.gather_static(cx, fields['grid_fraction'], target)
    cx.issue('sub', requested, requested, other)
    cx.release(other)
    _vector(cx, 'floor_zero', requested, 0., requested)
    occupied = _vector(cx, 'positive', fields['grid_mass'], NODE_TINY)
    for endpoints in (source, target):
        mask = _conv.gather_static(cx, occupied, endpoints)
        cx.issue('mul', requested, requested, mask)
        cx.release(mask)
    cx.release(occupied)
    rate = cx.binary('mul', fields['diffusivity'], fields['dt'])
    cx.issue('mul_rows', requested, requested, rate)
    cx.release(rate)
    supply = _edge_limit(cx, requested, source, fields['grid_species'])
    capacity = _edge_limit(cx, requested, target, room)
    _vector(cx, 'minimum', supply, capacity, supply)
    cx.issue('mul', requested, requested, supply)
    cx.release(supply)
    cx.release(capacity)
    _conv.scatter_add_static(cx, change, target, requested)
    cx.issue('scale', requested, requested, -1.)
    _conv.scatter_add_static(cx, change, source, requested)
    cx.release(requested)


def _back_transfer(cx, shares, concentration, room):
    fields = cx.fields
    change = fields['grid_change']
    increment = cx.temp(*concentration.shape)
    for sign, available in ((1., room), (-1., fields['grid_species'])):
        ratio = cx.binary('scale', change, sign)
        _vector(cx, 'floor_zero', ratio, 0., ratio)
        inverse = _inverse(cx, available)
        cx.issue('mul', ratio, ratio, inverse)
        cx.release(inverse)
        weighted = cx.temp(*concentration.shape)
        cx.issue('fill', weighted, weighted, 0.)
        for row, share in enumerate(shares):
            term = cx.binary('mul_rows', share, ratio.rows(row, 1))
            cx.issue('add', weighted, weighted, term)
            cx.release(term)
        cx.release(ratio)
        if sign > 0:
            free = cx.binary('scale', concentration, -1.)
            cx.issue('offset', free, free, 1.)
            cx.issue('mul', increment, weighted, free)
            cx.release(free)
        else:
            cx.issue('mul', weighted, weighted, concentration)
            cx.issue('sub', increment, increment, weighted)
        cx.release(weighted)
    for tile in (*shares, room):
        cx.release(tile)
    updated = cx.binary('add', concentration, increment)
    cx.release(concentration)
    _vector(cx, 'floor_zero', updated, 0., updated)
    _vector(cx, 'cap_one', updated, 1., updated)
    output = fields['particle_fraction']
    cx.issue('copy', output, fields['fraction'])
    magnitude = cx.binary('abs', increment)
    moved = _vector(cx, 'positive', magnitude, 0.)
    cx.release(magnitude)
    cx.issue('copy_if', output, updated, moved)
    for tile in (updated, moved, increment):
        cx.release(tile)


def emit(cx, model, constants=None):
    shares, concentration = _scatter(cx)
    mass, species, fraction, change, updated = (cx.fields[key] for key in BINDING.writes[:5])
    inverse = _inverse(cx, mass)
    cx.issue('mul', fraction, species, inverse)
    cx.release(inverse)
    room = cx.binary('sub', mass, species)
    full = _vector(cx, 'equal', room, 0.)
    occupied = _vector(cx, 'positive', mass, NODE_TINY)
    cx.issue('copy_if', fraction, occupied, full)
    cx.release(full)
    cx.release(occupied)
    _exchange(cx, *_edges(model), room)
    cx.issue('add', updated, species, change)
    _back_transfer(cx, shares, concentration, room)


def build(m, G=1):
    cx = _conv.Context(G)
    particle = (m.nparticle, 1)
    slots = (m.nparticle, m.nneighbor)
    grid = (2 * prod(m.grid_shape), 1)
    sizes = [particle] * 4 + [slots] * 3 + [(1, 1)] * 2 + [grid] * 5 + [particle]
    if min(m.nparticle, m.nneighbor, *m.grid_shape) < 1 or len(m.grid_shape) != 3:
        raise ValueError('expected positive physical dimensions')
    integers = ('material', 'valid', 'node_index', 'neighbor_valid')
    for key, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[key] = cx.temp(*size, nl.int32 if key in integers else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sizes)

    @nki.jit
    def kernel(mass, fraction, material, valid, node_index, weight, neighbor_valid, diffusivity, dt):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (mass, fraction, material, valid, node_index, weight, neighbor_valid, diffusivity, dt)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in range(9, 15)]
        for index, output in enumerate(outputs):
            nisa.dma_copy(dst=output, src=tiles[9 + index])
        return tuple(outputs)

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:9], inputs)


def prepare(mass, fraction, material, valid, node_index, weight, neighbor_valid,
            grid_shape, diffusivity, dt, *, exchange=False):
    """Validate the array boundary and pad zero-length physical axes with inactive slots."""
    if any(field.dtype != np.float32 for field in (mass, fraction, weight)):
        raise TypeError('expected float32 mass, fraction and weight')
    if valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise TypeError('expected integer material and node indices')
    if mass.ndim != 2 or not mass.shape == fraction.shape == material.shape == valid.shape:
        raise ValueError('inconsistent particle fields')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('inconsistent neighbor fields')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0:
        raise ValueError('expected three nonnegative grid dimensions')
    shape = tuple(map(int, shape))
    nenv, particles, neighbors = weight.shape
    active = valid & (mass > 0)
    slots = active[..., None] & neighbor_valid & (weight > 0)
    supported = slots.any(axis=-1)
    nodes, phases = node_index[slots], material[supported]
    if not ((nodes >= 0) & (nodes < prod(shape))).all() or not ((phases >= 0) & (phases <= 1)).all():
        raise IndexError('active node or material outside grid')
    concentrations = fraction[supported]
    if not ((concentrations >= 0) & (concentrations <= 1)).all():
        raise ValueError('active fraction must be in [0, 1]')
    parameters = [np.broadcast_to(np.asarray(value, np.float32), (nenv,)) for value in (diffusivity, dt)]
    if any(not np.isfinite(value).all() or not (value >= 0).all() for value in parameters):
        raise ValueError('expected finite nonnegative diffusivity and dt')
    model = Grid(max(particles, 1), max(neighbors, 1), shape if prod(shape) else (1, 1, 1), exchange)
    fields = (mass, fraction, material, valid, node_index, weight, neighbor_valid)
    if not particles or not neighbors:
        padding = ((0, 0), (0, int(not particles)), (0, int(not neighbors)))
        fields = tuple(np.pad(field, padding[:field.ndim]) for field in fields)
    grids = [np.empty((nenv, prod(model.grid_shape), 2), np.float32) for _ in range(5)]
    data = TransportData(nenv, np.float32, *fields, *parameters, *grids, np.empty_like(fields[0]))
    return model, data


def run(mass, fraction, material, valid, node_index, weight, neighbor_valid,
        grid_shape, diffusivity, dt, *, exchange=False):
    model, data = prepare(mass, fraction, material, valid, node_index, weight, neighbor_valid,
                          grid_shape, diffusivity, dt, exchange=exchange)
    result = build(model).simulate(data)
    grids = (getattr(result, name)[:, :prod(grid_shape)] for name in BINDING.writes[:5])
    return SpeciesTransport(*grids, result.particle_fraction[:, :mass.shape[1]])
