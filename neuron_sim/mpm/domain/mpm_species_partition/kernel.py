"""Two-phase MPM species exchange on runtime particle stencils."""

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

BINDING = Binding('mpm_species_partition',
                  ('mass', 'fraction', 'material', 'valid', 'node_index', 'weight', 'neighbor_valid',
                   'partition_ratio', 'transfer_coefficient', 'dt'),
                  ('grid_mass', 'grid_species', 'grid_fraction', 'interface', 'flux', 'grid_change',
                   'grid_species_new', 'particle_fraction'))
ParticleData = make_data_class(BINDING.reads + BINDING.writes)
SpeciesPartition = namedtuple('SpeciesPartition', BINDING.writes)


@dataclass(frozen=True)
class Grid:
    nparticle: int
    nslot: int
    grid_shape: tuple

    def edges(self):
        nodes = np.arange(prod(self.grid_shape)).reshape(self.grid_shape)
        pairs = [(nodes.ravel(), nodes.ravel())]
        for axis in range(3):
            planes = np.moveaxis(nodes, axis, 0)
            low, high = planes[:-1].ravel(), planes[1:].ravel()
            pairs.extend(((low, high), (high, low)))
        return np.concatenate(pairs, axis=1)


def _vector(cx, op, source, other=None, target=None):
    if target is None:
        target = cx.temp(*source.shape)
    cx.ops.append((op, target.ref(), source.ref(), other.ref() if isinstance(other, _conv.Tile) else other))
    cx.instructions['Vector'] += 1
    return target


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('equal', 'positive', 'cap'):
            func = nl.equal if op == 'equal' else (nl.maximum if op == 'positive' else nl.minimum)
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op0=func,
                               operand0=right, engine=nisa.vector_engine)
        elif op in ('minimum', 'mul_cols'):
            source = _conv._view(slots, left)
            other = _conv._view(slots, right)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=source,
                               data2=other.broadcast(3, source.shape[3]) if op == 'mul_cols' else other,
                               op=nl.multiply if op == 'mul_cols' else nl.minimum, engine=nisa.vector_engine)
        elif op == 'sum_particles':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    mask = cx.binary('greater', value, zero)
    cx.release(zero)
    return mask


def _inverse(cx, value):
    """1 / value of a node mass, stock, room or edge total, 0 at or below the smallest normal float32
    (``mpm_grid_update.static.held``: the reciprocal of a subnormal value is inf)."""
    mask = _positive(cx, value, NODE_TINY)
    result = emit_recip_or(cx, value, mask, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    cx.release(mask)
    return result


def _deposit(cx, model):
    fields = cx.fields
    active = cx.binary('mul', fields['valid'], _positive(cx, fields['mass']))
    use = _vector(cx, 'mul_cols', fields['neighbor_valid'], active)
    cx.issue('mul', use, use, _positive(cx, fields['weight']))
    weight = cx.select(use, fields['weight'], 0.)
    total = cx.temp(model.nparticle, 1)
    cx.issue('sum_cols', total, weight)
    supported = _positive(cx, total)
    mass = cx.select(supported, fields['mass'], 0.)
    fraction = cx.select(supported, fields['fraction'], 0.)
    share = _vector(cx, 'mul_cols', weight, _inverse(cx, total))
    phases = [_vector(cx, 'equal', fields['material'], phase) for phase in range(2)]
    stencil = []
    for node in range(prod(model.grid_shape)):
        match = _vector(cx, 'equal', fields['node_index'], node)
        cx.issue('mul', match, match, share)
        portion = cx.temp(model.nparticle, 1)
        cx.issue('sum_cols', portion, match)
        cx.release(match)
        for phase, mask in enumerate(phases):
            part = cx.binary('mul', portion, mask)
            stencil.append((node, phase, part))
            amount = cx.binary('mul', part, mass)
            for name in ('grid_mass', 'grid_species'):
                if name == 'grid_species':
                    cx.issue('mul', amount, amount, fraction)
                _vector(cx, 'sum_particles', amount, target=fields[name].rows(node, 1).cols(phase))
            cx.release(amount)
        cx.release(portion)
    return fraction, stencil


def _ends(cx, grid, edges):
    return tuple(_conv.gather_static(cx, grid.cols(phase), nodes) for phase, nodes in enumerate(edges))


def _accumulate(cx, grid, edges, left, right):
    cx.issue('fill', grid, grid, 0.)
    _conv.scatter_add_static(cx, grid.cols(0), edges[0], left)
    _conv.scatter_add_static(cx, grid.cols(1), edges[1], right)


def _limit(cx, request, stock, room, edges):
    forward = _vector(cx, 'positive', request, 0.)
    backward = _vector(cx, 'positive', cx.binary('neg', request), 0.)
    outgoing, incoming = cx.temp(*stock.shape), cx.temp(*stock.shape)
    _accumulate(cx, outgoing, edges, forward, backward)
    _accumulate(cx, incoming, edges, backward, forward)
    supply = cx.binary('mul', stock, _inverse(cx, outgoing))
    space = cx.binary('mul', room, _inverse(cx, incoming))
    supply0, supply1 = _ends(cx, supply, edges)
    space0, space1 = _ends(cx, space, edges)
    scale = cx.select(_positive(cx, request), _vector(cx, 'minimum', supply0, space1),
                      _vector(cx, 'minimum', supply1, space0))
    return _vector(cx, 'cap', scale, 1.)


def emit(cx, model, edges):
    """Keep only particle stencils and phase balances live between stages."""
    resident = set(range(len(cx.shapes))) - cx.free

    def release_except(*kept):
        scratch = set(range(len(cx.shapes))) - resident - cx.free - {tile.slot for tile in kept}
        for index in scratch:
            rows, width = cx.shapes[index][2:]
            cx.release(_conv.Tile(index, 0, rows, 0, width))

    fields = cx.fields
    fraction, stencil = _deposit(cx, model)
    shares = [part for _, _, part in stencil]
    release_except(fraction, *shares)
    mass, stock, initial = (fields[name] for name in BINDING.writes[:3])
    cx.issue('mul', initial, stock, _inverse(cx, mass))
    left, right = _ends(cx, _positive(cx, mass, NODE_TINY), edges)
    interface = cx.binary('mul', left, right)
    cx.issue('copy', fields['interface'], interface)
    conc0, conc1 = _ends(cx, initial, edges)
    drive = cx.binary('mul_rows', conc0, fields['partition_ratio'])
    cx.issue('sub', drive, drive, conc1)
    rate = cx.binary('mul', fields['transfer_coefficient'], fields['dt'])
    request = cx.binary('mul_rows', drive, rate)
    cx.issue('mul', request, request, interface)
    release_except(fraction, request, *shares)
    room = cx.binary('sub', mass, stock)
    flux, change = fields['flux'], fields['grid_change']
    cx.issue('mul', flux, request, _limit(cx, request, stock, room, edges))
    _accumulate(cx, change, edges, cx.binary('neg', flux), flux)
    remaining = _vector(cx, 'positive', cx.binary('add', stock, change), 0.)
    _vector(cx, 'minimum', remaining, mass, fields['grid_species_new'])
    release_except(fraction, room, *shares)

    loss = cx.binary('mul', _vector(cx, 'positive', cx.binary('neg', change), 0.), _inverse(cx, stock))
    gain = cx.binary('mul', _vector(cx, 'positive', change, 0.), _inverse(cx, room))
    empty = cx.binary('offset', cx.binary('neg', fraction), 1.)
    increment = cx.binary('fill', fraction, 0.)
    for node, phase, part in stencil:
        added = cx.binary('mul_rows', empty, gain.rows(node, 1).cols(phase))
        removed = cx.binary('mul_rows', fraction, loss.rows(node, 1).cols(phase))
        cx.issue('sub', added, added, removed)
        cx.issue('mul', added, added, part)
        cx.issue('add', increment, increment, added)
        for tile in (part, added, removed):
            cx.release(tile)
    updated = _vector(cx, 'positive', cx.binary('add', fraction, increment), 0.)
    updated = _vector(cx, 'cap', updated, 1.)
    cx.issue('copy', fields['particle_fraction'], fields['fraction'])
    cx.issue('copy_if', fields['particle_fraction'], updated, _positive(cx, cx.binary('abs', increment)))
    release_except()


def build(m, G=1):
    edges = m.edges()
    cx = _conv.Context(G)
    particle, slot = (m.nparticle, 1), (m.nparticle, m.nslot)
    grid, edge = (prod(m.grid_shape), 2), (edges.shape[1], 1)
    sizes = [particle] * 4 + [slot] * 3 + [(1, 1)] * 3 + [grid] * 3 + [edge] * 2 + [grid] * 2 + [particle]
    integers = ('material', 'valid', 'node_index', 'neighbor_valid', 'interface')
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in integers else nl.float32)
    emit(cx, m, edges)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes)

    @nki.jit
    def kernel(mass, fraction, material, valid, node_index, weight, neighbor_valid,
               partition_ratio, transfer_coefficient, dt):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (mass, fraction, material, valid, node_index, weight, neighbor_valid,
                  partition_ratio, transfer_coefficient, dt)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in range(10, 18):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def prepare(mass, fraction, material, valid, node_index, weight, neighbor_valid,
            grid_shape, partition_ratio, transfer_coefficient, dt):
    """Validate the standalone array ABI and allocate logical output fields."""
    if any(field.dtype != np.float32 for field in (mass, fraction, weight)):
        raise TypeError('expected float32 mass, fraction and weight')
    if material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise TypeError('expected integer material and node indices')
    if valid.dtype != bool or neighbor_valid.dtype != bool:
        raise TypeError('expected boolean masks')
    if mass.ndim != 2 or not mass.shape == fraction.shape == material.shape == valid.shape:
        raise ValueError('expected matching particle fields')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching slot fields')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0:
        raise ValueError('expected three nonnegative grid dimensions')
    nenv, count, slots = weight.shape
    nodes = prod(map(int, shape))
    used = (valid & (mass > 0))[..., None] & neighbor_valid & (weight > 0)
    active = used.any(axis=2)
    indices, phases = node_index[used], material[active]
    if (indices < 0).any() or (indices >= nodes).any() or (phases < 0).any() or (phases > 1).any():
        raise IndexError('active node or material outside grid')
    if not ((fraction[active] >= 0) & (fraction[active] <= 1)).all():
        raise ValueError('active fraction outside [0, 1]')
    if not np.isfinite(mass[active]).all() or not np.isfinite(weight.sum(axis=2, where=used)).all():
        raise ValueError('expected finite active masses and weight sums')
    parameters = []
    for value in (partition_ratio, transfer_coefficient, dt):
        array = np.asarray(value, np.float32)
        if array.shape not in ((), (nenv,)) or not np.isfinite(array).all() or (array < 0).any():
            raise ValueError('invalid transfer parameter')
        parameters.append(np.broadcast_to(array, (nenv,)))
    if (parameters[0] <= 0).any():
        raise ValueError('partition ratio must be positive')
    if not count:
        mass = fraction = np.zeros((nenv, 1), np.float32)
        material = np.zeros((nenv, 1), np.int32)
        valid = np.zeros((nenv, 1), bool)
    if not slots or not count:
        padded = (nenv, max(count, 1), 1)
        node_index = np.zeros(padded, np.int32)
        weight = np.zeros(padded, np.float32)
        neighbor_valid = np.zeros(padded, bool)
    model = Grid(mass.shape[1], weight.shape[2], tuple(map(int, shape)) if nodes else (1, 1, 1))
    grid = (nenv, max(nodes, 1), 2)
    edge = (nenv, model.edges().shape[1])
    outputs = [np.empty(size, bool if name == 'interface' else np.float32) for name, size in zip(
        BINDING.writes, (grid, grid, grid, edge, edge, grid, grid, mass.shape), strict=True)]
    return model, ParticleData(nenv, np.float32, mass, fraction, material, valid, node_index, weight,
                               neighbor_valid, *parameters, *outputs)


def run(mass, fraction, material, valid, node_index, weight, neighbor_valid,
        grid_shape, partition_ratio, transfer_coefficient, dt):
    model, data = prepare(mass, fraction, material, valid, node_index, weight, neighbor_valid,
                          grid_shape, partition_ratio, transfer_coefficient, dt)
    result = build(model).simulate(data)
    grids = [getattr(result, name) for name in BINDING.writes[:-1]]
    if not prod(grid_shape):
        grids = [field[:, :0] for field in grids]
    return SpeciesPartition(*grids, result.particle_fraction[:, :mass.shape[1]])
