"""Ordered compliant exchange between a runtime grid stencil and bound particles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_pbd_exchange', (
    'timestep', 'grid_mass', 'grid_momentum', 'grid_valid', 'position', 'velocity', 'inv_mass', 'valid',
    'node_index', 'weight', 'neighbor_valid', 'weights', 'compliance', 'point_valid'), (
    'grid_momentum', 'grid_velocity', 'position', 'velocity', 'local_velocity', 'point_velocity', 'impulse',
    'grid_impulse', 'particle_impulse', 'reaction', 'no_response'))
ExchangeData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op0=nl.equal,
                               operand0=right, engine=nisa.vector_engine)
        elif op == 'column':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left).permute((0, 1, 3, 2)),
                             engine=nisa.vector_engine)
        elif op in ('weighted', 'masked'):
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left)
            factors = _conv._view(slots, right).broadcast(3, dst.shape[3])
            if op == 'weighted':
                if source.shape[2] != dst.shape[2]:
                    source = source.broadcast(2, dst.shape[2])
                nisa.tensor_tensor(dst=dst, data1=source, data2=factors, op=nl.multiply, engine=nisa.vector_engine)
            else:
                nisa.tensor_copy_predicated(dst=dst, src=source, predicate=factors.view(nl.uint32))
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _issue(cx, op, dst, source, operand):
    cx.ops.append((op, dst.ref(), source.ref(), operand.ref() if isinstance(operand, _conv.Tile) else operand))
    cx.instructions['Vector'] += 1


def _masked(cx, source, mask):
    result = cx.binary('fill', source, 0.)
    _issue(cx, 'masked', result, source, mask)
    return result


def _positive(cx, values, floor=0.):
    zero = cx.binary('fill', values, floor)
    mask = cx.binary('greater', values, zero)
    cx.release(zero)
    return mask


def _stencil(cx, occupied, bindings):
    fields = cx.fields
    nodes = occupied.shape[0]
    count = len(bindings)
    coeff = cx.temp(count, nodes)
    cx.issue('fill', coeff, coeff, 0.)
    if 'weight' in fields:
        weight = cx.select(fields['neighbor_valid'], fields['weight'], 0.)
        matches = cx.temp(*weight.shape)
        for node in range(nodes):
            _issue(cx, 'match', matches, fields['node_index'], node)
            chosen = cx.select(matches, weight, 0.)
            cx.issue('sum_cols', coeff.cols(node), chosen)
            cx.release(chosen)
        cx.release(matches)
        cx.release(weight)
    enabled = cx.temp(1, nodes)
    _issue(cx, 'column', enabled, occupied, None)
    cx.issue('mul_rows', coeff, coeff, enabled)
    cx.release(enabled)
    total = cx.temp(count, 1)
    cx.issue('sum_cols', total, coeff)
    supported = _positive(cx, total)
    active = cx.select(fields['point_valid'], supported, 0.)
    cx.release(supported)
    for row, ends in enumerate(bindings):
        flag = active.rows(row, 1)
        for end in ends:
            kept = cx.select(fields['valid'].rows(end, 1), flag, 0.)
            cx.issue('copy', flag, kept)
            cx.release(kept)
    inverse = emit_recip_or(cx, total, active, 0.)
    cx.release(total)
    normalized = cx.temp(count, nodes)
    _issue(cx, 'weighted', normalized, coeff, inverse)
    cx.release(inverse)
    cx.release(coeff)
    result = _masked(cx, normalized, active)
    cx.release(normalized)
    return result, active


def _sum_rows(cx, dst, values):
    cx.issue('copy', dst, values.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('add', dst, dst, values.rows(row, 1))


def _exchange(cx, row, ends, coeff, bary, inverse_mass, mobility, dynamic, softness, active):
    fields = cx.fields
    local, point, impulse = (fields[name].rows(row, 1) for name in ('local_velocity', 'point_velocity', 'impulse'))
    grid = fields['grid_momentum']
    speed = fields['velocity']
    alpha = cx.temp(grid.shape[0], 1)
    _issue(cx, 'column', alpha, coeff.rows(row, 1), None)
    terms = _masked(cx, grid, alpha)
    _issue(cx, 'weighted', terms, terms, inverse_mass)
    _issue(cx, 'weighted', terms, terms, alpha)
    _sum_rows(cx, local, terms)
    squares = cx.binary('mul', alpha, alpha)
    cx.issue('mul', squares, squares, inverse_mass)
    response = cx.temp(1, 1)
    _sum_rows(cx, response, squares)
    cx.release(squares)
    beta = cx.temp(len(ends), 1)
    _issue(cx, 'column', beta, bary.rows(row, 1), None)
    velocities = _conv.gather_static(cx, speed, ends)
    _issue(cx, 'weighted', velocities, velocities, beta)
    sampled = cx.temp(1, 3)
    _sum_rows(cx, sampled, velocities)
    cx.issue('fill', point, point, 0.)
    _issue(cx, 'masked', point, sampled, active.rows(row, 1))
    cx.release(sampled)
    cx.release(velocities)
    mobilities = _conv.gather_static(cx, mobility, ends)
    squares = cx.binary('mul', beta, beta)
    cx.issue('mul', squares, squares, mobilities)
    particle_response = cx.temp(1, 1)
    _sum_rows(cx, particle_response, squares)
    cx.release(squares)
    cx.issue('add', particle_response, particle_response, softness.rows(row, 1))
    cx.issue('add', response, response, particle_response)
    cx.release(particle_response)
    inverse = emit_recip_or(cx, response, active.rows(row, 1), 0.)
    cx.release(response)
    cx.issue('sub', impulse, local, point)
    _issue(cx, 'weighted', impulse, impulse, inverse)
    cx.release(inverse)

    _issue(cx, 'weighted', terms, impulse, alpha)
    cx.issue('sub', fields['grid_impulse'], fields['grid_impulse'], terms)
    updated = cx.binary('sub', grid, terms)
    _issue(cx, 'masked', grid, updated, alpha)
    for tile in (updated, terms, alpha):
        cx.release(tile)
    shares = cx.temp(len(ends), 3)
    _issue(cx, 'weighted', shares, impulse, beta)
    cx.release(beta)
    moving = _conv.gather_static(cx, dynamic, ends)
    delivered = _masked(cx, shares, moving)
    cx.release(moving)
    _conv.scatter_add_static(cx, fields['particle_impulse'], ends, delivered)
    cx.issue('sub', shares, shares, delivered)
    _conv.scatter_add_static(cx, fields['reaction'], ends, shares)
    _issue(cx, 'weighted', delivered, delivered, mobilities)
    _conv.scatter_add_static(cx, speed, ends, delivered)
    for tile in (shares, delivered, mobilities):
        cx.release(tile)


def emit(cx, bindings):
    fields = cx.fields
    for name in ('grid_impulse', 'particle_impulse', 'reaction'):
        cx.issue('fill', fields[name], fields[name], 0.)
    mass = cx.select(fields['grid_valid'], fields['grid_mass'], 0.)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    occupied = _positive(cx, mass, NODE_TINY)
    inverse_mass = emit_recip_or(cx, mass, occupied, 0.)
    cx.release(mass)
    mobility = cx.select(fields['valid'], fields['inv_mass'], 0.)
    dynamic = _positive(cx, mobility)
    fields['velocity'] = _masked(cx, fields['velocity'], dynamic)
    fields['position'] = _masked(cx, fields['position'], fields['valid'])
    coeff, active = _stencil(cx, occupied, bindings)
    cx.issue('le', fields['no_response'], active, 0.)
    bary = _masked(cx, fields['weights'], active)
    timestep = fields['timestep']
    squared = cx.binary('mul', timestep, timestep)
    inverse_dt2 = emit_recip(cx, squared)
    cx.release(squared)
    softness = cx.select(active, fields['compliance'], 0.)
    cx.issue('mul_rows', softness, softness, inverse_dt2)
    cx.release(inverse_dt2)
    for row, ends in enumerate(bindings):
        _exchange(cx, row, ends, coeff, bary, inverse_mass, mobility, dynamic, softness, active)
    for tile in (coeff, bary, mobility, softness, active):
        cx.release(tile)
    grid_speed = fields['grid_velocity']
    safe = _masked(cx, fields['grid_momentum'], occupied)
    _issue(cx, 'weighted', grid_speed, safe, inverse_mass)
    for tile in (safe, occupied, inverse_mass):
        cx.release(tile)
    position = fields['position']
    moved = cx.temp(*position.shape)
    for axis in range(3):
        cx.issue('mul_rows', moved.cols(axis), fields['velocity'].cols(axis), timestep)
    cx.issue('add', moved, moved, position)
    _issue(cx, 'masked', position, moved, dynamic)
    cx.release(moved)
    cx.release(dynamic)


def build(bindings, nnode, nparticle, nneighbor, G=1):
    """Specialize shared particle topology only; runtime arrays follow the reference's valid-input contract."""
    table = np.asarray(bindings)
    if table.ndim != 2 or table.dtype.kind not in 'iu' or min(table.shape) < 1:
        raise ValueError('expected a nonempty integer (point, endpoint) table')
    if min(nnode, nparticle) < 1 or nneighbor < 0:
        raise ValueError('expected positive node and particle counts and nonnegative stencil width')
    ends = table.tolist()
    if any(min(row) < 0 or max(row) >= nparticle or len(set(row)) != len(row) for row in ends):
        raise ValueError('expected distinct in-range particles per binding')
    count, width = table.shape
    sizes = ((1, 1), (nnode, 1), (nnode, 3), (nnode, 1), (nparticle, 3), (nparticle, 3),
             (nparticle, 1), (nparticle, 1), *((count, nneighbor),) * 3, (count, width), (count, 1), (count, 1))
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        if shape[1]:
            dtype = nl.int32 if name.endswith('valid') or name == 'node_index' else nl.float32
            cx.fields[name] = cx.temp(*shape, dtype)
    inputs = tuple(cx.fields)
    for name, rows in zip(BINDING.writes[4:10], (count, count, count, nnode, nparticle, nparticle), strict=True):
        cx.fields[name] = cx.temp(rows, 3)
    cx.fields['grid_velocity'] = cx.temp(nnode, 3)
    cx.fields['no_response'] = cx.temp(count, 1, nl.int32)
    emit(cx, ends)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    def lower(args):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    @nki.jit
    def kernel(timestep, grid_mass, grid_momentum, grid_valid, position, velocity, inv_mass, valid,
               node_index, weight, neighbor_valid, weights, compliance, point_valid):
        return lower((timestep, grid_mass, grid_momentum, grid_valid, position, velocity, inv_mass, valid,
                      node_index, weight, neighbor_valid, weights, compliance, point_valid))

    @nki.jit
    def empty(timestep, grid_mass, grid_momentum, grid_valid, position, velocity, inv_mass, valid,
              weights, compliance, point_valid):
        return lower((timestep, grid_mass, grid_momentum, grid_valid, position, velocity, inv_mass, valid,
                      weights, compliance, point_valid))

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if nneighbor else empty, shapes[:len(inputs)], dtypes, input_names=inputs)


def mpm_pbd_exchange(timestep, grid_mass, grid_momentum, grid_valid, position, velocity, inv_mass, valid,
                     node_index, weight, neighbor_valid, bindings, weights, compliance, point_valid):
    """The reference's call on the kernel: the same arguments, broadcast as the reference broadcasts them.

    Returns ``{output: array}`` with the fields of the reference's result, in float32 and the reference's shapes.
    """
    grid_mass = np.asarray(grid_mass, np.float32)
    position = np.asarray(position, np.float32)
    weight = np.asarray(weight, np.float32)
    bindings = np.asarray(bindings)
    nenv, nnode = grid_mass.shape
    nparticle, (count, width), nneighbor = position.shape[1], bindings.shape, weight.shape[2]

    def field(value, tail, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), (nenv, *tail))

    stencil, point = (count, nneighbor), (count,)
    fields = dict(
        timestep=field(timestep, ()), grid_mass=grid_mass, grid_momentum=field(grid_momentum, (nnode, 3)),
        grid_valid=field(grid_valid, (nnode,), bool), position=position, velocity=field(velocity, (nparticle, 3)),
        inv_mass=field(inv_mass, (nparticle,)), valid=field(valid, (nparticle,), bool),
        node_index=field(node_index, stencil, np.int32), weight=weight,
        neighbor_valid=field(neighbor_valid, stencil, bool), weights=field(weights, (count, width)),
        compliance=field(compliance, point), point_valid=field(point_valid, point, bool))
    rows = dict(grid_velocity=nnode, local_velocity=count, point_velocity=count, impulse=count, grid_impulse=nnode,
                particle_impulse=nparticle, reaction=nparticle)
    for name, size in rows.items():
        fields[name] = np.empty((nenv, size, 3), np.float32)
    fields['no_response'] = np.empty((nenv, count), bool)
    kernel = build(bindings, nnode, nparticle, nneighbor)
    result = kernel.simulate(ExchangeData(nenv, np.float32, **fields))
    return {name: getattr(result, name) for name in BINDING.writes}
