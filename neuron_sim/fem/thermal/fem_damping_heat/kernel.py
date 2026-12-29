"""Fused tetrahedral damping and thermal commit from a runtime mechanical frame."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.material import fem_piola_transform
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('fem_damping_heat',
                  ('current', 'velocity', 'bulk', 'shear', 'conversion', 'nodal_capacity', 'temperature', 'dt',
                   'valid'),
                  ('valid', 'strain_rate', 'element_force', 'nodal_force', 'dissipation_power', 'dissipated_work',
                   'element_heat', 'unconverted', 'nodal_heat', 'temperature', 'nodal_capacity', 'bad_state'))
FemDampingHeat = namedtuple('FemDampingHeat', BINDING.writes)


def _geometry(reference, tets):
    if reference.ndim != 2 or reference.shape[1] != 3 or reference.dtype != np.float32:
        raise ValueError('expected float32 reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu' or not len(tets):
        raise ValueError('expected nonempty integer tetrahedra (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    base, node1, node2, node3 = reference[tets.T]
    first, second, third = node1 - base, node2 - base, node3 - base
    signed = sum(first[:, axis] * (second[:, head] * third[:, tail] - second[:, tail] * third[:, head])
                 for axis, head, tail in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
    volume = abs(signed) / 6
    if not np.isfinite(volume).all():
        raise ValueError('non-finite reference volume')
    used = volume > 0
    _, geometry = _reference(reference, tets[used])
    inverse = np.zeros((len(tets), 3, 3), np.float32)
    inverse[used] = geometry[:, :9].reshape(-1, 3, 3)
    return np.concatenate((-inverse.sum(axis=1), inverse.reshape(-1, 9), -volume[:, None]), axis=1)


def _gradient(cx, nodes, tets, geometry, valid):
    edges = cx.temp(len(tets), 9)
    for row, indices in enumerate(tets.tolist()):
        base = nodes.rows(indices[0], 1)
        for col, node in enumerate(indices[1:]):
            cx.issue('sub', edges.rows(row, 1).cols(3 * col, 3), nodes.rows(node, 1), base)
    moved = emit_mat_t(cx, edges)
    raw = emit_mat_mat(cx, moved, geometry.cols(3, 9))
    _release(cx, edges, moved)
    gradient = cx.binary('fill', raw, 0.)
    for col in range(9):
        cx.issue('copy_if', gradient.cols(col), raw.cols(col), valid)
    cx.release(raw)
    return gradient


def _damping(cx, gradient, speed, bulk, shear, volume):
    transposed = emit_mat_t(cx, gradient)
    product = emit_mat_mat(cx, transposed, speed)
    cx.release(transposed)
    rate = emit_mat_t(cx, product)
    cx.issue('add', rate, rate, product)
    cx.issue('scale', rate, rate, .5)
    cx.release(product)
    trace = cx.binary('add', rate.cols(0), rate.cols(4))
    cx.issue('add', trace, trace, rate.cols(8))
    mean = cx.binary('scale', trace, 1 / 3)
    dev = cx.binary('copy', rate)
    for col in (0, 4, 8):
        cx.issue('sub', dev.cols(col), rate.cols(col), mean)
    twice = cx.binary('scale', shear, 2.)
    pressure = cx.binary('mul', bulk, trace)
    second = _scale(cx, twice, dev)
    for col in (0, 4, 8):
        cx.issue('add', second.cols(col), second.cols(col), pressure)
    cx.issue('mul', dev, dev, dev)
    power = cx.temp(*trace.shape)
    cx.issue('sum_cols', power, dev)
    cx.issue('mul', power, power, twice)
    cx.issue('mul', trace, trace, trace)
    cx.issue('mul', trace, trace, bulk)
    cx.issue('add', power, power, trace)
    cx.issue('mul', power, power, volume)
    _release(cx, trace, mean, dev, twice, pressure)
    return rate, second, power


def _assemble(cx, tets, nodes, local, heat):
    force = cx.temp(nodes, 3)
    deposited = cx.temp(nodes, 1)
    for tile in (force, deposited):
        cx.issue('fill', tile, tile, 0.)
    share = cx.binary('scale', heat, .25)
    for corner, indices in enumerate(tets.T):
        scatter_add_static(cx, force, indices, local.cols(3 * corner, 3))
        scatter_add_static(cx, deposited, indices, share)
    cx.release(share)
    return force, deposited


def _bad_state(cx, capacity_ok, *fields):
    good = cx.temp(1, 1)
    cx.issue('fill', good, good, 1.)
    for row in range(capacity_ok.shape[0]):
        cx.issue('mul', good, good, capacity_ok.rows(row, 1))
    for field in fields:
        finite = cx.binary('mask_bits', field, 0x7f800000)
        cx.issue('lt', finite, finite, float('inf'))
        rows = cx.temp(field.shape[0], 1)
        cx.issue('min_cols', rows, finite)
        for row in range(rows.shape[0]):
            cx.issue('mul', good, good, rows.rows(row, 1))
        _release(cx, finite, rows)
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('lt', bad, good, 1.)
    cx.release(good)
    return bad


def emit(cx, tets, geometry, current, velocity, bulk, shear, conversion, nodal_capacity, temperature, dt, valid):
    """Borrow frame tiles and [grad N0..3, -V0]; return tiles in binding order.

    ``nodal_capacity`` is the already lumped capacity per node, as the NumPy reference takes it.
    """
    volume = cx.binary('neg', geometry.cols(12))
    nonzero = cx.binary('lt', geometry.cols(12), 0.)
    active = cx.temp(len(tets), 1, nl.int32)
    cx.issue('fill', active, active, 0.)
    cx.issue('copy_if', active, valid, nonzero)
    cx.release(nonzero)
    gradient = _gradient(cx, current, tets, geometry, active)
    speed = _gradient(cx, velocity, tets, geometry, active)
    active_bulk = cx.select(active, bulk, 0.)
    active_shear = cx.select(active, shear, 0.)
    rate, second, power = _damping(cx, gradient, speed, active_bulk, active_shear, volume)
    _release(cx, speed, active_bulk, active_shear)
    first = fem_piola_transform.emit(cx, gradient, second, active)
    raw = fem_element_force.emit(cx, first, active, geometry)
    _release(cx, gradient, second, first)
    local = cx.binary('fill', raw, 0.)
    for col in range(12):
        cx.issue('copy_if', local.cols(col), raw.cols(col), active)
    cx.release(raw)
    work = cx.binary('mul_rows', power, dt)
    fraction = cx.select(active, conversion, 0.)
    heat = cx.binary('mul', work, fraction)
    loss = cx.binary('fill', fraction, 1.)
    cx.issue('sub', loss, loss, fraction)
    cx.issue('mul', loss, loss, work)
    force, deposited = _assemble(cx, tets, current.shape[0], local, heat)
    capacity = cx.binary('copy', nodal_capacity)
    _release(cx, fraction, volume)
    zero = cx.binary('fill', capacity, 0.)
    heated = cx.binary('greater', deposited, zero)
    positive = cx.binary('greater', capacity, zero)
    capacity_ok = cx.select(heated, positive, 1.)
    cx.issue('mul', heated, heated, positive)
    safe = cx.select(heated, capacity, 1.)
    delta = emit_div(cx, deposited, safe)
    cx.issue('add', delta, temperature, delta)
    updated = cx.select(heated, delta, temperature)
    _release(cx, zero, positive, heated, safe, delta)
    bad = _bad_state(cx, capacity_ok, power, work, heat, force, capacity, updated)
    cx.release(capacity_ok)
    return active, rate, local, force, power, work, heat, loss, deposited, updated, capacity, bad


class HeatKernel(Kernel):
    def frame(self, current, velocity, bulk, shear, conversion, nodal_capacity, temperature, dt, valid=True):
        """Broadcast only. Capacity is already lumped per node and broadcasts to (env, node), as in the reference."""
        envs = len(current)
        nodes = self.shapes[0][2]
        shape = (envs, self.shapes[2][2])
        if current.shape != (envs, nodes, 3) or velocity.shape != current.shape or temperature.shape != (envs, nodes):
            raise ValueError('expected nodal coordinates, velocities and temperatures')
        if any(field.dtype != np.float32 for field in (current, velocity, temperature)):
            raise TypeError('expected float32 state')
        valid = np.broadcast_to(valid, shape)
        if valid.dtype != np.bool_:
            raise TypeError('expected boolean validity')
        return SimpleNamespace(nenv=envs, current=current, velocity=velocity, temperature=temperature,
                               bulk=np.broadcast_to(bulk, shape), shear=np.broadcast_to(shear, shape),
                               conversion=np.broadcast_to(conversion, shape), valid=valid,
                               nodal_capacity=np.broadcast_to(nodal_capacity, (envs, nodes)),
                               dt=np.broadcast_to(dt, (envs,)))

    def run(self, *args, **kwargs):
        data = self.frame(*args, **kwargs)
        nodes, rows = data.temperature.shape[1], data.valid.shape[1]
        tails = ((rows,), (rows, 3, 3), (rows, 4, 3), (nodes, 3), *((rows,),) * 4, *((nodes,),) * 3, ())
        result = FemDampingHeat(*(np.empty((data.nenv, *tail), bool if name in ('valid', 'bad_state') else np.float32)
                                  for name, tail in zip(self.writes, tails, strict=True)))
        width = 128 * self.G
        for batch, inputs in enumerate(self.batches(data)):
            for target, output in zip(result, self.simulate_batch(*inputs), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    values = _geometry(reference, tets)
    nodes, rows = len(reference), len(tets)
    cx = Context(G)
    inputs = (cx.temp(nodes, 3), cx.temp(nodes, 3), *(cx.temp(rows, 1) for _ in range(3)),
              cx.temp(nodes, 1), cx.temp(nodes, 1), cx.temp(1, 1), cx.temp(rows, 1, nl.int32))
    geometry = cx.temp(rows, 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, geometry, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(current, velocity, bulk, shear, conversion, nodal_capacity, temperature, dt, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((current, velocity, bulk, shear, conversion, nodal_capacity, temperature, dt,
                                       valid, _conv.shared_constant(constants))):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return HeatKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(inputs)], (np.float32,) * 8 + (np.int32,))


def fem_damping_heat(reference, tets, *args, G=1, **kwargs):
    return build(reference, tets, G).run(*args, **kwargs)
