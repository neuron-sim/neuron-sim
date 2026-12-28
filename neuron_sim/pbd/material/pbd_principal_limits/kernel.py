"""Standalone XPBD normal-strain blocks, with the 27 KKT states in parallel, averaged per node."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_average, emit_count
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class PrincipalLimitsStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray
    bad_env: np.ndarray


BINDING = Binding('pbd_principal_limits', ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass',
                                            'lower', 'upper', 'compliance', 'reference', 'material_axes',
                                            'valid', 'constraint_valid'),
                  PrincipalLimitsStep._fields)
AXES = range(3)


class _Context(conv.Context):
    def spread(self, value, width=27):
        result = self.temp(value.shape[0], width)
        self.ops.append(('spread', result.ref(), value.ref(), width))
        self.instructions['Vector'] += 1
        return result

    def reduce(self, op, value):
        result = self.temp(value.shape[0], 1)
        self.issue(op, result, value)
        return result

    def total(self, terms):
        terms = iter(terms)
        result = self.binary('copy', next(terms))
        for term in terms:
            self.issue('add', result, result, term)
        return result

    def product(self, *terms):
        result = self.binary('mul', terms[0], terms[1])
        for term in terms[2:]:
            self.issue('mul', result, result, term)
        return result

    def live_slots(self):
        return set(range(len(self.shapes))) - self.free

    def discard_except(self, keep):
        for slot in self.live_slots() - keep:
            self.release(conv.Tile(slot, 0, self.shapes[slot][2], 0, self.shapes[slot][3]))


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == 'spread':
            nisa.tensor_copy(dst=conv._view(slots, dst), src=conv._view(slots, left).broadcast(3, right),
                             engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, ((op, dst, left, right),))


def _states(cx, count):
    order = cx.temp(count, 27)
    for index in range(27):
        cx.issue('fill', order.cols(index), order.cols(index), float(index))
    states = []
    for stride in (9, 3, 1):
        code = cx.temp(count, 27)
        for start in range(0, 27, stride):
            part = code.cols(start, stride)
            cx.issue('fill', part, part, float(start // stride % 3))
        states.append((cx.binary('ge', code, 1.), cx.binary('ge', code, 2.)))
    return order, states


def _solve(cx, matrix, rhs):
    """Right-looking Cholesky on [T,27] lanes, rejecting small Schur pivots."""
    keep = cx.live_slots()
    inverse = []
    accepted = cx.binary('fill', rhs[0], 1.)
    cutoff = [cx.binary('scale', matrix[axis, axis], 2.**-19) for axis in AXES]
    for col in AXES:
        pivot = matrix[col, col]
        valid = cx.binary('greater', pivot, cutoff[col])
        cx.issue('mul', accepted, accepted, valid)
        scale = emit_rsqrt(cx, cx.select(valid, pivot, 1.))
        inverse.append(scale)
        cx.issue('mul', rhs[col], rhs[col], scale)
        for row in range(col + 1, 3):
            entry = matrix[row, col]
            cx.issue('mul', entry, entry, scale)
            cx.issue('sub', rhs[row], rhs[row], cx.product(entry, rhs[col]))
            for other in range(col + 1, row + 1):
                target = matrix[row, other]
                cx.issue('sub', target, target, cx.product(entry, matrix[other, col]))
    for col in reversed(AXES):
        if col < 2:
            tail = cx.total(cx.product(matrix[row, col], rhs[row]) for row in range(col + 1, 3))
            cx.issue('sub', rhs[col], rhs[col], tail)
        cx.issue('mul', rhs[col], rhs[col], inverse[col])
    cx.discard_except(keep | {accepted.slot})
    return accepted


def _project(cx, response, strain, limits, old, patterns):
    order, states = patterns
    lower, upper, alpha = limits
    matrix, rhs, offsets, mobile = {}, [], [], []
    for axis, (active, high) in enumerate(states):
        keep = cx.live_slots()
        row = response[axis]
        previous = cx.total(cx.product(row[col], old.cols(col)) for col in AXES)
        offset = cx.spread(cx.binary('sub', strain[axis], previous))
        offsets.append(offset)
        mobile.append(cx.binary('greater', row[axis], cx.binary('fill', row[axis], 0.)))
        target = cx.select(high, upper[axis], lower[axis])
        rhs.append(cx.select(active, cx.binary('sub', target, offset), 0.))
        diagonal = cx.binary('add', row[axis], alpha.cols(axis))
        matrix[axis, axis] = cx.select(active, cx.spread(diagonal), 1.)
        for col in range(axis):
            matrix[axis, col] = cx.product(active, states[col][0], cx.spread(row[col]))
        cx.discard_except(keep | {tile.slot for tile in (*matrix.values(), *rhs, *offsets, *mobile)})
    accepted = _solve(cx, matrix, rhs)
    for tile in matrix.values():
        cx.release(tile)
    zero = cx.binary('fill', order, 0.)
    for axis, (active, high) in enumerate(states):
        keep = cx.live_slots()
        change = cx.total(cx.product(cx.spread(response[axis][col]), rhs[col]) for col in AXES)
        free = cx.binary('add', offsets[axis], change)
        outside = cx.binary('add', cx.binary('greater', lower[axis], free), cx.binary('greater', free, upper[axis]))
        movable = cx.spread(mobile[axis])
        inside = cx.binary('lt', cx.product(outside, movable), 0.5)
        signed = cx.select(high, cx.binary('greater', zero, rhs[axis]), cx.binary('greater', rhs[axis], zero))
        cx.issue('mul', accepted, accepted, cx.select(active, cx.product(signed, movable), inside))
        cx.discard_except(keep)
    index = cx.reduce('min_cols', cx.select(accepted, order, 27.))
    solved = cx.binary('lt', index, 27.)
    chosen = cx.binary('le', cx.binary('abs', cx.binary('sub', order, cx.spread(index))), 0.)
    updated = cx.binary('copy', old)
    for axis in AXES:
        value = cx.reduce('sum_cols', cx.select(chosen, rhs[axis], 0.))
        cx.issue('copy_if', updated.cols(axis), value, solved)
    return updated, cx.binary('lt', cx.product(solved, cx.total(mobile)), 0.5)


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda context, tile: context.binary('recip_exact', tile), steps=0)


def _coefficients(cx, nodes):
    points = [conv.gather_static(cx, cx.fields['reference'], vertex) for vertex in nodes.T]
    edges = [cx.binary('sub', point, points[0]) for point in points[1:]]
    normals = [emit_cross(cx, edges[(col + 1) % 3], edges[(col + 2) % 3]) for col in AXES]
    volume = emit_dot3(cx, edges[0], normals[0])
    nonzero = cx.binary('greater', cx.binary('abs', volume), cx.binary('fill', volume, 0.))
    inverse = _inverse(cx, cx.select(nonzero, volume, 1.))
    scale = cx.spread(cx.select(nonzero, inverse, 0.), 3)
    basis = [cx.product(normal, scale) for normal in normals]
    weights = []
    for axis in AXES:
        direction = cx.fields['material_axes'].cols(3 * axis, 3)
        slopes = [emit_dot3(cx, direction, vector) for vector in basis]
        weights.append([cx.spread(value, 3) for value in (cx.binary('neg', cx.total(slopes)), *slopes)])
    return weights


def _geometry(cx, position, nodes, coefficients, masses):
    points = [conv.gather_static(cx, position, vertex) for vertex in nodes.T]
    edges = [cx.binary('sub', point, points[0]) for point in points[1:]]
    strain, gradients = [], []
    for weights in coefficients:
        direction = cx.total(cx.product(weights[col + 1], edges[col]) for col in AXES)
        norm = emit_dot3(cx, direction, direction)
        strain.append(cx.binary('scale', cx.binary('offset', norm, -1.), 0.5))
        gradients.append([cx.product(weight, direction) for weight in weights])
    response = []
    for row in gradients:
        weighted = [cx.product(grad, mass) for grad, mass in zip(row, masses, strict=True)]
        response.append([cx.total(emit_dot3(cx, weighted[node], col[node]) for node in range(4))
                         for col in gradients])
    return strain, gradients, response


def _masks(cx, nodes):
    fields = cx.fields
    valid = cx.binary('copy', fields['valid'])
    enabled = cx.binary('copy', fields['constraint_valid'])
    for vertex in nodes.T:
        cx.issue('mul', enabled, enabled, conv.gather_static(cx, valid, vertex))
    mass = fields['inv_mass']
    particles = cx.binary('ge', mass, 0.)
    limits = cx.binary('ge', fields['compliance'], 0.)
    reversed_bounds = cx.binary('greater', fields['lower'], fields['upper'])
    cx.issue('mul', limits, limits, cx.binary('lt', reversed_bounds, 0.5))
    for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'lower', 'upper', 'compliance'):
        exponent = cx.binary('mask_bits', fields[name], 0x7f800000)
        finite = cx.binary('lt', exponent, float('inf'))
        if name in ('lower', 'upper', 'compliance'):
            cx.issue('mul', limits, limits, finite)
        else:
            cx.issue('mul', particles, particles, finite if name == 'inv_mass' else cx.reduce('min_cols', finite))
    bad = cx.temp(1, 1)
    cx.issue('fill', bad, bad, 0.)
    for mask, numeric in ((valid, particles), (enabled, cx.reduce('min_cols', limits))):
        wrong = cx.binary('greater', mask, numeric)
        for row in range(mask.shape[0]):
            cx.issue('add', bad, bad, wrong.rows(row, 1))
    good = cx.binary('lt', bad, 0.5)
    for mask in (valid, enabled):
        cx.issue('mul_rows', mask, mask, good)
    return valid, enabled, cx.binary('ge', bad, 0.5)


def emit(cx, nodes, iterations):
    fields = cx.fields
    valid, enabled, bad = _masks(cx, nodes)
    mass = cx.select(valid, fields['inv_mass'], 0.)
    dynamic = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    moving = cx.spread(dynamic, 3)
    fixed = cx.spread(cx.binary('sub', valid, dynamic), 3)
    original = cx.select(cx.spread(valid, 3), fields['position'], 0.)
    dt = fields['timestep']
    speed = cx.binary('add', fields['velocity'], cx.binary('mul_rows', fields['acceleration'], dt))
    predicted = cx.select(moving, cx.binary('add', original, cx.binary('mul_rows', speed, dt)), original)
    position = cx.binary('copy', predicted)
    reaction = cx.binary('fill', position, 0.)
    old = cx.binary('fill', fields['compliance'], 0.)
    skipped = cx.binary('fill', enabled, 0.)
    inv_dt2 = _inverse(cx, cx.product(dt, dt))
    active = cx.spread(enabled, 3)
    bounds = [cx.select(active, fields[name], 0.) for name in ('lower', 'upper', 'compliance')]
    limits = tuple([cx.spread(bound.cols(axis)) for axis in AXES] for bound in bounds[:2])
    limits += (cx.binary('mul_rows', bounds[2], inv_dt2),)
    masses = [cx.spread(cx.product(enabled, conv.gather_static(cx, mass, vertex)), 3) for vertex in nodes.T]
    patterns = _states(cx, len(nodes))
    weights = _coefficients(cx, nodes)
    for _ in range(iterations):
        keep = cx.live_slots()
        strain, gradients, response = _geometry(cx, position, nodes, weights, masses)
        updated, failed = _project(cx, response, strain, limits, old, patterns)
        cx.issue('copy_if', skipped, failed, cx.product(enabled, failed))
        delta = cx.binary('sub', updated, old)
        cx.issue('copy', old, updated)
        load = cx.binary('fill', position, 0.)
        scales = [cx.spread(delta.cols(axis), 3) for axis in AXES]
        loads = [cx.total(cx.product(scales[axis], gradients[axis][vertex]) for axis in AXES) for vertex in range(4)]
        for index, element in enumerate(nodes):
            for vertex, node in enumerate(element):
                target = load.rows(int(node), 1)
                cx.issue('add', target, target, loads[vertex].rows(index, 1))
        cx.issue('sub', reaction, reaction, cx.select(fixed, load, 0.))
        # Every enabled block with a response on any axis counts, binding or not; a node moves by the mean load.
        zero = cx.binary('fill', enabled, 0.)
        mobile = cx.total(cx.binary('greater', response[axis][axis], zero) for axis in AXES)
        solved = cx.product(enabled, cx.binary('ge', mobile, 0.5))
        count = cx.binary('fill', mass, 0.)
        emit_count(cx, count, solved, nodes)
        emit_average(cx, load, count)
        cx.release(count)
        change = cx.product(cx.spread(mass, 3), load)
        cx.issue('copy_if', position, cx.binary('add', position, change), cx.binary('abs', change))
        cx.discard_except(keep)
    velocity = cx.binary('mul_rows', cx.binary('sub', position, original), _inverse(cx, dt))
    cx.issue('mul_rows', reaction, reaction, inv_dt2)
    flags = []
    for mask in (skipped, bad):
        output = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', output, mask)
        flags.append(output)
    return predicted, position, cx.select(moving, velocity, 0.), old, reaction, *flags


def _validate_model(tets, nparticle, iterations):
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu' or (
            (tets < 0) | (tets >= nparticle)).any():
        raise ValueError('expected in-range tetrahedra (T,4)')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')


def build(tets, nparticle, iterations, G=1):
    """Specialize only the connectivity, particle count, Jacobi rounds and batch width."""
    _validate_model(tets, nparticle, iterations)
    if not len(tets) or not nparticle:
        raise ValueError('physical kernel requires at least one particle and element slot')
    cx = _Context(G)
    for name in BINDING.reads:
        rows = len(tets) if name in ('lower', 'upper', 'compliance', 'constraint_valid', 'material_axes') else nparticle
        mask = name in ('valid', 'constraint_valid')
        width = 1 if mask or name == 'inv_mass' else (9 if name == 'material_axes' else 3)
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, width,
                                  nl.int32 if mask else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, tets, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def principal_kernel(timestep, position, velocity, acceleration, inv_mass, lower, upper, compliance,
                         reference, material_axes, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, lower, upper,
                                       compliance, reference, material_axes, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       principal_kernel, shapes[:inputs], (np.float32,) * 10 + (np.int32,) * 2)


def pbd_principal_limits(timestep, position, velocity, acceleration, inv_mass, reference, lower, upper,
                         compliance, tets, valid, constraint_valid, iterations,
                         material_axes=None) -> PrincipalLimitsStep:
    """Run the standalone float32 simulator, padding only the physical batch and empty element lists."""
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    count = len(position)
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (P,3)')
    if material_axes is None:
        material_axes = np.broadcast_to(np.asarray(((1, 0, 0), (0, 1, 0), (0, 0, 1)), np.float32), (len(tets), 3, 3))
    elif (material_axes.shape != (len(tets), 3, 3) or material_axes.dtype != np.float32
          or not np.isfinite(material_axes).all() or any(
              abs(sum(frame[row] * frame[col]) - float(row == col)) > 2.**-19
              for frame in material_axes for row in AXES for col in AXES)):
        raise ValueError('expected orthonormal float32 material axes (T,3,3)')
    if position.shape != (count, len(reference), 3) or any(
            field.shape != position.shape for field in (velocity, acceleration)):
        raise ValueError('expected particle vectors (E,P,3)')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected particle weights and boolean validity (E,P)')
    if constraint_valid.shape != (count, len(tets)) or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean constraint validity (E,T)')
    if any(field.shape != (count, len(tets), 3) for field in (lower, upper, compliance)):
        raise ValueError('expected limits and compliance (E,T,3)')
    fields = position, velocity, acceleration, inv_mass, lower, upper, compliance, reference
    if any(field.dtype != np.float32 for field in fields):
        raise TypeError('expected float32 particle and limit data')
    elements = len(tets)
    _validate_model(tets, len(reference), iterations)
    if not count or not len(reference):
        return PrincipalLimitsStep(position.copy(), position.copy(), velocity.copy(), compliance.copy(),
                                   position.copy(), constraint_valid.copy(), np.zeros(count, bool))
    if not elements:
        tets = np.zeros((1, 4), np.int32)
        lower = upper = compliance = np.zeros((count, 1, 3), np.float32)
        constraint_valid = np.zeros((count, 1), bool)
        material_axes = np.zeros((1, 3, 3), np.float32)
    kernel = build(tets, len(reference), iterations)
    data = SimpleNamespace(nenv=count, timestep=np.broadcast_to(dt, (count, 3)), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, valid=valid, constraint_valid=constraint_valid,
                           lower=lower, upper=upper, compliance=compliance,
                           reference=np.broadcast_to(reference, position.shape),
                           material_axes=np.broadcast_to(material_axes, (count, *material_axes.shape)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    arrays = [np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)]
    return PrincipalLimitsStep(*arrays[:3], arrays[3][:, :elements], arrays[4], arrays[5][:, :elements, 0].astype(bool),
                               arrays[6][:, 0, 0].astype(bool))
