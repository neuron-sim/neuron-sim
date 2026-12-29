"""Matrix-free linear tetrahedral action and fixed-round backward Euler in SBUF."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _join, _release, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.material.fem_element_force.kernel import emit as element_force
from neuron_sim.fem.material.fem_stvk_stress.kernel import emit as stress
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class Result(NamedTuple):
    action: np.ndarray
    rhs: np.ndarray
    iterates: np.ndarray
    delta_velocity: np.ndarray
    residual: np.ndarray
    velocity: np.ndarray
    position: np.ndarray


BINDING = Binding('fem_linear_implicit', (
    'position', 'velocity', 'external_force', 'direction', 'lame_lambda', 'lame_mu', 'mass', 'dt',
    'valid', 'fixed', 'prescribed_velocity',
), Result._fields)


def _stiffness(cx, vector, tets, geometry, material):
    edges = cx.temp(len(tets), 9)
    for row, nodes in enumerate(tets):
        base = vector.rows(nodes[0], 1)
        for corner, node in enumerate(nodes[1:]):
            cx.issue('sub', edges.rows(row, 1).cols(3 * corner, 3), vector.rows(node, 1), base)
    moved = emit_mat_t(cx, edges)
    gradient = emit_mat_mat(cx, moved, geometry.cols(3, 9))
    _release(cx, edges, moved)
    strain = emit_mat_t(cx, gradient)
    cx.issue('add', strain, gradient, strain)
    cx.issue('scale', strain, strain, .5)
    cx.release(gradient)
    piola = stress(cx, strain, *material)
    cx.release(strain)
    local = element_force(cx, piola, material[-1], geometry)
    cx.release(piola)
    result = cx.binary('fill', vector, 0.)
    for row, nodes in enumerate(tets):
        for corner, node in enumerate(nodes):
            target = result.rows(node, 1)
            cx.issue('sub', target, target, local.rows(row, 1).cols(3 * corner, 3))
    cx.release(local)
    return result


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    partial = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', partial, product)
    cx.release(product)
    total = cx.binary('copy', partial.rows(0, 1))
    for row in range(1, left.shape[0]):
        cx.issue('add', total, total, partial.rows(row, 1))
    cx.release(partial)
    return total


def _ratio(cx, numerator, denominator, active):
    inverse = emit_recip_or(cx, denominator, active, 0.)
    cx.issue('mul', inverse, numerator, inverse)
    scale = _join(cx, inverse, inverse, inverse)
    cx.release(inverse)
    return scale


def _solve(cx, rhs, apply, iterations, fixed, prescribed):
    nodes = rhs.shape[0]
    delta = cx.binary('fill', rhs, 0.)
    history = cx.temp(max(1, iterations) * nodes, 3)
    if not iterations:
        cx.issue('fill', history, history, 0.)
        return delta, history
    residual = cx.binary('copy', rhs)
    search = cx.binary('copy', rhs)
    norm = _dot(cx, residual, residual)
    for index in range(iterations):
        product = apply(search)
        curvature = _dot(cx, search, product)
        active = cx.binary('fill', norm, 0.)
        positive = cx.binary('greater', curvature, active)
        cx.issue('greater', active, norm, active)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
        alpha = _ratio(cx, norm, curvature, active)
        cx.release(curvature)
        change = cx.binary('mul_rows', search, alpha)
        cx.issue('add', delta, delta, change)
        cx.release(change)
        point = history.rows(index * nodes, nodes)
        cx.issue('copy', point, delta)
        cx.issue('copy_if', point, prescribed, fixed)
        if index + 1 < iterations:
            cx.issue('mul_rows', product, product, alpha)
            cx.issue('sub', residual, residual, product)
            updated = _dot(cx, residual, residual)
            beta = _ratio(cx, updated, norm, active)
            cx.issue('mul_rows', search, search, beta)
            cx.issue('add', search, residual, search)
            _release(cx, beta, norm)
            norm = updated
        _release(cx, product, alpha, active)
    _release(cx, norm, search, residual)
    return delta, history


def emit(cx, tets, reference, geometry, iterations):
    """Borrow input fields and reference tiles, returning action and six step outputs."""
    position, velocity, load, probe, lam, shear, mass, dt, valid, fixed, target = (
        cx.fields[name] for name in BINDING.reads
    )
    weights = _join(cx, mass, mass, mass)
    step = _join(cx, dt, dt, dt)
    squared = cx.binary('mul', step, step)
    zero = cx.binary('fill', weights, 0.)
    free = cx.binary('greater', weights, zero)
    cx.issue('copy_if', free, zero, fixed)
    cx.release(zero)

    def stiffness(vector):
        return _stiffness(cx, vector, tets, geometry, (lam, shear, valid))

    def action(vector):
        elastic = stiffness(vector)
        cx.issue('mul_rows', elastic, elastic, squared)
        result = cx.binary('mul', weights, vector)
        cx.issue('add', result, result, elastic)
        cx.release(elastic)
        return result

    def apply(vector):
        full = action(vector)
        reduced = cx.select(free, full, 0.)
        cx.release(full)
        return reduced

    probe_action = action(probe)
    base = cx.select(free, velocity, 0.)
    cx.issue('copy_if', base, target, fixed)
    cx.issue('mul_rows', base, base, step)
    predicted = cx.binary('sub', position, reference)
    cx.issue('add', predicted, predicted, base)
    cx.release(base)
    elastic = stiffness(predicted)
    cx.release(predicted)
    cx.issue('sub', elastic, load, elastic)
    cx.issue('mul_rows', elastic, elastic, step)
    rhs = cx.select(free, elastic, 0.)
    cx.release(elastic)
    prescribed = cx.binary('sub', target, velocity)
    delta, history = _solve(cx, rhs, apply, iterations, fixed, prescribed)
    residual = apply(delta)
    cx.issue('sub', residual, rhs, residual)
    _release(cx, weights, squared)
    speed = cx.binary('add', velocity, delta)
    next_velocity = cx.select(free, speed, velocity)
    cx.issue('copy_if', next_velocity, target, fixed)
    cx.issue('copy_if', delta, prescribed, fixed)
    _release(cx, prescribed, speed)
    moved = cx.binary('mul_rows', next_velocity, step)
    cx.issue('add', moved, position, moved)
    next_position = cx.select(free, moved, position)
    cx.issue('copy_if', next_position, moved, fixed)
    _release(cx, step, free, moved)
    return probe_action, rhs, history, delta, residual, next_velocity, next_position


@dataclass(kw_only=True)
class ImplicitKernel(Kernel):
    iterations: int

    def inputs(self, position, velocity, external_force, lame_lambda, lame_mu, mass, dt,
               valid=True, fixed=False, prescribed_velocity=0, direction=None):
        count = len(position)
        shape = (count, *self.shapes[0][2:])
        elements = self.shapes[4][2]
        direction = velocity if direction is None else direction
        for field in (position, velocity, external_force, direction):
            if field.shape != shape or field.dtype != np.float32:
                raise ValueError('expected float32 node vectors (env, node, 3)')
        for parameter in (lame_lambda, lame_mu):
            if parameter.shape != (elements,) or parameter.dtype != np.float32:
                raise ValueError('expected float32 material (tet,)')
        mass = np.broadcast_to(np.asarray(mass, np.float32), shape[:2])
        dt = np.broadcast_to(np.asarray(dt, np.float32), (count,))
        if not np.isfinite(mass).all() or (mass < 0).any() or not np.isfinite(dt).all() or (dt <= 0).any():
            raise ValueError('expected finite nonnegative mass and finite positive dt')
        valid = np.broadcast_to(valid, (count, elements))
        fixed = np.broadcast_to(fixed, shape)
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        return SimpleNamespace(
            nenv=count, position=position, velocity=velocity, external_force=external_force, direction=direction,
            lame_lambda=np.broadcast_to(lame_lambda, valid.shape), lame_mu=np.broadcast_to(lame_mu, valid.shape),
            mass=mass, dt=dt, valid=valid, fixed=fixed,
            prescribed_velocity=np.broadcast_to(np.asarray(prescribed_velocity, np.float32), shape),
        )

    def unpack(self, outputs, count):
        nodes = self.shapes[0][2]
        fields = [value.reshape(128 * self.G, -1, 3)[:count] for value in outputs]
        fields[2] = fields[2].reshape(count, max(1, self.iterations), nodes, 3)[:, :self.iterations]
        return Result(*fields)

    def run(self, *args, **kwargs):
        data = self.inputs(*args, **kwargs)
        if not data.nenv:
            return Result(*(np.empty((0, self.iterations, *data.position.shape[1:]) if name == 'iterates'
                                     else data.position.shape, np.float32) for name in self.writes))
        width = 128 * self.G
        results = []
        for index, batch in enumerate(self.batches(data)):
            count = min(width, data.nenv - index * width)
            results.append(self.unpack(self.simulate_batch(*batch), count))
        return Result(*(np.concatenate(parts) for parts in zip(*results, strict=True)))


def build(reference, tets, iterations, G=1):
    """Specialize only the rest mesh and round count; the probe defaults to velocity."""
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    volume, inverse = _reference(reference, tets)
    nodes, elements = len(reference), len(tets)
    gradients = inverse[:, :9]
    first = -gradients.reshape(elements, 3, 3).sum(axis=1)
    values = np.concatenate((first, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    sizes = [(nodes, 3)] * 4 + [(elements, 1)] * 2 + [(nodes, 1), (1, 1), (elements, 1), (nodes, 3), (nodes, 3)]
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('valid', 'fixed') else nl.float32)
    rest = cx.temp(nodes, 3)
    geometry = cx.temp(elements, 13)
    coords = np.broadcast_to(reference, cx.shapes[rest.slot]).copy()
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets.tolist(), rest, geometry, int(iterations)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(sizes)
    cx.instructions['DMA'] = inputs + 2 + len(outputs)

    @nki.jit
    def kernel(position, velocity, load, direction, lam, shear, mass, dt, valid, fixed, target):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (position, velocity, load, direction, lam, shear, mass, dt, valid, fixed, target)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        nisa.dma_copy(dst=slots[inputs], src=_conv.shared_constant(coords))
        nisa.dma_copy(dst=slots[inputs + 1], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in ('valid', 'fixed') else np.float32 for name in BINDING.reads)
    return ImplicitKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:inputs], types, iterations=int(iterations))
