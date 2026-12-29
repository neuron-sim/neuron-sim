"""Resident consistent-mass backward Euler on a static tetrahedral mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime.conv import Context, Kernel
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.fem.material.fem_consistent_damping.static import BINDING


class FemConsistentDamping(NamedTuple):
    mass: np.ndarray
    damping: np.ndarray
    next_velocity: np.ndarray
    reaction: np.ndarray
    nodal_power: np.ndarray
    power: np.ndarray


def _multiply(cx, dst, left, right, left_steps, right_steps, shape=None, steps=None):
    rows, cols = shape or dst.shape

    def view(tile, strides):
        return _chol._pattern(cx, tile, rows, cols, *strides)

    _chol._binary(cx, 'broadcast_mul', view(dst, steps or (cx.shapes[dst.slot][-1], 1)),
                  view(left, left_steps), view(right, right_steps))


def _scale(cx, field, scalar):
    result = cx.temp(*field.shape)
    _multiply(cx, result, field, scalar, (cx.shapes[field.slot][-1], 1), (0, 0))
    return result


def _matvec(cx, matrix, vector):
    product = cx.temp(*matrix.shape)
    _multiply(cx, product, matrix, vector, (matrix.shape[1], 1), (0, 1))
    result = cx.temp(matrix.shape[0], 1)
    cx.issue('sum_cols', result, product)
    cx.release(product)
    return result


def _elastic(cx, gradient, lam, mu):
    """K_ia,jb / V = lambda gi_a gj_b + mu (gi_b gj_a + delta_ab gi.gj)."""
    outer = cx.temp(12, 12)
    _multiply(cx, outer, gradient, gradient, (1, 0), (0, 1))
    result = _scale(cx, outer, lam)
    cx.release(outer)
    dot = cx.temp(4, 4)
    cx.issue('fill', dot, dot, 0.)
    products = cx.temp(4, 4)
    for axis in range(3):
        component = gradient.cols(axis)
        _multiply(cx, products, component, component, (3, 0), (0, 3))
        cx.issue('add', dot, dot, products)
    shear = cx.temp(12, 12)
    for row in range(3):
        for col in range(3):
            _multiply(cx, products, gradient.cols(col), gradient.cols(row), (3, 0), (0, 3))
            if row == col:
                cx.issue('add', products, products, dot)
            _multiply(cx, shear.rows(row, 1).cols(col), products, mu, (4, 1), (0, 0), (4, 4), (36, 3))
    cx.issue('add', result, result, shear)
    _release(cx, dot, products, shear)
    return result


def _scatter(cx, matrix, local, tet):
    for row, first in enumerate(tet):
        for col, second in enumerate(tet):
            block = matrix.rows(3 * first, 3).cols(3 * second, 3)
            cx.issue('add', block, block, local.rows(3 * row, 3).cols(3 * col, 3))


def _assemble(cx, tets, geometry, stencil, size):
    mass = cx.temp(size, size)
    damping = cx.temp(size, size)
    for matrix in (mass, damping):
        cx.issue('fill', matrix, matrix, 0.)
    material = [cx.select(cx.fields['valid'], cx.fields[name], 0.) for name in BINDING.reads[4:9]]
    for index, tet in enumerate(tets):
        rho, lam, mu, alpha, beta = (tile.rows(index, 1) for tile in material)
        rest = geometry.rows(index, 1)
        volume = rest.cols(12)
        weight = cx.binary('mul', volume, rho)
        cx.issue('scale', weight, weight, .05)
        local = _scale(cx, stencil, weight)
        _scatter(cx, mass, local, tet)
        drag = _scale(cx, local, alpha)
        cx.release(local)
        stiffness = _elastic(cx, rest.cols(0, 12), lam, mu)
        cx.issue('mul', weight, volume, beta)
        elastic = _scale(cx, stiffness, weight)
        cx.issue('add', drag, drag, elastic)
        _scatter(cx, damping, drag, tet)
        _release(cx, weight, drag, stiffness, elastic)
    _release(cx, *material)
    return mass, damping


def _solve(cx, mass, damping, old, load, dt, fixed, target):
    size = old.shape[0]
    system = _scale(cx, damping, dt)
    cx.issue('add', system, mass, system)
    known = cx.select(fixed, target, 0.)
    rhs = _matvec(cx, mass, old)
    impulse = _scale(cx, load, dt)
    cx.issue('add', rhs, rhs, impulse)
    coupling = _matvec(cx, system, known)
    cx.issue('sub', rhs, rhs, coupling)
    _release(cx, impulse, coupling)
    zero = cx.binary('fill', old, 0.)
    free = cx.binary('fill', old, 1.)
    cx.issue('copy_if', free, zero, fixed)
    cx.issue('copy_if', rhs, zero, fixed)
    mask = cx.temp(size, size)
    _multiply(cx, mask, free, free, (1, 0), (0, 1))
    cx.issue('mul', system, system, mask)
    _release(cx, mask, free, zero)
    one = cx.binary('fill', dt, 1.)
    for index in range(size):
        cx.issue('copy_if', system.rows(index, 1).cols(index), one, fixed.rows(index, 1))
    cx.release(one)
    inverse, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, inverse, rhs)
    cx.issue('copy_if', rhs, known, fixed)
    _release(cx, inverse, system, known)
    return rhs, failed


def _sum_groups(cx, vector, count, width):
    total = cx.temp(count, 1)
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, total, count, 1, 1, 0),
                  _chol._pattern(cx, vector, count, width, width, 1), None)
    return total


def emit(cx, tets, geometry, stencil):
    """Borrow resident inputs; return the six fields and a private factor status."""
    old, load, dt, fixed, target = (cx.fields[key] for key in ('velocity', 'force', 'dt', 'fixed', 'prescribed'))
    size = old.shape[0]
    mass, damping = _assemble(cx, tets, geometry, stencil, size)
    speed, failed = _solve(cx, mass, damping, old, load, dt, fixed, target)
    drag = _matvec(cx, damping, speed)
    change = cx.binary('sub', speed, old)
    inertia = _matvec(cx, mass, change)
    inverse = emit_recip(cx, dt)
    cx.issue('mul_rows', inertia, inertia, inverse)
    cx.issue('add', inertia, inertia, drag)
    cx.issue('sub', inertia, inertia, load)
    reaction = cx.select(fixed, inertia, 0.)
    cx.issue('mul', change, speed, drag)
    nodal = _sum_groups(cx, change, size // 3, 3)
    power = _sum_groups(cx, nodal, 1, size // 3)
    _release(cx, drag, change, inertia, inverse)
    return mass, damping, speed, reaction, nodal, power, failed


class DampingKernel(Kernel):
    def inputs(self, velocity, force, density, lame_lambda, lame_mu, alpha, beta, dt,
               fixed=False, prescribed=0, valid=True):
        count, size = len(velocity), self.shapes[0][2]
        shape = (count, size // 3, 3)
        if velocity.shape != shape or force.shape != shape or velocity.dtype != np.float32 or force.dtype != np.float32:
            raise ValueError('expected matching float32 velocity and force (env, node, 3)')
        fixed = np.broadcast_to(fixed, shape[:2])
        valid = np.broadcast_to(valid, (count, self.shapes[2][2]))
        if fixed.dtype != np.bool_ or valid.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        dt = np.broadcast_to(np.asarray(dt, np.float32), (count,))
        target = np.broadcast_to(np.asarray(prescribed, np.float32), shape)
        if (dt <= 0).any() or not all(np.isfinite(field).all() for field in (dt, velocity, force, target[fixed])):
            raise ValueError('expected finite fields and positive finite dt')
        fields = [np.broadcast_to(np.asarray(value, np.float32), valid.shape)
                  for value in (density, lame_lambda, lame_mu, alpha, beta)]
        rho, lam, mu, mass_coeff, stiffness_coeff = (field[valid] for field in fields)
        if (not all(np.isfinite(field[valid]).all() for field in fields) or (rho <= 0).any() or (mu < 0).any()
                or (3 * lam + 2 * mu < 0).any() or (mass_coeff < 0).any() or (stiffness_coeff < 0).any()):
            raise ValueError('invalid active material')
        return SimpleNamespace(nenv=count, velocity=velocity, force=force, dt=dt, prescribed=target,
                               fixed=np.broadcast_to(fixed[..., None], shape), valid=valid,
                               **dict(zip(BINDING.reads[4:9], fields, strict=True)))

    def unpack(self, batches, count):
        size = self.shapes[0][2]
        shapes = ((size, size), (size, size), (size // 3, 3), (size // 3, 3), (size // 3,), ())
        result = FemConsistentDamping(*(np.empty((count, *shape), np.float32) for shape in shapes))
        width = 128 * self.G
        for index, outputs in enumerate(batches):
            if outputs[-1].any():
                raise ValueError('free system is not positive definite')
            for field, tile in zip(result, outputs[:-1], strict=True):
                chunk = field[index * width:(index + 1) * width]
                chunk[...] = tile.reshape(width, *field.shape[1:])[:len(chunk)]
        if not all(np.isfinite(field).all() for field in result):
            raise ValueError('nonfinite damping response')
        return result

    def run(self, *args, **kwargs):
        data = self.inputs(*args, **kwargs)
        return self.unpack((self.simulate_batch(*batch) for batch in self.batches(data)), data.nenv)


def build(reference, tets, G=1):
    volume, inverse = _reference(reference, tets)
    if not len(tets):
        raise ValueError('expected a nonempty tetrahedral mesh')
    gradients = inverse[:, :9]
    base = -gradients.reshape(-1, 3, 3).sum(axis=1)
    rest = np.concatenate((base, gradients, volume[:, None]), axis=1)
    pattern = np.asarray([[2 if row == col else int(row % 3 == col % 3) for col in range(12)]
                          for row in range(12)], np.float32)
    cx = Context(G)
    names = BINDING.reads[2:]
    types = tuple(np.int32 if name in ('fixed', 'valid') else np.float32 for name in names)
    size = 3 * len(reference)
    lengths = (size, size, *([len(tets)] * 5), 1, size, size, len(tets))
    for name, length, dtype in zip(names, lengths, types, strict=True):
        cx.fields[name] = cx.temp(length, 1, nl.int32 if dtype == np.int32 else nl.float32)
    geometry, stencil = cx.temp(len(tets), 13), cx.temp(12, 12)
    constants = np.broadcast_to(rest, cx.shapes[geometry.slot]).copy()
    weights = np.broadcast_to(pattern, cx.shapes[stencil.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets.tolist(), geometry, stencil))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(names)
    cx.instructions['DMA'] = inputs + 2 + len(outputs)

    @nki.jit
    def kernel(velocity, force, density, lam, mu, alpha, beta, dt, fixed, prescribed, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (velocity, force, density, lam, mu, alpha, beta, dt, fixed, prescribed, valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        nisa.dma_copy(dst=slots[inputs], src=_conv.shared_constant(constants))
        nisa.dma_copy(dst=slots[inputs + 1], src=_conv.shared_constant(weights))
        _chol.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return DampingKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:inputs], types, names, (*BINDING.writes, 'failed'))


def run(reference, tets, *args, **kwargs):
    return build(reference, tets).run(*args, **kwargs)
