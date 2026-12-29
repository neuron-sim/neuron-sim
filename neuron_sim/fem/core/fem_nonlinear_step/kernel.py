"""Resident backward Euler step for a static tetrahedral mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.core import fem_deformation_gradient
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.fem.material import fem_piola_transform
from neuron_sim.fem.material.fem_stvk_stress import kernel as fem_stvk_stress
from neuron_sim.primitives.chol.kernel import _pattern as _view
from neuron_sim.primitives.vector_math.kernel import _release, emit_mat_mat, emit_mat_t
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('fem_nonlinear_step',
                  ('position', 'velocity', 'lame_lambda', 'lame_mu', 'mass', 'external_force', 'valid', 'fixed', 'dt'),
                  ('position', 'velocity', 'reaction', 'residual'))


class FemNonlinearStep(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray
    residual: np.ndarray


def _copy(cx, dst, src, row_stride, col_stride):
    _chol._binary(cx, 'layout', dst.ref(), _view(cx, src, *dst.shape, row_stride, col_stride), None)


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == 'layout':
            nisa.tensor_copy(dst=_conv._view(slots, dst), src=_chol._ap(slots, left), engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _matvec(cx, matrix, vector, transpose=False):
    size = matrix.shape[0]
    product = cx.temp(size, size)
    strides = (1, size) if transpose else (size, 1)
    _chol._binary(cx, 'broadcast_mul', _view(cx, product, size, size, size, 1),
                  _view(cx, matrix, size, size, *strides), _view(cx, vector, size, size, 0, 1))
    result = cx.temp(size, 1)
    cx.issue('sum_cols', result, product)
    cx.release(product)
    return result


def _square_norm(cx, vector):
    square = cx.binary('mul', vector, vector)
    result = cx.temp(1, 1)
    _chol._binary(cx, 'rhs_sum', _view(cx, result, 1, 1, 1, 1), _view(cx, square, 1, vector.shape[0], 0, 1), None)
    cx.release(square)
    return result


def _solve(cx, columns, residual):
    """Greville column updates, including dependent columns, then residual refinement."""
    size = columns.shape[0]
    inverse = cx.binary('fill', columns, 0.)
    norms = cx.binary('mul', columns, columns)
    sums = cx.temp(size, 1)
    cx.issue('sum_cols', sums, norms)
    cx.release(norms)
    zeros = cx.binary('fill', sums, 0.)
    active = cx.binary('greater', sums, zeros)
    count = _square_norm(cx, active)
    row = cx.temp(1, size)
    _copy(cx, row, sums, 0, 1)
    cx.issue('neg', row, row)
    scale = cx.temp(1, 1)
    cx.issue('min_cols', scale, row)
    cx.issue('scale', count, count, float(np.finfo(np.float32).eps))
    cx.issue('mul', count, count, count)
    cx.issue('mul', scale, scale, count)
    cx.issue('neg', scale, scale)
    _release(cx, zeros, active, sums, row, count)
    for index in range(size):
        column = columns.rows(index, 1)
        coeff = _matvec(cx, inverse, column)
        orthogonal = _matvec(cx, columns, coeff, True)
        original = cx.temp(size, 1)
        _copy(cx, original, column, 1, 0)
        cx.issue('sub', orthogonal, original, orthogonal)
        cx.release(original)
        norm = _square_norm(cx, orthogonal)
        independent = cx.binary('greater', norm, scale)
        denom = _square_norm(cx, coeff)
        cx.issue('offset', denom, denom, 1.)
        cx.issue('copy_if', denom, norm, independent)
        reciprocal = emit_recip(cx, denom, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
        direction = _matvec(cx, inverse, coeff, True)
        mask = cx.temp(size, 1)
        _copy(cx, mask, independent, 0, 0)
        cx.issue('copy_if', direction, orthogonal, mask)
        cx.issue('mul_rows', direction, direction, reciprocal)
        _release(cx, norm, independent, denom, reciprocal, mask, orthogonal)
        pivot = coeff.rows(index, 1)
        cx.issue('offset', pivot, pivot, -1.)
        update = cx.temp(size, size)
        _chol._binary(cx, 'broadcast_mul', _view(cx, update, size, size, size, 1),
                      _view(cx, coeff, size, size, 1, 0), _view(cx, direction, size, size, 0, 1))
        cx.issue('sub', inverse, inverse, update)
        _release(cx, coeff, direction, update)
    cx.release(scale)
    delta = _matvec(cx, inverse, residual)
    error = _matvec(cx, columns, delta, True)
    cx.issue('sub', error, error, residual)
    refinement = _matvec(cx, inverse, error)
    cx.issue('sub', delta, refinement, delta)
    _release(cx, inverse, error, refinement)
    return delta


def _expand(cx, tile, size):
    rows, width = tile.shape
    result = cx.temp(rows * size, width, cx.dtypes[tile.slot])
    for row in range(rows):
        _copy(cx, result.rows(row * size, size), tile.rows(row, 1), 0, 1)
    return result


def _tangent(cx, tets, geometry, gradient, stress, material, valid, mass, fixed, dt):
    """Pack all coordinate differentials of F along the element axis."""
    size = fixed.shape[0]
    moved = _expand(cx, gradient, size)
    second = _expand(cx, stress, size)
    basis = cx.binary('fill', moved, 0.)
    for elem, nodes in enumerate(tets):
        for local, node in enumerate(nodes):
            for axis in range(3):
                entry = basis.rows(elem * size + node * 3 + axis, 1).cols(3 * axis, 3)
                cx.issue('copy', entry, geometry.rows(elem, 1).cols(3 * local, 3))
    transpose = emit_mat_t(cx, moved)
    product = emit_mat_mat(cx, transpose, basis)
    strain = emit_mat_t(cx, product)
    cx.issue('add', strain, strain, product)
    cx.issue('scale', strain, strain, 0.5)
    _release(cx, transpose, product)
    active = _expand(cx, valid, size)
    params = [_expand(cx, field, size) for field in material]
    change = fem_stvk_stress.emit(cx, strain, *params, active)
    first = emit_mat_mat(cx, basis, second)
    response = emit_mat_mat(cx, moved, change)
    cx.issue('add', first, first, response)
    _release(cx, strain, *params, change, basis, second, moved, response)
    expanded = _expand(cx, geometry, size)
    forces = fem_element_force.emit(cx, first, active, expanded)
    _release(cx, expanded, active, first)
    columns = cx.temp(size, size)
    cx.issue('fill', columns, columns, 0.)
    for elem, nodes in enumerate(tets):
        for local, node in enumerate(nodes):
            block = columns.cols(3 * node, 3)
            cx.issue('add', block, block, forces.rows(elem * size, size).cols(3 * local, 3))
    cx.release(forces)
    factor = cx.binary('mul', dt, dt)
    cx.issue('neg', factor, factor)
    matrix = _view(cx, columns, size, size, size, 1)
    _chol._binary(cx, 'broadcast_mul', matrix, matrix, _view(cx, factor, size, size, 0, 0))
    cx.release(factor)
    for index in range(size):
        entry = columns.rows(index, 1).cols(index)
        cx.issue('add', entry, entry, mass.rows(index // 3, 1))
    mask = cx.temp(size, size, nl.int32)
    zeros = cx.binary('fill', columns, 0.)
    for strides in ((1, 0), (0, 1)):
        _copy(cx, mask, fixed, *strides)
        cx.issue('copy_if', columns, zeros, mask)
    _release(cx, mask, zeros)
    return columns


def emit(cx, tets, geometry, iterations):
    position, velocity, lame_lambda, lame_mu, mass, external, valid, fixed, step = cx.fields.values()
    size = position.shape[0]
    history = cx.temp((iterations + 1) * size, 1)
    speed = cx.binary('copy', velocity)
    inertia = cx.temp(size, 1)
    for node in range(size // 3):
        _copy(cx, inertia.rows(node * 3, 3), mass.rows(node, 1), 0, 0)
    zero = cx.binary('fill', speed, 0.)
    stationary = cx.binary('le', step, 0.)
    hold = cx.temp(size, 1)
    _copy(cx, hold, stationary, 0, 0)
    cx.release(stationary)
    material = lame_lambda, lame_mu
    for iteration in range(iterations + 1):
        current = cx.binary('mul_rows', speed, step)
        cx.issue('add', current, position, current)
        cx.issue('copy_if', current, position, fixed)
        cx.issue('copy_if', current, position, hold)
        edges = cx.temp(len(tets), 9)
        for elem, nodes in enumerate(tets):
            for col, node in enumerate(nodes[1:]):
                edge = cx.temp(3, 1)
                cx.issue('sub', edge, current.rows(3 * node, 3), current.rows(3 * nodes[0], 3))
                _copy(cx, edges.rows(elem, 1).cols(3 * col, 3), edge, 0, 1)
                cx.release(edge)
        moved = emit_mat_t(cx, edges)
        gradient = emit_mat_mat(cx, moved, geometry.cols(3, 9))
        strain = fem_green_strain.emit(cx, gradient, valid)
        stress = fem_stvk_stress.emit(cx, strain, *material, valid)
        first = fem_piola_transform.emit(cx, gradient, stress, valid)
        local = fem_element_force.emit(cx, first, valid, geometry)
        _release(cx, edges, moved, strain, first)
        load = cx.binary('copy', external)
        for elem, nodes in enumerate(tets):
            for index, node in enumerate(nodes):
                part = load.rows(3 * node, 3)
                force = cx.temp(3, 1)
                _copy(cx, force, local.rows(elem, 1).cols(3 * index, 3), 1, 0)
                cx.issue('add', part, part, force)
                cx.release(force)
        cx.release(local)
        residual = history.rows(iteration * size, size)
        cx.issue('sub', residual, speed, velocity)
        cx.issue('mul', residual, residual, inertia)
        impulse = cx.binary('mul_rows', load, step)
        cx.issue('sub', residual, residual, impulse)
        cx.issue('copy_if', residual, zero, fixed)
        cx.release(impulse)
        if iteration == iterations:
            cx.issue('neg', load, load)
            reaction = cx.select(fixed, load, 0.)
            return current, speed, reaction, history
        columns = _tangent(cx, tets, geometry, gradient, stress, material, valid, mass, fixed, step)
        delta = _solve(cx, columns, residual)
        updated = cx.binary('add', speed, delta)
        magnitude = cx.binary('abs', delta)
        changed = cx.binary('greater', magnitude, zero)
        cx.issue('copy_if', speed, updated, changed)
        _release(cx, current, load, gradient, stress, columns, delta, updated, magnitude, changed)


class StepKernel(_conv.Kernel):
    def inputs(self, position, velocity, lame_lambda, lame_mu, mass, external_force, valid, fixed, dt):
        count = len(position)
        nodes = self.shapes[0][2] // 3
        elements = self.shapes[2][2]
        for field in (position, velocity, external_force):
            if field.shape != (count, nodes, 3) or field.dtype != np.float32:
                raise ValueError('expected float32 state and loads (env, node, 3)')
        for field in (lame_lambda, lame_mu):
            if field.shape != (elements,) or field.dtype != np.float32:
                raise ValueError('expected float32 material (tet,)')
        valid, fixed = np.asarray(valid), np.asarray(fixed)
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        fixed = np.broadcast_to(fixed if fixed.ndim == 3 else fixed[..., None], position.shape)
        valid = np.broadcast_to(valid, (count, elements))
        mass = np.broadcast_to(np.asarray(mass, np.float32), (count, nodes))
        dt = np.broadcast_to(np.asarray(dt, np.float32), (count,))
        if not np.isfinite(mass).all() or not np.isfinite(dt).all() or (mass < 0).any() or (dt < 0).any():
            raise ValueError('expected finite nonnegative mass and dt')
        fields = (position, velocity, np.broadcast_to(lame_lambda, valid.shape), np.broadcast_to(lame_mu, valid.shape),
                  mass, external_force, valid, fixed, dt)
        return SimpleNamespace(nenv=count, **dict(zip(self.reads, fields, strict=True)))

    def run(self, *args, **kwargs):
        data = self.inputs(*args, **kwargs)
        nodes = data.position.shape[1]
        shapes = [(nodes, 3)] * 3 + [(self.rounds, nodes, 3)]
        result = FemNonlinearStep(*(np.empty((data.nenv, *shape), np.float32) for shape in shapes))
        width = 128 * self.G
        for index, batch in enumerate(self.batches(data)):
            for target, output in zip(result, self.simulate_batch(*batch), strict=True):
                part = target[index * width:(index + 1) * width]
                part[:] = output.reshape(width, *target.shape[1:])[:len(part)]
        return result


def build(reference, tets, iterations, G=1):
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    volume, inverse = fem_deformation_gradient._reference(reference, tets)
    elements, nodes = len(tets), len(reference)
    gradients = inverse[:, :9]
    first = -gradients.reshape(elements, 3, 3).sum(axis=1)
    values = np.concatenate((first, gradients, -volume[:, None]), axis=1)
    cx = _conv.Context(G)
    lengths = (3 * nodes, 3 * nodes, elements, elements, nodes, 3 * nodes, elements, 3 * nodes, 1)
    for name, length in zip(BINDING.reads, lengths, strict=True):
        cx.fields[name] = cx.temp(length, 1, nl.int32 if name in ('fixed', 'valid') else nl.float32)
    geometry = cx.temp(elements, 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets.tolist(), geometry, int(iterations)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(lengths) + 1 + len(outputs)

    @nki.jit
    def kernel(position, velocity, lame_lambda, lame_mu, mass, external_force, valid, fixed, dt):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, velocity, lame_lambda, lame_mu, mass, external_force, valid, fixed, dt,
                  _conv.shared_constant(constants))
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in ('fixed', 'valid') else np.float32 for name in BINDING.reads)
    result = StepKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(lengths)], types)
    result.rounds = int(iterations) + 1
    return result


def fem_nonlinear_step(reference, tets, position, velocity, lame_lambda, lame_mu, mass, external_force, valid, fixed,
                       dt, iterations, *, G=1):
    return build(reference, tets, iterations, G).run(position, velocity, lame_lambda, lame_mu, mass, external_force,
                                                    valid, fixed, dt)
