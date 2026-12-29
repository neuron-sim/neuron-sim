"""Matrix-free StVK tangent and shared-node assembly on a static tet mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.material.fem_element_force.kernel import emit as emit_force
from neuron_sim.fem.core.fem_green_strain.kernel import emit as emit_strain
from neuron_sim.fem.material.fem_stvk_stress.kernel import emit as emit_stress
from neuron_sim.types import Binding


class FemTangentAction(NamedTuple):
    delta_gradient: np.ndarray
    delta_strain: np.ndarray
    delta_second_piola: np.ndarray
    delta_first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    action: np.ndarray


BINDING = Binding('fem_tangent_action', ('position', 'direction', 'lame_lambda', 'lame_mu', 'valid', 'fixed'),
                  FemTangentAction._fields)


def _project(cx, source, fixed):
    result = cx.binary('copy', source)
    zero = cx.temp(*source.shape)
    cx.issue('fill', zero, zero, 0.)
    cx.issue('copy_if', result, zero, fixed)
    cx.release(zero)
    return result


def _gradient(cx, nodes, tets, geometry, valid):
    edges = cx.temp(len(tets), 9)
    for row, indices in enumerate(tets):
        base = nodes.rows(indices[0], 1)
        for col, node in enumerate(indices[1:]):
            cx.issue('sub', edges.rows(row, 1).cols(3 * col, 3), nodes.rows(node, 1), base)
    moved = emit_mat_t(cx, edges)
    cx.issue('fill', edges, edges, 0.)
    for col in range(9):
        cx.issue('copy_if', edges.cols(col), moved.cols(col), valid)
    cx.release(moved)
    gradient = emit_mat_mat(cx, edges, geometry.cols(3, 9))
    cx.release(edges)
    return gradient


def emit(cx, position, direction, lame_lambda, lame_mu, valid, fixed, tets, geometry):
    """Borrow input tiles and [grad N0..3, -V]; return seven live increment tiles."""
    gradient = _gradient(cx, position, tets, geometry, valid)
    free = _project(cx, direction, fixed)
    delta_gradient = _gradient(cx, free, tets, geometry, valid)
    cx.release(free)
    strain = emit_strain(cx, gradient, valid)
    second = emit_stress(cx, strain, lame_lambda, lame_mu, valid)
    cx.release(strain)

    transpose = emit_mat_t(cx, gradient)
    product = emit_mat_mat(cx, transpose, delta_gradient)
    cx.release(transpose)
    delta_strain = emit_mat_t(cx, product)
    cx.issue('add', delta_strain, delta_strain, product)
    cx.issue('scale', delta_strain, delta_strain, .5)
    cx.release(product)
    delta_second = emit_stress(cx, delta_strain, lame_lambda, lame_mu, valid)
    delta_first = emit_mat_mat(cx, delta_gradient, second)
    cx.release(second)
    material = emit_mat_mat(cx, gradient, delta_second)
    cx.issue('add', delta_first, delta_first, material)
    _release(cx, gradient, material)

    local = emit_force(cx, delta_first, valid, geometry)
    nodal = cx.temp(*position.shape)
    cx.issue('fill', nodal, nodal, 0.)
    for row, indices in enumerate(tets):
        for corner, node in enumerate(indices):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, local.rows(row, 1).cols(3 * corner, 3))
    action = _project(cx, nodal, fixed)
    return delta_gradient, delta_strain, delta_second, delta_first, local, nodal, action


class TangentKernel(Kernel):
    def inputs(self, position, direction, lame_lambda, lame_mu, valid=True, fixed=False):
        if position.ndim != 3 or position.shape[1:] != self.shapes[0][2:] or direction.shape != position.shape:
            raise ValueError('expected matching position and direction (env, node, 3)')
        if position.dtype != np.float32 or direction.dtype != np.float32:
            raise TypeError('expected float32 position and direction')
        rows = self.shapes[2][2]
        for parameter in (lame_lambda, lame_mu):
            if parameter.shape != (rows,):
                raise ValueError('expected one Lamé parameter per element')
            if parameter.dtype != np.float32:
                raise TypeError('expected float32 Lamé parameters')
        shape = (len(position), rows)
        valid = np.broadcast_to(valid, shape)
        fixed = np.asarray(fixed)
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean valid and fixed masks')
        if fixed.ndim < 3:
            fixed = fixed[..., None]
        return SimpleNamespace(nenv=len(position), position=position, direction=direction, valid=valid,
                               fixed=np.broadcast_to(fixed, position.shape),
                               lame_lambda=np.broadcast_to(lame_lambda, shape),
                               lame_mu=np.broadcast_to(lame_mu, shape))

    def run(self, position, direction, lame_lambda, lame_mu, valid=True, fixed=False):
        data = self.inputs(position, direction, lame_lambda, lame_mu, valid, fixed)
        shapes = [(*data.valid.shape, 3, 3)] * 4 + [(*data.valid.shape, 4, 3), position.shape, position.shape]
        result = FemTangentAction(*(np.zeros(shape, np.float32) for shape in shapes))
        if not data.valid.size:
            return result
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, tile in zip(result, self.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = tile.reshape(width, *target.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    """Specialize only the mesh; both Lamé fields and both masks remain runtime inputs."""
    volume, inverse = _reference(reference, tets)
    rows = len(tets)
    first = -inverse[:, :9].reshape(rows, 3, 3).sum(axis=1)
    values = np.concatenate((first, inverse[:, :9], -volume[:, None]), axis=1)
    cx = Context(G)
    nodes = len(reference)
    inputs = (cx.temp(nodes, 3), cx.temp(nodes, 3), cx.temp(rows, 1), cx.temp(rows, 1),
              cx.temp(rows, 1, nl.int32), cx.temp(nodes, 3, nl.int32))
    geometry = cx.temp(rows, 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, tets.tolist(), geometry))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(position, direction, lame_lambda, lame_mu, valid, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, direction, lame_lambda, lame_mu, valid, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[6], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return TangentKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:6], (np.float32,) * 4 + (np.int32,) * 2)


def fem_tangent_action(reference, tets, position, direction, lame_lambda, lame_mu, valid=True, fixed=False, *, G=1):
    return build(reference, tets, G).run(position, direction, lame_lambda, lame_mu, valid, fixed)
