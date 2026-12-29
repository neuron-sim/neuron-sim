"""Fused directional thermal expansion on a static tetrahedral mesh."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.fem.material.fem_stvk_stress import kernel as fem_stvk_stress
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding(
    'fem_directional_expansion',
    ('current', 'temperature', 'reference_temperature', 'axes', 'alpha', 'lame_lambda', 'lame_mu', 'fixed'),
    ('element_temperature', 'thermal_strain', 'thermal_gradient', 'mechanical_gradient', 'mechanical_strain',
     'second_piola', 'first_piola', 'element_force', 'nodal_force', 'reaction'),
)
FemDirectionalExpansion = namedtuple('FemDirectionalExpansion', BINDING.writes)


def _project(cx, axes, weights, transpose):
    scaled = cx.temp(*axes.shape)
    for row in range(3):
        cx.issue('mul', scaled.cols(3 * row, 3), axes.cols(3 * row, 3), weights)
    result = emit_mat_mat(cx, scaled, transpose)
    cx.release(scaled)
    return result


def _thermal(cx, centroid, reference_temperature, axes, alpha):
    delta = cx.binary('sub', centroid, reference_temperature)
    extension = cx.temp(*alpha.shape)
    for axis in range(3):
        cx.issue('mul', extension.cols(axis), alpha.cols(axis), delta)
    cx.release(delta)
    transpose = emit_mat_t(cx, axes)
    strain = _project(cx, axes, extension, transpose)
    thermal = cx.binary('copy', strain)
    stretch = cx.binary('offset', extension, 1.)
    fraction = emit_div(cx, extension, stretch)
    _release(cx, extension, stretch)
    inverse = _project(cx, axes, fraction, transpose)
    _release(cx, fraction, transpose)
    cx.issue('neg', inverse, inverse)
    for diagonal in (0, 4, 8):
        for matrix in (thermal, inverse):
            cx.issue('offset', matrix.cols(diagonal), matrix.cols(diagonal), 1.)
    return strain, thermal, inverse


def emit(cx, tets, geometry, current, temperature, reference_temperature, axes, alpha, lame_lambda, lame_mu, fixed):
    """Borrow resident inputs; assemble forces in element order before masking supports."""
    rows = len(tets)
    centroid = cx.temp(rows, 1)
    edges = cx.temp(rows, 9)
    for row, nodes in enumerate(tets.tolist()):
        total = centroid.rows(row, 1)
        cx.issue('copy', total, temperature.rows(nodes[0], 1))
        for col, node in enumerate(nodes[1:]):
            cx.issue('add', total, total, temperature.rows(node, 1))
            cx.issue('sub', edges.rows(row, 1).cols(3 * col, 3), current.rows(node, 1), current.rows(nodes[0], 1))
    cx.issue('scale', centroid, centroid, .25)
    moved = emit_mat_t(cx, edges)
    gradient = emit_mat_mat(cx, moved, geometry.cols(3, 9))
    _release(cx, edges, moved)
    strain, thermal, inverse = _thermal(cx, centroid, reference_temperature, axes, alpha)
    mechanical = emit_mat_mat(cx, gradient, inverse)
    valid = cx.temp(rows, 1, nl.int32)
    cx.issue('fill', valid, valid, 1.)
    green = fem_green_strain.emit(cx, mechanical, valid)
    stress = fem_stvk_stress.emit(cx, green, lame_lambda, lame_mu, valid)
    left = emit_mat_mat(cx, inverse, stress)
    transpose = emit_mat_t(cx, inverse)
    _release(cx, stress, inverse)
    second = emit_mat_mat(cx, left, transpose)
    _release(cx, left, transpose)
    first = emit_mat_mat(cx, gradient, second)
    cx.release(gradient)
    local = fem_element_force.emit(cx, first, valid, geometry)
    cx.release(valid)
    nodal = cx.temp(*current.shape)
    cx.issue('fill', nodal, nodal, 0.)
    for row, nodes in enumerate(tets.tolist()):
        for index, node in enumerate(nodes):
            dest = nodal.rows(node, 1)
            cx.issue('add', dest, dest, local.rows(row, 1).cols(3 * index, 3))
    negative = cx.binary('neg', nodal)
    reaction = cx.select(fixed, negative, 0.)
    cx.release(negative)
    return centroid, strain, thermal, mechanical, green, second, first, local, nodal, reaction


class ExpansionKernel(Kernel):
    def inputs(self, current, temperature, reference_temperature, axes, alpha, lame_lambda, lame_mu, fixed):
        """Pack a frame with orthonormal axes and positive thermal stretches."""
        nodes, rows = self.shapes[0][2], self.shapes[2][2]
        count = len(current)
        if current.shape != (count, nodes, 3) or temperature.shape != (count, nodes):
            raise ValueError('expected current (env,node,3) and temperature (env,node)')
        fixed = np.broadcast_to(fixed, current.shape)
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed')
        data = SimpleNamespace(nenv=count, current=current, temperature=temperature, fixed=fixed)
        fields = reference_temperature, axes, alpha, lame_lambda, lame_mu
        tails = (rows,), (rows, 3, 3), (rows, 3), (rows,), (rows,)
        for name, value, tail in zip(self.reads[2:-1], fields, tails, strict=True):
            if value.shape != tail:
                raise ValueError(f'expected {name} {tail}')
            setattr(data, name, np.broadcast_to(value, (count, *tail)))
        if any(value.dtype != np.float32 for value in (current, temperature, *fields)):
            raise TypeError('expected float32 coordinates, temperatures and materials')
        return data

    def run(self, *args, **kwargs):
        data = self.inputs(*args, **kwargs)
        rows = self.shapes[2][2]
        node_shape = data.current.shape[1:]
        tails = [(rows,), *[(rows, 3, 3)] * 6, (rows, 4, 3), node_shape, node_shape]
        result = FemDirectionalExpansion(*(np.zeros((data.nenv, *tail), np.float32) for tail in tails))
        if not rows:
            return result
        width = 128 * self.G
        for batch, inputs in enumerate(self.batches(data)):
            for target, output in zip(result, self.simulate_batch(*inputs), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    """Specialize only topology, reference gradients and volume."""
    volume, inverse = _reference(reference, tets)
    nodes, rows = len(reference), len(tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(rows, 3, 3).sum(axis=1)
    values = np.concatenate((base, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    inputs = (cx.temp(nodes, 3), cx.temp(nodes, 1), cx.temp(rows, 1), cx.temp(rows, 9), cx.temp(rows, 3),
              cx.temp(rows, 1), cx.temp(rows, 1), cx.temp(nodes, 3, nl.int32))
    geometry = cx.temp(rows, 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, geometry, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(current, temperature, reference_temperature, axes, alpha, lame_lambda, lame_mu, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((current, temperature, reference_temperature, axes, alpha, lame_lambda,
                                        lame_mu, fixed, _conv.shared_constant(constants))):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            results.append(target)
        return tuple(results)

    return ExpansionKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                           kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,))


def fem_directional_expansion(reference, tets, current, temperature, reference_temperature, axes, alpha,
                              lame_lambda, lame_mu, fixed, *, G=1):
    return build(reference, tets, G).run(current, temperature, reference_temperature, axes, alpha,
                                         lame_lambda, lame_mu, fixed)
