"""Tension-only fibers with fixed rest elements and runtime world-node ownership."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3, emit_mat_mat, emit_mat_t, emit_mat_vec
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.material.fem_element_force.kernel import emit as emit_force
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('fem_fiber', ('current', 'owners', 'direction', 'stiffness', 'prestretch', 'valid'),
                  ('stretch', 'energy', 'second_piola', 'first_piola', 'element_force', 'nodal_force'))
FemFiber = namedtuple('FemFiber', BINDING.writes)


def _masked(cx, value, valid, fill=0.):
    result = cx.temp(*value.shape)
    cx.issue('fill', result, result, fill)
    for component in range(value.shape[1]):
        cx.issue('copy_if', result.cols(component), value.cols(component), valid)
    return result


def _route(cx, owners, nodes, local, *, scatter):
    """Use the same per-lane incidence relation for gather and its additive transpose."""
    target = nodes if scatter else local
    cx.issue('fill', target, target, 0.)
    for node in range(nodes.shape[0]):
        match = cx.binary('ge', owners, node)
        upper = cx.binary('lt', owners, node + 1)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        world = nodes.rows(node, 1)
        for elem in range(owners.shape[0]):
            for corner in range(4):
                part = local.rows(elem, 1).cols(3 * corner, 3)
                mask = match.rows(elem, 1).cols(corner)
                if scatter:
                    term = _masked(cx, part, mask)
                    cx.issue('add', world, world, term)
                    cx.release(term)
                else:
                    for axis in range(3):
                        cx.issue('copy_if', part.cols(axis), world.cols(axis), mask)
        cx.release(match)


def _gradient(cx, current, owners, valid, geometry):
    vertices = cx.temp(owners.shape[0], 12)
    _route(cx, owners, current, vertices, scatter=False)
    clean = _masked(cx, vertices, valid)
    cx.release(vertices)
    edges = cx.temp(owners.shape[0], 9)
    for col in range(3):
        cx.issue('sub', edges.cols(3 * col, 3), clean.cols(3 + 3 * col, 3), clean.cols(0, 3))
    cx.release(clean)
    moved = emit_mat_t(cx, edges)
    cx.release(edges)
    gradient = emit_mat_mat(cx, moved, geometry.cols(3, 9))
    cx.release(moved)
    return gradient


def _inverse_length(cx, square):
    zero = cx.binary('le', square, 0.)
    one = cx.binary('fill', square, 1.)
    safe = cx.select(zero, one, square)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    _release(cx, zero, one, safe)
    return inverse


def emit(cx, current, owners, direction, stiffness, prestretch, valid, geometry):
    """Borrow six runtime tiles and [grad N0..3, -V0]; return six resident outputs."""
    gradient = _gradient(cx, current, owners, valid, geometry)
    material = _masked(cx, direction, valid)
    norm2 = emit_dot3(cx, material, material)
    inverse = _inverse_length(cx, norm2)
    axis = _scale(cx, inverse, material)
    _release(cx, norm2, inverse, material)
    line = emit_mat_vec(cx, gradient, axis)
    square = emit_dot3(cx, line, line)
    cx.release(line)
    inverse = _inverse_length(cx, square)
    stretch = cx.binary('mul', square, inverse)
    cx.release(square)
    pre = cx.select(valid, prestretch, 1.)
    excess = cx.binary('mul', pre, stretch)
    cx.issue('offset', excess, excess, -1.)
    active = cx.binary('ge', excess, 0.)
    extension = cx.select(active, excess, 0.)
    _release(cx, active, excess)
    modulus = cx.select(valid, stiffness, 0.)
    tension = cx.binary('mul', modulus, extension)
    cx.release(modulus)
    energy = cx.binary('scale', geometry.cols(12), -.5)
    cx.issue('mul', energy, energy, tension)
    cx.issue('mul', energy, energy, extension)
    cx.release(extension)
    scale = cx.binary('mul', pre, tension)
    cx.issue('mul', scale, scale, inverse)
    _release(cx, pre, tension, inverse)
    second = cx.temp(owners.shape[0], 9)
    for row in range(3):
        for col in range(3):
            entry = second.cols(3 * row + col)
            cx.issue('mul', entry, axis.cols(row), axis.cols(col))
            cx.issue('mul', entry, entry, scale)
    _release(cx, axis, scale)
    first = emit_mat_mat(cx, gradient, second)
    cx.release(gradient)
    local = emit_force(cx, first, valid, geometry)
    nodal = cx.temp(*current.shape)
    _route(cx, owners, nodal, local, scatter=True)
    return FemFiber(stretch, energy, second, first, local, nodal)


@dataclass(kw_only=True)
class FiberKernel(Kernel):
    tets: np.ndarray

    def inputs(self, current, direction, stiffness, prestretch, valid=True, owners=None):
        if current.ndim != 3 or current.shape[1:] != self.shapes[0][2:]:
            raise ValueError('expected current (env, node, 3)')
        shape = (len(current), len(self.tets))
        owners = np.broadcast_to(self.tets if owners is None else owners, (*shape, 4))
        valid = np.broadcast_to(valid, shape)
        direction = np.broadcast_to(direction, (*shape, 3))
        stiffness = np.broadcast_to(stiffness, shape)
        prestretch = np.broadcast_to(prestretch, shape)
        if any(field.dtype != np.float32 for field in (current, direction, stiffness, prestretch)):
            raise TypeError('expected float32 positions and materials')
        if valid.dtype != np.bool_ or owners.dtype.kind not in 'iu':
            raise TypeError('expected boolean validity and integer owners')
        if ((owners[valid] < 0) | (owners[valid] >= current.shape[1])).any():
            raise IndexError('active endpoint out of bounds')
        if not (np.isfinite(direction[valid]).all(-1) & (direction[valid] != 0).any(-1)).all():
            raise ValueError('expected finite nonzero directions')
        if not (np.isfinite(stiffness[valid]) & (stiffness[valid] >= 0)
                & np.isfinite(prestretch[valid]) & (prestretch[valid] > 0)).all():
            raise ValueError('invalid stiffness or prestretch')
        return SimpleNamespace(nenv=len(current), current=current, owners=owners, direction=direction,
                               stiffness=stiffness, prestretch=prestretch, valid=valid)

    def run(self, current, direction, stiffness, prestretch, valid=True, owners=None):
        data = self.inputs(current, direction, stiffness, prestretch, valid, owners)
        shape = (data.nenv, len(self.tets))
        result = FemFiber(*(np.empty((*shape, *tail), np.float32) for tail in
                            ((), (), (3, 3), (3, 3), (4, 3))), np.zeros_like(current))
        width = 128 * self.G
        if len(self.tets):
            for batch, args in enumerate(self.batches(data)):
                for target, output in zip(result, self.simulate_batch(*args), strict=True):
                    chunk = target[batch * width:(batch + 1) * width]
                    chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    """Specialize rest geometry; owners default to tets but may relabel current nodes per lane."""
    volume, inverse = _reference(reference, tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(len(tets), 3, 3).sum(axis=1)
    values = np.concatenate((base, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    inputs = [cx.temp(len(reference), 3), cx.temp(len(tets), 4, nl.int32), cx.temp(len(tets), 3),
              cx.temp(len(tets), 1), cx.temp(len(tets), 1), cx.temp(len(tets), 1, nl.int32)]
    geometry = cx.temp(len(tets), 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, geometry))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(current, owners, direction, stiffness, prestretch, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((current, owners, direction, stiffness, prestretch, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[6], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return FiberKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:6], (np.float32, np.int32, np.float32, np.float32, np.float32, np.int32),
                       tets=tets.copy())


def fem_fiber(reference, tets, current, direction, stiffness, prestretch, valid=True, owners=None, *, G=1):
    return build(reference, tets, G).run(current, direction, stiffness, prestretch, valid, owners)
