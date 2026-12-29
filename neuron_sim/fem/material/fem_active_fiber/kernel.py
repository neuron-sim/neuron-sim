"""Runtime active strain and assembled tetrahedral loads on resident NKI tiles."""

from collections import namedtuple
from math import factorial
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_mat_mat, emit_mat_vec
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.core.fem_deformation_gradient import emit as deformation
from neuron_sim.fem.material.fem_element_force.kernel import emit as element_force
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding

FemActiveFiber = namedtuple('FemActiveFiber', 'active activation active_map elastic_gradient elastic_stretch '
                            'tension energy active_work first_piola element_force nodal_force reaction')
BINDING = Binding('fem_active_fiber', ('current', 'direction', 'stiffness', 'contraction', 'tau', 'ctrl',
                                      'activation', 'dt', 'fixed', 'enabled', 'reset'), FemActiveFiber._fields)


def _finite(cx, value):
    magnitude = cx.binary('abs', value)
    mask = cx.binary('lt', magnitude, float('inf'))
    cx.release(magnitude)
    return mask


def _masked(cx, mask, value):
    result = cx.binary('fill', value, 0.)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), mask)
    return result


def _clip(cx, value):
    positive = cx.binary('ge', value, 0.)
    bounded = cx.binary('le', value, 1.)
    lower = cx.select(positive, value, 0.)
    result = cx.select(bounded, lower, 1.)
    _release(cx, positive, bounded, lower)
    return result


def _axis(cx, direction):
    finite = _finite(cx, direction)
    valid = cx.temp(direction.shape[0], 1)
    cx.issue('min_cols', valid, finite)
    safe = _masked(cx, valid, direction)
    magnitude = cx.binary('abs', safe)
    cx.issue('neg', magnitude, magnitude)
    scale = cx.temp(*valid.shape)
    cx.issue('min_cols', scale, magnitude)
    cx.issue('neg', scale, scale)
    zero = cx.binary('fill', scale, 0.)
    nonzero = cx.binary('greater', scale, zero)
    cx.release(zero)
    denominator = cx.select(nonzero, scale, 1.)
    tiny = cx.binary('lt', denominator, 2.**-126)
    boost = cx.binary('fill', scale, 2.**24)
    multiplier = cx.select(tiny, boost, 1.)
    cx.issue('mul', denominator, denominator, multiplier)
    scaled = _scale(cx, multiplier, safe)
    inverse = emit_recip(cx, denominator)
    relative = _scale(cx, inverse, scaled)
    axis, norm = emit_normalize3(cx, relative)
    _release(cx, finite, valid, safe, magnitude, scale, denominator, norm, tiny, boost, multiplier,
             scaled, inverse, relative)
    return axis, nonzero


def _gain(cx, dt, tau, one):
    """Evaluate -expm1(-dt/tau) without subtracting nearly equal table values."""
    rate = emit_div(cx, dt, tau)
    cx.issue('neg', rate, rate)
    decay = emit_exp(cx, rate)
    gain = cx.binary('sub', one, decay)
    short = cx.binary('ge', rate, -4.)
    argument = cx.select(short, rate, 0.)
    cx.issue('scale', argument, argument, 0.125)
    series = cx.binary('fill', rate, -1 / factorial(9))
    for order in range(8, 0, -1):
        cx.issue('mul', series, series, argument)
        cx.issue('offset', series, series, -1 / factorial(order))
    cx.issue('mul', series, series, argument)
    for _ in range(3):
        factor = cx.binary('neg', series)
        cx.issue('offset', factor, factor, 2.)
        cx.issue('mul', series, series, factor)
        cx.release(factor)
    cx.issue('copy_if', gain, series, short)
    _release(cx, rate, decay, short, argument, series)
    return gain


def _outer(cx, left, right):
    matrix = cx.temp(left.shape[0], 9)
    for row in range(3):
        for col in range(3):
            cx.issue('mul', matrix.cols(3 * row + col), left.cols(row), right.cols(col))
    return matrix


def _mapping(cx, projector, factor):
    matrix = _scale(cx, factor, projector)
    for col in (0, 4, 8):
        cx.issue('offset', matrix.cols(col), matrix.cols(col), 1.)
    return matrix


def _response(cx, length, inverse, half_modulus):
    stretch = cx.binary('mul', length, inverse)
    strain = cx.binary('offset', stretch, -1.)
    taut = cx.binary('ge', strain, 0.)
    extension = cx.select(taut, strain, 0.)
    energy = cx.binary('mul', extension, extension)
    cx.issue('mul', energy, energy, half_modulus)
    _release(cx, strain, taut)
    return stretch, extension, energy


def emit(cx, tets, geometry, current, direction, stiffness, contraction, tau, ctrl, activation, dt,
         fixed, enabled, reset):
    """Borrow geometry [Dm^-1, det Dm, grad N0..3, -V0] and runtime fields."""
    finite = _finite(cx, current)
    node_valid = cx.temp(current.shape[0], 1)
    cx.issue('min_cols', node_valid, finite)
    safe = cx.select(finite, current, 0.)
    gradient, determinant = deformation(cx, safe, tets, geometry.cols(0, 10))
    _release(cx, safe, finite)
    axis, active = _axis(cx, direction)
    for row, indices in enumerate(tets.tolist()):
        valid = active.rows(row, 1)
        for node in indices:
            cx.issue('mul', valid, valid, node_valid.rows(node, 1))
    cx.release(node_valid)
    zero = cx.binary('fill', ctrl, 0.)
    one = cx.binary('fill', ctrl, 1.)
    history = cx.select(reset, zero, activation)
    known = _finite(cx, history)
    bounded = _clip(cx, history)
    old = cx.select(known, bounded, 0.)
    for mask in (known, _finite(cx, ctrl), _finite(cx, determinant), cx.binary('greater', determinant, zero)):
        cx.issue('mul', active, active, mask)
        cx.release(mask)
    cx.issue('mul', active, active, enabled)
    target = cx.select(active, ctrl, old)
    delta = _clip(cx, target)
    cx.issue('sub', delta, delta, old)
    gain = _gain(cx, dt, tau, one)
    cx.issue('mul', delta, delta, gain)
    cx.issue('add', delta, old, delta)
    updated = _clip(cx, delta)
    _release(cx, history, bounded, determinant, target, delta, gain, zero)

    shortening = cx.binary('mul', contraction, updated)
    cx.issue('mul', shortening, shortening, active)
    rest = cx.binary('sub', one, shortening)
    inverse = emit_recip(cx, rest)
    projector = _outer(cx, axis, axis)
    factor = cx.binary('mul', shortening, inverse)
    expansion = _mapping(cx, projector, factor)
    cx.issue('neg', shortening, shortening)
    mapping = _mapping(cx, projector, shortening)
    valid_gradient = _masked(cx, active, gradient)
    elastic = emit_mat_mat(cx, valid_gradient, expansion)
    fiber = emit_mat_vec(cx, valid_gradient, axis)
    _release(cx, gradient, valid_gradient, expansion, factor, projector, shortening, rest)
    unit, length = emit_normalize3(cx, fiber)
    half_modulus = cx.binary('scale', geometry.cols(22), -0.5)
    cx.issue('mul', half_modulus, half_modulus, stiffness)
    stretch, extension, energy = _response(cx, length, inverse, half_modulus)
    tension = cx.binary('mul', stiffness, extension)
    cx.issue('mul', tension, tension, inverse)
    previous = cx.binary('mul', contraction, old)
    cx.issue('sub', previous, one, previous)
    prior_inverse = emit_recip(cx, previous)
    prior_stretch, prior_extension, prior_energy = _response(cx, length, prior_inverse, half_modulus)
    work = cx.binary('sub', energy, prior_energy)
    _release(cx, previous, prior_inverse, prior_stretch, prior_extension, prior_energy, half_modulus,
             length, extension, inverse, fiber, old, one)
    traction = _scale(cx, tension, unit)
    first = _outer(cx, traction, axis)
    _release(cx, traction, unit, axis)
    local = element_force(cx, first, active, geometry.cols(10, 13))
    nodal = cx.binary('fill', current, 0.)
    for row, indices in enumerate(tets.tolist()):
        for corner, node in enumerate(indices):
            dst = nodal.rows(node, 1)
            cx.issue('add', dst, dst, local.rows(row, 1).cols(3 * corner, 3))
    opposing = cx.binary('neg', nodal)
    reaction = _masked(cx, fixed, opposing)
    cx.release(opposing)
    return FemActiveFiber(active, updated, mapping, elastic, stretch, tension, energy, work, first,
                          local, nodal, reaction)


class FiberKernel(Kernel):
    def run(self, current, direction, stiffness, contraction, tau, ctrl, activation, dt,
            fixed=False, enabled=True, reset=False, *, launch=None):
        """Pack one frame, launch physical batches and return the next history with the loads."""
        count, nodes, rows = len(current), self.shapes[0][2], self.shapes[1][2]
        shape = (count, rows)
        if current.shape != (count, nodes, 3) or direction.shape != (rows, 3):
            raise ValueError('expected current (env, node, 3) and direction (tet, 3)')
        if ctrl.shape != shape or activation.shape != shape or any(
                param.shape != (rows,) for param in (stiffness, contraction, tau)):
            raise ValueError('expected control/history (env, tet) and material parameters (tet,)')
        fields = (current, direction, stiffness, contraction, tau, ctrl, activation)
        if any(value.dtype != np.float32 for value in fields):
            raise TypeError('expected float32 inputs')
        dt = np.asarray(dt, np.float32)
        if dt.ndim or not np.isfinite(dt) or dt < 0 or not (
                np.isfinite(stiffness) & (stiffness >= 0) & (contraction >= 0) & (contraction < 1)
                & np.isfinite(tau) & (tau > 0)).all():
            raise ValueError('invalid material parameters or time step')
        reset = np.asarray(reset)
        if any(np.asarray(mask).dtype != np.bool_ for mask in (fixed, enabled, reset)):
            raise TypeError('expected boolean masks')
        data = SimpleNamespace(nenv=count, current=current, direction=np.broadcast_to(direction, (*shape, 3)),
                               stiffness=np.broadcast_to(stiffness, shape),
                               contraction=np.broadcast_to(contraction, shape),
                               tau=np.broadcast_to(tau, shape), ctrl=ctrl, activation=activation,
                               dt=np.broadcast_to(dt, shape), fixed=np.broadcast_to(fixed, (count, nodes)),
                               enabled=np.broadcast_to(enabled, shape),
                               reset=np.broadcast_to(reset[:, None] if reset.ndim == 1 else reset, shape))
        matrix = (*shape, 3, 3)
        shapes = (shape, shape, matrix, matrix, shape, shape, shape, shape, matrix, (*shape, 4, 3),
                  current.shape, current.shape)
        outputs = FemActiveFiber(*(np.zeros(size, bool if index == 0 else np.float32)
                                   for index, size in enumerate(shapes)))
        width = 128 * self.G
        if rows:
            for batch, args in enumerate(self.batches(data)):
                results = (launch or self.simulate_batch)(*args)
                for output, result in zip(outputs, results, strict=True):
                    chunk = output[batch * width:(batch + 1) * width]
                    chunk[:] = result.reshape(width, *output.shape[1:])[:len(chunk)]
        return outputs


def build(reference, tets, G=1):
    volume, inverse = _reference(reference, tets)
    first = -inverse[:, :9].reshape(len(tets), 3, 3).sum(axis=1)
    values = np.concatenate((inverse, first, inverse[:, :9], -volume[:, None]), axis=1)
    cx = Context(G)
    inputs = [cx.temp(len(reference) if name in ('current', 'fixed') else len(tets),
                      3 if name in ('current', 'direction') else 1) for name in BINDING.reads]
    geometry = cx.temp(len(tets), 23)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, geometry, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    ninputs = len(inputs)
    cx.instructions['DMA'] = ninputs + 1 + len(outputs)

    @nki.jit
    def kernel(current, direction, stiffness, contraction, tau, ctrl, activation, dt, fixed, enabled, reset):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (current, direction, stiffness, contraction, tau, ctrl, activation, dt, fixed, enabled, reset)
        for index in range(ninputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        nisa.dma_copy(dst=slots[ninputs], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return FiberKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:ninputs])


def fem_active_fiber(reference, tets, *args, G=1, **kwargs):
    return build(reference, tets, G).run(*args, **kwargs)
