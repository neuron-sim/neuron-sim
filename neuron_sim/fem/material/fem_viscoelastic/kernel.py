"""Fused tetrahedral Maxwell update and nodal assembly for a fixed mesh."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.core import fem_deformation_gradient
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.fem.material import fem_piola_transform
from neuron_sim.fem.material.fem_stvk_stress import kernel as fem_stvk_stress
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding


class FemViscoelastic(NamedTuple):
    volume: np.ndarray
    active: np.ndarray
    strain: np.ndarray
    history: np.ndarray
    equilibrium: np.ndarray
    transient: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


BINDING = Binding('fem_viscoelastic', ('current', 'history', 'lame_lambda', 'lame_mu', 'branch_lambda',
                                      'branch_mu', 'tau', 'dt', 'valid', 'reset'), FemViscoelastic._fields[1:])


def _relax(cx, strain, history, active, reset, tau, dt):
    ratio = emit_div(cx, dt, tau, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    exponent = cx.binary('neg', ratio)
    decay = emit_exp(cx, exponent)
    cx.release(exponent)
    gain = cx.binary('offset', decay, -1.)
    cx.issue('neg', gain, gain)
    small = cx.binary('lt', ratio, 0.01)
    series = cx.binary('scale', ratio, 1. / 6.)
    cx.issue('offset', series, series, -0.5)
    cx.issue('mul', series, series, ratio)
    cx.issue('offset', series, series, 1.)
    cx.issue('mul', series, series, ratio)
    cx.issue('copy_if', gain, series, small)
    _release(cx, ratio, small, series)

    updated = cx.temp(*history.shape)
    residual = cx.temp(*history.shape)
    zero = cx.binary('fill', tau, 0.)
    for component in range(9):
        target = updated.cols(component)
        cx.issue('copy', target, history.cols(component))
        cx.issue('copy_if', target, zero, reset)
        old = cx.select(active, target, 0.)
        difference = residual.cols(component)
        cx.issue('sub', difference, strain.cols(component), old)
        cx.issue('mul', difference, difference, decay)
        cx.issue('mul', old, old, decay)
        increment = cx.binary('mul', strain.cols(component), gain)
        cx.issue('add', old, old, increment)
        cx.issue('copy_if', target, old, active)
        _release(cx, old, increment)
    _release(cx, zero, gain, decay)
    return updated, residual


def emit(cx, tets, geometry, current, history, lame_lambda, lame_mu, branch_lambda, branch_mu, tau, dt, valid, reset):
    """Borrow input tiles and return resident fields in binding order."""
    magnitude = cx.binary('mask_bits', current, 0x7fffffff)
    coordinates_ok = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.release(magnitude)
    safe = cx.select(coordinates_ok, current, 0.)
    nodes_ok = cx.temp(current.shape[0], 1)
    cx.issue('min_cols', nodes_ok, coordinates_ok)
    cx.release(coordinates_ok)
    gradient, determinant = fem_deformation_gradient.emit(cx, safe, tets, geometry.cols(13, 10))
    cx.release(safe)
    active = cx.temp(len(tets), 1, nl.int32)
    zero = cx.binary('fill', determinant, 0.)
    positive = cx.binary('greater', determinant, zero)
    finite = cx.binary('le', determinant, float(np.finfo(np.float32).max))
    cx.issue('mul', positive, positive, finite)
    for element, indices in enumerate(tets.tolist()):
        eligible = positive.rows(element, 1)
        for node in indices:
            cx.issue('mul', eligible, eligible, nodes_ok.rows(node, 1))
    cx.release(nodes_ok)
    cx.issue('fill', active, active, 0.)
    cx.issue('copy_if', active, valid, positive)
    _release(cx, zero, positive, finite, determinant)
    strain = fem_green_strain.emit(cx, gradient, active)
    updated, residual = _relax(cx, strain, history, active, reset, tau, dt)
    equilibrium = fem_stvk_stress.emit(cx, strain, lame_lambda, lame_mu, active)
    transient = fem_stvk_stress.emit(cx, residual, branch_lambda, branch_mu, active)
    cx.release(residual)
    second = cx.binary('add', equilibrium, transient)
    first = fem_piola_transform.emit(cx, gradient, second, active)
    cx.release(gradient)
    local = fem_element_force.emit(cx, first, active, geometry.cols(0, 13))
    nodal = cx.temp(*current.shape)
    cx.issue('fill', nodal, nodal, 0.)
    for element, indices in enumerate(tets.tolist()):
        for corner, node in enumerate(indices):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, local.rows(element, 1).cols(3 * corner, 3))
    return active, strain, updated, equilibrium, transient, second, first, local, nodal


@dataclass(kw_only=True)
class ViscoelasticKernel(Kernel):
    reference_volume: np.ndarray

    def run(self, current, history, lame_lambda, lame_mu, branch_lambda, branch_mu, tau, dt,
            valid=True, reset=False, *, launch=None):
        """Advance one frame, passing result.history directly to the next call."""
        if current.ndim != 3 or current.shape[1:] != self.shapes[0][2:]:
            raise ValueError('expected current (env, node, 3)')
        shape = (len(current), len(self.reference_volume))
        if history.shape != (*shape, 3, 3):
            raise ValueError('expected history (env, tet, 3, 3)')
        parameters = (lame_lambda, lame_mu, branch_lambda, branch_mu, tau)
        if any(field.shape != shape[1:] for field in parameters):
            raise ValueError('expected one material value per tetrahedron')
        if any(field.dtype != np.float32 for field in (current, history, *parameters)):
            raise TypeError('expected float32 inputs')
        if any(not np.isfinite(field).all() or (field < 0).any() for field in parameters) or (tau == 0).any():
            raise ValueError('expected finite nonnegative moduli and finite positive tau')
        dt = np.asarray(dt, dtype=np.float32)
        if dt.ndim or not np.isfinite(dt) or dt < 0:
            raise ValueError('expected finite nonnegative scalar dt')
        valid = np.broadcast_to(valid, shape)
        reset = np.broadcast_to(reset, shape[:1])
        if valid.dtype != np.bool_ or reset.dtype != np.bool_:
            raise TypeError('expected boolean valid and reset masks')
        fields = (current, history, *(np.broadcast_to(field, shape) for field in (*parameters, dt)),
                  valid, np.broadcast_to(reset[:, None], shape))
        data = SimpleNamespace(nenv=len(current), **dict(zip(self.reads, fields, strict=True)))
        result = FemViscoelastic(self.reference_volume.copy(), np.empty(shape, bool),
                                 *(np.empty_like(history) for _ in range(6)),
                                 np.empty((*shape, 4, 3), np.float32), np.zeros_like(current))
        if not history.size:
            return result
        width = 128 * self.G
        execute = self.simulate_batch if launch is None else launch
        for batch, args in enumerate(self.batches(data)):
            for target, source in zip(result[1:], execute(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = source.reshape(width, *target.shape[1:])[:len(chunk)]
        if not np.isfinite(history[result.active & ~reset[:, None]]).all():
            raise ValueError('nonfinite active history')
        return result


def build(reference, tets, G=1):
    volume, inverse = fem_deformation_gradient._reference(reference, tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(len(tets), 3, 3).sum(axis=1)
    values = np.concatenate((base, gradients, -volume[:, None], inverse), axis=1)
    cx = Context(G)
    inputs = (cx.temp(len(reference), 3), cx.temp(len(tets), 9), *(cx.temp(len(tets), 1) for _ in range(6)),
              cx.temp(len(tets), 1, nl.int32), cx.temp(len(tets), 1, nl.int32))
    geometry = cx.temp(len(tets), 23)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, geometry, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(current, history, lame_lambda, lame_mu, branch_lambda, branch_mu, tau, dt, valid, reset):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((current, history, lame_lambda, lame_mu, branch_lambda, branch_mu,
                                       tau, dt, valid, reset)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[10], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return ViscoelasticKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                              kernel, shapes[:len(inputs)], (np.float32,) * 8 + (np.int32,) * 2,
                              reference_volume=volume)


def fem_viscoelastic(reference, tets, current, history, lame_lambda, lame_mu, branch_lambda, branch_mu, tau, dt,
                     valid=True, reset=False, *, G=1):
    return build(reference, tets, G).run(current, history, lame_lambda, lame_mu, branch_lambda, branch_mu,
                                         tau, dt, valid, reset)
