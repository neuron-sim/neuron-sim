"""Rayleigh damping on a static reference mesh with runtime regional coefficients."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.material.fem_element_force.kernel import emit as element_force
from neuron_sim.fem.material.fem_viscous_force.kernel import _gradient
from neuron_sim.types import Binding


class FemRayleighLoss(NamedTuple):
    mass_force: np.ndarray
    stiffness_force: np.ndarray
    nodal_force: np.ndarray
    reaction: np.ndarray
    nodal_power: np.ndarray
    power: np.ndarray


BINDING = Binding('fem_rayleigh_loss',
                  ('velocity', 'density', 'lame_lambda', 'lame_mu', 'alpha', 'beta', 'valid', 'fixed'),
                  FemRayleighLoss._fields)


def _stiffness(cx, velocity, lam, mu, beta, valid, tets, geometry):
    gradient = _gradient(cx, velocity, tets, geometry.cols(3, 9), valid)
    trace = cx.binary('add', gradient.cols(0), gradient.cols(4))
    cx.issue('add', trace, trace, gradient.cols(8))
    cx.issue('mul', trace, trace, lam)
    symmetric = emit_mat_t(cx, gradient)
    cx.issue('add', symmetric, symmetric, gradient)
    cx.release(gradient)
    stress = _scale(cx, mu, symmetric)
    cx.release(symmetric)
    for col in (0, 4, 8):
        cx.issue('add', stress.cols(col), stress.cols(col), trace)
    cx.release(trace)
    weighted = _scale(cx, beta, stress)
    cx.release(stress)
    local = element_force(cx, weighted, valid, geometry)
    cx.release(weighted)
    return local


def emit(cx, velocity, density, lame_lambda, lame_mu, alpha, beta, valid, fixed, tets, geometry):
    """Borrow resident inputs; return the six nodal and environment fields."""
    lam, mu, factor = (cx.select(valid, value, 0.) for value in (lame_lambda, lame_mu, beta))
    local = _stiffness(cx, velocity, lam, mu, factor, valid, tets, geometry)
    _release(cx, lam, mu, factor)
    weight = cx.select(valid, alpha, 0.)
    rho = cx.select(valid, density, 0.)
    cx.issue('mul', weight, weight, rho)
    cx.release(rho)
    cx.issue('mul', weight, weight, geometry.cols(12))
    cx.issue('scale', weight, weight, .25)
    mass = cx.temp(*fixed.shape)
    stiffness = cx.temp(*velocity.shape)
    active = cx.temp(*fixed.shape, nl.int32)
    for tile in (mass, stiffness, active):
        cx.issue('fill', tile, tile, 0.)
    for row, indices in enumerate(tets.tolist()):
        mask = valid.rows(row, 1)
        for corner, node in enumerate(indices):
            scalar = mass.rows(node, 1)
            vector = stiffness.rows(node, 1)
            cx.issue('copy_if', active.rows(node, 1), mask, mask)
            cx.issue('add', scalar, scalar, weight.rows(row, 1))
            cx.issue('add', vector, vector, local.rows(row, 1).cols(3 * corner, 3))
    _release(cx, local, weight)
    speed = cx.temp(*velocity.shape)
    cx.issue('fill', speed, speed, 0.)
    for axis in range(3):
        cx.issue('copy_if', speed.cols(axis), velocity.cols(axis), active)
    cx.release(active)
    mass_force = _scale(cx, mass, speed)
    cx.release(mass)
    total = cx.binary('add', mass_force, stiffness)
    opposite = cx.binary('neg', total)
    reaction = cx.temp(*total.shape)
    cx.issue('fill', reaction, reaction, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fixed)
    cx.release(opposite)
    nodal = emit_dot3(cx, speed, total)
    cx.release(speed)
    cx.issue('neg', nodal, nodal)
    power = cx.temp(1, 1)
    cx.issue('fill', power, power, 0.)
    for node in range(nodal.shape[0]):
        cx.issue('add', power, power, nodal.rows(node, 1))
    return mass_force, stiffness, total, reaction, nodal, power


def build(reference, tets, G=1):
    volume, inverse = _reference(reference, tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(len(tets), 3, 3).sum(axis=1)
    values = np.concatenate((base, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    nodes, rows = len(reference), len(tets)
    inputs = (cx.temp(nodes, 3), *(cx.temp(rows, 1) for _ in range(5)),
              cx.temp(rows, 1, nl.int32), cx.temp(nodes, 1, nl.int32))
    geometry = cx.temp(rows, 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, tets, geometry))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(velocity, density, lame_lambda, lame_mu, alpha, beta, valid, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((velocity, density, lame_lambda, lame_mu, alpha, beta, valid, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[8], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:8], (np.float32,) * 6 + (np.int32,) * 2)


def fem_rayleigh_loss(reference, tets, velocity, density, lame_lambda, lame_mu, alpha, beta,
                      valid=True, fixed=False, *, G=1):
    program = build(reference, tets, G)
    if velocity.ndim != 3 or velocity.shape[1:] != reference.shape:
        raise ValueError('expected velocity (env, node, 3) matching reference')
    if velocity.dtype != np.float32:
        raise TypeError('expected float32 velocity')
    nenv = len(velocity)
    valid = np.broadcast_to(valid, (nenv, len(tets)))
    fixed = np.broadcast_to(fixed, velocity.shape[:2])
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean valid and fixed masks')
    params = (density, lame_lambda, lame_mu, alpha, beta)
    arrays = [np.broadcast_to(np.asarray(value, np.float32), valid.shape) for value in params]
    rho, lam, mu, damping, stiffness = (value[valid] for value in arrays)
    if not all(np.isfinite(value[valid]).all() for value in arrays):
        raise ValueError('expected finite active material and damping parameters')
    if ((rho < 0) | (damping < 0) | (stiffness < 0) | (mu < 0) | (3 * lam + 2 * mu < 0)).any():
        raise ValueError('invalid material or damping coefficients')
    data = SimpleNamespace(nenv=nenv, velocity=velocity, valid=valid, fixed=fixed,
                           **dict(zip(program.reads[1:6], arrays, strict=True)))
    fields = FemRayleighLoss(*(np.zeros_like(velocity) for _ in range(4)),
                             np.zeros(fixed.shape, np.float32), np.zeros(nenv, np.float32))
    if len(tets):
        width = 128 * G
        for batch, args in enumerate(program.batches(data)):
            for target, result in zip(fields, program.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
    return fields
