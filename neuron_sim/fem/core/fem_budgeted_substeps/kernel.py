"""Resident adaptive StVK integration with a static round budget."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.fem.core.fem_mass_load import kernel as fem_mass_load
from neuron_sim.fem.core.fem_nodal_step import kernel as fem_nodal_step
from neuron_sim.fem.material import fem_piola_transform
from neuron_sim.fem.material.fem_stvk_stress import kernel as fem_stvk_stress
from neuron_sim.fem.material.fem_viscous_force import kernel as fem_viscous_force
from neuron_sim.fem.core.fem_stable_step import kernel as wave
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.core.fem_budgeted_substeps.static import BINDING


class FemBudgetedSubsteps(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    external_impulse: np.ndarray
    substeps: np.ndarray
    actual_dt: np.ndarray
    remaining_dt: np.ndarray
    insufficient_budget: np.ndarray
    blocked: np.ndarray
    complete: np.ndarray


def _duration(cx, tets, position, speed, valid, safety, remaining):
    height = wave._height(cx, position, tets)
    numerator = cx.binary('mul_rows', height, safety)
    usable = wave._positive(cx, speed)
    divisor = cx.select(usable, speed, 1.)
    transit = wave._divide(cx, numerator, divisor)
    candidate = cx.select(usable, transit, 0.)
    _release(cx, height, numerator, usable, divisor, transit)
    limit, winner, empty, ready = wave._minimum(cx, candidate, valid)
    tail = cx.binary('greater', limit, remaining)
    cx.issue('copy_if', limit, remaining, tail)
    _release(cx, candidate, winner, empty, ready, tail)
    return limit


def _force(cx, tets, geometry, position, velocity, lame_lambda, lame_mu, bulk, shear, valid):
    gradient, tangent, rate, second, first, local, nodal, bits, bad = fem_viscous_force.emit(
        cx, position, velocity, bulk, shear, valid, tets, geometry)
    _release(cx, tangent, rate, second, first, nodal, bits, bad)
    strain = fem_green_strain.emit(cx, gradient, valid)
    stress = fem_stvk_stress.emit(cx, strain, lame_lambda, lame_mu, valid)
    piola = fem_piola_transform.emit(cx, gradient, stress, valid)
    elastic = fem_element_force.emit(cx, piola, valid, geometry)
    cx.issue('add', local, elastic, local)
    _release(cx, gradient, strain, stress, piola, elastic)
    return local


def emit(cx, tets, max_substeps, position, velocity, density, acceleration, valid, fixed, dt,
         lame_lambda, lame_mu, bulk, shear, safety, geometry, vertices):
    """Borrow inputs; keep time, state and impulse in SBUF across rounds."""
    impulse = cx.binary('fill', position, 0.)
    elapsed = cx.binary('fill', dt, 0.)
    remaining = cx.binary('copy', dt)
    count = cx.binary('fill', dt, 0.)
    blocked = cx.binary('fill', dt, 0.)
    current, speed = cx.binary('copy', position), cx.binary('copy', velocity)
    if max_substeps:
        volume, mass, nodal_mass, inverse, local, load, bits, bad = fem_mass_load.emit(
            cx, tets, vertices, density, acceleration, valid, fixed)
        _release(cx, volume, mass, nodal_mass, local, bits, bad)
        wave_speed = wave._speed(cx, density, lame_lambda, lame_mu)
    for _ in range(max_substeps):
        step = _duration(cx, tets, current, wave_speed, valid, safety, remaining)
        pending = wave._positive(cx, remaining)
        moving = wave._positive(cx, step)
        cx.issue('sub', blocked, pending, moving)
        cx.issue('add', count, count, moving)
        force = _force(cx, tets, geometry, current, speed, lame_lambda, lame_mu, bulk, shear, valid)
        duration = cx.binary('fill', fixed, 1.)
        cx.issue('mul_rows', duration, duration, step)
        internal, total, moved, updated = fem_nodal_step.emit(
            cx, tets, force, valid, load, inverse, fixed, current, speed, duration)
        _release(cx, force, internal, total, current, speed)
        current, speed = moved, updated
        active = wave._positive(cx, duration)
        for axis in range(3):
            increment = cx.binary('mul', load.cols(axis), duration)
            target = impulse.cols(axis)
            cx.issue('add', increment, target, increment)
            cx.issue('copy_if', target, increment, active)
            cx.release(increment)
        cx.issue('add', elapsed, elapsed, step)
        cx.issue('sub', remaining, remaining, step)
        unfinished = cx.binary('greater', dt, elapsed)
        cx.issue('mul', remaining, remaining, unfinished)
        finished = cx.binary('le', remaining, 0.)
        cx.issue('copy_if', elapsed, dt, finished)
        _release(cx, step, pending, moving, duration, active, unfinished, finished)
    if max_substeps:
        _release(cx, inverse, load, wave_speed)
    complete = cx.binary('le', remaining, 0.)
    short = wave._positive(cx, remaining)
    cx.issue('sub', short, short, blocked)
    outputs = [current, speed, impulse, count, elapsed, remaining, short, blocked, complete]
    for index in (3, 6, 7, 8):
        value = outputs[index]
        outputs[index] = cx.temp(1, 1, nl.int32)
        cx.issue('copy', outputs[index], value)
        cx.release(value)
    return tuple(outputs)


@dataclass(kw_only=True)
class BudgetKernel(Kernel):
    elements: int

    def run(self, position, velocity, lame_lambda, lame_mu, bulk, shear, density, acceleration, valid, fixed,
            dt, safety=1., *, launch=None):
        envs = len(position)
        nodes = self.shapes[0][2]
        materials = lame_lambda, lame_mu, bulk, shear
        if any(field.shape != (envs, nodes, 3) for field in (position, velocity, acceleration)):
            raise ValueError('expected matching (env, node, 3) states and acceleration')
        if any(field.shape != (self.elements,) for field in materials):
            raise ValueError('expected one material coefficient per tetrahedron')
        if any(field.dtype != np.float32 for field in (position, velocity, acceleration, *materials)):
            raise TypeError('expected float32 inputs')
        shape = (envs, self.elements)
        valid, fixed = np.broadcast_to(valid, shape), np.broadcast_to(fixed, (envs, nodes))
        if valid.dtype != bool or fixed.dtype != bool:
            raise TypeError('expected boolean masks')
        dt = np.broadcast_to(np.asarray(dt, np.float32), (envs,))
        safety = np.asarray(safety, np.float32)
        if safety.ndim or not 0 < safety <= 1 or not (np.isfinite(dt) & (dt >= 0)).all():
            raise ValueError('expected safety in (0, 1] and finite nonnegative dt')
        fields = [np.broadcast_to(field, shape) for field in materials]
        density = np.broadcast_to(np.asarray(density, np.float32), shape)
        if not self.elements:
            valid = np.zeros((envs, 1), bool)
            density = np.ones((envs, 1), np.float32)
            fields = [density] * 4
        values = position, velocity, density, acceleration, valid, fixed, dt, *fields, np.broadcast_to(safety, (envs,))
        data = SimpleNamespace(nenv=envs, **dict(zip(self.input_names, values, strict=True)))
        output = FemBudgetedSubsteps(*(np.empty_like(position) for _ in range(3)),
                                     *(np.empty(envs, dtype) for dtype in (np.int64, np.float32, np.float32,
                                                                           bool, bool, bool)))
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for result, tile in zip(output, (launch or self.simulate_batch)(*args), strict=True):
                chunk = result[batch * width:(batch + 1) * width]
                chunk[:] = tile.reshape(width, *result.shape[1:])[:len(chunk)]
        return output


def build(reference, tets, max_substeps, G=1):
    if isinstance(max_substeps, bool) or not isinstance(max_substeps, (int, np.integer)) or max_substeps < 0:
        raise ValueError('expected a nonnegative integer substep budget')
    volume, values = _reference(reference, tets)
    nodes, rows = len(reference), max(1, len(tets))
    inverse = values[:, :9]
    base = -(inverse[:, :3] + inverse[:, 3:6] + inverse[:, 6:])
    gradients = np.concatenate((base, inverse, -volume[:, None]), axis=1)
    if not len(tets):
        gradients = np.zeros((1, 13), np.float32)
    connectivity = tets if len(tets) else np.zeros((1, 4), np.int32)
    cx = Context(G)
    inputs = (cx.temp(nodes, 3), cx.temp(nodes, 3), cx.temp(rows, 1), cx.temp(nodes, 3),
              cx.temp(rows, 1, nl.int32), cx.temp(nodes, 1, nl.int32), cx.temp(1, 1),
              *(cx.temp(rows, 1) for _ in range(4)), cx.temp(1, 1))
    geometry, vertices = cx.temp(rows, 13), cx.temp(4 * rows, 3)
    constants = np.broadcast_to(gradients, cx.shapes[geometry.slot]).copy()
    coordinates = np.broadcast_to(reference[connectivity.T.ravel()], cx.shapes[vertices.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, connectivity, max_substeps, *inputs, geometry, vertices))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 2 + len(outputs)

    @nki.jit
    def kernel(position, velocity, density, acceleration, valid, fixed, dt, lame_lambda, lame_mu, bulk, shear, safety):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, velocity, density, acceleration, valid, fixed, dt,
                                        lame_lambda, lame_mu, bulk, shear, safety,
                                        _conv.shared_constant(constants), _conv.shared_constant(coordinates))):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            dest = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[slot])
            results.append(dest)
        return tuple(results)

    types = (np.float32,) * 4 + (np.int32,) * 2 + (np.float32,) * 6
    names = (*BINDING.reads, 'lame_lambda', 'lame_mu', 'bulk', 'shear', 'safety')
    return BudgetKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types, names, elements=len(tets))


def fem_budgeted_substeps(reference, tets, position, velocity, lame_lambda, lame_mu, bulk, shear, density,
                          acceleration, valid, fixed, dt, max_substeps, safety=1., *, G=1):
    return build(reference, tets, max_substeps, G).run(position, velocity, lame_lambda, lame_mu, bulk, shear,
                                                       density, acceleration, valid, fixed, dt, safety)
