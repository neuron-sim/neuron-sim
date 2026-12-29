"""Standalone NKI thermal Maxwell membrane with static material triangles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _join, _products, _release
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.core.surface_tangent_green_strain import emit as emit_green
from neuron_sim.types import Binding


class ClothThermalRelaxation(NamedTuple):
    face_temperature: np.ndarray
    strain: np.ndarray
    relaxation_time: np.ndarray
    history: np.ndarray
    branch_stress: np.ndarray
    stress: np.ndarray
    branch_energy: np.ndarray
    dissipation: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_thermal_relaxation', (
    'position', 'temperature', 'reference_temperature', 'stiffness', 'branch_stiffness',
    'reference_time', 'shift_rate', 'dt', 'history', 'active'), ClothThermalRelaxation._fields)


def _reference(reference, faces, vertices):
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if (faces < 0).any() or (faces >= vertices).any():
        raise IndexError('face vertex out of bounds')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 material coordinates')
    if reference.shape == (vertices, 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or corner')
    return reference.reshape(len(faces), 6)


def _material(cx, reference):
    rows = reference.shape[0]
    material = cx.temp(rows, 6)
    edges = []
    for start in (2, 4):
        edge = cx.temp(rows, 3)
        cx.issue('sub', edge.cols(0, 2), reference.cols(start, 2), reference.cols(0, 2))
        cx.issue('fill', edge.cols(2), edge.cols(2), 0.)
        edges.append(edge)
    first, second = edges
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    scale, length = _norm(cx, first), _norm(cx, second)
    cx.issue('mul', scale, scale, length)
    cx.issue('scale', scale, scale, float(np.finfo(np.float32).eps))
    magnitude, usable = material.cols(4), material.cols(5)
    cx.issue('abs', magnitude, det)
    cx.issue('greater', usable, magnitude, scale)
    cx.issue('scale', magnitude, magnitude, .5)
    _release(cx, scale, length)
    inverse = emit_recip_or(cx, det, usable, 0., seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)
    for col, value in enumerate((second.cols(1), second.cols(0), first.cols(1), first.cols(0))):
        cx.issue('mul', material.cols(col), value, inverse)
    cx.issue('neg', material.cols(1, 2), material.cols(1, 2))
    _release(cx, det, inverse, first, second)
    return material


def _repeat(cx, source, count):
    rows, width = source.shape
    result = cx.temp(rows, width * count)
    for index in range(count):
        cx.issue('copy', result.cols(width * index, width), source)
    return result


def _geometry(cx, faces, material, position, temperature, valid):
    corners = [gather_static(cx, position, indices) for indices in faces.T]
    temps = [gather_static(cx, temperature, indices) for indices in faces.T]
    cx.issue('add', temps[0], temps[0], temps[1])
    cx.issue('add', temps[0], temps[0], temps[2])
    cx.issue('scale', temps[0], temps[0], 1 / 3)
    mean = cx.select(valid, temps[0], 0.)
    _release(cx, *temps)
    for end in corners[1:]:
        cx.issue('sub', end, end, corners[0])
    gradient = cx.temp(len(faces), 6)
    cx.issue('fill', gradient, gradient, 0.)
    value = cx.temp(len(faces), 1)
    for axis in range(3):
        for mode in range(2):
            _products(cx, value, ((corners[edge + 1].cols(axis), material.cols(2 * edge + mode))
                                  for edge in range(2)))
            cx.issue('copy_if', gradient.cols(2 * axis + mode), value, valid)
    _release(cx, value, *corners)
    green = emit_green(cx, gradient, valid)
    strain = _join(cx, green.cols(0), green.cols(3), green.cols(1))
    cx.issue('scale', strain.cols(2), strain.cols(2), 2.)
    cx.release(green)
    return mean, gradient, strain


def _relax(cx, strain, mean, valid, area, reference_temperature, stiffness, branch_stiffness,
           reference_time, shift_rate, dt, history):
    width = history.shape[1]
    branches = width // 3
    mask = _repeat(cx, valid, width)
    delta = cx.binary('sub', reference_temperature, mean)
    exponent = _repeat(cx, delta, width)
    cx.release(delta)
    cx.issue('mul', exponent, exponent, shift_rate)
    safe = cx.select(mask, exponent, 0.)
    cx.release(exponent)
    shifted = emit_exp(cx, safe)
    cx.release(safe)
    cx.issue('mul', shifted, shifted, reference_time)
    tau = cx.select(mask, shifted, 1.)
    cx.release(shifted)
    inverse = emit_recip(cx, tau)
    times = cx.select(mask, tau, 0.)
    cx.release(tau)
    step = cx.select(valid, dt, 0.)
    elapsed = _repeat(cx, step, width)
    cx.release(step)
    cx.issue('mul', elapsed, elapsed, inverse)
    cx.release(inverse)
    cx.issue('neg', elapsed, elapsed)
    decay = emit_exp(cx, elapsed)
    fraction = cx.binary('offset', decay, -1.)
    small = cx.binary('ge', elapsed, -.0625)
    series = cx.select(small, elapsed, 0.)
    poly = cx.binary('scale', series, 1 / 120)
    for coefficient in (1 / 24, 1 / 6, .5, 1.):
        cx.issue('offset', poly, poly, coefficient)
        cx.issue('mul', poly, poly, series)
    cx.issue('copy_if', fraction, poly, small)
    _release(cx, elapsed, small, series, poly)
    gap = _repeat(cx, strain, branches)
    old = cx.select(mask, history, 0.)
    cx.issue('sub', gap, gap, old)
    change = cx.binary('mul', gap, fraction)
    cx.issue('sub', old, old, change)
    updated = cx.select(mask, old, history)
    _release(cx, old, change)
    elastic = cx.binary('mul', gap, decay)
    modulus = cx.select(mask, branch_stiffness, 0.)
    cx.release(mask)
    branch = cx.binary('mul', modulus, elastic)
    base_mask = _repeat(cx, valid, 3)
    stress = cx.select(base_mask, stiffness, 0.)
    cx.release(base_mask)
    cx.issue('mul', stress, stress, strain)
    for index in range(branches):
        cx.issue('add', stress, stress, branch.cols(3 * index, 3))
    half_area = _repeat(cx, area, width)
    cx.issue('scale', half_area, half_area, .5)
    energy = cx.binary('mul', half_area, branch)
    cx.issue('mul', energy, energy, elastic)
    cx.issue('mul', modulus, modulus, half_area)
    cx.issue('mul', gap, gap, gap)
    cx.issue('mul', modulus, modulus, gap)
    cx.issue('offset', decay, decay, 1.)
    cx.issue('neg', fraction, fraction)
    cx.issue('mul', fraction, fraction, decay)
    loss = cx.binary('mul', modulus, fraction)
    _release(cx, modulus, elastic, gap, half_area, fraction, decay)
    return times, updated, branch, stress, energy, loss


def _forces(cx, faces, vertices, material, gradient, stress):
    force = cx.temp(len(faces), 9)
    piola = cx.temp(len(faces), 2)
    for axis in range(3):
        for mode, columns in enumerate(((0, 2), (2, 1))):
            _products(cx, piola.cols(mode), ((gradient.cols(2 * axis + index), stress.cols(col))
                                              for index, col in enumerate(columns)))
        for edge in range(2):
            end = force.cols(3 * (edge + 1) + axis)
            _products(cx, end, ((material.cols(2 * edge + mode), piola.cols(mode)) for mode in range(2)))
            cx.issue('mul', end, end, material.cols(4))
    cx.release(piola)
    cx.issue('add', force.cols(0, 3), force.cols(3, 3), force.cols(6, 3))
    cx.issue('neg', force.cols(3, 6), force.cols(3, 6))
    nodes = cx.temp(vertices, 3)
    cx.issue('fill', nodes, nodes, 0.)
    for row, indices in enumerate(faces):
        for corner, vertex in enumerate(indices):
            scatter_add_static(cx, nodes, (vertex,), force.rows(row, 1).cols(3 * corner, 3))
    return force, nodes


def emit(cx, faces, reference, position, temperature, reference_temperature, stiffness, branch_stiffness,
         reference_time, shift_rate, dt, history, active):
    material = _material(cx, reference)
    valid = cx.binary('mul', active, material.cols(5))
    mean, gradient, strain = _geometry(cx, faces, material, position, temperature, valid)
    state = _relax(cx, strain, mean, valid, material.cols(4), reference_temperature, stiffness,
                   branch_stiffness, reference_time, shift_rate, dt, history)
    force, nodes = _forces(cx, faces, position.shape[0], material, gradient, state[3])
    _release(cx, gradient, material)
    return mean, strain, *state, force, nodes, valid


def build(reference, faces, vertices, branches, G=1):
    coordinates = _reference(reference, faces, vertices)
    cx = Context(G)
    count = len(faces)
    scalar, vector, modes = (count, 1), (count, 3), (count, branches * 3)
    sizes = ((vertices, 3), (vertices, 1), scalar, vector, modes, modes, modes, scalar, modes, scalar)
    inputs = [cx.temp(*size) for size in sizes]
    constants = cx.temp(count, 6)
    values = np.broadcast_to(coordinates, cx.shapes[constants.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, faces, constants, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(position, temperature, reference_temperature, stiffness, branch_stiffness,
               reference_time, shift_rate, dt, history, active):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((position, temperature, reference_temperature, stiffness, branch_stiffness,
                                       reference_time, shift_rate, dt, history, active)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[10], src=_conv.shared_constant(values))
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def cloth_thermal_relaxation(reference, position, faces, temperature, reference_temperature, stiffness,
                             branch_stiffness, reference_time, shift_rate, dt, history=0, active=True, *, G=1):
    """Simulate one step; pass the returned history to the next call."""
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected positions (env, vertex, 3) and temperatures (env, vertex)')
    if position.dtype != np.float32 or temperature.dtype != np.float32:
        raise TypeError('expected float32 positions and temperatures')
    nenv, vertices = temperature.shape
    scalar = (nenv, len(faces))
    vector = (*scalar, 3)
    branch_stiffness = np.asarray(branch_stiffness, np.float32)
    if branch_stiffness.ndim < 2 or branch_stiffness.shape[-1] != 3:
        raise ValueError('expected branch stiffness ending in (branch, 3)')
    modes = (*scalar, *branch_stiffness.shape[-2:])
    active = np.broadcast_to(active, scalar)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    data = SimpleNamespace(nenv=nenv, position=position, temperature=temperature, active=active)
    fields = (reference_temperature, stiffness, branch_stiffness, reference_time, shift_rate, dt, history)
    for name, value, shape in zip(BINDING.reads[2:-1], fields, (scalar, vector, modes, modes, modes, scalar, modes),
                                  strict=True):
        setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), shape))
    shapes = (scalar, vector, modes, modes, modes, vector, modes, modes, (*vector, 3), position.shape, scalar)
    result = ClothThermalRelaxation(*(np.empty(shape, np.float32) for shape in shapes[:-1]), np.empty(scalar, bool))
    if not nenv or not len(faces):
        _reference(reference, faces, vertices)
        result.node_force.fill(0)
        return result
    if not modes[2]:
        for name in ('branch_stiffness', 'reference_time', 'shift_rate', 'history'):
            setattr(data, name, np.broadcast_to(float(name == 'reference_time'), (*scalar, 1, 3)))
    program = build(reference, faces, vertices, max(1, modes[2]), G)
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for target, output in zip(result, program.simulate_batch(*args), strict=True):
            if not target.size:
                continue
            chunk = target[start:start + 128 * G]
            chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return result
