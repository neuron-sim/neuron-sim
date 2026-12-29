"""Fused wet membrane and distributed two-sided seam integration."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _join, _products, _release
from neuron_sim.cloth.thermal.cloth_hygrostrain.kernel import _masked
from neuron_sim.cloth.thermal.cloth_hygrostrain.kernel import emit as emit_wet
from neuron_sim.cloth.thermal.cloth_thermal_relaxation.kernel import _reference, _repeat
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.coupling.deformable.wet_cloth_cable.static import BINDING

WetClothCable = namedtuple('WetClothCable', BINDING.writes)
_GAUSS = (0.21132487058639526, 0.7886751294136047)


def _side(cx, nodes, position, velocity, interval, valid):
    ends = [gather_static(cx, position, indices) for indices in nodes.T]
    delta = cx.binary('sub', ends[1], ends[0])
    size = _norm(cx, delta)
    cx.release(delta)
    span = cx.binary('sub', interval.cols(1), interval.cols(0))
    magnitude = cx.binary('abs', span)
    cx.issue('mul', size, size, magnitude)
    cx.issue('fill', magnitude, magnitude, 0.)
    cx.issue('greater', magnitude, size, magnitude)
    cx.issue('mul', valid, valid, magnitude)
    cx.release(magnitude)
    weights = []
    for sample in _GAUSS:
        coord = cx.binary('scale', span, sample)
        cx.issue('add', coord, interval.cols(0), coord)
        weights.append(_repeat(cx, coord, 3))
        cx.release(coord)
    right = _join(cx, *weights)
    _release(cx, span, *weights)
    left = cx.binary('fill', right, 1.)
    cx.issue('sub', left, left, right)
    basis = left, right

    def interpolate(values):
        result = cx.temp(len(nodes), 6)
        for offset in (0, 3):
            _products(cx, result.cols(offset, 3), ((weight.cols(offset, 3), value)
                                                   for weight, value in zip(basis, values, strict=True)))
        _release(cx, *values)
        return result

    point = interpolate(ends)
    speed = interpolate([gather_static(cx, velocity, indices) for indices in nodes.T])
    return size, point, speed, basis


def _assemble(cx, count, nodes, basis, load):
    total = cx.temp(count, 3)
    cx.issue('fill', total, total, 0.)
    terms = []
    for weight in basis:
        term = cx.temp(len(nodes), 3)
        _products(cx, term, ((weight.cols(offset, 3), load.cols(offset, 3)) for offset in (0, 3)))
        terms.append(term)
    for link, pair in enumerate(nodes):
        for node, term in zip(pair, terms, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, term.rows(link, 1))
    _release(cx, *terms, *basis)
    return total


def emit(cx, faces, bindings, dry, edge, cloth_position, cloth_velocity, cable_position, cable_velocity,
         moisture, alpha_warp, alpha_weft, warp, weft, shear, cloth_interval, cable_interval,
         stiffness, damping, enabled, active):
    fixed = cx.temp(cloth_position.shape[0], 1)
    cx.issue('fill', fixed, fixed, 0.)
    stretch, metric, strain, stress, energy, force, internal, reaction, face_valid = emit_wet(
        cx, faces, dry, cloth_position, moisture, alpha_warp, alpha_weft, warp, weft, shear, fixed, enabled)
    _release(cx, fixed, strain, stress, energy, force, reaction)
    face = bindings[:, 0]
    vertices = faces[face[:, None], bindings[:, 1:3]]
    nodes = bindings[:, 3:]
    valid = gather_static(cx, face_valid, face)
    cx.issue('mul', valid, valid, active)
    scale = gather_static(cx, stretch, face)
    cx.release(stretch)
    wet_edge = cx.temp(len(face), 3)
    cx.issue('mul', wet_edge.cols(0, 2), edge, scale)
    cx.issue('fill', wet_edge.cols(2), wet_edge.cols(2), 0.)
    rest = _norm(cx, wet_edge)
    _release(cx, scale, wet_edge)
    cloth_size, cloth, cloth_speed, cloth_basis = _side(
        cx, vertices, cloth_position, cloth_velocity, cloth_interval, valid)
    cable_size, cable, cable_speed, cable_basis = _side(
        cx, nodes, cable_position, cable_velocity, cable_interval, valid)
    length = cx.binary('add', cloth_size, cable_size)
    cx.issue('scale', length, length, .5)
    gap = cx.binary('sub', cable, cloth)
    relative = cx.binary('sub', cable_speed, cloth_speed)
    _release(cx, cloth_speed, cable_speed)
    spring, drag = _repeat(cx, stiffness, 6), _repeat(cx, damping, 6)
    load = cx.temp(len(face), 6)
    _products(cx, load, ((spring, gap), (drag, relative)))
    _release(cx, spring, drag, gap)
    half = _repeat(cx, length, 6)
    cx.issue('scale', half, half, .5)
    cx.issue('mul', load, load, half)
    cx.release(half)

    def clean(field):
        result = _masked(cx, valid, field)
        cx.release(field)
        return result

    load = clean(load)
    opposite = clean(cx.binary('neg', load))
    attachment = _assemble(cx, cloth_position.shape[0], vertices, tuple(map(clean, cloth_basis)), load)
    cable_force = _assemble(cx, cable_position.shape[0], nodes, tuple(map(clean, cable_basis)), opposite)
    total = cx.binary('add', internal, attachment)
    return (metric, face_valid, internal, clean(rest), clean(cloth_size), clean(cable_size), clean(length), valid,
            clean(cloth), clean(cable), clean(relative), load, opposite, attachment, cable_force, total)


def _indices(bindings, face_count, ncable):
    rows = np.asarray(bindings)
    if rows.ndim != 2 or rows.shape[1] != 5 or rows.dtype.kind not in 'iu':
        raise ValueError('expected integer (link, 5) bindings')
    invalid = ((rows < 0) | (rows >= (face_count, 3, 3, ncable, ncable))).any(axis=1)
    safe = rows.copy()
    safe[invalid] = 0
    return safe, invalid


def build(reference, faces, bindings, ncloth, ncable, G=1):
    coordinates = _reference(reference, faces, ncloth)
    rows, _ = _indices(bindings, len(faces), ncable)
    uv = coordinates.reshape(-1, 3, 2)[rows[:, 0, None], rows[:, 1:3]]
    cx = Context(G)
    face, link = (len(faces), 1), (len(rows), 1)
    specs = ([(ncloth, 3)] * 2 + [(ncable, 3)] * 2 + [face] * 6 + [(len(rows), 2)] * 2
             + [link, link, face, link])
    inputs = [cx.temp(*shape) for shape in specs]
    dry, edge = cx.temp(len(faces), 6), cx.temp(len(rows), 2)
    constants = (np.broadcast_to(coordinates, cx.shapes[dry.slot]).copy(),
                 np.broadcast_to(uv[:, 1] - uv[:, 0], cx.shapes[edge.slot]).copy())
    outputs = tuple(tile.slot for tile in emit(cx, faces, rows, dry, edge, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(constants) + len(outputs)

    @nki.jit
    def kernel(cloth_position, cloth_velocity, cable_position, cable_velocity, moisture, alpha_warp, alpha_weft,
               warp, weft, shear, cloth_interval, cable_interval, stiffness, damping, enabled, active):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (cloth_position, cloth_velocity, cable_position, cable_velocity, moisture, alpha_warp, alpha_weft,
                  warp, weft, shear, cloth_interval, cable_interval, stiffness, damping, enabled, active)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        for index, value in enumerate(constants):
            nisa.dma_copy(dst=slots[len(fields) + index], src=_conv.shared_constant(value))
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def wet_cloth_cable(reference, faces, bindings, cloth_position, cloth_velocity, cable_position, cable_velocity,
                    moisture, alpha_warp, alpha_weft, warp, weft, shear, cloth_interval, cable_interval,
                    stiffness, damping, enabled=True, active=True, *, G=1):
    states = cloth_position, cloth_velocity, cable_position, cable_velocity
    if (any(state.ndim != 3 or state.shape[-1] != 3 for state in states)
            or cloth_position.shape != cloth_velocity.shape or cable_position.shape != cable_velocity.shape
            or len(cloth_position) != len(cable_position)):
        raise ValueError('expected matching (env, node, 3) states')
    if any(field.dtype != np.float32 for field in (*states, moisture, reference)):
        raise TypeError('expected float32 states, moisture and reference')
    nenv, ncloth = cloth_position.shape[:2]
    ncable = cable_position.shape[1]
    _reference(reference, faces, ncloth)
    rows, invalid = _indices(bindings, len(faces), ncable)
    face, link = (nenv, len(faces)), (nenv, len(rows))
    if moisture.shape != face:
        raise ValueError('expected moisture (env, face)')
    enabled, active = np.broadcast_to(enabled, face), np.broadcast_to(active, link)
    if enabled.dtype != np.bool_ or active.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if active[:, invalid].any():
        raise IndexError('active binding out of range')

    def broadcast(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    material = [broadcast(value, face) for value in (alpha_warp, alpha_weft, warp, weft, shear)]
    intervals = [broadcast(value, (*link, 2)) for value in (cloth_interval, cable_interval)]
    for interval in intervals:
        ends = interval[active]
        if not ((ends >= 0) & (ends <= 1)).all():
            raise ValueError('interval ends must lie in [0, 1]')
    coefficients = [broadcast(value, link) for value in (stiffness, damping)]
    for coefficient in coefficients:
        values = coefficient[active]
        if not (np.isfinite(values) & (values >= 0)).all():
            raise ValueError('expected finite nonnegative seam coefficients')
    cloth, cable = cloth_position.shape, cable_position.shape
    sizes = [(*face, 2, 2), face, cloth] + [link] * 5 + [(*link, 2, 3)] * 5 + [cloth, cable, cloth]
    result = WetClothCable(*(np.zeros(size, bool if name in ('face_valid', 'valid') else np.float32)
                             for name, size in zip(BINDING.writes, sizes, strict=True)))
    if not nenv or not len(faces):
        return result
    if not len(rows):
        rows = np.zeros((1, 5), np.int32)
        active = np.zeros((nenv, 1), bool)
        intervals = [np.zeros((nenv, 1, 2), np.float32)] * 2
        coefficients = [np.zeros((nenv, 1), np.float32)] * 2
    if not ncable:
        states = cloth_position, cloth_velocity, *(np.zeros((nenv, 1, 3), np.float32) for _ in range(2))
    fields = (*states, moisture, *material, *intervals, *coefficients, enabled, active)
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, fields, strict=True)))
    program = build(reference, faces, rows, ncloth, max(ncable, 1), G)
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for target, output in zip(result, program.simulate_batch(*args), strict=True):
            if target.size:
                chunk = target[start:start + 128 * G]
                chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    for modulus in material[2:]:
        values = modulus[result.face_valid]
        if not (np.isfinite(values) & (values >= 0)).all():
            raise ValueError('expected finite nonnegative stiffness')
    env, link_index = np.nonzero(result.valid)
    selected = rows[link_index]
    for state, indices in ((cloth_velocity, faces[selected[:, 0, None], selected[:, 1:3]]),
                           (cable_position, selected[:, 3:]), (cable_velocity, selected[:, 3:])):
        if not np.isfinite(state[env[:, None], indices]).all():
            raise ValueError('expected finite seam states')
    return result
