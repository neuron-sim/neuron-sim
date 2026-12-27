# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched hull pairs; batched support features and clipping; batched support.
"""Native incident polygon for an already penetrating, zero-margin face/face pair."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.contact.convex_ccd import convex_face_four as _convex_face_four, convex_face_pair as _convex_face_pair
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere.kernel import _frame
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.static import tables
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="split_incident_face",
    summary="Native incident polygon for an already penetrating, zero-margin face/face pair.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_split_incident_face', ('vertex', 'normal', 'origin', 'basis', 'support', 'reference', 'axis'),
                  ('subject', 'arity', 'contour', 'count', 'valid', 'distance', 'midpoint', 'frame'))
execute_ops = _convex_face_pair.execute_ops


def emit(cx, faces, counts, vertex, normal, origin, basis, support, axis):
    """Return world vertices, arity and outward normal. Support is the three live EPA vertex IDs (repeats OK).

    All indices use the incident hull's vertex numbering. The reference outward normal is in world axes.
    If no incident native face passes alignedFaces, return zero arity. Inputs are borrowed, outputs owned.
    """
    work = _convex._Work(cx)
    points = work.op('add', work.own(_convex_face_pair._rotate(cx, vertex, basis)), origin)
    normals = work.own(_convex_face_pair._rotate(cx, normal, basis))
    scores = work.dot(normals, axis)
    best = work.op('fill', scores.cols(0), -.996)
    polygon = work.temp(3, faces.shape[1])
    arity = work.temp(1, 1)
    outward = work.temp(3, 1)
    for field in (polygon, arity, outward):
        cx.issue('fill', field, field, 0.)
    for index, (face, count) in enumerate(zip(faces, counts, strict=True)):
        hits = work.op('fill', support, 0.)
        for corner in face[:count]:
            matches = work.op('lt', work.op('abs', work.op('offset', support, -float(corner))), .5)
            cx.issue('add', hits, hits, matches)
        eligible = work.temp(1, 1)
        cx.issue('min_cols', eligible, hits)
        score = scores.cols(index)
        take = work.op('mul', work.op('ge', eligible, 1.), work.op('greater', best, score))
        cx.issue('copy_if', best, score, take)
        cx.issue('copy_if', arity, work.op('fill', take, float(count)), take)
        mask = work.expand(take, outward.shape)
        cx.issue('copy_if', outward, normals.cols(index), mask)
        for column, corner in enumerate(face):
            cx.issue('copy_if', polygon.cols(column), points.cols(int(corner)), mask)
        work.keep(points, normals, scores, best, polygon, arity, outward)
    work.keep(polygon, arity, outward)
    return polygon, arity, outward


def build(m, G=1):
    """Fused probe: the caller supplies a compact world reference polygon (full reference width)."""
    ((_, _, _, _, hull, ref, incident, _),) = tables(m)
    cx = _conv.Context(G)
    specs = ((3, len(hull.vert)), (3, len(incident.face)), (3, 1), (1, 9), (1, 3), (3, ref.face.shape[1]), (3, 1))
    fields = [cx.temp(*shape) for shape in specs]
    reference, axis = fields[-2:]
    subject, arity, outward = emit(cx, incident.face, incident.count, *fields[:-2], axis)
    work = _convex._Work(cx)
    polygon, count = subject, arity
    for side in range(reference.shape[1]):
        polygon, count = map(work.own, _convex_face_pair._clip_side(
            cx, polygon, count, reference.cols(side), reference.cols((side + 1) % reference.shape[1]), axis))
        work.keep(polygon, count)
    height = work.dot(work.op('sub', polygon, reference.cols(0)), axis)
    direction = work.op('neg', outward)
    distance = work.op('mul', height, work.op('abs', work.dot(axis, direction)))
    projected = work.op('sub', polygon, work.op('mul', height, axis))
    midpoint = work.op('add', projected, work.op('mul', work.op('scale', distance, .5), direction))
    width = polygon.shape[1]
    mask = work.temp(1, width, nl.int32)
    cx.issue('mul', mask, work.op('greater', count, work.ramp(width)), work.op('lt', distance, 0.))
    axis_row, frame_row, frame = work.temp(1, 3), work.temp(1, 9), work.temp(9, width)
    for row in range(3):
        cx.issue('copy', axis_row.cols(row), direction.rows(row, 1))
    _frame(cx, axis_row, frame_row)
    for row in range(9):
        cx.issue('copy', frame.rows(row, 1), work.expand(frame_row.cols(row), (1, width)))
    work.keep(polygon, count, mask, distance, midpoint, frame)
    records = _convex_face_four.emit(cx, polygon, mask, distance, midpoint, frame)
    ports = tuple(tile.slot for tile in (subject, arity, polygon, count, *records))
    slotspec = tuple(zip(cx.shapes, cx.dtypes, strict=True))
    ops = tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + len(ports)

    @nki.jit
    def probe(vertex, normal, origin, basis, support, reference, axis):
        slots = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in slotspec]
        for index, value in enumerate((vertex, normal, origin, basis, support, reference, axis)):
            nisa.dma_copy(dst=slots[index], src=value)
        execute_ops(slots, ops)
        result = []
        for port in ports:
            value = nl.ndarray(*slotspec[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[port])
            result.append(value)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        probe, tuple(cx.shapes[:len(fields)]))
