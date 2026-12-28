"""One resident PBD step with ordered distance, volume and bending sweeps, each row scaled by its nodes' row count."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_angle_step import kernel as pbd_angle_step
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_distance import kernel as pbd_distance
from neuron_sim.pbd.core.pbd_volume import kernel as pbd_volume
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

_FAMILIES = (('rest_length', 'distance_valid'), ('rest_volume', 'strength', 'volume_valid'),
             ('rest_cosine', 'angle_valid'))
BINDING = Binding('pbd_mixed_step',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                   *_FAMILIES[0], *_FAMILIES[1], *_FAMILIES[2]),
                  ('predicted_position', 'position', 'velocity'))


def _active(cx, present, nodes, enabled):
    mask = conv.gather_static(cx, present, nodes[:, 0])
    for indices in nodes.T[1:]:
        other = conv.gather_static(cx, present, indices)
        cx.issue('mul', mask, mask, other)
        cx.release(other)
    active = cx.select(enabled, mask, 0.)
    cx.release(mask)
    return active


def _project(cx, family, nodes, mass, mask, dynamic):
    fields = cx.fields
    position = fields['position']
    count, width = nodes.shape
    moves = [cx.temp(count, 3) for _ in range(width)]
    solvable = cx.temp(count, 1, nl.int32)
    cx.fields = dict(fields, xpos=position, invmass=mass, valid=mask, solvable=solvable)
    cx.fields.update(zip(family.BINDING.writes[:width], moves, strict=True))
    if family is pbd_volume:
        cx.fields['volume'] = cx.temp(count, 1)
    family.emit(cx, nodes, ())
    if family is pbd_volume:
        cx.release(cx.fields['volume'])
    # An unsolvable row's move is gradient * 0, NaN next to a NaN node: zero it before the scatter.
    for move in moves:
        for axis in range(3):
            column = move.cols(axis)
            gated = cx.select(solvable, column, 0.)
            cx.issue('copy', column, gated)
            cx.release(gated)
    cx.fields = fields
    # Each row's correction is scaled by the reciprocal of the largest solved-row count among its nodes (the
    # reference's per-family count).
    ones = cx.temp(count, 1)
    cx.issue('fill', ones, ones, 1.)
    solved = cx.select(solvable, ones, 0.)
    cx.release(ones)
    cx.release(solvable)
    hits = cx.binary('fill', mass, 0.)
    emit_count(cx, hits, solved, nodes)
    cx.release(solved)
    if family is pbd_distance:
        # pbd_gather_corrections counts only the movable ends of a pair.
        cx.issue('mul', hits, hits, dynamic)
    share = emit_row_scale(cx, hits, nodes)
    cx.release(hits)
    for move in moves:
        for axis in range(3):
            cx.issue('mul', move.cols(axis), move.cols(axis), share)
    cx.release(share)
    total = cx.binary('fill', position, 0.)
    for slot, endpoints in enumerate(nodes):
        for node, move in zip(endpoints, moves, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, move.rows(slot, 1))
    for move in moves:
        cx.release(move)
    # Only dynamic nodes are written: a fixed node's move is gradient * 0, NaN next to a NaN node.
    cx.issue('add', total, position, total)
    for axis in range(3):
        cx.issue('copy_if', position.cols(axis), total.cols(axis), dynamic)
    cx.release(total)


def _sweep(cx, topology, iterations, mass, dynamic):
    ones = cx.binary('fill', mass, 1.)
    present = cx.select(cx.fields['valid'], ones, 0.)
    cx.release(ones)
    masks = [_active(cx, present, nodes, cx.fields[names[-1]]) if len(nodes) else None
             for nodes, names in zip(topology, _FAMILIES, strict=True)]
    cx.release(present)
    pairs, cells, bends = topology
    weights = [conv.gather_static(cx, mass, indices) for indices in bends.T] if len(bends) else []
    for _ in range(iterations):
        if len(pairs):
            _project(cx, pbd_distance, pairs, mass, masks[0], dynamic)
        if len(cells):
            _project(cx, pbd_volume, cells, mass, masks[1], dynamic)
        if len(bends):
            pbd_angle_step._project(cx, cx.fields['position'], bends, dynamic, weights, masks[2])
    for tile in masks + weights:
        if tile is not None:
            cx.release(tile)


def emit(cx, model, constants):
    _, pairs, cells, bends, iterations = model
    fields = cx.fields
    predicted, position, velocity = (fields[name] for name in BINDING.writes)
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    original = cx.binary('copy', position)
    step = fields['timestep']
    cx.issue('mul_rows', predicted, fields['acceleration'], step)
    cx.issue('add', velocity, velocity, predicted)
    cx.issue('mul_rows', velocity, velocity, step)
    cx.issue('add', velocity, position, velocity)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), position.cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), velocity.cols(axis), dynamic)
    cx.issue('copy', position, predicted)
    if iterations and (len(pairs) or len(cells) or len(bends)):
        _sweep(cx, (pairs, cells, bends), iterations, mass, dynamic)
    cx.release(mass)
    cx.issue('sub', original, position, original)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), original.cols(axis), dynamic)
    cx.release(dynamic)
    cx.issue('fill', original, original, 1.)
    cx.issue('mul_rows', original, original, step)
    recovered = emit_div(cx, velocity, original, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.issue('copy', velocity, recovered)
    cx.release(recovered)
    cx.release(original)


def build(m, G=1):
    """Specialize (particle count, pairs, tetrahedra, angle triples, iterations)."""
    particles, pairs, cells, bends, iterations = m
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    topology = tuple(np.asarray(nodes) for nodes in (pairs, cells, bends))
    cx = conv.Context(G)
    for name in BINDING.reads[:6]:
        width = 1 if name in ('inv_mass', 'valid') else 3
        cx.fields[name] = cx.temp(1 if name == 'timestep' else particles, width,
                                  nl.int32 if name == 'valid' else nl.float32)
    for nodes, width, names in zip(topology, (2, 4, 3), _FAMILIES, strict=True):
        if nodes.ndim != 2 or nodes.shape[1] != width or nodes.dtype.kind not in 'iu':
            raise ValueError(f'expected integer endpoints of width {width}')
        if any(not 0 <= index < particles for index in nodes.flat):
            raise ValueError('particle index out of range')
        if iterations and len(nodes):
            for name in names:
                cx.fields[name] = cx.temp(len(nodes), 1, nl.int32 if name.endswith('_valid') else nl.float32)
    reads = tuple(cx.fields)
    cx.fields['predicted_position'] = cx.temp(particles, 3)
    emit(cx, (particles, *topology, iterations), ())
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def mixed_kernel(timestep, position, velocity, acceleration, inv_mass, valid,
                     arg6=None, arg7=None, arg8=None, arg9=None, arg10=None, arg11=None, arg12=None):
        args = (timestep, position, velocity, acceleration, inv_mass, valid,
                arg6, arg7, arg8, arg9, arg10, arg11, arg12)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm) for slot in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       mixed_kernel, shapes[:inputs], dtypes[:inputs], input_names=reads)
