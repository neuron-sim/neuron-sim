"""Fused float32 PBD step with a static Jacobi projection schedule, each pair scaled by its ends' pair count."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core import pbd_correction_gather
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_distance import kernel as pbd_distance
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_distance_step',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                   'rest_length', 'constraint_valid'), ('predicted_position', 'position', 'velocity'))


def _project(cx, particles, pairs, iterations, weights):
    fields = cx.fields
    edges = len(pairs)
    ones = cx.binary('fill', weights, 1.)
    valid = cx.select(fields['valid'], ones, 0.)
    cx.release(ones)
    left, right = (conv.gather_static(cx, valid, indices) for indices in pairs.T)
    cx.release(valid)
    cx.issue('mul', left, left, right)
    cx.release(right)
    active = cx.select(fields['constraint_valid'], left, 0.)
    cx.release(left)
    first, second = cx.temp(edges, 3), cx.temp(edges, 3)
    solvable = cx.temp(edges, 1, nl.int32)
    total, count = cx.temp(particles, 3), cx.temp(particles, 1, nl.int32)
    zero = cx.binary('fill', weights, 0.)
    movable = cx.binary('greater', weights, zero)
    cx.release(zero)
    ones = cx.temp(edges, 1)
    cx.issue('fill', ones, ones, 1.)
    position = fields['position']
    for _ in range(iterations):
        cx.fields = dict(xpos=position, invmass=weights, rest_length=fields['rest_length'], valid=active,
                         move_first=first, move_second=second, solvable=solvable)
        pbd_distance.emit(cx, pairs, ())
        # The gather's count: solvable pairs at each movable end. Each pair's correction is scaled by the
        # reciprocal of the larger count of its ends, as the reference's pbd_row_scale.
        solved = cx.select(solvable, ones, 0.)
        hits = cx.binary('fill', weights, 0.)
        emit_count(cx, hits, solved, pairs)
        cx.release(solved)
        cx.issue('mul', hits, hits, movable)
        share = emit_row_scale(cx, hits, pairs)
        cx.release(hits)
        for move in (first, second):
            for axis in range(3):
                cx.issue('mul', move.cols(axis), move.cols(axis), share)
        cx.release(share)
        cx.fields = dict(invmass=weights, first=first, second=second, solvable=solvable, total=total, count=count)
        pbd_correction_gather.emit(cx, (particles, pairs), ())
        cx.issue('add', position, position, total)
    cx.fields = fields
    for tile in (active, first, second, solvable, total, count, movable, ones):
        cx.release(tile)


def emit(cx, model, constants):
    particles, pairs, iterations = model
    fields = cx.fields
    weights = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', weights, 0.)
    unit = cx.binary('greater', weights, zero)
    cx.release(zero)
    gravity = cx.temp(1, 3)
    cx.issue('fill', gravity, gravity, 0.)
    original, speed = cx.temp(particles, 3), cx.temp(particles, 3)
    dynamic, fixed = cx.temp(particles, 1, nl.int32), cx.temp(particles, 1, nl.int32)
    cx.fields = dict(fields, inv_mass=unit, gravity=gravity, force=fields['acceleration'], original_position=original,
                     predicted_velocity=speed, dynamic=dynamic, fixed=fixed)
    pbd_predict.emit(cx, particles, ())
    cx.fields = fields
    for tile in (unit, gravity, speed, fixed):
        cx.release(tile)
    cx.issue('copy', fields['position'], fields['predicted_position'])
    if iterations and len(pairs):
        _project(cx, particles, pairs, iterations, weights)
    cx.release(weights)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    cx.issue('sub', original, fields['position'], original)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), original.cols(axis), dynamic)
    cx.release(dynamic)
    cx.release(original)
    step = cx.binary('fill', velocity, 1.)
    cx.issue('mul_rows', step, step, fields['timestep'])
    recovered = emit_div(cx, velocity, step, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.issue('copy', velocity, recovered)
    cx.release(recovered)
    cx.release(step)


def build(m, G=1):
    """Build for (particle count, integer endpoint pairs, fixed iteration count)."""
    particles, endpoints, iterations = m
    pairs = np.asarray(endpoints)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if any(not 0 <= index < particles for index in pairs.flat):
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    cx = conv.Context(G)
    reads = BINDING.reads if len(pairs) and iterations else BINDING.reads[:6]
    for name in reads:
        rows = len(pairs) if name in ('rest_length', 'constraint_valid') else particles
        width = 3 if name in ('timestep', 'position', 'velocity', 'acceleration') else 1
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, width, dtype)
    cx.fields['predicted_position'] = cx.temp(particles, 3)
    emit(cx, (particles, pairs, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def step_kernel(timestep, position, velocity, acceleration, inv_mass, valid,
                    rest_length=None, constraint_valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, inv_mass, valid, rest_length, constraint_valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm) for slot in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       step_kernel, shapes[:inputs], dtypes[:inputs], input_names=reads)
