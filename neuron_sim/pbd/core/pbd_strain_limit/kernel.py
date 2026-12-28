"""Fused PBD prediction, Jacobi interval projections (each edge scaled by its particles' edge count) and velocity
recovery."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_strain_limit',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                   'rest_length', 'compression', 'stretch', 'constraint_valid'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'active', 'correction'))


def _predict(cx):
    fields = cx.fields
    target = fields['predicted_position']
    zero = cx.binary('fill', fields['inv_mass'], 0.)
    positive = cx.binary('greater', fields['inv_mass'], zero)
    dynamic = cx.select(fields['valid'], positive, 0.)
    cx.release(zero)
    cx.release(positive)
    work = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', work, fields['velocity'], work)
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', work, fields['position'], work)
    cx.issue('fill', target, target, 0.)
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), fields['position'].cols(axis), fields['valid'])
        cx.issue('copy_if', target.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    cx.release(dynamic)
    cx.issue('copy', fields['projected_position'], target)


def _parameters(cx, pairs):
    fields = cx.fields
    enabled = cx.binary('copy', fields['constraint_valid'])
    weights = []
    for indices in pairs.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', enabled, enabled, valid)
        cx.release(valid)
        weights.append(conv.gather_static(cx, fields['inv_mass'], indices))
    total = cx.binary('add', *weights)
    zero = cx.binary('fill', total, 0.)
    movable = cx.binary('greater', total, zero)
    cx.issue('mul', enabled, enabled, movable)
    divisor = cx.select(enabled, total, 1.)
    for tile in (zero, movable, total):
        cx.release(tile)
    shares = []
    for weight in weights:
        safe = cx.select(enabled, weight, 0.)
        shares.append(emit_div(cx, safe, divisor))
        cx.release(safe)
        cx.release(weight)
    cx.release(divisor)
    cx.issue('neg', shares[1], shares[1])
    bounds = []
    for op, name in (('sub', 'compression'), ('add', 'stretch')):
        bound = cx.binary('fill', enabled, 1.)
        cx.issue(op, bound, bound, fields[name])
        cx.issue('mul', bound, bound, fields['rest_length'])
        bounds.append(bound)
    return enabled, shares, bounds


def _project(cx, pairs, enabled, shares, bounds, active, correction):
    position = cx.fields['projected_position']
    start, delta = [conv.gather_static(cx, position, indices) for indices in pairs.T]
    cx.issue('sub', delta, delta, start)
    cx.release(start)
    length = _normalize(cx, delta)
    error = cx.binary('fill', length, 0.)
    separated = cx.binary('greater', length, error)
    cx.issue('mul', separated, separated, enabled)
    for side, bound in enumerate(bounds):
        violation = cx.binary('greater', bound, length) if side == 0 else cx.binary('greater', length, bound)
        cx.issue('mul', violation, violation, separated)
        cx.issue('copy', active.cols(side), violation)
        residual = cx.binary('sub', length, bound)
        cx.issue('copy_if', error, residual, violation)
        cx.release(residual)
        cx.release(violation)
    cx.release(length)
    moves = [cx.temp(*delta.shape) for share in shares]
    for axis in range(3):
        column = delta.cols(axis)
        cx.issue('mul', column, column, error)
        for move, share in zip(moves, shares, strict=True):
            cx.issue('mul', move.cols(axis), column, share)
    cx.release(error)
    cx.release(delta)
    # Each edge's correction is scaled by the reciprocal of the largest count of enabled edges with a response,
    # binding or not, at either particle: a plain sum over-shoots by up to a particle's edge count.
    count = cx.binary('fill', cx.fields['inv_mass'], 0.)
    emit_count(cx, count, separated, pairs)
    cx.release(separated)
    scale = emit_row_scale(cx, count, pairs)
    cx.release(count)
    for move in moves:
        for axis in range(3):
            cx.issue('mul', move.cols(axis), move.cols(axis), scale)
    cx.release(scale)
    cx.issue('fill', correction, correction, 0.)
    for edge, pair in enumerate(pairs):
        for particle, move in zip(pair, moves, strict=True):
            dest = correction.rows(int(particle), 1)
            cx.issue('add', dest, dest, move.rows(edge, 1))
    for move in moves:
        cx.release(move)
    updated = cx.binary('add', position, correction)
    changed = cx.binary('mask_bits', correction, 0x7fffffff)
    cx.issue('copy_if', position, updated, changed)
    cx.release(updated)
    cx.release(changed)


def emit(cx, model, constants):
    """Active columns are lower/upper response bits; diagnostics stack rounds on rows."""
    particles, pairs, iterations = model
    fields = cx.fields
    _predict(cx)
    if iterations and len(pairs):
        enabled, shares, bounds = _parameters(cx, pairs)
        for step in range(iterations):
            active = fields['active'].rows(step * len(pairs), len(pairs))
            correction = fields['correction'].rows(step * particles, particles)
            _project(cx, pairs, enabled, shares, bounds, active, correction)
        for tile in (enabled, *shares, *bounds):
            cx.release(tile)
    cx.fields = dict(fields, original_position=fields['position'], velocity=fields['recovered_velocity'])
    pbd_velocity_recovery.emit(cx, particles, ())
    cx.fields = fields


def build(m, G=1):
    """Build for (particle count, endpoints[C,2], rounds); omit empty projection ports."""
    particles, pairs, iterations = m
    pairs = np.asarray(pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if particles <= 0 or any(not 0 <= index < particles for index in pairs.flat):
        raise ValueError('invalid particle count or endpoint')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    iterations = int(iterations)
    project = iterations and len(pairs)
    reads = BINDING.reads if project else BINDING.reads[:6]
    writes = BINDING.writes if project else BINDING.writes[:3]
    cx = conv.Context(G)
    shapes = {'timestep': (1, 3), 'inv_mass': (particles, 1), 'valid': (particles, 1),
              'active': (iterations * len(pairs), 2), 'correction': (iterations * particles, 3)}
    shapes.update(dict.fromkeys(BINDING.reads[6:], (len(pairs), 1)))
    for name in (*reads, *writes):
        dtype = nl.int32 if name in ('valid', 'constraint_valid', 'active') else nl.float32
        cx.fields[name] = cx.temp(*shapes.get(name, (particles, 3)), dtype)
    emit(cx, (particles, pairs, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(reads)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def strain_kernel(timestep, position, velocity, acceleration, inv_mass, valid,
                      rest_length=None, compression=None, stretch=None, constraint_valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, inv_mass, valid,
                rest_length, compression, stretch, constraint_valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:inputs])
    return conv.Kernel(BINDING.segment, reads, writes, G, cx.instructions, cx.slot_bytes,
                       strain_kernel, shapes[:inputs], types)
