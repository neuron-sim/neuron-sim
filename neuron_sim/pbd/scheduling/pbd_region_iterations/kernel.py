"""Fixed-cap, lane-local regional XPBD scheduling and Jacobi projection, each edge scaled by its ends' edge count."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class Model(NamedTuple):
    endpoints: np.ndarray
    particles: int
    regions: int
    max_scans: int


class RegionIterations(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    schedule: np.ndarray
    rounds: np.ndarray
    used_budget: np.ndarray
    unfinished: np.ndarray


BINDING = Binding('pbd_region_iterations',
                  ('timestep', 'original_position', 'initial_velocity', 'acceleration', 'inv_mass', 'rest_length',
                   'compliance', 'region_weight', 'tolerance', 'valid', 'constraint_valid', 'region_id', 'min_rounds',
                   'budget'), RegionIterations._fields)


@contextmanager
def _scratch(cx):
    resident = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - resident - cx.free:
        rows, width = cx.shapes[slot][-2:]
        cx.release(conv.Tile(slot, 0, rows, 0, width))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _normalize(cx, delta):
    """Keep squared lengths in range and use the same GpSimd seed at both levels."""
    op = cx.binary
    largest = cx.temp(delta.shape[0], 1)
    cx.issue('min_cols', largest, op('neg', op('abs', delta)))
    cx.issue('neg', largest, largest)
    scale = op('fill', largest, 1.)
    undo = op('fill', largest, 1.)
    for test, limit, exponent in (('lt', 2.**-40, 96), ('ge', 2.**40, -80)):
        mask = op(test, largest, limit)
        cx.issue('copy_if', scale, op('fill', largest, 2.**exponent), mask)
        cx.issue('copy_if', undo, op('fill', largest, 2.**-exponent), mask)
    for axis in range(3):
        cx.issue('mul', delta.cols(axis), delta.cols(axis), scale)
    square = cx.temp(*largest.shape)
    cx.issue('sum_cols', square, op('mul', delta))
    safe = cx.select(op('greater', square, op('fill', square, 0.)), square, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, tile: ctx.binary('rsqrt_exact', tile), steps=0)
    for axis in range(3):
        cx.issue('mul', delta.cols(axis), delta.cols(axis), inverse)
    return op('mul', op('mul', square, inverse), undo)


def _predict(cx, dynamic):
    fields = cx.fields
    target = fields['predicted_position']
    cx.issue('fill', target, target, 0.)
    for axis in range(3):
        start = fields['original_position'].cols(axis)
        speed = cx.binary('mul_rows', fields['acceleration'].cols(axis), fields['timestep'].cols(axis))
        cx.issue('add', speed, fields['initial_velocity'].cols(axis), speed)
        cx.issue('mul_rows', speed, speed, fields['timestep'].cols(axis))
        cx.issue('add', speed, start, speed)
        cx.issue('copy_if', target.cols(axis), start, fields['valid'])
        cx.issue('copy_if', target.cols(axis), speed, dynamic)
        cx.release(speed)
    cx.issue('copy', fields['position'], target)


def _equal_id(cx, ids, index):
    return cx.binary('mul', cx.binary('ge', ids, index), cx.binary('lt', ids, index + 1))


def _choose(cx, model, membership, residual, counts, used, scan):
    """Reduce negative errors, then lexicographically minimize debt tier, -score and ID."""
    fields = cx.fields
    errors = cx.temp(1, len(model.endpoints))
    for edge in range(len(model.endpoints)):
        cx.issue('neg', errors.cols(edge), residual.rows(edge, 1))
    worst = cx.temp(model.regions, 1)
    for index, mask in enumerate(membership):
        masked = cx.select(mask, errors, 1.)
        cx.issue('min_cols', worst.rows(index, 1), masked)
        cx.release(masked)
    cx.issue('neg', worst, worst)
    owed = cx.binary('greater', fields['min_rounds'], counts)
    tolerance = cx.binary('mul_rows', cx.binary('fill', worst, 1.), fields['tolerance'])
    pending = cx.binary('greater', worst, tolerance)
    cx.issue('copy_if', pending, owed, owed)
    cx.issue('mul', pending, pending, cx.binary('ge', worst, 0.))
    cx.issue('copy', fields['unfinished'], pending)
    if scan == model.max_scans:
        return None
    tier = cx.select(owed, counts, model.max_scans + 1)
    scores = cx.binary('mul', worst, fields['region_weight'])
    best = cx.binary('fill', used, model.max_scans + 2)
    score = cx.binary('fill', used, -1.)
    winner = cx.binary('fill', used, -1.)
    for index in range(model.regions):
        with _scratch(cx):
            rank, value = tier.rows(index, 1), scores.rows(index, 1)
            better = cx.binary('greater', value, score)
            cx.issue('copy_if', better, cx.binary('fill', used, 0.), cx.binary('greater', rank, best))
            lower = cx.binary('greater', best, rank)
            cx.issue('copy_if', better, lower, lower)
            cx.issue('mul', better, better, pending.rows(index, 1))
            cx.issue('copy_if', best, rank, better)
            cx.issue('copy_if', score, value, better)
            cx.issue('copy_if', winner, cx.binary('fill', used, index), better)
    chosen = cx.select(cx.binary('greater', fields['budget'], used), winner, -1.)
    cx.issue('copy', fields['schedule'].rows(scan, 1), chosen)
    cx.issue('add', used, used, cx.binary('ge', chosen, 0.))
    for index in range(model.regions):
        row = counts.rows(index, 1)
        cx.issue('add', row, row, _equal_id(cx, chosen, index))
    return chosen


def _commit(cx, model, masses, delta, change, take):
    position = cx.fields['position']
    multiplier = cx.fields['multiplier']
    # Each scanned edge's change is scaled by the reciprocal of the largest scanned-edge count at either end, for
    # the multiplier and the motion alike.
    count = cx.binary('fill', cx.fields['inv_mass'], 0.)
    emit_count(cx, count, take, model.endpoints)
    scale = emit_row_scale(cx, count, model.endpoints)
    cx.release(count)
    cx.issue('mul', change, change, scale)
    cx.release(scale)
    cx.issue('add', multiplier, multiplier, change)
    total = cx.binary('fill', position, 0.)
    for axis in range(3):
        cx.issue('mul', delta.cols(axis), delta.cols(axis), change)
    for side, mass in enumerate(masses):
        shift = cx.temp(*delta.shape)
        for axis in range(3):
            cx.issue('mul', shift.cols(axis), mass, delta.cols(axis))
        if side:
            cx.issue('neg', shift, shift)
        conv.scatter_add_static(cx, total, model.endpoints[:, side], shift)
        cx.release(shift)
    cx.issue('add', position, position, total)


def emit(cx, model, constants):
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    dynamic = cx.binary('fill', mass, 0.)
    cx.issue('greater', dynamic, mass, dynamic)
    _predict(cx, dynamic)
    for name in ('multiplier', 'schedule'):
        cx.issue('fill', fields[name], fields[name], -1 if name == 'schedule' else 0.)
    with _scratch(cx):
        op = cx.binary
        counts = op('fill', fields['region_weight'], 0.)
        used = op('fill', fields['budget'], 0.)
        valid = op('copy', fields['constraint_valid'])
        masses = [conv.gather_static(cx, mass, indices) for indices in model.endpoints.T]
        for indices in model.endpoints.T:
            cx.issue('mul', valid, valid, conv.gather_static(cx, fields['valid'], indices))
        total = op('add', *masses)
        zero = op('fill', total, 0.)
        movable = op('mul', valid, op('greater', total, zero))
        rest = cx.select(valid, fields['rest_length'], 0.)
        scale = _inverse(cx, cx.select(op('greater', rest, zero), rest, 1.))
        dt2 = op('mul', fields['timestep'].cols(0))
        alpha = op('mul_rows', cx.select(valid, fields['compliance'], 0.), _inverse(cx, dt2))
        gain = _inverse(cx, cx.select(movable, op('add', total, alpha), 1.))
        ids = op('copy', fields['region_id'])
        columns = cx.temp(1, len(model.endpoints))
        for edge in range(len(model.endpoints)):
            cx.issue('copy', columns.cols(edge), ids.rows(edge, 1))
        membership = []
        for index in range(model.regions):
            mask = cx.temp(*columns.shape)
            with _scratch(cx):
                cx.issue('mul', mask, op('ge', columns, index), op('lt', columns, index + 1))
            membership.append(mask)
        for scan in range(model.max_scans + 1):
            with _scratch(cx):
                points = [conv.gather_static(cx, fields['position'], indices) for indices in model.endpoints.T]
                delta = op('sub', *points)
                length = _normalize(cx, delta)
                solvable = op('mul', movable, op('greater', length, zero))
                error = op('add', op('sub', length, rest), op('mul', alpha, fields['multiplier']))
                residual = cx.select(solvable, op('mul', op('abs', error), scale), -1.)
                chosen = _choose(cx, model, membership, residual, counts, used, scan)
                if chosen is not None:
                    difference = op('sub', ids, op('mul_rows', op('fill', ids, 1.), chosen))
                    take = op('mul', solvable, op('lt', op('abs', difference), 0.5))
                    change = cx.select(take, op('mul', op('neg', error), gain), 0.)
                    _commit(cx, model, masses, delta, change, take)
        cx.issue('copy', fields['rounds'], counts)
        cx.issue('copy', fields['used_budget'], used)
    with _scratch(cx):
        velocity = fields['velocity']
        difference = cx.binary('sub', fields['position'], fields['original_position'])
        cx.issue('mul_rows', difference, difference, _inverse(cx, fields['timestep']))
        cx.issue('fill', velocity, velocity, 0.)
        for axis in range(3):
            cx.issue('copy_if', velocity.cols(axis), difference.cols(axis), dynamic)
    cx.release(mass)
    cx.release(dynamic)


def build(m, G=1):
    if (m.particles < 1 or m.regions < 1 or m.max_scans < 0 or m.endpoints.ndim != 2
            or m.endpoints.shape[1] != 2 or not len(m.endpoints) or m.endpoints.dtype.kind not in 'iu'
            or (m.endpoints < 0).any() or (m.endpoints >= m.particles).any()):
        raise ValueError('invalid physical topology or scan cap')
    cx = conv.Context(G)
    particle = (m.particles, 3)
    mass, edge, region = (m.particles, 1), (len(m.endpoints), 1), (m.regions, 1)
    scalar = (1, 1)
    inputs = ((1, 3), particle, particle, particle, mass, edge, edge, region, scalar, mass, edge, edge, region, scalar)
    outputs = (particle, particle, particle, edge, (max(1, m.max_scans), 1), region, scalar, region)
    types = (nl.float32,) * 9 + (nl.int32,) * 5 + (nl.float32,) * 4 + (nl.int32,) * 4
    for name, shape, dtype in zip(BINDING.reads + BINDING.writes, inputs + outputs, types, strict=True):
        cx.fields[name] = cx.temp(*shape, dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(writes)

    @nki.jit
    def region_kernel(dt, position, velocity, acceleration, mass, rest, compliance, weight, tolerance, valid,
                      constraint_valid, region_id, minimum, budget):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((dt, position, velocity, acceleration, mass, rest, compliance, weight, tolerance,
                                       valid, constraint_valid, region_id, minimum, budget)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in writes:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       region_kernel, shapes[:len(inputs)], (np.float32,) * 9 + (np.int32,) * 5)


def prepare(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance, endpoints, valid,
            constraint_valid, region_id, region_weight, min_rounds, budget, max_scans, tolerance=1e-4):
    """Check the float32 boundary and pad empty axes, without choosing any scans."""
    dt, tol = (np.asarray(value, np.float32) for value in (timestep, tolerance))
    if dt.ndim or not np.isfinite(dt) or dt <= 0 or tol.ndim or not np.isfinite(tol) or tol < 0:
        raise ValueError('expected positive finite timestep and nonnegative finite tolerance')
    if not isinstance(max_scans, (int, np.integer)) or isinstance(max_scans, bool) or max_scans < 0:
        raise ValueError('expected nonnegative integer scan cap')
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, rest_length,
                                                   compliance, region_weight)):
        raise TypeError('expected float32 particle, edge and region data')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape or (
            acceleration.shape != position.shape):
        raise ValueError('expected matching particle vectors')
    envs, particles = position.shape[:2]
    if (valid.shape != (envs, particles) or valid.dtype != np.bool_ or inv_mass.shape != valid.shape
            or not (inv_mass[valid] >= 0).all()):
        raise ValueError('expected particle validity and nonnegative live masses')
    if (endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu'
            or (endpoints < 0).any() or (endpoints >= particles).any()):
        raise ValueError('expected in-range endpoint pairs')
    if (region_weight.ndim != 2 or len(region_weight) != envs or min_rounds.shape != region_weight.shape
            or not np.isfinite(region_weight).all() or (region_weight < 0).any() or budget.shape != (envs,)
            or any(array.dtype.kind not in 'iu' or (array < 0).any() for array in (min_rounds, budget))):
        raise ValueError('invalid region tables or budget')
    regions = region_weight.shape[1]
    if (region_id.dtype.kind not in 'iu' or constraint_valid.dtype != np.bool_ or any(
            array.shape != (envs, len(endpoints)) for array in (constraint_valid, rest_length, compliance, region_id))):
        raise ValueError('invalid edge tables')
    live = constraint_valid & valid[:, endpoints].all(axis=-1)
    if (region_id[live] < 0).any() or (region_id[live] >= regions).any():
        raise ValueError('live region ID out of range')
    if any(not np.isfinite(array[live]).all() or (array[live] < 0).any() for array in (rest_length, compliance)):
        raise ValueError('invalid live rest length or compliance')
    if not particles:
        position = velocity = acceleration = np.zeros((envs, 1, 3), np.float32)
        inv_mass = np.zeros((envs, 1), np.float32)
        valid = np.zeros((envs, 1), bool)
    if not len(endpoints):
        endpoints = np.zeros((1, 2), np.int32)
        constraint_valid = np.zeros((envs, 1), bool)
        rest_length = compliance = np.zeros((envs, 1), np.float32)
        region_id = np.zeros((envs, 1), np.int32)
    if not regions:
        region_weight = np.zeros((envs, 1), np.float32)
        min_rounds = np.zeros((envs, 1), np.int32)
    model = Model(endpoints, max(1, particles), max(1, regions), int(max_scans))
    data = SimpleNamespace(nenv=envs, timestep=np.broadcast_to(dt, (envs, 3)), original_position=position,
                           initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass,
                           rest_length=rest_length, compliance=compliance, region_weight=region_weight,
                           tolerance=np.broadcast_to(tol, (envs,)), valid=valid, constraint_valid=constraint_valid,
                           region_id=region_id, min_rounds=min_rounds.clip(max=2**31 - 1),
                           budget=budget.clip(max=2**31 - 1))
    return model, data


def unpack(batches, envs, particles, edges, regions, scans):
    sizes = (particles,) * 3 + (edges, scans, regions, 1, regions)
    arrays = []
    for index, size in enumerate(sizes):
        shape = (envs, size, 3) if index < 3 else (envs, size)
        dtype = np.float32 if index < 4 else (np.bool_ if index == 7 else np.int64)
        if batches:
            value = np.concatenate([batch[index] for batch in batches]).reshape(-1, *batches[0][index].shape[2:])
            arrays.append(value[:envs, :size].reshape(shape).astype(dtype, copy=False))
        else:
            arrays.append(np.empty(shape, dtype))
    arrays[6] = arrays[6].reshape(envs)
    return RegionIterations(*arrays)


def pbd_region_iterations(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance, endpoints,
                          valid, constraint_valid, region_id, region_weight, min_rounds, budget, max_scans,
                          tolerance=1e-4) -> RegionIterations:
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance, endpoints,
                          valid, constraint_valid, region_id, region_weight, min_rounds, budget, max_scans, tolerance)
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return unpack(batches, data.nenv, position.shape[1], len(endpoints), region_weight.shape[1], max_scans)
