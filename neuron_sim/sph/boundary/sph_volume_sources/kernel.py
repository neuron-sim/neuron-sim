"""Distributed SPH exchange on resident particle and source tiles.

``box = (box_size, periodic)`` (the periodic form, ``Options(advance='periodic')``) gives the source-particle
offsets their minimum images, as the reference's ``box``: particles and source centres are reduced into the box and
each offset is moved to its nearest image (the emitters of ``sph_adaptive_support``).
"""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.sph.core.sph_adaptive_support.kernel import _axes, _nearest, _wrap
from neuron_sim.types import Binding

BINDING = Binding('sph_volume_sources',
                  ('pos', 'vel', 'mass', 'temperature', 'heat_capacity', 'valid', 'source_pos', 'mass_rate',
                   'source_vel', 'source_temperature', 'source_specific_heat', 'source_valid', 'smoothing_length',
                   'dt', 'min_mass'),
                  ('weight', 'transfer', 'requested_mass', 'applied_mass', 'unmet_mass', 'momentum', 'heat',
                   'mass', 'heat_capacity', 'vel', 'temperature'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _inverse(cx, value):
    zero = cx.binary('fill', value, 0.)
    positive = cx.binary('greater', value, zero)
    safe = cx.select(positive, value, 1.)
    result = emit_recip(cx, safe, seed=_exact, steps=0)
    _release(cx, positive, zero, safe)
    return result


def _active(cx, valid, pos, vel, mass, temperature, capacity):
    active = cx.binary('copy', valid)
    zero = cx.binary('fill', mass, 0.)
    for field in (pos, vel, mass, temperature, capacity):
        finite = cx.binary('mask_bits', field, 0x7f800000)
        cx.issue('lt', finite, finite, float('inf'))
        for axis in range(field.shape[1]):
            cx.issue('mul', active, active, finite.cols(axis))
        cx.release(finite)
    for field in (mass, capacity):
        positive = cx.binary('greater', field, zero)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    cx.release(zero)
    return active


def _sum(cx, target, values):
    cx.issue('copy', target, values.rows(0, 1))
    for index in range(1, values.shape[0]):
        cx.issue('add', target, target, values.rows(index, 1))


def _weights(cx, pos, active, centers, enabled, radius, requested, axes=()):
    count, sources = pos.shape[0], centers.shape[0]
    weights = cx.temp(sources * count, 1)
    wanted = cx.binary('fill', active, 0.)
    ones = cx.binary('fill', pos, 1.)
    clean = cx.binary('fill', pos, 0.)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), pos.cols(axis), active)
    if axes:
        # a disabled source's centre may be non-finite: it is wrapped as well and never copied below
        wrapped = _wrap(cx, clean, axes)
        cx.release(clean)
        clean = wrapped
        centers = _wrap(cx, centers, axes)
    safe = cx.select(enabled, radius, 1.)
    squared = cx.binary('mul', safe)
    inverse = _inverse(cx, squared)
    negative = cx.binary('lt', requested, 0.)
    sinks = cx.select(negative, requested, 0.)
    cx.issue('neg', sinks, sinks)
    for source in range(sources):
        row = weights.rows(source * count, count)
        center = cx.binary('fill', centers.rows(source, 1), 0.)
        for axis in range(3):
            cx.issue('copy_if', center.cols(axis), centers.rows(source, 1).cols(axis), enabled.rows(source, 1))
        delta = cx.binary('mul_rows', ones, center)
        cx.issue('sub', delta, clean, delta)
        if axes:
            _nearest(cx, delta, axes)
        distance = emit_dot3(cx, delta, delta)
        limit = cx.binary('mul_rows', ones.cols(0), squared.rows(source, 1))
        inside = cx.binary('greater', limit, distance)
        cx.issue('mul', inside, inside, active)
        cx.issue('mul_rows', inside, inside, enabled.rows(source, 1))
        cx.issue('sub', distance, limit, distance)
        cx.issue('mul_rows', distance, distance, inverse.rows(source, 1))
        factor = cx.select(inside, distance, 0.)
        cx.issue('mul', row, factor, factor)
        cx.issue('mul', row, row, factor)
        total = cx.temp(1, 1)
        _sum(cx, total, row)
        norm = _inverse(cx, total)
        cx.issue('mul_rows', row, row, norm)
        demand = cx.binary('mul_rows', row, sinks.rows(source, 1))
        cx.issue('add', wanted, wanted, demand)
        _release(cx, center, delta, distance, inside, limit, factor, total, norm, demand)
    _release(cx, ones, clean, safe, squared, inverse, negative, sinks)
    if axes:
        cx.release(centers)
    return weights, wanted


def _limit(cx, mass, floor, wanted):
    above = cx.binary('greater', mass, floor)
    excess = cx.binary('sub', mass, floor)
    available = cx.select(above, excess, 0.)
    limited = cx.binary('greater', wanted, available)
    scale = _inverse(cx, wanted)
    cx.issue('mul', scale, scale, available)
    ratio = cx.select(limited, scale, 1.)
    remaining = cx.binary('sub', mass, wanted)
    lower = cx.select(above, floor, mass)
    clamp = cx.binary('greater', lower, remaining)
    cx.issue('copy_if', remaining, lower, clamp)
    _release(cx, above, excess, available, limited, scale, lower, clamp)
    return ratio, remaining


def emit(cx, pos, vel, mass, temperature, heat_capacity, valid, source_pos, mass_rate, source_vel,
         source_temperature, source_specific_heat, source_valid, smoothing_length, dt, min_mass, *, axes=()):
    """Borrow raw fields; pair tiles use contiguous source-major blocks of N rows."""
    count, sources = mass.shape[0], mass_rate.shape[0]
    active = _active(cx, valid, pos, vel, mass, temperature, heat_capacity)
    enabled = cx.binary('copy', source_valid)
    requested = cx.select(enabled, mass_rate, 0.)
    cx.issue('mul_rows', requested, requested, dt)
    weight, wanted = _weights(cx, pos, active, source_pos, enabled, smoothing_length, requested, axes)
    old_mass = cx.select(active, mass, 0.)
    ratio, remaining = _limit(cx, old_mass, min_mass, wanted)
    old_capacity = cx.select(active, heat_capacity, 0.)
    inverse = _inverse(cx, old_mass)
    specific = cx.binary('mul', old_capacity, inverse)
    fraction = cx.binary('mul', remaining, inverse)
    reduced = cx.binary('mul', old_capacity, fraction)
    zero = cx.binary('fill', mass, 0.)
    draining = cx.binary('greater', old_mass, remaining)
    capacity = cx.select(draining, reduced, old_capacity)
    new_mass = cx.binary('copy', remaining)
    _release(cx, enabled, old_mass, old_capacity, inverse, fraction, reduced, wanted)

    transfer = cx.temp(sources * count, 1)
    applied, momentum, heat = cx.temp(sources, 1), cx.temp(sources, 3), cx.temp(sources, 1)
    incoming = cx.binary('fill', mass, 0.)
    totals = []
    old_fields = []
    for field in (vel.cols(0), vel.cols(1), vel.cols(2), temperature):
        old = cx.select(active, field, 0.)
        old_fields.append(old)
        totals.append(cx.binary('mul', old, capacity if field is temperature else remaining))
    _release(cx, active, remaining)
    for source in range(sources):
        row = weight.rows(source * count, count)
        flow = transfer.rows(source * count, count)
        raw = cx.binary('mul_rows', row, requested.rows(source, 1))
        inject = cx.binary('greater', raw, zero)
        added = cx.select(inject, raw, 0.)
        cx.issue('add', incoming, incoming, added)
        cx.issue('add', new_mass, new_mass, added)
        cx.issue('mul', flow, raw, ratio)
        cx.issue('copy_if', flow, raw, inject)
        _sum(cx, applied.rows(source, 1), flow)
        ones = cx.binary('fill', mass, 1.)
        supplied = cx.binary('mul_rows', ones, source_specific_heat.rows(source, 1))
        exchanged = cx.select(inject, supplied, specific)
        cx.issue('mul', exchanged, exchanged, flow)
        added_capacity = cx.select(inject, exchanged, 0.)
        cx.issue('add', capacity, capacity, added_capacity)
        for axis, old in enumerate(old_fields):
            thermal = axis == 3
            src = source_temperature if thermal else source_vel.cols(axis)
            dst = heat if thermal else momentum.cols(axis)
            cx.issue('mul_rows', supplied, ones, src.rows(source, 1))
            flux = cx.select(inject, supplied, old)
            cx.issue('mul', flux, flux, exchanged if thermal else flow)
            _sum(cx, dst.rows(source, 1), flux)
            contribution = cx.select(inject, flux, 0.)
            cx.issue('add', totals[axis], totals[axis], contribution)
            _release(cx, flux, contribution)
        _release(cx, raw, inject, added, ones, supplied, exchanged, added_capacity)
    _release(cx, ratio, specific, *old_fields)
    mixed = cx.binary('greater', incoming, zero)
    changed = cx.binary('add', mixed, draining)
    final_mass = cx.select(changed, new_mass, mass)
    final_capacity = cx.select(changed, capacity, heat_capacity)
    new_vel, new_temp = cx.binary('copy', vel), cx.binary('copy', temperature)
    inv_mass, inv_capacity = _inverse(cx, new_mass), _inverse(cx, capacity)
    for axis, total in enumerate(totals):
        cx.issue('mul', total, total, inv_capacity if axis == 3 else inv_mass)
        cx.issue('copy_if', new_temp if axis == 3 else new_vel.cols(axis), total, mixed)
    _release(cx, incoming, zero, mixed, draining, changed, new_mass, capacity, inv_mass, inv_capacity, *totals)
    unmet = cx.binary('sub', requested, applied)
    return weight, transfer, requested, applied, unmet, momentum, heat, final_mass, final_capacity, new_vel, new_temp


def _dimensions(name, count, sources):
    if name == 'dt':
        return 1, 1
    rows = sources if name.startswith('source_') or name in ('mass_rate', 'smoothing_length') else count
    return rows, 3 if name in ('pos', 'vel', 'source_pos', 'source_vel') else 1


def build(m=None, G=1, *, count=1, sources=1, box=None):
    if any(type(size) is not int or size < 1 for size in (count, sources)):
        raise ValueError('expected positive particle and source counts')
    axes = _axes(box)
    if m is not None:
        return m.cache((__name__, G, count, sources, axes),
                       lambda: build(G=G, count=count, sources=sources, box=box))
    cx = Context(G)
    inputs = []
    for name in BINDING.reads:
        rows, width = _dimensions(name, count, sources)
        inputs.append(cx.temp(rows, width, nl.int32 if name.endswith('valid') else nl.float32))
    indices = tuple(tile.slot for tile in emit(cx, *inputs, axes=axes))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)
    output_shapes = ((128, G, sources, count),) * 2 + tuple(shapes[index] for index in indices[2:])

    @nki.jit
    def kernel(pos, vel, mass, temperature, heat_capacity, valid, source_pos, mass_rate, source_vel,
               source_temperature, source_specific_heat, source_valid, smoothing_length, dt, min_mass):
        fields = (pos, vel, mass, temperature, heat_capacity, valid, source_pos, mass_rate, source_vel,
                  source_temperature, source_specific_heat, source_valid, smoothing_length, dt, min_mass)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        outputs = []
        for index, slot in enumerate(indices):
            out = nl.ndarray(output_shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot].reshape(output_shapes[index]))
            outputs.append(out)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name.endswith('valid') else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], dtypes)


def run(pos, vel, mass, temperature, heat_capacity, valid, source_pos, mass_rate, source_vel,
        source_temperature, source_specific_heat, source_valid, smoothing_length, dt, min_mass=0., *, box=None,
        G=1):
    """Pack arrays, simulate physical batches and trim disabled padding slots.

    ``box = (box_size, periodic)``: source-particle offsets take minimum images (the reference's ``box``).
    """
    pos = np.asarray(pos)
    mass_rate = np.asarray(mass_rate, np.float32)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    if mass_rate.ndim != 2 or len(mass_rate) != len(pos):
        raise ValueError('expected mass_rate (env, source)')
    nenv, count = pos.shape[:2]
    sources = mass_rate.shape[1]
    fields = (pos, vel, mass, temperature, heat_capacity, valid, source_pos, mass_rate, source_vel,
              source_temperature, source_specific_heat, source_valid,
              np.broadcast_to(smoothing_length, mass_rate.shape), np.broadcast_to(dt, (nenv,)),
              np.broadcast_to(min_mass, pos.shape[:2]))
    kernel = build(G=G, count=max(1, count), sources=max(1, sources), box=box)
    data = SimpleNamespace(nenv=nenv)
    for name, value, dtype in zip(kernel.reads, fields, kernel.dtypes, strict=True):
        array = np.asarray(value, bool if dtype == np.int32 else dtype)
        rows, width = _dimensions(name, count, sources)
        shape = (nenv,) if name == 'dt' else ((nenv, rows) if width == 1 else (nenv, rows, width))
        if array.shape != shape:
            raise ValueError(f'{name} must have shape {shape}')
        if not rows:
            array = np.zeros((nenv, 1, *shape[2:]), array.dtype)
        setattr(data, name, array)
    enabled = data.source_valid
    injecting = enabled & (data.mass_rate > 0)
    for field in (data.mass_rate, data.source_pos, data.smoothing_length):
        if not np.isfinite(field[enabled]).all():
            raise ValueError('expected finite enabled source data')
    for field in (data.source_vel, data.source_temperature, data.source_specific_heat):
        if not np.isfinite(field[injecting]).all():
            raise ValueError('expected finite injection data')
    if not (data.smoothing_length[enabled] > 0).all() or not (data.source_specific_heat[injecting] > 0).all():
        raise ValueError('expected positive radius and injection specific heat')
    for field in (data.dt, data.min_mass):
        if not np.isfinite(field).all() or not (field >= 0).all():
            raise ValueError('expected nonnegative finite dt and min_mass')
    pair = (nenv, sources, count)
    src, particle = mass_rate.shape, pos.shape[:2]
    shapes = (pair, pair, src, src, src, (*src, 3), src, particle, particle, pos.shape, particle)
    result = {name: np.empty(shape, np.float32) for name, shape in zip(kernel.writes, shapes, strict=True)}
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for target, output in zip(result.values(), kernel.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            if chunk.size:
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    return result
