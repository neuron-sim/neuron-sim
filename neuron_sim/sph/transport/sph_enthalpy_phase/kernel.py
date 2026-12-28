"""Resident SPH enthalpy exchange and phase-dependent velocity step."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

MATERIALS = ('specific_heat', 'solidus', 'liquidus', 'latent_heat', 'conductivity',
             'solid_viscosity', 'liquid_viscosity')
BINDING = Binding('sph_enthalpy_phase',
                  ('pos', 'vel', 'mass', 'density', 'enthalpy', *MATERIALS,
                   'smoothing_length', 'dt', 'valid', 'pair', 'pair_valid'),
                  ('pair_heat', 'heat', 'enthalpy', 'temperature', 'liquid_fraction',
                   'viscosity', 'pair_force', 'force', 'vel'))


def _route(cx, operation, dest, source, mask):
    cx.ops.append((operation, dest.ref(), source.ref(), mask.ref()))
    cx.instructions['Vector'] += 1


def _gather(cx, source):
    pair = cx.fields['pair']
    rows = pair.shape[0]
    index = cx.temp(1, 1, nl.int32)
    owner = cx.temp(rows, 1, nl.int32)
    ends = [cx.temp(rows, source.shape[1]) for _ in range(2)]
    for dest in ends:
        cx.issue('fill', dest, dest, 0.)
    for particle in range(source.shape[0]):
        cx.issue('fill', index, index, particle)
        for end, dest in enumerate(ends):
            _route(cx, 'sph_match', owner, pair.cols(end), index)
            _route(cx, 'sph_select', dest, source.rows(particle, 1), owner)
    cx.release(index)
    cx.release(owner)
    return ends


def _exchange(cx, first, enabled, records, total):
    pair = cx.fields['pair']
    particles, width = total.shape
    ordinal = cx.temp(particles, 1, nl.int32)
    owner = cx.temp(particles, 1, nl.int32)
    term = cx.temp(particles, width)
    for particle in range(particles):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    cx.issue('fill', records, records, 0.)
    cx.issue('fill', total, total, 0.)
    for axis in range(width):
        component = first.cols(axis)
        cx.issue('copy_if', records.cols(axis), component, enabled)
        cx.issue('copy_if', records.cols(width + axis), cx.binary('neg', component), enabled)
    for slot in range(pair.shape[0]):
        for end in range(2):
            _route(cx, 'sph_match', owner, ordinal, pair.rows(slot, 1).cols(end))
            cx.issue('fill', term, term, 0.)
            _route(cx, 'sph_select', term, records.rows(slot, 1).cols(end * width, width), owner)
            cx.issue('add', total, total, term)
    for tile in (ordinal, owner, term):
        cx.release(tile)


def _recover(cx, enthalpy, active, capacity, lower, width, span, latent, capable):
    """Temperature and liquid fraction of the reference's ``mpm_phase_enthalpy._phase``; ``span`` is 0 where it is at
    or below the smallest normal float32, ``capable`` 0 where the capacity is (no sensible temperature there: 0 off
    the phase interval)."""
    op = cx.binary
    excess = op('sub', enthalpy, op('mul', capacity, lower))
    zero = op('fill', excess, 0.)
    positive = op('greater', excess, zero)
    below_top = op('greater', span, excess)
    interior = op('mul', positive, below_top)
    ratio = emit_div(cx, excess, cx.select(interior, span, 1.))
    fraction = cx.select(interior, ratio, positive)
    sensible = op('sub', enthalpy, op('mul', latent, fraction))
    outside = op('add', op('lt', excess, 0.), op('greater', excess, span))
    ramp = op('add', lower, op('mul', width, fraction))
    temperature = cx.select(outside, cx.select(capable, emit_div(cx, sensible, capacity), 0.), ramp)
    return cx.select(active, temperature, 0.), cx.select(active, fraction, 0.)


def _weight(cx, left, right):
    op = cx.binary
    delta = op('sub', left.cols(0, 3), right.cols(0, 3))
    squares = op('mul', delta)
    norm2 = op('add', squares.cols(0), squares.cols(1))
    cx.issue('add', norm2, norm2, squares.cols(2))
    zero = op('fill', norm2, 0.)
    safe = cx.select(op('greater', norm2, zero), norm2, 1.)
    distance = op('mul', norm2, emit_rsqrt(cx, safe))
    radius = cx.fields['smoothing_length']
    cube = op('mul', op('mul', radius), radius)
    coefficient = emit_div(cx, op('fill', radius, float(45 / np.pi)), op('mul', cube))
    gap = op('sub', op('mul_rows', op('fill', norm2, 1.), radius), distance)
    both = op('mul', left.cols(6), right.cols(6))
    inside = op('mul', both, op('greater', gap, zero))
    enabled = cx.select(cx.fields['pair_valid'], inside, 0.)
    volumes = op('mul', left.cols(7), right.cols(7))
    return enabled, op('mul', op('mul_rows', gap, coefficient), volumes)


def emit(cx, model=None, constants=()):
    fields, op = cx.fields, cx.binary
    mass, density, enthalpy = (fields[name] for name in ('mass', 'density', 'enthalpy'))
    specific, lower, upper, latent, conduct, solid, liquid = (fields[name] for name in MATERIALS)
    zero = op('fill', mass, 0.)
    active = cx.select(fields['valid'], op('greater', mass, zero), 0.)
    for field in (density, specific):
        cx.issue('mul', active, active, op('greater', field, zero))
    for field in (mass, density, specific, enthalpy, fields['pos'], fields['vel']):
        finite = op('lt', op('abs', field), float('inf'))
        for col in range(field.shape[1]):
            cx.issue('mul', active, active, finite.cols(col))
    safe_mass = cx.select(active, mass, 1.)
    lower, upper, latent, conduct, solid, liquid = (
        cx.select(active, field, 0.) for field in (lower, upper, latent, conduct, solid, liquid))
    capacity = op('mul', safe_mass, cx.select(active, specific, 1.))
    width = op('sub', upper, lower)
    latent = op('mul', safe_mass, latent)
    span = op('add', op('mul', capacity, width), latent)
    # a span or a capacity at or below the smallest normal float32 is none (mpm_grid_update.static.held, as the
    # reference's mpm_phase_enthalpy._phase): such a span is 0, such a capacity has no sensible temperature (0)
    cx.issue('mul', span, span, op('gt', span, NODE_TINY))
    capable = op('gt', capacity, NODE_TINY)
    phase = active, capacity, lower, width, span, latent, capable
    old_temperature, _ = _recover(cx, enthalpy, *phase)
    volume = emit_div(cx, safe_mass, cx.select(active, density, 1.))
    packed = cx.temp(mass.shape[0], 10)
    for start, field in ((0, fields['pos']), (3, fields['vel']), (6, active), (7, volume),
                         (8, conduct), (9, old_temperature)):
        cx.issue('copy', packed.cols(start, field.shape[1]), field)
    left, right = _gather(cx, packed)
    enabled, weight = _weight(cx, left, right)
    total = op('add', left.cols(8), right.cols(8))
    product = op('mul', op('scale', left.cols(8), 2.), right.cols(8))
    mean = emit_div(cx, product, cx.select(op('greater', total, op('fill', total, 0.)), total, 1.))
    rate = op('mul', op('mul_rows', mean, fields['dt']), weight)
    transfer = op('mul', rate, op('sub', right.cols(9), left.cols(9)))
    _exchange(cx, transfer, enabled, fields['pair_heat'], fields['heat'])
    heat = fields['heat']
    changed = op('greater', op('abs', heat), zero)
    cx.issue('copy_if', enthalpy, op('add', enthalpy, heat), changed)
    temperature, fraction = _recover(cx, enthalpy, *phase)
    fields['temperature'], fields['liquid_fraction'] = temperature, fraction
    complement = op('sub', op('fill', fraction, 1.), fraction)
    viscosity = op('add', op('mul', solid, complement), op('mul', liquid, fraction))
    fields['viscosity'] = cx.select(active, viscosity, 0.)
    first, second = _gather(cx, fields['viscosity'])
    drag = op('mul', op('scale', op('add', first, second), .5), weight)
    force = op('sub', right.cols(3, 3), left.cols(3, 3))
    for axis in range(3):
        cx.issue('mul', force.cols(axis), force.cols(axis), drag)
    _exchange(cx, force, enabled, fields['pair_force'], fields['force'])
    step = op('mul_rows', active, fields['dt'])
    factor = emit_div(cx, step, safe_mass)
    magnitude = op('abs', fields['force'])
    moving = cx.temp(*mass.shape)
    cx.issue('sum_cols', moving, magnitude)
    moving = op('mul', op('greater', moving, zero), op('greater', step, zero))
    for axis in range(3):
        velocity = fields['vel'].cols(axis)
        delta = op('mul', factor, fields['force'].cols(axis))
        cx.issue('copy_if', velocity, op('add', velocity, delta), moving)


def build(nparticle, nslot, G=1):
    """Specialize particle and slot capacities; all physics inputs remain dynamic."""
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nslot if name in ('pair', 'pair_valid') else nparticle
        if name in ('smoothing_length', 'dt'):
            rows = 1
        width = {'pos': 3, 'vel': 3, 'pair': 2}.get(name, 1)
        dtype = nl.int32 if name in ('valid', 'pair', 'pair_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    cx.fields.update(pair_heat=cx.temp(nslot, 2), heat=cx.temp(nparticle, 1),
                     pair_force=cx.temp(nslot, 6), force=cx.temp(nparticle, 3))
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, density, enthalpy, specific_heat, solidus, liquidus, latent_heat,
               conductivity, solid_viscosity, liquid_viscosity, smoothing_length, dt, valid, pair, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (pos, vel, mass, density, enthalpy, specific_heat, solidus, liquidus, latent_heat,
                  conductivity, solid_viscosity, liquid_viscosity, smoothing_length, dt, valid, pair, pair_valid)
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 14 + (np.int32,) * 3)


def sph_enthalpy_phase(pos, vel, mass, density, enthalpy, specific_heat, solidus, liquidus,
                       latent_heat, conductivity, solid_viscosity, liquid_viscosity,
                       smoothing_length, dt, valid, pair, pair_valid, *, G=1, launch=None):
    """Pack the arrays, launch each physical batch, and strip padded rows."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, particles = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel, np.float32), valid=np.asarray(valid, bool),
                           pair=np.asarray(pair), pair_valid=np.asarray(pair_valid, bool))
    if data.vel.shape != pos.shape or data.valid.shape != pos.shape[:2]:
        raise ValueError('expected matching vel and valid')
    for name, value in zip(('mass', 'density', 'enthalpy', *MATERIALS),
                           (mass, density, enthalpy, specific_heat, solidus, liquidus, latent_heat,
                            conductivity, solid_viscosity, liquid_viscosity), strict=True):
        array = np.asarray(value, np.float32)
        if array.shape != pos.shape[:2] and not (name in MATERIALS and array.ndim == 0):
            raise ValueError(f'invalid {name} shape')
        setattr(data, name, np.broadcast_to(array, pos.shape[:2]))
    radius, step = np.asarray(smoothing_length, np.float32), np.asarray(dt, np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (nenv,)) or not np.isfinite(step).all() or not (step >= 0).all():
        raise ValueError('expected finite nonnegative dt scalar or (env,)')
    data.smoothing_length = np.broadcast_to(radius, (nenv,))
    data.dt = np.broadcast_to(step, (nenv,))
    flags = data.pair_valid
    if (flags.ndim != 2 or len(flags) != nenv or data.pair.shape != (*flags.shape, 2)
            or data.pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    ends = data.pair[flags]
    if any(not (0 <= first < particles and 0 <= second < particles and first != second) for first, second in ends):
        raise ValueError('enabled pairs require distinct in-range particle IDs')
    active = data.valid & np.isfinite(pos).all(-1) & np.isfinite(data.vel).all(-1) & np.isfinite(data.enthalpy)
    for field in (data.mass, data.density, data.specific_heat):
        active &= np.isfinite(field) & (field > 0)
    if (not (data.liquidus[active] >= data.solidus[active]).all()
            or any(not np.isfinite(getattr(data, name)[active]).all() for name in MATERIALS[1:])
            or any(not (getattr(data, name)[active] >= 0).all() for name in MATERIALS[3:])):
        raise ValueError('invalid phase lines or transport coefficients')
    slots = flags.shape[1]
    if not slots:
        data.pair = np.zeros((nenv, 1, 2), np.int32)
        data.pair_valid = np.zeros((nenv, 1), bool)
    if not particles:
        for name in ('pos', 'vel', 'valid', 'mass', 'density', 'enthalpy', *MATERIALS):
            field = getattr(data, name)
            setattr(data, name, np.zeros((nenv, 1, *field.shape[2:]), field.dtype))
    shapes = dict(pair_heat=(slots, 2), pair_force=(slots, 2, 3), force=(particles, 3), vel=(particles, 3))
    result = {name: np.empty((nenv, *shapes.get(name, (particles,))), np.float32) for name in BINDING.writes}
    kernel = build(max(1, particles), max(1, slots), G)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        for dest, output in zip(result.values(), outputs, strict=True):
            chunk = dest[batch * width:(batch + 1) * width]
            if chunk.size:
                chunk[:] = output.reshape(width, *dest.shape[1:])[:len(chunk)]
    return result
