"""Single-launch MPM heat exchange with total particle enthalpy as history."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle.kernel import execute_ops
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('mpm_phase_enthalpy', (
    'mass', 'specific_heat', 'solidus', 'liquidus', 'latent_heat', 'enthalpy', 'valid',
    'node_index', 'weight', 'neighbor_valid', 'conductance', 'dt', 'boundary_power',
), (
    'grid_capacity', 'grid_enthalpy', 'grid_temperature', 'conduction_heat', 'boundary_heat',
    'grid_enthalpy_new', 'slot_heat', 'particle_heat', 'particle_enthalpy', 'particle_temperature',
    'liquid_fraction',
))


def _inverse(cx, value, positive):
    safe = cx.select(positive, value, 1.)
    result = emit_recip(cx, safe, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    cx.release(safe)
    return result


def _material(cx, capacity, span):
    """``(inv_span, inv_capacity)`` of :func:`_phase` for the heat capacity ``capacity`` (m c) and the phase span
    ``span`` (m c (liquidus - solidus) + m L), as the reference's ``_phase``: a span at or below the smallest normal
    float32 is 0 (``mpm_grid_update.static.held``; zeroed in place here, its reciprocal is inf), and such a capacity
    has reciprocal 0 (temperature 0 off the phase interval)."""
    held = cx.binary('gt', span, NODE_TINY)
    cx.issue('mul', span, span, held)
    inv_span = _inverse(cx, span, held)
    cx.release(held)
    capable = cx.binary('gt', capacity, NODE_TINY)
    inv_capacity = _inverse(cx, capacity, capable)
    cx.issue('mul', inv_capacity, inv_capacity, capable)
    cx.release(capable)
    return inv_span, inv_capacity


def _phase(cx, energy, temperature, fraction, solid, width, latent, lower, span, inv_span, inv_capacity):
    """Temperature and liquid fraction of the enthalpy ``energy``; the last two arguments are :func:`_material`'s."""
    excess = cx.binary('sub', energy, lower)
    limit = cx.binary('fill', excess, 0.)
    positive = cx.binary('greater', excess, limit)
    above = cx.binary('greater', excess, span)
    ratio = cx.binary('mul', excess, inv_span)
    below = cx.binary('greater', span, excess)
    cx.issue('fill', limit, limit, 1.)
    cx.issue('copy_if', limit, ratio, below)
    cx.release(below)
    cx.issue('fill', fraction, fraction, 0.)
    cx.issue('copy_if', fraction, limit, positive)
    cx.release(limit)
    cx.issue('mul', ratio, latent, fraction)
    cx.issue('sub', ratio, energy, ratio)
    cx.issue('mul', ratio, ratio, inv_capacity)
    cx.issue('mul', temperature, width, fraction)
    cx.issue('add', temperature, solid, temperature)
    cx.issue('lt', excess, excess, 0.)
    cx.issue('copy_if', temperature, ratio, excess)
    cx.issue('copy_if', temperature, ratio, above)
    for tile in (excess, positive, above, ratio):
        cx.release(tile)


def _scatter(cx, active, capacity, energy, initial):
    fields = cx.fields
    index, weight, valid = (fields[name] for name in ('node_index', 'weight', 'neighbor_valid'))
    count, slots = weight.shape
    surviving = cx.select(valid, weight, 0.)
    zero = cx.binary('fill', weight, 0.)
    positive = cx.binary('greater', surviving, zero)
    cx.issue('copy_if', zero, surviving, positive)
    cx.release(positive)
    cx.issue('fill', surviving, surviving, 0.)
    for slot in range(slots):
        cx.issue('copy_if', surviving.cols(slot), zero.cols(slot), active)
    cx.release(zero)
    total = cx.temp(count, 1)
    cx.issue('sum_cols', total, surviving)
    zero = cx.binary('fill', total, 0.)
    supported = cx.binary('greater', total, zero)
    cx.release(zero)
    inverse = _inverse(cx, total, supported)
    cx.release(total)
    cx.release(supported)
    amount, history, thermal = (cx.temp(count, slots) for _ in range(3))
    for slot in range(slots):
        share = surviving.cols(slot)
        cx.issue('mul', share, share, inverse)
        cx.issue('mul', amount.cols(slot), share, capacity)
        cx.issue('mul', history.cols(slot), share, energy)
        cx.issue('mul', thermal.cols(slot), amount.cols(slot), initial)
    cx.release(inverse)
    outputs = [fields[name] for name in BINDING.writes[:3]]
    match = cx.temp(count, slots)
    for node in range(outputs[0].shape[0]):
        cx.ops.append(('match', match.ref(), index.ref(), node))
        cx.instructions['Vector'] += 1
        for source, grid in zip((amount, history, thermal), outputs, strict=True):
            cx.issue('mul', surviving, source, match)
            cx.ops.append(('sum_slots', grid.rows(node, 1).ref(), surviving.ref(), None))
            cx.instructions['Vector'] += 1
    for tile in (match, surviving, history, thermal):
        cx.release(tile)
    return amount


def _exchange(cx, shape, occupied):
    fields = cx.fields
    temperature, internal, external, updated = (fields[name] for name in BINDING.writes[2:6])
    dt = fields['dt']
    cx.issue('fill', internal, internal, 0.)
    for axis, length in enumerate(shape):
        if length < 2:
            continue
        step = cx.binary('mul', dt, fields['conductance'].cols(axis))
        stride = prod(shape[axis + 1:])
        size = stride * (length - 1)
        for start in range(0, prod(shape), stride * length):
            end = start + stride
            connected = cx.binary('mul', occupied.rows(start, size), occupied.rows(end, size))
            flow = cx.binary('sub', temperature.rows(end, size), temperature.rows(start, size))
            cx.issue('mul_rows', flow, flow, step)
            cx.issue('mul', flow, flow, connected)
            left, right = internal.rows(start, size), internal.rows(end, size)
            cx.issue('add', left, left, flow)
            cx.issue('sub', right, right, flow)
            cx.release(flow)
            cx.release(connected)
        cx.release(step)
    power = cx.select(occupied, fields['boundary_power'], 0.)
    cx.issue('mul_rows', external, power, dt)
    cx.release(power)
    change = cx.binary('add', internal, external)
    cx.issue('add', updated, fields['grid_enthalpy'], change)
    return change


def emit(cx, grid_shape):
    fields = cx.fields
    mass, heat, solidus, liquidus, latent_heat, enthalpy, valid = (fields[name] for name in BINDING.reads[:7])
    zero = cx.binary('fill', mass, 0.)
    active = cx.select(valid, mass, 0.)
    cx.issue('greater', active, active, zero)
    specific = cx.select(active, heat, 0.)
    cx.issue('greater', active, specific, zero)
    cx.release(zero)
    clean_mass, specific_heat, solid, width, latent, energy = (
        cx.select(active, value, 0.) for value in (mass, specific, solidus, liquidus, latent_heat, enthalpy))
    cx.release(specific)
    capacity = cx.binary('mul', clean_mass, specific_heat)
    cx.release(specific_heat)
    cx.issue('mul', latent, clean_mass, latent)
    cx.release(clean_mass)
    cx.issue('sub', width, width, solid)
    lower = cx.binary('mul', capacity, solid)
    span = cx.binary('mul', capacity, width)
    cx.issue('add', span, span, latent)
    material = solid, width, latent, lower, span, *_material(cx, capacity, span)
    temperature, fraction = fields['particle_temperature'], fields['liquid_fraction']
    _phase(cx, energy, temperature, fraction, *material)
    amount = _scatter(cx, active, capacity, energy, temperature)
    cx.release(capacity)
    total, grid_temp = fields['grid_capacity'], fields['grid_temperature']
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    empty = cx.binary('fill', total, NODE_TINY)
    occupied = cx.binary('greater', total, empty)
    cx.release(empty)
    inverse = _inverse(cx, total, occupied)
    cx.issue('mul', grid_temp, grid_temp, inverse)
    change = _exchange(cx, grid_shape, occupied)
    cx.release(occupied)
    safe_index = cx.temp(*amount.shape, dtype=nl.int32)
    cx.issue('fill', safe_index, safe_index, 0)
    cx.issue('copy_if', safe_index, fields['node_index'], amount)
    slot_heat = fields['slot_heat']
    for source in (inverse, change):
        cx.ops.append(('gather', slot_heat.ref(), source.ref(), safe_index.ref()))
        cx.instructions['GpSimd'] += cx.G
        cx.issue('mul', amount, amount, slot_heat)
        cx.release(source)
    cx.release(safe_index)
    nonzero = cx.binary('mask_bits', amount, 0x7fffffff)
    cx.issue('fill', slot_heat, slot_heat, 0.)
    cx.issue('copy_if', slot_heat, amount, nonzero)
    cx.release(nonzero)
    cx.release(amount)
    received, updated = fields['particle_heat'], fields['particle_enthalpy']
    cx.issue('sum_cols', received, slot_heat)
    cx.issue('add', energy, energy, received)
    changed = cx.binary('mask_bits', received, 0x7fffffff)
    cx.issue('copy', updated, enthalpy)
    cx.issue('copy_if', updated, energy, changed)
    _phase(cx, energy, temperature, fraction, *material)
    for tile in (*material, active, energy, changed):
        cx.release(tile)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, operand = instruction
        if kind == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op0=nl.equal, operand0=operand, engine=nisa.vector_engine)
        elif kind == 'sum_slots':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op=nl.add, axis=(2, 3), engine=nisa.vector_engine)
        else:
            execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nneighbor, grid_shape):
    """Specialize positive dimensions; supply valid active indices and ordered phase lines."""
    shape = tuple(grid_shape)
    if len(shape) != 3 or any(type(size) is not int or size < 1 for size in (*shape, nparticle, nneighbor)):
        raise ValueError('expected positive particle, slot and xyz counts')
    if m is not None:
        return m.cache((__name__, G, nparticle, nneighbor, shape),
                       lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor, grid_shape=shape))
    cx = _conv.Context(G)
    particle, stencil, grid = (nparticle, 1), (nparticle, nneighbor), (prod(shape), 1)
    tails = (particle,) * 7 + (stencil,) * 3 + ((1, 3), (1, 1), grid)
    integers = ('valid', 'node_index', 'neighbor_valid')
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name in integers else nl.float32)
    for name, tail in zip(BINDING.writes, (grid,) * 6 + (stencil,) + (particle,) * 4, strict=True):
        cx.fields[name] = cx.temp(*tail)
    emit(cx, shape)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)

    @nki.jit
    def kernel(mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, valid, node_index, weight,
               neighbor_valid, conductance, dt, boundary_power):
        inputs = (mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, valid, node_index, weight,
                  neighbor_valid, conductance, dt, boundary_power)
        slots = [nl.ndarray(size, dtype=dtypes[num], buffer=nl.sbuf) for num, size in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], types)
