"""Dynamic phase stress and particle-to-node force transfer on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core.mpm_particle_to_grid import _sum_particles, execute_ops
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding(
    'mpm_phase_stress',
    ('mass', 'specific_heat', 'solidus', 'liquidus', 'latent_heat', 'enthalpy', 'deformation_gradient',
     'velocity_gradient', 'reference_gradient', 'has_reference', 'reference_volume', 'solid_bulk',
     'shear_modulus', 'liquid_bulk', 'viscosity', 'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid'),
    ('particle_temperature', 'liquid_fraction', 'reference_gradient', 'has_reference', 'volume',
     'deviatoric_stress', 'pressure', 'stress', 'slot_force', 'grid_force', 'valid'),
)


def _require(cx, valid, condition):
    cx.issue('mul', valid, valid, condition)
    cx.release(condition)


def _finite(cx, valid, value):
    magnitude = cx.binary('mask_bits', value, 0x7fffffff)
    _require(cx, valid, cx.binary('le', magnitude, float(np.finfo(np.float32).max)))
    cx.release(magnitude)


def _inverse(cx, value, positive):
    safe = cx.select(positive, value, 1.)
    result = emit_recip(cx, safe, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)
    cx.release(safe)
    return result


def _det(cx, matrix):
    cross = _math.emit_cross(cx, matrix.cols(3, 3), matrix.cols(6, 3))
    result = _math.emit_dot3(cx, matrix.cols(0, 3), cross)
    cx.release(cross)
    return result


def _phase(cx, valid, zero, one):
    fields = cx.fields
    mass, heat, lower, upper, latent, energy = (fields[name] for name in BINDING.reads[:6])
    capacity = cx.binary('mul', mass, heat)
    fusion = cx.binary('mul', mass, latent)
    width = cx.binary('sub', upper, lower)
    for value in (mass, heat):
        _require(cx, valid, cx.binary('greater', value, zero))
    # a capacity or a span at or below the smallest normal float32 is none (mpm_grid_update.static.held, the
    # reference's mpm_phase_enthalpy._phase): its reciprocal is inf; no capacity is an invalid particle, no span a
    # span of 0
    _require(cx, valid, cx.binary('gt', capacity, NODE_TINY))
    for value in (width, latent, fields['solid_bulk'], fields['shear_modulus'], fields['liquid_bulk'],
                  fields['viscosity']):
        _require(cx, valid, cx.binary('ge', value, 0.))
    for value in (mass, heat, lower, upper, latent, energy, capacity, fusion, fields['solid_bulk'],
                  fields['shear_modulus'], fields['liquid_bulk'], fields['viscosity']):
        _finite(cx, valid, value)
    span = cx.binary('mul', capacity, width)
    cx.issue('add', span, span, fusion)
    excess = cx.binary('mul', capacity, lower)
    cx.issue('sub', excess, energy, excess)
    positive = cx.binary('gt', span, NODE_TINY)
    cx.issue('mul', span, span, positive)
    inverse = _inverse(cx, span, positive)
    fraction = fields['liquid_fraction']
    cx.issue('mul', fraction, excess, inverse)
    below = cx.binary('le', excess, 0.)
    interior = cx.binary('greater', span, excess)
    above = cx.binary('sub', one, interior)
    cx.issue('copy_if', fraction, one, above)
    cx.issue('copy_if', fraction, zero, below)
    _math._release(cx, positive, inverse, below, interior, above)
    inside = cx.binary('ge', excess, 0.)
    outside = cx.binary('greater', excess, span)
    cx.issue('copy_if', inside, zero, outside)
    temperature = fields['particle_temperature']
    cx.issue('mul', temperature, fusion, fraction)
    cx.issue('sub', temperature, energy, temperature)
    inverse = _inverse(cx, capacity, valid)
    cx.issue('mul', temperature, temperature, inverse)
    cx.issue('mul', width, width, fraction)
    cx.issue('add', width, width, lower)
    cx.issue('copy_if', temperature, width, inside)
    _finite(cx, valid, temperature)
    _math._release(cx, capacity, fusion, width, span, excess, inside, outside, inverse)


def _elastic(cx, current, old, retained, valid, zero, one):
    rows = [old.cols(3 * axis, 3) for axis in range(3)]
    cofactors = [_math.emit_cross(cx, rows[(axis + 1) % 3], rows[(axis + 2) % 3]) for axis in range(3)]
    determinant = _math.emit_dot3(cx, rows[0], cofactors[0])
    safe = cx.select(retained, determinant, 1.)
    _finite(cx, valid, safe)
    _require(cx, valid, cx.binary('greater', safe, zero))
    inverse = _inverse(cx, safe, valid)
    adjugate = _math._join(cx, *(row.cols(col) for col in range(3) for row in cofactors))
    _math._release(cx, determinant, safe, *cofactors)
    product = _math.emit_mat_mat(cx, current, adjugate)
    cx.release(adjugate)
    elastic = _math._scale(cx, inverse, product)
    _math._release(cx, product, inverse)
    reset = cx.binary('sub', one, retained)
    for col in range(9):
        cx.issue('copy_if', elastic.cols(col), one if col % 4 == 0 else zero, reset)
    cx.release(reset)
    return elastic


def _response(cx, elastic, ratio, valid, zero, one):
    fields = cx.fields

    def weighted(part, material):
        value = cx.select(valid, fields[material], 0.)
        cx.issue('mul', value, value, part)
        return value

    def compression(part, material, jacobian):
        pressure = weighted(part, material)
        delta = cx.binary('sub', one, jacobian)
        cx.issue('mul', pressure, pressure, delta)
        cx.release(delta)
        return pressure

    fraction, flow = fields['liquid_fraction'], fields['velocity_gradient']
    stretch = _det(cx, elastic)
    _require(cx, valid, cx.binary('greater', stretch, zero))
    solid = cx.binary('sub', one, fraction)
    pressure = fields['pressure']
    elastic_pressure = compression(solid, 'solid_bulk', stretch)
    fluid_pressure = compression(fraction, 'liquid_bulk', ratio)
    cx.issue('add', pressure, elastic_pressure, fluid_pressure)
    _math._release(cx, elastic_pressure, fluid_pressure)
    inverse = _inverse(cx, stretch, valid)
    shear = weighted(solid, 'shear_modulus')
    cx.issue('mul', shear, shear, inverse)
    _math._release(cx, solid, stretch, inverse)
    liquid = weighted(fraction, 'viscosity')
    wet = cx.binary('greater', fraction, zero)
    dev, stress = fields['deviatoric_stress'], fields['stress']
    for row in range(3):
        for col in range(row, 3):
            index, mirror = 3 * row + col, 3 * col + row
            distortion = _math.emit_dot3(cx, elastic.cols(3 * row, 3), elastic.cols(3 * col, 3))
            if row == col:
                cx.issue('sub', distortion, distortion, one)
            cx.issue('mul', distortion, distortion, shear)
            rate = cx.binary('add', flow.cols(index), flow.cols(mirror))
            viscous = cx.select(wet, rate, 0.)
            cx.issue('mul', viscous, viscous, liquid)
            cx.issue('add', dev.cols(index), distortion, viscous)
            if row != col:
                cx.issue('copy', dev.cols(mirror), dev.cols(index))
            _math._release(cx, distortion, rate, viscous)
    _math._release(cx, wet, liquid, shear)
    mean = cx.binary('add', dev.cols(0), dev.cols(4))
    cx.issue('add', mean, mean, dev.cols(8))
    cx.issue('scale', mean, mean, 1. / 3.)
    for col in (0, 4, 8):
        cx.issue('sub', dev.cols(col), dev.cols(col), mean)
    cx.release(mean)
    cx.issue('copy', stress, dev)
    for col in (0, 4, 8):
        cx.issue('sub', stress.cols(col), stress.cols(col), pressure)
    for col in (0, 1, 2, 4, 5, 8):
        _finite(cx, valid, stress.cols(col))


def _forces(cx, valid):
    fields = cx.fields
    slots, grid = fields['slot_force'], fields['grid_force']
    negative = cx.binary('neg', fields['volume'])
    cx.issue('fill', grid, grid, 0.)
    for slot in range(fields['node_index'].shape[1]):
        active = cx.binary('mul', valid, fields['neighbor_valid'].cols(slot))
        gradient = cx.temp(valid.shape[0], 3)
        cx.issue('fill', gradient, gradient, 0.)
        for axis in range(3):
            cx.issue('copy_if', gradient.cols(axis), fields['weight_gradient'].cols(3 * slot + axis), active)
        force = _math.emit_mat_vec(cx, fields['stress'], gradient)
        cx.release(gradient)
        for axis in range(3):
            target = slots.cols(3 * slot + axis)
            cx.issue('mul', force.cols(axis), force.cols(axis), negative)
            cx.issue('fill', target, target, 0.)
            cx.issue('copy_if', target, force.cols(axis), active)
        _math._release(cx, active, force)
        index = fields['node_index'].cols(slot)
        for node in range(grid.shape[0]):
            match = cx.binary('ge', index, node)
            _require(cx, match, cx.binary('le', index, node))
            for axis in range(3):
                contribution = cx.select(match, slots.cols(3 * slot + axis), 0.)
                total = cx.temp(1, 1)
                _sum_particles(cx, total, contribution)
                target = grid.rows(node, 1).cols(axis)
                cx.issue('add', target, target, total)
                _math._release(cx, contribution, total)
            cx.release(match)
    cx.release(negative)


def emit(cx, model=None, constants=()):
    fields = cx.fields
    current, old, present = (fields[name] for name in ('deformation_gradient', 'reference_gradient', 'has_reference'))
    zero = cx.binary('fill', fields['mass'], 0.)
    one = cx.binary('fill', zero, 1.)
    valid = cx.binary('copy', fields['particle_valid'])
    ratio = _det(cx, current)
    volume = fields['volume']
    cx.issue('mul', volume, ratio, fields['reference_volume'])
    _finite(cx, valid, volume)
    for value in (ratio, volume):
        _require(cx, valid, cx.binary('greater', value, zero))
    _phase(cx, valid, zero, one)
    solid = cx.binary('lt', fields['liquid_fraction'], 1.)
    retained = cx.binary('mul', solid, present)
    elastic = _elastic(cx, current, old, retained, valid, zero, one)
    _response(cx, elastic, ratio, valid, zero, one)
    _math._release(cx, elastic, ratio)
    invalid = cx.binary('sub', one, valid)
    for name in ('particle_temperature', 'liquid_fraction', 'volume', 'pressure', 'stress', 'deviatoric_stress'):
        for col in range(fields[name].shape[1]):
            cx.issue('copy_if', fields[name].cols(col), zero, invalid)
    history = fields['reference_gradient'] = cx.temp(*old.shape)
    cx.issue('fill', history, history, 0.)
    for col in range(9):
        cx.issue('copy_if', history.cols(col), current.cols(col), solid)
        cx.issue('copy_if', history.cols(col), old.cols(col), retained)
        cx.issue('copy_if', history.cols(col), old.cols(col), invalid)
    flag = fields['has_reference'] = cx.temp(*valid.shape, nl.int32)
    cx.issue('copy', flag, solid)
    cx.issue('copy_if', flag, present, invalid)
    cx.issue('copy', fields['valid'], valid)
    _math._release(cx, invalid, retained, solid, zero, one)
    _forces(cx, valid)
    cx.release(valid)


def build(m=None, G=1, *, nparticle, nneighbor, nnode):
    """Specialize the standalone MPM port; active node IDs must be in [0, nnode)."""
    if any(type(size) is not int or size <= 0 for size in (nparticle, nneighbor, nnode)):
        raise ValueError('expected positive particle, slot and node counts')
    if m is not None:
        return m.cache((__name__, G, nparticle, nneighbor, nnode),
                       lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor, nnode=nnode))
    cx = _conv.Context(G)
    widths = dict.fromkeys(('deformation_gradient', 'velocity_gradient', 'reference_gradient',
                            'deviatoric_stress', 'stress'), 9)
    widths.update(node_index=nneighbor, neighbor_valid=nneighbor, weight_gradient=3 * nneighbor,
                  slot_force=3 * nneighbor, grid_force=3)
    integers = ('node_index', 'has_reference', 'particle_valid', 'neighbor_valid', 'valid')
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        cx.fields[name] = cx.temp(nnode if name == 'grid_force' else nparticle, widths.get(name, 1),
                                  nl.int32 if name in integers else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, deformation_gradient,
               velocity_gradient, reference_gradient, has_reference, reference_volume, solid_bulk,
               shear_modulus, liquid_bulk, viscosity, node_index, weight_gradient, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((mass, specific_heat, solidus, liquidus, latent_heat, enthalpy,
                                        deformation_gradient, velocity_gradient, reference_gradient, has_reference,
                                        reference_volume, solid_bulk, shear_modulus, liquid_bulk, viscosity,
                                        node_index, weight_gradient, particle_valid, neighbor_valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)
