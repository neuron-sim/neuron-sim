"""Resident mixed displacement/pressure rounds on a static tetrahedral mesh."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.core import fem_deformation_gradient
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_mat_mat
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding(
    'fem_mixed_pressure',
    ('position', 'velocity', 'pressure', 'bulk', 'shear', 'inv_mass', 'dt', 'valid', 'fixed'),
    ('volume_ratio', 'pressure_residual', 'deviatoric_piola', 'pressure_piola', 'element_force',
     'nodal_force', 'pressure', 'position', 'velocity'),
)
FemMixedPressure = namedtuple('FemMixedPressure', BINDING.writes)


def _stresses(cx, gradient, valid, double_shear, pressure):
    strain = fem_green_strain.emit(cx, gradient, valid)
    mean = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', mean, mean, strain.cols(8))
    cx.issue('scale', mean, mean, 1 / 3)
    for axis in (0, 4, 8):
        cx.issue('sub', strain.cols(axis), strain.cols(axis), mean)
    second = _scale(cx, double_shear, strain)
    _release(cx, mean, strain)
    deviatoric = emit_mat_mat(cx, gradient, second)
    cx.release(second)

    negative = cx.binary('neg', pressure)
    hydrostatic = cx.temp(*gradient.shape)
    rows = [gradient.cols(3 * axis, 3) for axis in range(3)]
    for axis in range(3):
        normal = emit_cross(cx, rows[(axis + 1) % 3], rows[(axis + 2) % 3])
        for col in range(3):
            cx.issue('mul', hydrostatic.cols(3 * axis + col), negative, normal.cols(col))
        cx.release(normal)
    cx.release(negative)
    return deviatoric, hydrostatic


def _advance(cx, state, factor, rate, fixed):
    updated = _scale(cx, factor, rate)
    cx.issue('add', updated, state, updated)
    cx.issue('copy_if', updated, state, fixed)
    return updated


def _inverse(cx, tile):
    return emit_recip(cx, tile, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _active_nodes(cx, nodes, tets, valid):
    active = cx.temp(nodes, 1, nl.int32)
    cx.issue('fill', active, active, 0)
    for elem, corners in enumerate(tets.tolist()):
        enabled = valid.rows(elem, 1)
        for node in corners:
            cx.issue('copy_if', active.rows(node, 1), enabled, enabled)
    return active


def emit(cx, tets, geometry, rounds, position, velocity, pressure, bulk, shear, inv_mass, dt, valid, fixed):
    """Borrow inputs and return last assembly plus post-update state, all in SBUF."""
    volume = geometry.cols(23)
    compliance = _inverse(cx, bulk)
    inverse_volume = _inverse(cx, volume)
    half_bulk = cx.binary('scale', bulk, 0.5)
    double_shear = cx.binary('scale', shear, 2.)
    impulse = cx.binary('mul_rows', inv_mass, dt)
    ones = cx.binary('fill', inv_mass, 1.)
    step = cx.binary('mul_rows', ones, dt)
    cx.release(ones)
    current = cx.select(valid, pressure, 0.)
    active = _active_nodes(cx, position.shape[0], tets, valid)
    for iteration in range(rounds):
        coordinates = cx.temp(*position.shape)
        cx.issue('fill', coordinates, coordinates, 0.)
        for axis in range(3):
            cx.issue('copy_if', coordinates.cols(axis), position.cols(axis), active)
        gradient, signed = fem_deformation_gradient.emit(cx, coordinates, tets, geometry.cols(0, 10))
        cx.release(coordinates)
        ratio = cx.select(valid, signed, 0.)
        cx.release(signed)
        masked = cx.temp(*gradient.shape)
        cx.issue('fill', masked, masked, 0.)
        for col in range(9):
            cx.issue('copy_if', masked.cols(col), gradient.cols(col), valid)
        cx.release(gradient)
        deviatoric, hydrostatic = _stresses(cx, masked, valid, double_shear, current)
        cx.release(masked)
        stress = cx.binary('add', deviatoric, hydrostatic)
        local = fem_element_force.emit(cx, stress, valid, geometry.cols(10, 13))
        cx.release(stress)
        nodal = cx.temp(*position.shape)
        cx.issue('fill', nodal, nodal, 0.)
        for elem, nodes in enumerate(tets.tolist()):
            for corner, node in enumerate(nodes):
                target = nodal.rows(node, 1)
                cx.issue('add', target, target, local.rows(elem, 1).cols(3 * corner, 3))

        gap = cx.binary('offset', ratio, -1.)
        scaled = cx.binary('mul', current, compliance)
        cx.issue('add', gap, gap, scaled)
        cx.issue('mul', gap, gap, volume)
        residual = cx.select(valid, gap, 0.)
        _release(cx, gap, scaled)
        correction = cx.binary('mul', residual, inverse_volume)
        cx.issue('mul', correction, correction, half_bulk)
        cx.issue('sub', current, current, correction)
        cx.release(correction)
        next_velocity = _advance(cx, velocity, impulse, nodal, fixed)
        next_position = _advance(cx, position, step, next_velocity, fixed)
        if iteration:
            _release(cx, position, velocity)
        position, velocity = next_position, next_velocity
        if iteration + 1 < rounds:
            _release(cx, ratio, residual, deviatoric, hydrostatic, local, nodal)
    _release(cx, compliance, inverse_volume, half_bulk, double_shear, impulse, step, active)
    return ratio, residual, deviatoric, hydrostatic, local, nodal, current, position, velocity


class MixedKernel(Kernel):
    def run(self, position, velocity, pressure, bulk, shear, inv_mass, dt, valid=True, fixed=False):
        count = len(position)
        nodes, elements = self.shapes[0][2], self.shapes[2][2]
        if (position.shape != (count, nodes, 3) or velocity.shape != position.shape
                or pressure.shape != (count, elements)):
            raise ValueError('expected nodal states (env, node, 3) and pressure (env, tet)')
        if any(field.dtype != np.float32 for field in (position, velocity, pressure, bulk, shear)):
            raise TypeError('expected float32 states and material parameters')
        if bulk.shape != (elements,) or shear.shape != bulk.shape:
            raise ValueError('expected bulk and shear (tet,)')
        if not np.isfinite(bulk).all() or not np.isfinite(shear).all() or (bulk <= 0).any() or (shear < 0).any():
            raise ValueError('expected finite positive bulk and nonnegative shear')
        inv_mass = np.broadcast_to(np.asarray(inv_mass, np.float32), (count, nodes))
        dt = np.asarray(dt, np.float32)
        if dt.ndim or not np.isfinite(dt) or dt <= 0 or not np.isfinite(inv_mass).all() or (inv_mass < 0).any():
            raise ValueError('expected finite positive dt and nonnegative inverse masses')
        valid = np.broadcast_to(valid, pressure.shape)
        fixed = np.asarray(fixed)
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean valid and fixed masks')
        fixed = np.broadcast_to(fixed[..., None] if fixed.ndim < 3 else fixed, position.shape)
        data = SimpleNamespace(nenv=count, position=position, velocity=velocity, pressure=pressure,
                               bulk=np.broadcast_to(bulk, pressure.shape), shear=np.broadcast_to(shear, pressure.shape),
                               inv_mass=inv_mass, dt=np.broadcast_to(dt, (count,)), valid=valid, fixed=fixed)
        matrix = (count, elements, 3, 3)
        shapes = (pressure.shape, pressure.shape, matrix, matrix, (count, elements, 4, 3),
                  position.shape, pressure.shape, position.shape, position.shape)
        outputs = FemMixedPressure(*(np.empty(shape, np.float32) for shape in shapes))
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, result in zip(outputs, self.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
        return outputs


def build(reference, tets, rounds=1, G=1):
    if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError('expected a positive integer round count')
    volume, inverse = fem_deformation_gradient._reference(reference, tets)
    nodes, elements = len(reference), len(tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(elements, 3, 3).sum(axis=1)
    values = np.concatenate((inverse, base, gradients, -volume[:, None], volume[:, None]), axis=1)
    cx = Context(G)
    inputs = (cx.temp(nodes, 3), cx.temp(nodes, 3), cx.temp(elements, 1), cx.temp(elements, 1),
              cx.temp(elements, 1), cx.temp(nodes, 1), cx.temp(1, 1), cx.temp(elements, 1, nl.int32),
              cx.temp(nodes, 3, nl.int32))
    geometry = cx.temp(elements, 24)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, geometry, int(rounds), *inputs))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(position, velocity, pressure, bulk, shear, inv_mass, dt, valid, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, velocity, pressure, bulk, shear, inv_mass, dt, valid, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[9], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return MixedKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,) * 2)


def fem_mixed_pressure(reference, tets, position, velocity, pressure, bulk, shear, inv_mass, dt,
                       rounds=1, valid=True, fixed=False, *, G=1):
    return build(reference, tets, rounds, G).run(position, velocity, pressure, bulk, shear, inv_mass, dt, valid, fixed)
