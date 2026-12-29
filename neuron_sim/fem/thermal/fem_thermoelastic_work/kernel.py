"""Reversible thermoelastic work and internal forces on a fixed tetrahedral mesh."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.material.fem_element_force.kernel import emit as emit_force
from neuron_sim.fem.material.fem_stvk_stress.kernel import emit as emit_stress
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding(
    'fem_thermoelastic_work',
    ('current', 'velocity', 'temperature', 'reference_temperature', 'alpha', 'lame_lambda', 'lame_mu',
     'heat_capacity', 'dt'),
    ('volumetric_rate', 'reversible_power', 'element_heat', 'nodal_heat', 'nodal_capacity', 'temperature',
     'thermal_stress', 'stress', 'element_force', 'nodal_force'),
)
FemThermoelasticWork = namedtuple('FemThermoelasticWork', BINDING.writes)


def _edges(cx, field, tets):
    edges = cx.temp(len(tets), 9)
    for row, nodes in enumerate(tets):
        for corner, node in enumerate(nodes[1:]):
            cx.issue('sub', edges.rows(row, 1).cols(3 * corner, 3), field.rows(node, 1), field.rows(nodes[0], 1))
    moved = emit_mat_t(cx, edges)
    cx.release(edges)
    return moved


def _mean(cx, temperature, tets):
    mean = cx.temp(len(tets), 1)
    for row, nodes in enumerate(tets):
        dest = mean.rows(row, 1)
        cx.issue('add', dest, temperature.rows(nodes[0], 1), temperature.rows(nodes[1], 1))
        for node in nodes[2:]:
            cx.issue('add', dest, dest, temperature.rows(node, 1))
    cx.issue('scale', mean, mean, 0.25)
    return mean


def _assemble(cx, nodes, tets, values, width):
    result = cx.temp(nodes, width)
    cx.issue('fill', result, result, 0.)
    for row, indices in enumerate(tets):
        for corner, node in enumerate(indices):
            dest = result.rows(node, 1)
            source = values.rows(row, 1)
            cx.issue('add', dest, dest, source if width == 1 else source.cols(corner * width, width))
    return result


def emit(cx, tets, reference, geometry, current, velocity, temperature, reference_temperature, alpha,
         lame_lambda, lame_mu, heat_capacity, dt):
    """Borrow raw state and [grad N0..3, -V0]; assemble heat before evaluating stress."""
    nodes = reference.shape[0]
    inverse = geometry.cols(3, 9)
    moved = _edges(cx, velocity, tets)
    columns = emit_mat_t(cx, inverse)
    rate = emit_dot3(cx, moved.cols(0, 3), columns.cols(0, 3))
    for offset in (3, 6):
        term = emit_dot3(cx, moved.cols(offset, 3), columns.cols(offset, 3))
        cx.issue('add', rate, rate, term)
        cx.release(term)
    _release(cx, moved, columns)

    beta = cx.binary('scale', lame_lambda, 3.)
    twice_mu = cx.binary('scale', lame_mu, 2.)
    cx.issue('add', beta, beta, twice_mu)
    cx.release(twice_mu)
    cx.issue('mul', beta, beta, alpha)
    power = _mean(cx, temperature, tets)
    for factor in (beta, rate, geometry.cols(12)):
        cx.issue('mul', power, power, factor)
    heat = cx.binary('mul_rows', power, dt)
    share = cx.binary('scale', heat, 0.25)
    nodal_heat = _assemble(cx, nodes, tets, share, 1)
    cx.issue('mul', share, geometry.cols(12), heat_capacity)
    cx.issue('scale', share, share, -0.25)
    capacity = _assemble(cx, nodes, tets, share, 1)
    cx.release(share)
    magnitude = cx.binary('abs', nodal_heat)
    active = cx.binary('fill', nodal_heat, 0.)
    cx.issue('greater', active, magnitude, active)
    cx.release(magnitude)
    reciprocal = emit_recip_or(cx, capacity, active, 0.,
                               seed=lambda ctx, val: ctx.binary('recip_exact', val), steps=0)
    increment = cx.binary('mul', reciprocal, nodal_heat)
    cx.release(reciprocal)
    cx.issue('add', increment, temperature, increment)
    updated = cx.select(active, increment, temperature)
    _release(cx, active, increment)

    delta = _mean(cx, updated, tets)
    cx.issue('sub', delta, reference_temperature, delta)
    cx.issue('mul', delta, beta, delta)
    cx.release(beta)
    thermal = cx.temp(len(tets), 9)
    cx.issue('fill', thermal, thermal, 0.)
    for offset in (0, 4, 8):
        cx.issue('copy', thermal.cols(offset), delta)
    cx.release(delta)

    displacement = cx.binary('sub', current, reference)
    moved = _edges(cx, displacement, tets)
    cx.release(displacement)
    gradient = emit_mat_mat(cx, moved, inverse)
    cx.release(moved)
    strain = emit_mat_t(cx, gradient)
    cx.issue('add', strain, strain, gradient)
    cx.release(gradient)
    cx.issue('scale', strain, strain, 0.5)
    valid = cx.binary('fill', alpha, 1.)
    stress = emit_stress(cx, strain, lame_lambda, lame_mu, valid)
    cx.release(strain)
    cx.issue('add', stress, stress, thermal)
    local = emit_force(cx, stress, valid, geometry)
    cx.release(valid)
    nodal = _assemble(cx, nodes, tets, local, 3)
    return FemThermoelasticWork(rate, power, heat, nodal_heat, capacity, updated, thermal, stress, local, nodal)


class WorkKernel(Kernel):
    def frame(self, current, velocity, temperature, reference_temperature, alpha, lame_lambda, lame_mu,
              heat_capacity, dt):
        nenv = len(current)
        rows = self.shapes[3][2]
        if (current.shape != (nenv, *self.shapes[0][2:]) or velocity.shape != current.shape
                or temperature.shape != current.shape[:2]):
            raise ValueError('expected matching current, velocity and temperature axes')
        if any(field.dtype != np.float32 for field in (current, velocity, temperature)):
            raise TypeError('expected float32 current, velocity and temperature')
        materials = (reference_temperature, alpha, lame_lambda, lame_mu, heat_capacity)
        fields = [current, velocity, temperature]
        for value in materials:
            field = np.broadcast_to(np.asarray(value, np.float32), (rows,))
            fields.append(np.broadcast_to(field, (nenv, rows)))
        fields.append(np.broadcast_to(np.asarray(dt, np.float32), (nenv,)))
        if not all(np.isfinite(field).all() for field in fields):
            raise ValueError('expected finite mechanical and thermal inputs')
        if (fields[-2] <= 0).any() or (fields[-1] < 0).any():
            raise ValueError('expected positive heat capacity and nonnegative dt')
        return SimpleNamespace(nenv=nenv, **dict(zip(self.reads, fields, strict=True)))

    def run(self, *args, **kwargs):
        data = self.frame(*args, **kwargs)
        rows = self.shapes[3][2]
        nodes = self.shapes[0][2]
        tails = ((rows,),) * 3 + ((nodes,),) * 3 + ((rows, 3, 3),) * 2 + ((rows, 4, 3), (nodes, 3))
        result = FemThermoelasticWork(*(np.empty((data.nenv, *tail), np.float32) for tail in tails))
        if not rows:
            result.temperature[:] = data.temperature
            for field in (result.nodal_heat, result.nodal_capacity, result.nodal_force):
                field.fill(0)
            return result
        width = 128 * self.G
        for batch, inputs in enumerate(self.batches(data)):
            for field, tile in zip(result, self.simulate_batch(*inputs), strict=True):
                chunk = field[batch * width:(batch + 1) * width]
                chunk[:] = tile.reshape(width, *field.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    """Specialize only the reference geometry and connectivity, not a frame or material."""
    volume, inverse = _reference(reference, tets)
    rows = len(tets)
    gradients = inverse[:, :9]
    first = -gradients.reshape(rows, 3, 3).sum(axis=1)
    geometry = np.concatenate((first, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    inputs = [cx.temp(len(reference), width) for width in (3, 3, 1)]
    inputs.extend(cx.temp(rows, 1) for _ in range(5))
    inputs.append(cx.temp(1, 1))
    rest = cx.temp(len(reference), 3)
    coefficients = cx.temp(rows, 13)
    positions = np.broadcast_to(reference, cx.shapes[rest.slot]).copy()
    constants = np.broadcast_to(geometry, cx.shapes[coefficients.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets.tolist(), rest, coefficients, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 2 + len(outputs)

    @nki.jit
    def kernel(current, velocity, temperature, reference_temperature, alpha, lame_lambda, lame_mu, heat_capacity, dt):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (current, velocity, temperature, reference_temperature, alpha, lame_lambda, lame_mu, heat_capacity, dt)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[9], src=_conv.shared_constant(positions))
        nisa.dma_copy(dst=slots[10], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return WorkKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(inputs)])


def fem_thermoelastic_work(reference, tets, *args, G=1, **kwargs):
    return build(reference, tets, G).run(*args, **kwargs)
