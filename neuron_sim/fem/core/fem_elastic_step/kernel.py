"""Fused tetrahedral StVK, material damping, body load and nodal update."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.fem.core.fem_mass_load import kernel as fem_mass_load
from neuron_sim.fem.core.fem_nodal_step import kernel as fem_nodal_step
from neuron_sim.fem.material import fem_piola_transform
from neuron_sim.fem.material.fem_stvk_stress import kernel as fem_stvk_stress
from neuron_sim.fem.material.fem_viscous_force import kernel as fem_viscous_force
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.core.fem_nodal_step.kernel import FemNodalStep
from neuron_sim.fem.material.fem_viscous_force.kernel import FemViscousForce
from neuron_sim.types import Binding


class FemMassLoad(NamedTuple):
    volume: np.ndarray
    element_mass: np.ndarray
    nodal_mass: np.ndarray
    inv_mass: np.ndarray
    element_load: np.ndarray
    nodal_load: np.ndarray


class FemElasticStep(NamedTuple):
    strain: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    elastic_force: np.ndarray
    viscous: FemViscousForce
    mass_load: FemMassLoad
    nodal: FemNodalStep
    reaction: np.ndarray


BINDING = Binding(
    'fem_elastic_step',
    ('position', 'velocity', 'lame_lambda', 'lame_mu', 'bulk', 'shear', 'density', 'acceleration',
     'valid', 'fixed', 'dt'),
    ('strain', 'second_piola', 'first_piola', 'elastic_force',
     *('viscous_' + name for name in FemViscousForce._fields), *FemMassLoad._fields, *FemNodalStep._fields,
     'reaction', 'valid_out', 'fixed_out', 'bad_env'),
)


def emit(cx, tets, geometry, vertices, position, velocity, lame_lambda, lame_mu, bulk, shear, density,
         acceleration, valid, fixed, dt):
    """Share F and shape gradients; assemble both internal forces before the sole update."""
    *fields, bits, viscous_bad = fem_viscous_force.emit(cx, position, velocity, bulk, shear, valid, tets, geometry)
    cx.release(bits)
    viscous = FemViscousForce(*fields)
    gradient = viscous.gradient
    strain = fem_green_strain.emit(cx, gradient, valid)
    second = fem_stvk_stress.emit(cx, strain, lame_lambda, lame_mu, valid)
    first = fem_piola_transform.emit(cx, gradient, second, valid)
    elastic = fem_element_force.emit(cx, first, valid, geometry)
    *fields, active, mass_bad = fem_mass_load.emit(cx, tets, vertices, density, acceleration, valid, fixed)
    loads = FemMassLoad(*fields)
    combined = cx.binary('add', elastic, viscous.element_force)
    nodal = FemNodalStep(*fem_nodal_step.emit(cx, tets, combined, valid, loads.nodal_load, loads.inv_mass,
                                             fixed, position, velocity, dt))
    cx.release(combined)
    opposite = cx.binary('neg', nodal.total_force)
    reaction = cx.temp(*position.shape)
    cx.issue('fill', reaction, reaction, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fixed)
    cx.release(opposite)
    fixed_out = cx.temp(*fixed.shape, nl.int32)
    cx.issue('copy', fixed_out, fixed)
    fields = strain, second, first, elastic
    bad = fem_viscous_force._bad_env(cx, (*fields, *nodal, reaction))
    for flag in (viscous_bad, mass_bad):
        cx.issue('copy_if', bad, flag, flag)
        cx.release(flag)
    return *fields, *viscous, *loads, *nodal, reaction, active, fixed_out, bad


@dataclass(kw_only=True)
class ElasticKernel(Kernel):
    reference_volume: np.ndarray

    def bind(self, position, velocity, lame_lambda, lame_mu, bulk, shear, density, acceleration, valid, fixed, dt):
        nodes, count = self.shapes[0][2], self.shapes[2][2]
        if position.shape != (len(position), nodes, 3) or not position.shape == velocity.shape == acceleration.shape:
            raise ValueError('expected matching nodal vectors (env, node, 3)')
        material = lame_lambda, lame_mu, bulk, shear
        if any(field.shape != (count,) for field in material):
            raise ValueError('expected one material coefficient per tetrahedron')
        if any(field.dtype != np.float32 for field in (position, velocity, acceleration, *material)):
            raise TypeError('expected float32 states, acceleration and material')
        valid = np.broadcast_to(valid, (len(position), count))
        fixed = np.broadcast_to(fixed, position.shape[:2])
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean valid and fixed masks')
        density = np.broadcast_to(np.asarray(density, np.float32), valid.shape)
        if (density[valid] < 0).any() or not np.isfinite(density[valid]).all():
            raise ValueError('expected finite nonnegative active density')
        coefficients = [np.broadcast_to(field, valid.shape) for field in material]
        args = (position, velocity, *coefficients, density, acceleration, valid, fixed,
                np.broadcast_to(np.asarray(dt, np.float32), fixed.shape))
        return SimpleNamespace(nenv=len(position), **dict(zip(self.reads, args, strict=True)))

    def run(self, *args, **kwargs):
        data = self.bind(*args, **kwargs)
        count, nodes = data.valid.shape[1], data.fixed.shape[1]
        matrix, local, vector = (count, 3, 3), (count, 4, 3), (nodes, 3)

        def empty(shape):
            return np.empty((data.nenv, *shape), np.float32)

        viscous = FemViscousForce(*(empty(matrix) for _ in range(5)), empty(local), empty(vector))
        loads = FemMassLoad(self.reference_volume.copy(), empty((count,)), empty((nodes,)), empty((nodes,)),
                            empty(local), empty(vector))
        nodal = FemNodalStep(*(empty(vector) for _ in range(4)))
        result = FemElasticStep(empty(matrix), empty(matrix), empty(matrix), empty(local), viscous, loads, nodal,
                                empty(vector))
        fields = (*result[:4], *viscous, *loads, *nodal, result.reaction)
        width = 128 * self.G
        for batch, ports in enumerate(self.batches(data)):
            outputs = self.simulate_batch(*ports)
            for field, tile in zip(fields, outputs[:-3], strict=True):
                if field is loads.volume:
                    field[:] = tile[0, 0, :, 0]
                    continue
                chunk = field[batch * width:(batch + 1) * width]
                chunk[:] = tile.reshape(width, *field.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    """Specialize connectivity and reference geometry, not material or step data."""
    volume, inverse = _reference(reference, tets)
    count, nodes = len(tets), len(reference)
    if not count:
        raise ValueError('expected nonempty tetrahedral mesh')
    cx = Context(G)
    inputs = (cx.temp(nodes, 3), cx.temp(nodes, 3), *(cx.temp(count, 1) for _ in range(5)), cx.temp(nodes, 3),
              cx.temp(count, 1, nl.int32), cx.temp(nodes, 1, nl.int32), cx.temp(nodes, 1))
    geometry, vertices = cx.temp(count, 13), cx.temp(4 * count, 3)
    gradients = inverse[:, :9]
    base = -gradients.reshape(count, 3, 3).sum(axis=1)
    values = np.concatenate((base, gradients, -volume[:, None]), axis=1)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    coordinates = np.broadcast_to(reference[tets.T.ravel()], cx.shapes[vertices.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, geometry, vertices, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 2 + len(outputs)

    @nki.jit
    def kernel(position, velocity, lame_lambda, lame_mu, bulk, shear, density, acceleration, valid, fixed, dt):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (position, velocity, lame_lambda, lame_mu, bulk, shear, density, acceleration, valid, fixed, dt,
                   _conv.shared_constant(constants), _conv.shared_constant(coordinates))
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return ElasticKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:len(inputs)], (np.float32,) * 8 + (np.int32, np.int32, np.float32),
                         reference_volume=volume)


def fem_elastic_step(reference, tets, *args, G=1, **kwargs):
    return build(reference, tets, G).run(*args, **kwargs)
