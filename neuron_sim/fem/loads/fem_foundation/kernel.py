"""Bilateral spring and dashpot integration on a static triangular boundary."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.types import Binding

BINDING = Binding(
    'fem_foundation',
    ('position', 'velocity', 'support_reference', 'support_displacement', 'support_velocity', 'stiffness', 'damping'),
    ('displacement', 'relative_velocity', 'traction', 'external_force', 'support_reaction',
     'elastic_energy', 'dissipation'),
)
FemFoundation = namedtuple('FemFoundation', BINDING.writes)


def _interpolate(cx, field, faces, factors):
    result = cx.temp(len(faces), 3)
    for corner, weight in enumerate(factors):
        values = gather_static(cx, field, faces[:, corner])
        if corner == 0:
            cx.issue('mul', result, values, weight)
        else:
            cx.issue('mul', values, values, weight)
            cx.issue('add', result, result, values)
        cx.release(values)
    return result


def _integral(cx, area, response, relative):
    work = cx.binary('mul', area, response)
    cx.issue('mul', work, work, relative)
    rows = cx.temp(work.shape[0], 1)
    cx.issue('sum_cols', rows, work)
    cx.release(work)
    total = cx.temp(1, 1)
    cx.issue('copy', total, rows.rows(0, 1))
    for point in range(1, rows.shape[0]):
        cx.issue('add', total, total, rows.rows(point, 1))
    cx.release(rows)
    return total


def emit(cx, faces, geometry, position, velocity, reference, translation, speed, stiffness, damping):
    """Borrow resident state and quadrature tiles; return seven fresh output tiles."""
    if not len(faces):
        outputs = [cx.temp(*shape) for shape in (
            reference.shape, reference.shape, reference.shape, position.shape, reference.shape, (1, 1), (1, 1),
        )]
        for tile in outputs:
            cx.issue('fill', tile, tile, 0.)
        return tuple(outputs)
    factors = [geometry.cols(offset, 3) for offset in (0, 3, 6)]
    area = geometry.cols(9, 3)
    displacement = _interpolate(cx, position, faces, factors)
    anchor = cx.binary('add', reference, translation)
    cx.issue('sub', displacement, displacement, anchor)
    cx.release(anchor)
    rate = _interpolate(cx, velocity, faces, factors)
    cx.issue('sub', rate, rate, speed)
    spring = cx.binary('mul', stiffness, displacement)
    drag = cx.binary('mul', damping, rate)
    traction = cx.binary('neg', spring)
    cx.issue('sub', traction, traction, drag)
    energy = _integral(cx, area, spring, displacement)
    cx.issue('scale', energy, energy, 0.5)
    cx.release(spring)
    dissipation = _integral(cx, area, drag, rate)
    cx.release(drag)

    point_force = cx.binary('mul', area, traction)
    external = cx.temp(*position.shape)
    cx.issue('fill', external, external, 0.)
    contributions = [cx.binary('mul', point_force, weight) for weight in factors]
    for point, face in enumerate(faces):
        for corner, node in enumerate(face):
            target = external.rows(int(node), 1)
            cx.issue('add', target, target, contributions[corner].rows(point, 1))
    for tile in contributions:
        cx.release(tile)
    cx.issue('neg', point_force, point_force)
    return displacement, rate, traction, external, point_force, energy, dissipation


@dataclass
class FoundationKernel(Kernel):
    empty_boundary: bool = False

    def frame(self, position, velocity, support_reference, support_displacement, support_velocity, stiffness, damping):
        """Validate and broadcast runtime inputs, without computing any loads."""
        nodes = self.shapes[0][2]
        points = 0 if self.empty_boundary else self.shapes[2][2]
        if position.shape != (len(position), nodes, 3) or velocity.shape != position.shape:
            raise ValueError('expected matching nodal states (env, node, 3)')
        if position.dtype != np.float32 or velocity.dtype != np.float32:
            raise TypeError('expected float32 nodal states')
        data = SimpleNamespace(nenv=len(position), position=position, velocity=velocity)
        fields = support_reference, support_displacement, support_velocity, stiffness, damping
        for name, value in zip(self.reads[2:], fields, strict=True):
            field = np.broadcast_to(np.asarray(value, np.float32), (data.nenv, points, 3))
            if name in ('stiffness', 'damping') and not (np.isfinite(field) & (field >= 0)).all():
                raise ValueError('expected finite nonnegative coefficients')
            setattr(data, name, field if points else np.zeros((data.nenv, 1, 3), np.float32))
        return data

    def run(self, *args, **kwargs):
        data = self.frame(*args, **kwargs)
        point_shape = data.support_reference.shape
        result = FemFoundation(*(np.empty(shape, np.float32) for shape in (
            point_shape, point_shape, point_shape, data.position.shape, point_shape, (data.nenv,), (data.nenv,),
        )))
        width = 128 * self.G
        for batch, inputs in enumerate(self.batches(data)):
            outputs = self.simulate_batch(*inputs)
            for field, tile in zip(result, outputs, strict=True):
                chunk = field[batch * width:(batch + 1) * width]
                chunk[:] = tile.reshape(width, *field.shape[1:])[:len(chunk)]
        return self.trim_boundary(result)

    def trim_boundary(self, result):
        """Remove the physical placeholder row used for zero-length point fields."""
        if not self.empty_boundary:
            return result
        return FemFoundation(result.displacement[:, :0], result.relative_velocity[:, :0], result.traction[:, :0],
                             result.external_force, result.support_reaction[:, :0], result.elastic_energy,
                             result.dissipation)


def build(faces, weights, area, nnode, G=1):
    """Specialize only topology and reference quadrature; node count includes unused nodes."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (point, 3)')
    if (faces < 0).any() or (faces >= nnode).any():
        raise IndexError('boundary node index out of range')
    weights = np.asarray(weights, np.float32)
    if weights.shape != faces.shape or (weights < 0).any() or not (
        abs(weights.sum(axis=1) - 1) <= 8 * np.finfo(np.float32).eps
    ).all():
        raise ValueError('expected barycentric weights (point, 3)')
    points = len(faces)
    area = np.broadcast_to(np.asarray(area, np.float32), (points,))
    if not (np.isfinite(area) & (area >= 0)).all():
        raise ValueError('expected finite nonnegative area')
    cx = Context(G)
    rows = max(points, 1)
    inputs = [cx.temp(nnode, 3) for _ in range(2)] + [cx.temp(rows, 3) for _ in range(5)]
    geometry = cx.temp(rows, 12)
    quadrature = np.concatenate((weights, area[:, None]), axis=1)
    values = np.zeros((rows, 4, 3), np.float32)
    values[:points] = quadrature[:, :, None]
    constants = np.broadcast_to(values.reshape(rows, 12), cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, faces, geometry, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(position, velocity, support_reference, support_displacement, support_velocity, stiffness, damping):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (position, velocity, support_reference, support_displacement, support_velocity, stiffness, damping)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[7], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return FoundationKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:len(inputs)], empty_boundary=not points)


def fem_foundation(faces, weights, area, position, velocity, support_reference, support_displacement,
                   support_velocity, stiffness, damping, *, G=1):
    return build(faces, weights, area, position.shape[1], G).run(
        position, velocity, support_reference, support_displacement, support_velocity, stiffness, damping,
    )
