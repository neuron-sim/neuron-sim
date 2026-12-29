"""One resident tetrahedral creep and surface exchange step."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.core import fem_deformation_gradient
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_mat_mat, emit_mat_t
from neuron_sim.fem.thermal.fem_surface_radiation.kernel import _area
from neuron_sim.fem.thermal.fem_thermal_boundary.kernel import _exterior, _sum
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.fem.thermal.fem_thermal_creep.static import BINDING

FemThermalCreep = namedtuple('FemThermalCreep', BINDING.writes)


def _material(cx, tets, temperature, material_id, thresholds, parameters, bands):
    mean = gather_static(cx, temperature, tets[:, 0])
    for indices in tets.T[1:]:
        corner = gather_static(cx, temperature, indices)
        cx.issue('add', mean, mean, corner)
        cx.release(corner)
    cx.issue('scale', mean, mean, .25)
    band = cx.temp(*mean.shape, nl.int32)
    cx.issue('fill', band, band, 0)
    width = 3 * bands
    table = cx.binary('copy', parameters.cols(0, width))
    for index in range(1, parameters.shape[1] // width):
        mask = cx.binary('ge', material_id, index)
        for col in range(width):
            cx.issue('copy_if', table.cols(col), parameters.cols(index * width + col), mask)
        cx.release(mask)
    selected = cx.binary('copy', table.cols(0, 3))
    for index in range(1, bands):
        below = cx.binary('greater', thresholds.cols(index - 1), mean)
        passed = cx.temp(*mean.shape, nl.int32)
        cx.issue('le', passed, below, 0.)
        cx.issue('add', band, band, passed)
        for col in range(3):
            cx.issue('copy_if', selected.cols(col), table.cols(3 * index + col), passed)
        _release(cx, below, passed)
    cx.release(table)
    return mean, band, selected


def _strain(cx, tets, displacement, inverse):
    edges = cx.temp(len(tets), 9)
    for row, nodes in enumerate(tets.tolist()):
        base = displacement.rows(nodes[0], 1)
        for col, node in enumerate(nodes[1:]):
            cx.issue('sub', edges.rows(row, 1).cols(3 * col, 3), displacement.rows(node, 1), base)
    moved = emit_mat_t(cx, edges)
    gradient = emit_mat_mat(cx, moved, inverse)
    strain = emit_mat_t(cx, gradient)
    cx.issue('add', strain, strain, gradient)
    cx.issue('scale', strain, strain, .5)
    _release(cx, edges, moved, gradient)
    return strain


def _deviator(cx, tensor):
    first = tensor.cols(0)
    trace = cx.binary('add', first, tensor.cols(4))
    cx.issue('add', trace, trace, tensor.cols(8))
    mean = cx.binary('scale', trace, 1 / 3)
    equal = cx.binary('fill', first, 1.)
    for col in (4, 8):
        diff = cx.binary('sub', first, tensor.cols(col))
        cx.issue('abs', diff, diff)
        cx.issue('le', diff, diff, 0.)
        cx.issue('mul', equal, equal, diff)
        cx.release(diff)
    cx.issue('copy_if', mean, first, equal)
    dev = cx.binary('copy', tensor)
    for col in (0, 4, 8):
        cx.issue('sub', dev.cols(col), tensor.cols(col), mean)
    _release(cx, mean, equal)
    return dev, trace


def _creep(cx, strain, old, material, valid, dt, substeps, negative_volume):
    mask = _join(cx, *([valid] * 9))
    history = cx.select(mask, old, 0.)
    total = cx.select(mask, strain, 0.)
    stiffness = cx.binary('scale', material.cols(1), 2.)
    duration = cx.binary('scale', dt, 1 / substeps)
    step = cx.binary('mul_rows', material.cols(2), duration)
    work = cx.binary('fill', valid, 0.)
    for _ in range(substeps):
        elastic = cx.binary('sub', total, history)
        dev, trace = _deviator(cx, elastic)
        driving = _scale(cx, stiffness, dev)
        increment = _scale(cx, step, driving)
        cx.issue('mul', driving, driving, increment)
        energy = cx.temp(*work.shape)
        cx.issue('sum_cols', energy, driving)
        cx.issue('add', work, work, energy)
        _release(cx, elastic, dev, trace, driving, energy)
        trial = cx.binary('add', history, increment)
        projected, trace = _deviator(cx, trial)
        cx.issue('abs', increment, increment)
        still = cx.temp(*work.shape)
        cx.issue('sum_cols', still, increment)
        cx.issue('le', still, still, 0.)
        for col in range(9):
            cx.issue('copy_if', projected.cols(col), history.cols(col), still)
        _release(cx, trial, trace, increment, still, history)
        history = projected
    elastic = cx.binary('sub', total, history)
    updated = cx.select(mask, history, old)
    dev, pressure = _deviator(cx, elastic)
    stress = _scale(cx, stiffness, dev)
    cx.issue('mul', pressure, pressure, material.cols(0))
    for col in (0, 4, 8):
        cx.issue('add', stress.cols(col), stress.cols(col), pressure)
    cx.issue('mul', work, work, negative_volume)
    cx.issue('neg', work, work)
    _release(cx, mask, history, total, stiffness, duration, step, dev, pressure)
    return updated, elastic, stress, work


def _assemble(cx, nodes, indices, parts):
    result = cx.temp(nodes, parts[0].shape[1])
    cx.issue('fill', result, result, 0.)
    for row, corners in enumerate(indices.tolist()):
        for node, part in zip(corners, parts, strict=True):
            target = result.rows(node, 1)
            cx.issue('add', target, target, part.rows(row, 1))
    return result


def _surface(cx, faces, current, temperature, ambient, coefficient, dt, insulated):
    if not len(faces):
        return tuple(cx.binary('fill', field, 0.) for field in (ambient, ambient, temperature, dt))
    area = _area(cx, current, faces)
    scale = cx.binary('mul', area, coefficient)
    zero = cx.binary('fill', scale, 0.)
    cx.issue('copy_if', scale, zero, insulated)
    cx.issue('mul_rows', scale, scale, dt)
    cx.issue('scale', scale, scale, 1 / 12)
    delta = [gather_static(cx, temperature, indices) for indices in faces.T]
    for part in delta:
        cx.issue('sub', part, ambient, part)
        cx.issue('add', zero, zero, part)
    face = cx.binary('fill', scale, 0.)
    for part in delta:
        cx.issue('add', part, part, zero)
        cx.issue('mul', part, part, scale)
        cx.issue('add', face, face, part)
    surface = _assemble(cx, temperature.shape[0], faces, delta)
    environment = _sum(cx, face)
    cx.issue('neg', environment, environment)
    _release(cx, scale, zero, *delta)
    return area, face, surface, environment


def emit(cx, tets, faces, bands, substeps, reference, geometry, current, creep_strain, temperature,
         capacity, material_id, thresholds, parameters, fraction, ambient, coefficient, dt, valid, fixed, insulated):
    mean, band, material = _material(cx, tets, temperature, material_id, thresholds, parameters, bands)
    displacement = cx.binary('sub', current, reference)
    strain = _strain(cx, tets, displacement, geometry.cols(3, 9))
    cx.release(displacement)
    history, elastic, stress, work = _creep(cx, strain, creep_strain, material, valid, dt, substeps, geometry.cols(12))
    _release(cx, material, strain)
    local = fem_element_force.emit(cx, stress, valid, geometry)
    nodes = current.shape[0]
    force = _assemble(cx, nodes, tets, [local.cols(col, 3) for col in range(0, 12, 3)])
    recovered = cx.binary('mul', fraction, work)
    quarter = cx.binary('scale', recovered, .25)
    creep = _assemble(cx, nodes, tets, [quarter] * 4)
    cx.release(quarter)
    area, face, surface, environment = _surface(cx, faces, current, temperature, ambient, coefficient, dt, insulated)
    heat = cx.binary('add', creep, surface)
    support = cx.select(fixed, heat, 0.)
    ones = cx.binary('fill', capacity, 1.)
    safe = cx.select(fixed, ones, capacity)
    updated = emit_div(cx, heat, safe)
    cx.issue('add', updated, temperature, updated)
    unchanged = cx.binary('abs', heat)
    cx.issue('le', unchanged, unchanged, 0.)
    cx.issue('copy_if', updated, temperature, unchanged)
    cx.issue('copy_if', updated, temperature, fixed)
    _release(cx, ones, safe, unchanged)
    return (mean, band, history, elastic, stress, work, local, force, recovered, creep, area, face, surface,
            heat, environment, support, updated)


@dataclass(kw_only=True)
class ThermalCreepKernel(Kernel):
    face_count: int
    table_shape: tuple

    def run(self, current, creep_strain, temperature, capacity, material_id, thresholds, parameters,
            fraction, ambient, coefficient, dt, valid=True, fixed=False, insulated=False):
        batch = len(current)
        nodes, count = self.shapes[0][2], self.shapes[1][2]
        nodal, element, face = (batch, nodes), (batch, count), (batch, self.face_count)
        if (not batch or current.shape != (*nodal, 3) or temperature.shape != nodal
                or creep_strain.shape != (*element, 3, 3)):
            raise ValueError('expected batched positions, temperatures and element histories')
        if any(field.dtype != np.float32 for field in (current, temperature, creep_strain)):
            raise TypeError('expected float32 state')
        material_id = np.asarray(material_id)
        thresholds = np.asarray(thresholds, np.float32)
        parameters = np.asarray(parameters, np.float32)
        if (material_id.shape != (count,) or material_id.dtype.kind not in 'iu'
                or (material_id < 0).any() or (material_id >= self.table_shape[0]).any()):
            raise ValueError('invalid material indices')
        if (thresholds.shape != (self.table_shape[1] - 1,) or not np.isfinite(thresholds).all()
                or (thresholds[1:] <= thresholds[:-1]).any()):
            raise ValueError('expected increasing finite thresholds')
        if parameters.shape != self.table_shape or not np.isfinite(parameters).all() or (parameters < 0).any():
            raise ValueError('invalid parameter table')
        valid, fixed, insulated = (np.broadcast_to(value, shape) for value, shape in
                                   ((valid, element), (fixed, nodal), (insulated, face)))
        if any(mask.dtype != np.bool_ for mask in (valid, fixed, insulated)):
            raise TypeError('expected boolean masks')
        capacity = np.broadcast_to(np.asarray(capacity, np.float32), nodal)
        fraction = np.broadcast_to(np.asarray(fraction, np.float32), element)
        if not np.isfinite(temperature).all() or not (np.isfinite(capacity[~fixed]) & (capacity[~fixed] > 0)).all():
            raise ValueError('invalid temperature or free capacity')
        if not ((fraction >= 0) & (fraction <= 1)).all() or np.shape(dt) or not np.isfinite(dt) or dt < 0:
            raise ValueError('invalid recovery fraction or time step')
        ambient, coefficient = (np.broadcast_to(value, face) for value in (ambient, coefficient))
        if (coefficient < 0).any():
            raise ValueError('negative exchange coefficient')
        if not self.face_count:
            ambient = coefficient = insulated = np.zeros((batch, 1), np.float32)
        limits = np.broadcast_to(thresholds if thresholds.size else 0, (*element, max(1, thresholds.size)))
        data = SimpleNamespace(nenv=batch, current=current, creep_strain=creep_strain, temperature=temperature,
                               capacity=capacity, material_id=np.broadcast_to(material_id, element),
                               thresholds=limits, parameters=np.broadcast_to(parameters, (*element, *parameters.shape)),
                               fraction=fraction,
                               ambient=ambient, coefficient=coefficient, dt=np.broadcast_to(dt, (batch,)),
                               valid=valid, fixed=fixed, insulated=insulated)
        matrix = (*element, 3, 3)
        sizes = (element, element, matrix, matrix, matrix, element, (*element, 4, 3), current.shape, element,
                 nodal, face, face, nodal, nodal, (batch,), nodal, nodal)
        results = FemThermalCreep(*(np.empty(size, np.int64 if name == 'band' else np.float32)
                                    for name, size in zip(self.writes, sizes, strict=True)))
        width = 128 * self.G
        for index, args in enumerate(self.batches(data)):
            for target, output in zip(results, self.simulate_batch(*args), strict=True):
                chunk = target[index * width:(index + 1) * width]
                if chunk.size:
                    chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
        return results


def build(reference, tets, faces, table_shape, substeps, G=1):
    volume, inverse = fem_deformation_gradient._reference(reference, tets)
    nodes, count = len(reference), len(tets)
    if not count or len(_exterior(tets, faces, nodes)) != len(faces):
        raise ValueError('expected a nonempty mesh and exterior faces')
    if not isinstance(substeps, (int, np.integer)) or isinstance(substeps, bool) or substeps < 1:
        raise ValueError('expected positive integer substeps')
    materials, bands, width = table_shape
    if materials < 1 or bands < 1 or width != 3:
        raise ValueError('expected parameters (material, band, 3)')
    cx = Context(G)
    node, tet, face = (nodes, 1), (count, 1), (max(1, len(faces)), 1)
    sizes = ((nodes, 3), (count, 9), node, node, tet, (count, max(1, bands - 1)), (count, materials * bands * 3),
             tet, face, face, (1, 1), tet, node, face)
    names = tuple(name for name in BINDING.reads if name not in ('reference', 'tets', 'faces', 'substeps'))
    integers = ('material_id', 'valid', 'fixed', 'insulated')
    inputs = [cx.temp(*size, nl.int32 if name in integers else nl.float32)
              for name, size in zip(names, sizes, strict=True)]
    rest, geometry = cx.temp(nodes, 3), cx.temp(count, 13)
    gradients = inverse[:, :9]
    first = -gradients.reshape(count, 3, 3).sum(axis=1)
    values = np.concatenate((first, gradients, -volume[:, None]), axis=1)
    positions = np.broadcast_to(reference, cx.shapes[rest.slot]).copy()
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, faces, bands, substeps, rest, geometry, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    num_inputs = len(inputs)
    cx.instructions['DMA'] = num_inputs + 2 + len(outputs)

    @nki.jit
    def kernel(current, creep_strain, temperature, capacity, material_id, thresholds, parameters, fraction,
               ambient, coefficient, dt, valid, fixed, insulated):
        sources = (current, creep_strain, temperature, capacity, material_id, thresholds, parameters,
                   fraction, ambient, coefficient, dt, valid, fixed, insulated)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(num_inputs):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        nisa.dma_copy(dst=slots[num_inputs], src=_conv.shared_constant(positions))
        nisa.dma_copy(dst=slots[num_inputs + 1], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    input_dtypes = tuple(np.int32 if name in integers else np.float32 for name in names)
    return ThermalCreepKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                              kernel, shapes[:num_inputs], input_dtypes, names, face_count=len(faces),
                              table_shape=tuple(table_shape))


def fem_thermal_creep(reference, tets, current, creep_strain, temperature, capacity, material_id,
                      thresholds, parameters, fraction, faces, ambient, coefficient, dt, substeps,
                      valid=True, fixed=False, insulated=False, *, G=1):
    program = build(reference, tets, faces, np.shape(parameters), substeps, G)
    return program.run(current, creep_strain, temperature, capacity, material_id, thresholds, parameters,
                       fraction, ambient, coefficient, dt, valid, fixed, insulated)
