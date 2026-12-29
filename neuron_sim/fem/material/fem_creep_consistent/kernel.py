"""Small-strain creep and constrained consistent mass in one resident NKI graph."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime.conv import Context, Kernel
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.material.fem_element_force.kernel import emit as element_force
from neuron_sim.fem.material.fem_creep_consistent.static import BINDING

FemCreepConsistent = namedtuple('FemCreepConsistent', BINDING.writes)


def _strain(cx, tets, rest, geometry):
    displacement = cx.binary('sub', cx.fields['position'], rest)
    edges = cx.temp(len(tets), 9)
    for row, nodes in enumerate(tets):
        base = displacement.rows(nodes[0], 1)
        for corner, node in enumerate(nodes[1:]):
            cx.issue('sub', edges.rows(row, 1).cols(3 * corner, 3), displacement.rows(node, 1), base)
    moved = emit_mat_t(cx, edges)
    gradient = emit_mat_mat(cx, moved, geometry.cols(3, 9))
    strain = emit_mat_t(cx, gradient)
    cx.issue('add', strain, strain, gradient)
    cx.issue('scale', strain, strain, .5)
    _release(cx, displacement, edges, moved, gradient)
    return strain


def _deviator(cx, tensor):
    """Subtract the mean in place, preserving exact zero for spherical inputs."""
    first = tensor.cols(0)
    trace = cx.binary('add', first, tensor.cols(4))
    cx.issue('add', trace, trace, tensor.cols(8))
    mean = cx.binary('scale', trace, 1 / 3)
    differences = [cx.binary('sub', first, tensor.cols(index)) for index in (4, 8)]
    for delta in differences:
        cx.issue('abs', delta, delta)
    cx.issue('add', differences[0], *differences)
    cx.issue('le', differences[0], differences[0], 0.)
    cx.issue('copy_if', mean, first, differences[0])
    for index in (0, 4, 8):
        cx.issue('sub', tensor.cols(index), tensor.cols(index), mean)
    _release(cx, mean, *differences)
    return trace


def _material(cx, strain, geometry, substeps):
    valid = cx.fields['valid']
    history = cx.binary('copy', cx.fields['creep_strain'])
    elements = strain.shape[0]
    work = cx.temp(elements, 1)
    cx.issue('fill', work, work, 0.)
    stiffness, step = geometry.cols(14), geometry.cols(15)
    for _ in range(substeps):
        deviator = cx.binary('sub', strain, history)
        cx.release(_deviator(cx, deviator))
        driving = _scale(cx, stiffness, deviator)
        increment = _scale(cx, step, driving)
        cx.issue('mul', driving, driving, increment)
        total = cx.temp(elements, 1)
        cx.issue('sum_cols', total, driving)
        cx.issue('add', work, work, total)
        cx.issue('add', deviator, history, increment)
        cx.release(_deviator(cx, deviator))
        cx.issue('abs', increment, increment)
        cx.issue('sum_cols', total, increment)
        moving = cx.select(valid, total, 0.)
        cx.issue('fill', total, total, 0.)
        cx.issue('greater', moving, moving, total)
        for index in range(9):
            cx.issue('copy_if', history.cols(index), deviator.cols(index), moving)
        _release(cx, deviator, driving, increment, total, moving)
    cx.issue('mul', work, work, geometry.cols(12))
    cx.issue('neg', work, work)
    dissipation = cx.select(valid, work, 0.)
    raw = cx.binary('sub', strain, history)
    elastic = cx.binary('fill', raw, 0.)
    for index in range(9):
        cx.issue('copy_if', elastic.cols(index), raw.cols(index), valid)
    deviator = cx.binary('copy', elastic)
    pressure = _deviator(cx, deviator)
    cx.issue('mul', pressure, pressure, geometry.cols(13))
    stress = _scale(cx, stiffness, deviator)
    for index in (0, 4, 8):
        cx.issue('add', stress.cols(index), stress.cols(index), pressure)
    _release(cx, work, raw, deviator, pressure)
    return history, elastic, stress, dissipation


def _assemble(cx, tets, geometry, local, nodes):
    nodal = cx.temp(nodes, 3)
    matrix = cx.temp(nodes, nodes)
    for tile in (nodal, matrix):
        cx.issue('fill', tile, tile, 0.)
    weight = cx.select(cx.fields['valid'], geometry.cols(16), 0.)
    diagonal = cx.binary('scale', weight, 2.)
    for elem, indices in enumerate(tets):
        for corner, node in enumerate(indices):
            row = nodal.rows(node, 1)
            cx.issue('add', row, row, local.rows(elem, 1).cols(3 * corner, 3))
            for other in indices:
                entry = matrix.rows(node, 1).cols(other)
                coefficient = diagonal if node == other else weight
                cx.issue('add', entry, entry, coefficient.rows(elem, 1))
    _release(cx, weight, diagonal)
    return nodal, matrix


def _multiply(cx, dest, matrix, column, *, transpose=False):
    """Broadcast one strided vector across rows or columns of a square tile."""
    size = matrix.shape[0]
    stride = cx.shapes[column.slot][-1]
    pattern = _chol._pattern
    _chol._binary(cx, 'broadcast_mul', pattern(cx, dest, size, size, size, 1),
                  pattern(cx, matrix, size, size, size, 1),
                  pattern(cx, column, size, size, 0 if transpose else stride, stride if transpose else 0))


def _action(cx, matrix, vector):
    product = cx.temp(*matrix.shape)
    result = cx.temp(*vector.shape)
    for axis in range(3):
        _multiply(cx, product, matrix, vector.cols(axis), transpose=True)
        cx.issue('sum_cols', result.cols(axis), product)
    cx.release(product)
    return result


def _dynamics(cx, matrix, nodal, dt):
    nodes = matrix.shape[0]
    position, velocity, load, _, _, fixed, target = (cx.fields[name] for name in BINDING.reads)
    diagonal = cx.temp(nodes, 1)
    for node in range(nodes):
        cx.issue('copy', diagonal.rows(node, 1), matrix.rows(node, 1).cols(node))
    unsupported = cx.binary('le', diagonal, 0.)
    supported = cx.binary('le', unsupported, 0.)
    massive = _join(cx, supported, supported, supported)
    zero = cx.binary('fill', massive, 0.)
    free = cx.select(fixed, zero, massive)
    fixed_valid = cx.select(fixed, massive, 0.)
    delta = cx.binary('sub', target, velocity)
    acceleration = cx.select(fixed, delta, 0.)
    cx.issue('scale', acceleration, acceleration, 1 / dt)
    force = cx.binary('add', nodal, load)
    rhs = _action(cx, matrix, acceleration)
    cx.issue('sub', rhs, force, rhs)
    _release(cx, diagonal, unsupported, supported, massive, zero, delta)
    reduced = cx.temp(nodes, nodes)
    for axis in range(3):
        active = free.cols(axis)
        _multiply(cx, reduced, matrix, active)
        _multiply(cx, reduced, reduced, active, transpose=True)
        inactive = cx.binary('le', active, 0.)
        for node in range(nodes):
            pivot = reduced.rows(node, 1).cols(node)
            cx.issue('add', pivot, pivot, inactive.rows(node, 1))
        cx.release(inactive)
        solution = cx.select(active, rhs.cols(axis), 0.)
        inverse, failed = _chol.emit_factor(cx, reduced)
        _chol.emit_solve(cx, reduced, inverse, solution)
        cx.issue('copy_if', acceleration.cols(axis), solution, active)
        _release(cx, solution, inverse, failed)
    _release(cx, reduced, rhs)
    inertia = _action(cx, matrix, acceleration)
    residual = cx.binary('sub', inertia, force)
    reaction = cx.select(fixed_valid, residual, 0.)
    speed = cx.binary('scale', acceleration, dt)
    cx.issue('add', speed, velocity, speed)
    next_velocity = cx.select(free, speed, velocity)
    cx.issue('copy_if', next_velocity, target, fixed)
    shift = cx.binary('scale', next_velocity, dt)
    cx.issue('add', shift, position, shift)
    next_position = cx.select(free, shift, position)
    cx.issue('copy_if', next_position, shift, fixed)
    masks = (cx.temp(nodes, 3, nl.int32), cx.temp(nodes, 3, nl.int32))
    for dest, source in zip(masks, (free, fixed_valid), strict=True):
        cx.issue('copy', dest, source)
    _release(cx, force, residual, speed, shift, free, fixed_valid)
    return next_position, next_velocity, acceleration, inertia, reaction, *masks


def emit(cx, tets, rest, geometry, dt, substeps):
    strain = _strain(cx, tets, rest, geometry)
    material = _material(cx, strain, geometry, substeps)
    cx.release(strain)
    local = element_force(cx, material[2], cx.fields['valid'], geometry)
    nodal, matrix = _assemble(cx, tets, geometry, local, rest.shape[0])
    position, velocity, *response = _dynamics(cx, matrix, nodal, dt)
    cx.release(matrix)
    return position, velocity, *material, local, nodal, *response


@dataclass(kw_only=True)
class CreepKernel(Kernel):
    invalid_material: np.ndarray

    def run(self, position, velocity, external_force, creep_strain, valid=True, fixed=False,
            prescribed_velocity=0, *, launch=None):
        count = len(position)
        vectors = (count, *self.shapes[0][2:])
        elements = (count, len(self.invalid_material))
        history = (*elements, 3, 3)
        fields = position, velocity, external_force
        if any(field.shape != vectors for field in fields) or creep_strain.shape != history:
            raise ValueError('expected matching node vectors and (env, tet, 3, 3) history')
        if any(field.dtype != np.float32 for field in (position, velocity, external_force, creep_strain)):
            raise TypeError('expected float32 fields')
        valid = np.broadcast_to(valid, elements)
        fixed = np.broadcast_to(fixed, vectors)
        if valid.dtype != bool or fixed.dtype != bool:
            raise TypeError('expected boolean masks')
        if (valid & self.invalid_material).any():
            raise ValueError('expected finite nonnegative active material and density')
        target = np.broadcast_to(np.asarray(prescribed_velocity, np.float32), vectors)
        fields = (position, velocity, external_force, creep_strain, valid, fixed, target)
        data = SimpleNamespace(nenv=count, **dict(zip(self.reads, fields, strict=True)))
        shapes = (vectors, vectors, history, history, history, elements, (*elements, 4, 3), *(vectors,) * 6)
        result = FemCreepConsistent(*(np.empty(shape, bool if name in ('free', 'fixed_valid') else np.float32)
                                      for name, shape in zip(self.writes, shapes, strict=True)))
        execute = self.simulate_batch if launch is None else launch
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for dest, source in zip(result, execute(*args), strict=True):
                chunk = dest[batch * width:(batch + 1) * width]
                chunk[:] = source.reshape(width, *dest.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, density, bulk, shear, mobility, dt, substeps, G=1):
    volume, inverse = _reference(reference, tets)
    nodes, elements = len(reference), len(tets)
    if not isinstance(dt, (float, int, np.floating, np.integer)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive dt')
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError('expected positive integer substeps')
    for parameter in (bulk, shear, mobility):
        if parameter.shape != (elements,) or parameter.dtype != np.float32:
            raise ValueError('expected float32 material (tet,)')
    density = np.broadcast_to(np.asarray(density, np.float32), (elements,))
    parameters = np.stack((density, bulk, shear, mobility))
    invalid = (~np.isfinite(parameters) | (parameters < 0)).any(axis=0)
    parameters[:, invalid] = 0
    density, bulk, shear, mobility = parameters
    gradients = inverse[:, :9]
    base = -gradients.reshape(elements, 3, 3).sum(axis=1)
    coefficients = np.stack((-volume, bulk, 2 * shear, np.float32(dt / substeps) * mobility,
                             density * volume * np.float32(.05)), axis=1)
    values = np.concatenate((base, gradients, coefficients), axis=1)
    cx = Context(G)
    sizes = [(nodes, 3)] * 3 + [(elements, 9), (elements, 1), (nodes, 3), (nodes, 3)]
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('valid', 'fixed') else nl.float32)
    rest, geometry = cx.temp(nodes, 3), cx.temp(elements, 17)
    coords = np.broadcast_to(reference, cx.shapes[rest.slot]).copy()
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets.tolist(), rest, geometry, float(np.float32(dt)), int(substeps)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + 2 + len(outputs)

    @nki.jit
    def kernel(position, velocity, external_force, creep_strain, valid, fixed, prescribed_velocity):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (position, velocity, external_force, creep_strain, valid, fixed, prescribed_velocity)
        for index in range(7):
            nisa.dma_copy(dst=slots[index], src=args[index])
        nisa.dma_copy(dst=slots[7], src=_conv.shared_constant(coords))
        nisa.dma_copy(dst=slots[8], src=_conv.shared_constant(constants))
        _chol.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in ('valid', 'fixed') else np.float32 for name in BINDING.reads)
    return CreepKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:7], types, invalid_material=invalid)


def fem_creep_consistent(reference, tets, density, bulk, shear, mobility, dt, substeps, position, velocity,
                         external_force, creep_strain, valid=True, fixed=False, prescribed_velocity=0, *, G=1):
    return build(reference, tets, density, bulk, shear, mobility, dt, substeps, G).run(
        position, velocity, external_force, creep_strain, valid, fixed, prescribed_velocity)
