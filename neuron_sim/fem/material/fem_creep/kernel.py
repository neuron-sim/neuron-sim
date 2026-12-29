"""Small-strain tetrahedral creep with resident history across fixed frames."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.types import Binding


class FemCreep(NamedTuple):
    creep_strain: np.ndarray
    elastic_strain: np.ndarray
    stress: np.ndarray
    dissipation: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


BINDING = Binding('fem_creep', ('current', 'creep_strain', 'bulk', 'shear', 'mobility', 'dt', 'valid'),
                  FemCreep._fields)


def _deviate(cx, tensor):
    """Remove the mean in place, preserving exact spherical cancellation; return trace."""
    first, second, third = (tensor.cols(index) for index in (0, 4, 8))
    trace = cx.binary('add', first, second)
    cx.issue('add', trace, trace, third)
    mean = cx.binary('scale', trace, 1. / 3.)
    differences = cx.temp(tensor.shape[0], 2)
    cx.issue('sub', differences.cols(0), first, second)
    cx.issue('sub', differences.cols(1), first, third)
    cx.issue('mask_bits', differences, differences, 0x7fffffff)
    spread = cx.temp(*trace.shape)
    cx.issue('sum_cols', spread, differences)
    spherical = cx.temp(*trace.shape, nl.int32)
    cx.issue('le', spherical, spread, 0.)
    cx.issue('copy_if', mean, first, spherical)
    for diagonal in (first, second, third):
        cx.issue('sub', diagonal, diagonal, mean)
    _release(cx, mean, differences, spread, spherical)
    return trace


def _strain(cx, tets, reference, geometry, current):
    displacement = cx.binary('sub', current, reference)
    edges = cx.temp(len(tets), 9)
    for row, (base, *nodes) in enumerate(tets.tolist()):
        for axis, node in enumerate(nodes):
            cx.issue('sub', edges.rows(row, 1).cols(3 * axis, 3),
                     displacement.rows(node, 1), displacement.rows(base, 1))
    moved = emit_mat_t(cx, edges)
    _release(cx, displacement, edges)
    gradient = emit_mat_mat(cx, moved, geometry.cols(3, 9))
    transpose = emit_mat_t(cx, gradient)
    cx.issue('add', gradient, gradient, transpose)
    cx.issue('scale', gradient, gradient, .5)
    _release(cx, moved, transpose)
    return gradient


def _masked(cx, value, valid):
    result = cx.binary('fill', value, 0.)
    for index in range(value.shape[1]):
        cx.issue('copy_if', result.cols(index), value.cols(index), valid)
    return result


def emit(cx, tets, reference, geometry, substeps, current, creep_strain, bulk, shear, mobility, dt, valid):
    """Borrow one frame's inputs and return six resident tiles in binding order."""
    strain = _strain(cx, tets, reference, geometry, current)
    history = cx.binary('copy', creep_strain)
    stiffness = cx.binary('scale', shear, 2.)
    step = cx.binary('scale', dt, 1. / substeps)
    cx.issue('mul', step, step, mobility)
    work = cx.binary('fill', dt, 0.)
    zero = cx.binary('fill', dt, 0.)
    for _ in range(substeps):
        residual = cx.binary('sub', strain, history)
        cx.release(_deviate(cx, residual))
        driving = _scale(cx, stiffness, residual)
        cx.release(residual)
        increment = _scale(cx, step, driving)
        cx.issue('mul', driving, driving, increment)
        amount = cx.temp(*work.shape)
        cx.issue('sum_cols', amount, driving)
        cx.issue('add', work, work, amount)
        candidate = cx.binary('add', history, increment)
        cx.release(_deviate(cx, candidate))
        cx.issue('mask_bits', increment, increment, 0x7fffffff)
        cx.issue('sum_cols', amount, increment)
        moving = cx.temp(*work.shape, nl.int32)
        cx.issue('greater', moving, amount, zero)
        cx.issue('mul', moving, moving, valid)
        for index in range(9):
            cx.issue('copy_if', history.cols(index), candidate.cols(index), moving)
        _release(cx, amount, moving, driving, increment, candidate)
    _release(cx, zero, step)
    cx.issue('mul', work, work, geometry.cols(12))
    cx.issue('neg', work, work)
    dissipation = cx.select(valid, work, 0.)
    residual = cx.binary('sub', strain, history)
    elastic = _masked(cx, residual, valid)
    pressure = _deviate(cx, residual)
    cx.issue('mul', pressure, pressure, bulk)
    total = _scale(cx, stiffness, residual)
    for index in (0, 4, 8):
        cx.issue('add', total.cols(index), total.cols(index), pressure)
    stress = _masked(cx, total, valid)
    _release(cx, work, strain, residual, pressure, stiffness, total)
    forces = fem_element_force.emit(cx, stress, valid, geometry)
    local = _masked(cx, forces, valid)
    cx.release(forces)
    nodal = cx.binary('fill', current, 0.)
    for row, nodes in enumerate(tets.tolist()):
        for vertex, node in enumerate(nodes):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, local.rows(row, 1).cols(3 * vertex, 3))
    return history, elastic, stress, dissipation, local, nodal


@dataclass(kw_only=True)
class CreepKernel(Kernel):
    frames: int

    def run(self, current, creep_strain, bulk, shear, mobility, dt, valid=True, *, launch=None):
        """For multiple frames current, valid and outputs have a frame axis after env."""
        batch = (len(current),)
        prefix = batch if self.frames == 1 else (*batch, self.frames)
        rows = self.shapes[1][2]
        if current.shape != (*prefix, self.shapes[0][2] // self.frames, 3):
            raise ValueError('expected current (env, [frame,] node, 3)')
        if creep_strain.shape != (*batch, rows, 3, 3):
            raise ValueError('expected creep strain (env, tet, 3, 3)')
        materials = bulk, shear, mobility
        if any(field.dtype != np.float32 for field in (current, creep_strain, *materials)):
            raise TypeError('expected float32 inputs')
        valid = np.broadcast_to(valid, (*prefix, rows))
        if valid.dtype != np.bool_:
            raise TypeError('expected boolean validity')
        used = valid.any(axis=tuple(range(len(prefix))))
        for field in materials:
            if field.shape != (rows,) or not np.isfinite(field[used]).all() or (field[used] < 0).any():
                raise ValueError('expected finite nonnegative material parameters per used tet')
        dt = np.asarray(dt, dtype=np.float32)
        if dt.ndim or not np.isfinite(dt) or dt < 0:
            raise ValueError('expected finite nonnegative scalar dt')
        fields = (current, creep_strain, *(np.broadcast_to(value, (*batch, rows)) for value in (*materials, dt)), valid)
        data = SimpleNamespace(nenv=len(current), **dict(zip(self.reads, fields, strict=True)))
        shape = (*prefix, rows)
        result = FemCreep(*(np.empty((*shape, 3, 3), np.float32) for _ in range(3)), np.empty(shape, np.float32),
                          np.empty((*shape, 4, 3), np.float32), np.zeros_like(current))
        if not rows:
            return result
        execute = self.simulate_batch if launch is None else launch
        width = 128 * self.G
        for index, args in enumerate(self.batches(data)):
            for target, output in zip(result, execute(*args), strict=True):
                chunk = target[index * width:(index + 1) * width]
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, substeps, G=1, *, frames=1):
    """Specialize the mesh and static iteration counts, not the runtime state."""
    for count in (substeps, frames):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1:
            raise ValueError('expected positive integer substeps and frames')
    substeps, frames = int(substeps), int(frames)
    volume, inverse = _reference(reference, tets)
    nodes, rows = len(reference), len(tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(rows, 3, 3).sum(axis=1)
    values = np.concatenate((base, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    inputs = (cx.temp(frames * nodes, 3), cx.temp(rows, 9), *(cx.temp(rows, 1) for _ in range(4)),
              cx.temp(frames * rows, 1, nl.int32))
    rest, geometry = cx.temp(nodes, 3), cx.temp(rows, 13)
    coordinates = np.broadcast_to(reference, cx.shapes[rest.slot]).copy()
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    history = inputs[1]
    for frame in range(frames):
        current = inputs[0].rows(frame * nodes, nodes)
        valid = inputs[-1].rows(frame * rows, rows)
        fields = emit(cx, tets, rest, geometry, substeps, current, history, *inputs[2:-1], valid)
        if frames == 1:
            results = fields
        else:
            if frame == 0:
                results = tuple(cx.temp(frames * tile.shape[0], tile.shape[1]) for tile in fields)
            for target, tile in zip(results, fields, strict=True):
                length = tile.shape[0]
                cx.issue('copy', target.rows(frame * length, length), tile)
            history = results[0].rows(frame * rows, rows)
            _release(cx, *fields)
    outputs = tuple(tile.slot for tile in results)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 2 + len(outputs)

    @nki.jit
    def kernel(current, creep_strain, bulk, shear, mobility, dt, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((current, creep_strain, bulk, shear, mobility, dt, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[7], src=_conv.shared_constant(coordinates))
        nisa.dma_copy(dst=slots[8], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        returned = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            returned.append(output)
        return tuple(returned)

    return CreepKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                       shapes[:len(inputs)], (np.float32,) * 6 + (np.int32,), frames=frames)


def fem_creep(reference, tets, current, creep_strain, bulk, shear, mobility, dt, substeps, valid=True, *, G=1):
    return build(reference, tets, substeps, G).run(current, creep_strain, bulk, shear, mobility, dt, valid)
