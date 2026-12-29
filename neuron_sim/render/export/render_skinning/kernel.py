"""External bind mesh, with fresh body poses on every launch."""

from dataclasses import dataclass
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class Mesh(NamedTuple):
    bodyid: np.ndarray
    inverse_bind: np.ndarray
    position: np.ndarray
    normal: np.ndarray
    jointid: np.ndarray
    weight: np.ndarray


class RenderSkinning(NamedTuple):
    palette: np.ndarray
    position: np.ndarray
    normal: np.ndarray
    world_aabb: np.ndarray


BINDING = Binding('render_skinning', ('xpos', 'xmat'), RenderSkinning._fields)


@dataclass(kw_only=True)
class SkinKernel(_conv.Kernel):
    joints: int
    vertices: int

    def batches(self, data):
        if data.dtype != np.float32:
            raise TypeError('skinning requires float32 poses')
        for name, shape in zip(self.reads, self.shapes, strict=True):
            poses = getattr(data, name)
            if poses.shape != (data.nenv, *shape[2:]) or not np.isfinite(poses).all():
                raise ValueError(f'invalid {name} poses')
        yield from super().batches(data)

    def simulate(self, data):
        batch = 128 * self.G
        tails = ((self.joints, 4, 4), (self.vertices, 3), (self.vertices, 3), (6,))
        frame = RenderSkinning(*(np.empty((data.nenv, *tail), np.float32) for tail in tails))
        for index, args in enumerate(self.batches(data)):
            for field, output in zip(frame, self.simulate_batch(*args), strict=True):
                rows = field[index * batch:(index + 1) * batch]
                rows[:] = output.reshape(batch, -1)[:len(rows), :field[0].size].reshape(rows.shape)
        return frame


def _palette(cx, bodies, bind):
    rotation = _conv.gather_static(cx, cx.fields['xmat'], bodies)
    origin = _conv.gather_static(cx, cx.fields['xpos'], bodies)
    linear = _math.emit_mat_mat(cx, rotation, bind.cols(0, 9))
    offset = _math.emit_mat_vec(cx, rotation, bind.cols(9, 3))
    cx.issue('add', offset, offset, origin)
    _math._release(cx, rotation, origin)
    palette = cx.temp(len(bodies), 16)
    for axis in range(3):
        cx.issue('copy', palette.cols(4 * axis, 3), linear.cols(3 * axis, 3))
        cx.issue('copy', palette.cols(4 * axis + 3), offset.cols(axis))
    cx.issue('fill', palette.cols(12, 3), palette.cols(12, 3), 0.)
    cx.issue('fill', palette.cols(15), palette.cols(15), 1.)
    _math._release(cx, linear, offset)
    return palette


def _guard_zero(cx, positive):
    zero = cx.binary('le', positive, 0.)
    one = cx.binary('fill', positive, 1.)
    cx.issue('copy_if', positive, one, zero)
    _math._release(cx, one, zero)


def _rescale(cx, values):
    magnitude = cx.binary('abs', values)
    cx.issue('neg', magnitude, magnitude)
    peak = cx.temp(values.shape[0], 1)
    cx.issue('min_cols', peak, magnitude)
    cx.release(magnitude)
    cx.issue('neg', peak, peak)
    _guard_zero(cx, peak)
    tiny = cx.binary('lt', peak, 2.**-126)
    large = cx.binary('fill', peak, 2.**24)
    factor = cx.select(tiny, large, 1.)
    _math._release(cx, tiny, large)
    cx.issue('mul', peak, peak, factor)
    scaled = _math._scale(cx, factor, values)
    cx.release(factor)
    inverse = emit_recip(cx, peak)
    result = _math._scale(cx, inverse, scaled)
    _math._release(cx, peak, scaled, inverse)
    return result


def _blend(cx, palette, indices, weights):
    """Normalize the weighted affine transform, using identity for empty rows."""
    coeff = _rescale(cx, weights)
    total = cx.temp(weights.shape[0], 1)
    cx.issue('sum_cols', total, coeff)
    blend = cx.temp(weights.shape[0], 12)
    cx.issue('fill', blend, blend, 0.)
    for slot, joints in enumerate(indices):
        selected = _conv.gather_static(cx, palette.cols(0, 12), joints)
        term = _math._scale(cx, coeff.cols(slot), selected)
        cx.issue('add', blend, blend, term)
        _math._release(cx, selected, term)
    cx.release(coeff)
    empty = cx.binary('le', total, 0.)
    cx.issue('copy_if', total, empty, empty)
    inverse = emit_recip(cx, total)
    cx.release(total)
    matrix = _math._scale(cx, inverse, blend)
    _math._release(cx, inverse, blend)
    linear, offset = cx.temp(weights.shape[0], 9), cx.temp(weights.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', linear.cols(3 * axis, 3), matrix.cols(4 * axis, 3))
        cx.issue('copy', offset.cols(axis), matrix.cols(4 * axis + 3))
        cx.issue('copy_if', linear.cols(4 * axis), empty, empty)
    _math._release(cx, matrix, empty)
    return linear, offset


def _unit(cx, direction):
    scaled = _rescale(cx, direction)
    squared = _math.emit_dot3(cx, scaled, scaled)
    _guard_zero(cx, squared)
    inverse = emit_rsqrt(cx, squared)
    unit = _math._scale(cx, inverse, scaled)
    _math._release(cx, scaled, squared, inverse)
    return unit


def _extreme(cx, points, maximum):
    rows = points
    while rows.shape[0] > 1:
        count = rows.shape[0] // 2
        left, right = rows.rows(0, count), rows.rows(count, count)
        mask = cx.binary('greater', left, right) if maximum else cx.binary('greater', right, left)
        reduced = cx.temp(rows.shape[0] - count, 3)
        cx.issue('copy', reduced, rows.rows(count, reduced.shape[0]))
        cx.issue('copy_if', reduced.rows(0, count), left, mask)
        cx.release(mask)
        if rows is not points:
            cx.release(rows)
        rows = reduced
    half = cx.binary('scale', rows, .5)
    if rows is not points:
        cx.release(rows)
    return half


def emit(cx, bodies, indices, constants):
    """Emit one frame into the caller's context; no HBM traffic."""
    bind, position, normal, weights = constants
    palette = _palette(cx, bodies, bind)
    linear, offset = _blend(cx, palette, indices, weights)
    points = _math.emit_mat_vec(cx, linear, position)
    cx.issue('add', points, points, offset)
    direction = _math.emit_mat_vec(cx, linear, normal)
    _math._release(cx, linear, offset)
    unit = _unit(cx, direction)
    cx.release(direction)
    lower, upper = _extreme(cx, points, False), _extreme(cx, points, True)
    box = cx.temp(1, 6)
    cx.issue('add', box.cols(0, 3), lower, upper)
    cx.issue('sub', box.cols(3, 3), upper, lower)
    _math._release(cx, lower, upper)
    return palette, points, unit, box


def _tables(mesh, nbody):
    bodies, bind, position, normal, joints, weights = mesh
    if bodies.ndim != 1 or bodies.dtype.kind not in 'iu' or ((bodies < 0) | (bodies >= nbody)).any():
        raise ValueError('invalid bodyid')
    if bind.shape != (bodies.size, 4, 4) or not (bind[:, 3] == (0, 0, 0, 1)).all():
        raise ValueError('expected affine inverse_bind')
    if position.ndim != 2 or position.shape[1] != 3 or normal.shape != position.shape:
        raise ValueError('expected position and normal (V,3)')
    if (joints.ndim != 2 or joints.dtype.kind not in 'iu' or joints.shape[0] != len(position)
            or weights.shape != joints.shape):
        raise ValueError('expected integer jointid and matching weight (V,K)')
    if any(array.dtype != np.float32 for array in (bind, position, normal, weights)):
        raise TypeError('expected float32 bind mesh and weights')
    if not all(np.isfinite(array).all() for array in (bind, position, normal)):
        raise ValueError('bind mesh must be finite')
    packed = np.concatenate((bind[:, :3, :3].reshape(len(bind), 9), bind[:, :3, 3]), axis=1)
    rows, slots = max(1, len(position)), max(1, joints.shape[1])
    ids = np.zeros((rows, slots), np.int64)
    masses = np.zeros((rows, slots), np.float32)
    valid = (joints >= 0) & (joints < bodies.size) & np.isfinite(weights) & (weights > 0)
    active = np.nonzero(valid)
    ids[active], masses[active] = joints[active], weights[active]
    constants = tuple(value if len(value) else np.zeros((1, value.shape[1]), np.float32)
                      for value in (packed, position, normal, masses))
    return tuple(map(int, bodies)) or (0,), tuple(tuple(map(int, col)) for col in ids.T), constants


def _build(nbody, mesh, group):
    bodies, indices, tables = _tables(mesh, nbody)
    cx = _conv.Context(group)
    cx.fields['xpos'], cx.fields['xmat'] = cx.temp(nbody, 3), cx.temp(nbody, 9)
    constants = tuple(cx.temp(*value.shape) for value in tables)
    values = tuple(np.broadcast_to(value, (128, group, *value.shape)).copy() for value in tables)
    targets = tuple(tile.slot for tile in emit(cx, bodies, indices, constants))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = 2 + len(values) + len(targets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xmat):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=xpos)
        nisa.dma_copy(dst=slots[1], src=xmat.reshape(shapes[1]))
        for index in range(4):
            nisa.dma_copy(dst=slots[2 + index], src=_conv.shared_constant(values[index]))
        _conv.execute_ops(slots, ops)
        results = tuple(nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results

    return SkinKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                      kernel, (shapes[0], (128, group, nbody, 3, 3)), joints=len(mesh.bodyid),
                      vertices=len(mesh.position))


def build(m, G=1, *, mesh=None):
    """Bind an external Mesh to a Model, or read the six tables from m itself."""
    if mesh is None:
        mesh = Mesh(*(getattr(m, name) for name in Mesh._fields))
        return m.cache((__name__, G), lambda: _build(m.nbody, mesh, G))
    key = tuple((array.shape, array.dtype.str, array.tobytes()) for array in mesh)
    return m.cache((__name__, G, key), lambda: _build(m.nbody, mesh, G))
