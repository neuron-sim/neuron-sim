"""External instance frames from current body poses and a static instance table."""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding

BINDING = Binding('render_instances', ('xpos', 'xmat', 'visible'), ('world', 'normal', 'instance_id', 'visible'))


@dataclass(frozen=True)
class RenderInstances:
    world: np.ndarray
    normal: np.ndarray
    instance_id: np.ndarray
    visible: np.ndarray


@dataclass(kw_only=True)
class InstanceKernel(_conv.Kernel):
    count: int
    id_dtype: np.dtype

    def batches(self, data):
        shape = (data.nenv, self.count)
        visible = getattr(data, 'visible', None)
        if visible is None:
            visible = np.ones(self.count, bool)
        if visible.dtype != np.bool_ or visible.shape not in ((self.count,), shape):
            raise ValueError('visible must be bool (I,) or (E,I)')
        bodies = (data.nenv, self.shapes[0][2])
        if data.xpos.shape != (*bodies, 3) or data.xmat.shape != (*bodies, 3, 3):
            raise ValueError('expected xpos (E,B,3) and xmat (E,B,3,3)')
        if data.xpos.dtype != np.float32 or data.xmat.dtype != np.float32:
            raise TypeError('kernel requires float32 poses')
        frame = SimpleNamespace(nenv=data.nenv, xpos=data.xpos, xmat=data.xmat, visible=np.broadcast_to(visible, shape))
        yield from super().batches(frame)

    def unpack(self, outputs):
        world, normal, words, visible = outputs
        shape = (128 * self.G, self.count)
        ids = words.view(self.id_dtype).reshape(*shape, -1)[..., 0]
        return RenderInstances(world.reshape(*shape, 4, 4), normal.reshape(*shape, 3, 3),
                               np.ascontiguousarray(ids), visible.reshape(shape).astype(bool))

    def simulate(self, data):
        shape = (data.nenv, self.count)
        result = RenderInstances(np.empty((*shape, 4, 4), np.float32), np.empty((*shape, 3, 3), np.float32),
                                 np.empty(shape, self.id_dtype), np.empty(shape, bool))
        for batch, args in enumerate(self.batches(data)):
            physical = self.unpack(self.simulate_batch(*args))
            start = batch * 128 * self.G
            for name in self.writes:
                target = getattr(result, name)[start:start + 128 * self.G]
                target[:] = getattr(physical, name)[:len(target)]
        return result


def emit(cx, bodies, local_pos, local_mat, scale, ids, collapsed, fixed_rows, fixed_basis):
    """Compose all instance rows together, without reducing across bodies or environments."""
    count = len(bodies)
    indices = tuple(max(0, body) for body in bodies)
    parent = _conv.gather_static(cx, cx.fields['xmat'], indices)
    origin = _conv.gather_static(cx, cx.fields['xpos'], indices)
    rotation = _math.emit_mat_mat(cx, parent, local_mat)
    translation = _math.emit_mat_vec(cx, parent, local_pos)
    cx.issue('add', translation, translation, origin)
    cx.release(parent)
    cx.release(origin)
    for row in fixed_rows:
        cx.issue('copy', rotation.rows(row, 1), local_mat.rows(row, 1))
        cx.issue('copy', translation.rows(row, 1), local_pos.rows(row, 1))

    safe = cx.binary('copy', scale)
    for row in collapsed:
        part = safe.rows(row, 1)
        cx.issue('fill', part, part, 1)
    inverse = prim_recip.emit_recip(cx, safe)
    cx.release(safe)
    world = cx.temp(count, 16)
    normal = cx.temp(count, 9)
    for axis in range(3):
        direction = rotation.cols(3 * axis, 3)
        cx.issue('mul', world.cols(4 * axis, 3), direction, scale)
        cx.issue('copy', world.cols(4 * axis + 3), translation.cols(axis))
        cx.issue('mul', normal.cols(3 * axis, 3), direction, inverse)
    cx.issue('fill', world.cols(12, 3), world.cols(12, 3), 0)
    cx.issue('fill', world.cols(15), world.cols(15), 1)
    cx.release(rotation)
    cx.release(translation)
    cx.release(inverse)
    if fixed_rows:
        _conv.scatter_static(cx, normal, fixed_rows, fixed_basis)
    visible = cx.temp(count, 1, nl.int32)
    cx.issue('copy', visible, cx.fields['visible'])
    for row in collapsed:
        for tile in (normal, visible):
            part = tile.rows(row, 1)
            cx.issue('fill', part, part, 0)
    return world, normal, ids, visible


def _build(nbody, group, bodyid, local_pos, local_mat, scale, instance_id):
    count = len(bodyid)
    cx = _conv.Context(group)
    cx.fields['xpos'] = cx.temp(nbody, 3)
    cx.fields['xmat'] = cx.temp(nbody, 9)
    cx.fields['visible'] = cx.temp(count, 1, nl.int32)
    constants = []

    def constant(values, dtype=nl.float32):
        rows = len(values)
        tile = cx.temp(rows, values.size // rows, dtype)
        array = np.broadcast_to(values.reshape(rows, -1), cx.shapes[tile.slot]).copy()
        constants.append((tile.slot, array))
        return tile

    collapsed = tuple(row for row, axes in enumerate(scale) if 0 in axes)
    fixed_rows = tuple(row for row, body in enumerate(bodyid) if body == -1)
    fixed_basis = None
    if fixed_rows:
        basis = [[float(value) / float(axis) if axis else 0.
                  for vector in local_mat[row] for value, axis in zip(vector, scale[row], strict=True)]
                 for row in fixed_rows]
        fixed_basis = constant(np.asarray(basis, np.float32))
    words = np.ascontiguousarray(instance_id.astype(np.int32) if instance_id.itemsize < 4 else instance_id)
    outputs = emit(cx, tuple(map(int, bodyid)), constant(local_pos), constant(local_mat), constant(scale),
                   constant(words.view(np.int32).reshape(count, -1), nl.int32), collapsed, fixed_rows, fixed_basis)
    targets = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(cx.fields) + len(constants) + len(targets)

    @nki.jit
    def kernel(xpos, xmat, visible):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, array in enumerate((xpos, xmat, visible)):
            nisa.dma_copy(dst=slots[index], src=array)
        for slot, array in constants:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(array))
        _conv.execute_ops(slots, ops)
        results = tuple(nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results

    return InstanceKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:3], (np.float32, np.float32, np.int32), count=count,
                          id_dtype=instance_id.dtype)


def build(m, G=1, *, bodyid=None, local_pos=None, local_mat=None, scale=None, instance_id=None):
    """Bind an external table supplied as keywords or as attributes of the render model."""
    if bodyid is None:
        bodyid, local_pos, local_mat, scale, instance_id = m.bodyid, m.local_pos, m.local_mat, m.scale, m.instance_id
    count = bodyid.size
    if bodyid.shape != (count,) or bodyid.dtype.kind not in 'iu' or not count:
        raise ValueError('expected a nonempty integer bodyid vector')
    if m.nbody < 1 or any(body < -1 or body >= m.nbody for body in bodyid):
        raise ValueError('bodyid outside [-1, nbody)')
    if instance_id.shape != (count,) or instance_id.dtype.kind not in 'iu':
        raise ValueError('instance_id must be an integer vector of length I')
    if local_pos.shape != (count, 3) or local_mat.shape != (count, 3, 3) or scale.shape != (count, 3):
        raise ValueError('expected local_pos (I,3), local_mat (I,3,3) and scale (I,3)')
    if any(array.dtype != np.float32 for array in (local_pos, local_mat, scale)):
        raise TypeError('local poses and scale must be float32')
    if not np.isfinite(scale).all():
        raise ValueError('scale must be finite')
    table = (bodyid, local_pos, local_mat, scale, instance_id)
    key = tuple((array.dtype.str, array.tobytes()) for array in table)
    return m.cache((__name__, G, key), lambda: _build(m.nbody, G, *table))
