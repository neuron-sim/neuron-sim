"""Stable indexed draws from an external renderer's packed visibility frame."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('render_draw_batches', ('visible', 'instance_id'),
                  ('group_key', 'group_offset', 'group_count', 'instance_id', 'source_index', 'source_slot',
                   'inverse', 'draw_group', 'draw_args', 'draw_count'))
RenderDrawBatches = namedtuple('RenderDrawBatches', BINDING.writes)
_Frame = make_data_class((*BINDING.reads, 'count'))


def _integer(value):
    array = np.asarray(value)
    if array.dtype.kind not in 'iu' or (array < -2147483648).any() or (array > 2147483647).any():
        raise ValueError('expected int32 values')
    return array.astype(np.int32, copy=False)


@dataclass(frozen=True)
class DrawSpec:
    keys: tuple
    ranges: tuple
    cameras: int
    _kernels: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(visibility, mesh_id, material_id, draw_class, mesh_range):
    """Bind static scene inputs and adapt RenderVisibility for run_segment."""
    visible = np.asarray(visibility.visible)
    if visible.ndim != 3:
        raise ValueError('expected (env, camera, instance) visibility')
    keys = tuple(map(_integer, (mesh_id, material_id, draw_class)))
    ranges = _integer(mesh_range)
    if any(key.shape != visible.shape[2:] for key in keys):
        raise ValueError('expected one static key per instance')
    if ranges.ndim != 2 or ranges.shape[1] != 3 or (ranges[:, :2] < 0).any():
        raise ValueError('invalid mesh_range')
    if (keys[0] < 0).any() or (keys[0] >= len(ranges)).any():
        raise ValueError('mesh_id outside mesh_range')
    spec = DrawSpec(tuple(zip(*keys, strict=True)), tuple(map(tuple, ranges)), visible.shape[1])
    return spec, _Frame(len(visible), np.float32, visible, visibility.instance_id, visibility.count)


@dataclass(kw_only=True)
class DrawKernel(_conv.Kernel):
    spec: DrawSpec
    groups: int

    def batches(self, visibility):
        visible = np.asarray(visibility.visible)
        ids, count = map(_integer, (visibility.instance_id, visibility.count))
        if (visible.dtype != np.bool_ or visible.shape[1:] != (self.spec.cameras, len(self.spec.keys))
                or ids.shape != visible.shape or not np.array_equal(count, visible.sum(axis=-1))):
            raise ValueError('invalid visibility frame or count')
        if ((ids < 0) & (np.arange(ids.shape[-1]) < count[..., None])).any():
            raise ValueError('negative packed ID')
        batch = 128 * self.G
        for start in range(0, max(1, len(visible)), batch):
            if not visible.size:
                yield tuple(np.zeros(shape, np.int32) for shape in self.shapes)
            else:
                rows = np.arange(start, start + batch)
                rows[rows >= len(visible)] = 0
                yield tuple(np.ascontiguousarray(value[rows], np.int32).reshape(shape)
                            for value, shape in zip((visible, ids), self.shapes, strict=True))

    def execute(self, visibility, launch):
        """Unpad physical batches, retaining just one copy of the device's static key table."""
        env, cameras, size = visibility.visible.shape
        groups = self.groups
        tails = ((groups + 1,), (groups,), *((size,),) * 4, (groups,), (groups, 5), ())
        arrays = [np.empty((env, cameras, *tail), np.int32) for tail in tails]
        batch = 128 * self.G
        for number, args in enumerate(self.batches(visibility)):
            keys, *results = launch(*args)
            for target, result in zip(arrays, results, strict=True):
                part = target[number * batch:(number + 1) * batch]
                if part.size:
                    rows = part.reshape(len(part), cameras, -1)
                    rows[:] = result.reshape(batch, cameras, -1)[:len(part), :, :rows.shape[-1]]
        return RenderDrawBatches(keys[0, 0, :groups].copy(), *arrays)

    def simulate(self, visibility):
        return self.execute(visibility, self.simulate_batch)


def _execute(slots, ops):
    for kind, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        if kind == 'across':
            source = slots[left[0]]
            pitch = source.shape[2]
            pattern = ((pitch * source.shape[1], 128), (pitch, source.shape[1]), (0, dst.shape[2]), (1, dst.shape[3]))
            nisa.tensor_copy(dst=dst, src=source.ap(pattern=pattern, offset=left[1]), engine=nisa.vector_engine)
        elif kind == 'down':
            nisa.tensor_copy(dst=dst, src=_conv._view(slots, left).broadcast(3, dst.shape[3]),
                             engine=nisa.vector_engine)
        elif kind == 'eq' or kind == 'lt_int':
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), data2=_conv._view(slots, right),
                               op=nl.equal if kind == 'eq' else nl.less, engine=nisa.engine.gpsimd)
        elif kind == 'match':
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), data2=_conv._view(slots, right),
                               op=nl.equal, engine=nisa.vector_engine)
        elif kind == 'scan' or kind == 'gather':
            for lane in range(dst.shape[1]):
                target = slots[dest[0]][:, lane, dest[1]:dest[2], 0]
                source = slots[left[0]][:, lane, left[1]:left[2], 0]
                other = slots[right[0]][:, lane, right[1]:right[2], 0]
                if kind == 'scan':
                    nisa.tensor_tensor_scan(dst=target, data0=other, data1=source, initial=0.,
                                            op0=nl.multiply, op1=nl.add)
                else:
                    nisa.nc_n_gather(dst=target, data=source, indices=other)
        else:
            _conv.execute_ops(slots, ((kind, dest, left, right),))


def emit(cx, constants, size, groups, cameras, meshes):
    """Rank raw keys with a row tie-break; invert partial permutations by tiled equality reductions."""
    fields = cx.fields

    def op(kind, shape, left, right=None, dtype=nl.float32):
        result = cx.temp(*shape, dtype)
        cx.ops.append((kind, result.ref(), left.ref(), right.ref() if right else None))
        engine = 'GpSimd' if kind in ('eq', 'lt_int', 'gather') else 'Vector'
        cx.instructions[engine] += cx.G if kind in ('scan', 'gather') else 1
        return result

    def cast(value, dtype):
        result = cx.temp(*value.shape, dtype)
        cx.issue('copy', result, value)
        return result

    def gather(value, index):
        address = cast(index, nl.uint32)
        result = op('gather', index.shape, value, address, cx.dtypes[value.slot])
        cx.release(address)
        return result

    def write_valid(dest, value, valid):
        if cx.dtypes[value.slot] == nl.int32:
            cx.issue('copy_if', dest, value, valid)
        else:
            integer = cast(value, nl.int32)
            cx.issue('copy_if', dest, integer, valid)
            cx.release(integer)

    def scan(value):
        ones = cx.temp(*value.shape)
        cx.issue('fill', ones, ones, 1.)
        result = op('scan', value.shape, value, ones)
        cx.release(ones)
        return result

    def release(*tiles):
        for tile in tiles:
            cx.release(tile)

    def blocks(length, width):
        step = max(1, 3072 // (width * cx.G))
        for start in range(0, length, step):
            yield start, min(step, length - start)

    keys = [constants.rows(num * size, size) for num in range(3)]
    ranges = [constants.rows(3 * size + num * meshes, meshes) for num in range(3)]
    ordinal = cast(constants.rows(3 * (size + meshes), size), nl.float32)

    def invert(position, length):
        width = position.shape[0]
        result = cx.temp(length, 1)
        weights = cx.binary('offset', ordinal.rows(0, width), 1.)
        for start, rows in blocks(length, width):
            shape = (rows, width)
            target = op('down', shape, ordinal.rows(start, rows))
            values = op('across', shape, position)
            hit = op('match', shape, target, values)
            release(target, values)
            columns = op('across', shape, weights)
            cx.issue('mul', hit, hit, columns)
            cx.issue('sum_cols', result.rows(start, rows), hit)
            release(hit, columns)
        cx.issue('offset', result, result, -1.)
        cx.release(weights)
        return result

    def compact(mask, length, count=None):
        prefix = scan(mask)
        if count is not None:
            cx.issue('copy', count, prefix.rows(mask.shape[0] - 1, 1))
        position = cx.binary('mul', prefix, mask)
        cx.issue('offset', position, position, -1.)
        order = invert(position, length)
        release(position, prefix)
        return order

    rank, head = cx.temp(size, 1), cx.temp(size, 1)
    for start, rows in blocks(size, size):
        shape = (rows, size)
        columns = op('across', shape, ordinal)
        current = op('down', shape, ordinal.rows(start, rows))
        preceding = cx.binary('greater', current, columns)
        release(columns, current)
        for key in reversed(keys):
            raw = op('across', shape, key, dtype=nl.int32)
            pivot = op('down', shape, key.rows(start, rows), dtype=nl.int32)
            same = op('eq', shape, raw, pivot, nl.int32)
            smaller = op('lt_int', shape, raw, pivot, nl.int32)
            release(raw, pivot)
            cx.issue('mul', preceding, preceding, same)
            cx.issue('add', preceding, preceding, smaller)
            release(same, smaller)
        cx.issue('sum_cols', rank.rows(start, rows), preceding)
        cx.release(preceding)
    order = invert(rank, size)
    ordered_keys = [gather(key, order) for key in keys]
    cx.issue('fill', head, head, 1.)
    if size > 1:
        repeat = head.rows(1, size - 1)
        for key in ordered_keys:
            same = op('eq', repeat.shape, key.rows(0, size - 1), key.rows(1, size - 1), nl.int32)
            cx.issue('mul', repeat, repeat, same)
            cx.release(same)
        cx.issue('lt', repeat, repeat, 1.)
    starts = compact(head, groups)
    lengths = gather(ranges[1], ordered_keys[0])
    drawable = cx.binary('ge', lengths, 1.)
    release(lengths, head)
    for column, key in enumerate(ordered_keys):
        values = gather(key, starts)
        cx.issue('copy', fields['group_key'].cols(column), values)
        cx.release(key)
        if column == 0:
            group_mesh = values
        else:
            cx.release(values)
    for camera in range(cameras):
        def view(name, width, camera=camera):
            return fields[name].rows(camera * width, width)

        visible = cast(view('visible', size), nl.float32)
        packed = scan(visible)
        cx.issue('offset', packed, packed, -1.)
        keep = gather(visible, order)
        cx.issue('mul', keep, keep, drawable)
        prefix = scan(keep)
        before = cx.binary('sub', prefix, keep)
        offsets = gather(before, starts)
        ends = cx.temp(groups, 1)
        if groups > 1:
            cx.issue('copy', ends.rows(0, groups - 1), offsets.rows(1, groups - 1))
        total = prefix.rows(size - 1, 1)
        cx.issue('copy', ends.rows(groups - 1, 1), total)
        counts = cx.binary('sub', ends, offsets)
        table = view('group_offset', groups + 1)
        cx.issue('copy', table.rows(0, groups), offsets)
        cx.issue('copy', table.rows(groups, 1), total)
        cx.issue('copy', view('group_count', groups), counts)
        cx.issue('mul', prefix, prefix, keep)
        cx.issue('offset', prefix, prefix, -1.)
        inverse = gather(prefix, rank)
        source = invert(inverse, size)
        cx.issue('copy', view('inverse', size), inverse)
        cx.issue('copy', view('source_index', size), source)
        valid = cx.binary('ge', source, 0.)
        cx.issue('mul', source, source, valid)
        slots = gather(packed, source)
        cx.issue('mul', slots, slots, valid)
        ids = gather(view('instance_id', size), slots)
        for name, value in (('source_slot', slots), ('batch_id', ids)):
            dest = view(name, size)
            cx.issue('fill', dest, dest, -1)
            write_valid(dest, value, valid)
        release(visible, packed, keep, prefix, before, ends, inverse, source, valid, slots, ids)
        active = cx.binary('ge', counts, 1.)
        draws = compact(active, groups, view('draw_count', 1))
        cx.issue('copy', view('draw_group', groups), draws)
        valid = cx.binary('ge', draws, 0.)
        cx.issue('mul', draws, draws, valid)
        mesh = gather(group_mesh, draws)
        args = view('draw_args', groups)
        cx.issue('fill', args, args, 0)
        for column, value in enumerate((ranges[1], counts, ranges[0], ranges[2], offsets)):
            data = gather(value, draws if column in (1, 4) else mesh)
            write_valid(args.cols(column), data, valid)
            cx.release(data)
        release(offsets, counts, active, draws, valid, mesh)
    release(ordinal, order, rank, starts, group_mesh, drawable)


def _build(spec, group):
    cx = _conv.Context(group)
    keys = spec.keys or ((0, 0, 0),)
    ranges = spec.ranges or ((0, 0, 0),)
    size, groups, cameras = len(keys), len(set(keys)), max(1, spec.cameras)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(cameras * size, 1, nl.int32)
    shapes = ((groups, 3), (cameras * (groups + 1), 1), (cameras * groups, 1),
              *((cameras * size, 1),) * 4, (cameras * groups, 1), (cameras * groups, 5), (cameras, 1))
    for name, shape in zip(BINDING.writes, shapes, strict=True):
        cx.fields['batch_id' if name == 'instance_id' else name] = cx.temp(*shape, nl.int32)
    raw = np.concatenate((np.asarray(keys).T.ravel(), np.asarray(ranges).T.ravel(), np.arange(size)), dtype=np.int32)
    constants = cx.temp(len(raw), 1, nl.int32)
    table = np.broadcast_to(raw[:, None], cx.shapes[constants.slot]).copy()
    emit(cx, constants, size, groups, cameras, len(ranges))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(range(2, constants.slot))
    constant_slot = constants.slot
    cx.instructions['DMA'] = 3 + len(targets)

    @nki.jit
    def kernel(visible, instance_id):
        slots = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=visible)
        nisa.dma_copy(dst=slots[1], src=instance_id)
        nisa.dma_copy(dst=slots[constant_slot], src=_conv.shared_constant(table))
        _execute(slots, ops)
        results = tuple(nl.ndarray(shapes[num], nl.int32, buffer=nl.shared_hbm) for num in targets)
        for index, num in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[num])
        return results

    return DrawKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:2], (np.int32, np.int32), spec=spec, groups=groups if spec.keys else 0)


def build(m: DrawSpec, G=1) -> DrawKernel:
    return m.cache((__name__, G), lambda: _build(m, G))
