"""Batched temporal resolve with independent read and commit snapshots."""

from dataclasses import dataclass
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

_FRAME = ('rgb', 'depth', 'instance_id', 'valid', 'camera_id')
BINDING = Binding('temporal_resolve', _FRAME + tuple('old_' + name for name in _FRAME)
                  + ('displacement', 'motion_valid', 'reset'), tuple('next_' + name for name in _FRAME)
                  + ('history_valid',))


class TemporalFrame(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    instance_id: np.ndarray
    valid: np.ndarray
    camera_id: np.ndarray


class TemporalResolve(NamedTuple):
    history: TemporalFrame
    history_valid: np.ndarray


@dataclass(frozen=True)
class FrameSpec:
    cameras: int
    height: int
    width: int
    depth_tolerance: float = .01
    history_weight: float = .9


@dataclass(kw_only=True)
class ResolveKernel(_conv.Kernel):
    spec: FrameSpec

    def batches(self, current, previous, displacement, motion_valid, reset=False):
        count = len(current.depth)
        shape = (count, self.spec.cameras, self.spec.height, self.spec.width)
        reset = np.asarray(reset)
        if reset.dtype != bool or reset.shape not in ((), (count,)):
            raise ValueError('expected scalar or per-environment boolean reset')
        if previous is None:
            previous = current
            reset = True
        for frame in (current, previous):
            if (frame.rgb.shape != (*shape, 3) or frame.camera_id.shape != shape[:2]
                    or any(field.shape != shape for field in (frame.depth, frame.instance_id, frame.valid))):
                raise ValueError('frame dimensions differ from build')
            if frame.rgb.dtype != np.float32 or frame.depth.dtype != np.float32 or frame.valid.dtype != bool:
                raise TypeError('expected float32 color/depth and boolean validity')
            if frame.instance_id.dtype.kind != 'i':
                raise TypeError('instance IDs must be signed')
            for ids in (frame.camera_id, frame.instance_id):
                if ids.dtype.kind not in 'iu' or ids.min(initial=0) < -2**31 or ids.max(initial=0) >= 2**31:
                    raise ValueError('IDs must fit int32')
        if (displacement.shape != (*shape, 2) or displacement.dtype != np.float32
                or motion_valid.shape != shape or motion_valid.dtype != bool):
            raise ValueError('expected float32 xy motion and boolean motion validity')
        values = (*current, *previous, displacement, motion_valid, np.broadcast_to(reset, (count,)))
        batch = 128 * self.G
        for start in range(0, count, batch):
            indices = np.arange(start, start + batch)
            indices[indices >= count] = 0
            yield tuple(np.ascontiguousarray(value[indices], dtype).reshape(tile)
                        for value, dtype, tile in zip(values, self.dtypes, self.shapes, strict=True))

    def resolve(self, launch, current, previous, displacement, motion_valid, reset=False):
        results = [launch(*args) for args in self.batches(current, previous, displacement, motion_valid, reset)]
        fields = []
        for index, source in enumerate((*current, current.valid)):
            if results:
                merged = np.concatenate([batch[index] for batch in results])
                fields.append(merged.reshape(-1, *source.shape[1:])[:len(source)].astype(source.dtype))
            else:
                fields.append(np.empty_like(source))
        return TemporalResolve(TemporalFrame(*fields[:5]), fields[5])

    def simulate(self, current, previous, displacement, motion_valid, reset=False):
        return self.resolve(self.simulate_batch, current, previous, displacement, motion_valid, reset)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'finite':
            nisa.activation(dst=dst, op=nl.is_finite, data=src)
        elif kind == 'gather':
            indices = _conv._view(slots, right)
            flat = slots[left[0]].reshape((128, src.shape[1], src.shape[2] * src.shape[3]))
            for group in range(src.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=flat[:, group, :], indices=indices[:, group, :, :])
        elif kind in ('min', 'max', 'xor', 'or'):
            func = nl.minimum if kind == 'min' else nl.maximum if kind == 'max' else (
                nl.bitwise_xor if kind == 'xor' else nl.bitwise_or)
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        elif kind == 'zero':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, spec, tables):
    """Return next-frame SBUF handles; inputs are borrowed and never overwritten."""
    fields = cx.fields
    count = spec.cameras * spec.height * spec.width
    op = cx.binary

    def custom(kind, source, other=None, dtype=nl.float32):
        shape = other.shape if kind == 'gather' else source.shape
        result = cx.temp(*shape, dtype)
        cx.ops.append((kind, result.ref(), source.ref(), other.ref() if other else None))
        engine = {'finite': 'Scalar', 'gather': 'GpSimd'}.get(kind, 'Vector')
        cx.instructions[engine] += cx.G if kind == 'gather' else 1
        return result

    def same(first, second):
        bits = custom('xor', first, second, nl.int32)
        match = custom('zero', bits)
        cx.release(bits)
        return match

    def valid(prefix):
        depth = fields[prefix + 'depth']
        finite = custom('finite', fields[prefix + 'rgb'])
        mask = cx.temp(count, 1)
        cx.issue('min_cols', mask, finite)
        cx.release(finite)
        cx.issue('mul', mask, mask, fields[prefix + 'valid'])
        negative = op('neg', depth)
        for test in (custom('finite', depth), op('lt', negative, 0.),
                     op('ge', fields[prefix + 'instance_id'], 0)):
            cx.issue('mul', mask, mask, test)
            cx.release(test)
        cx.release(negative)
        return mask

    current = valid('')
    old = valid('old_')
    cameras = same(fields['camera_id'], fields['old_camera_id'])
    accepted = custom('gather', cameras, tables['camera'])
    keep = custom('zero', fields['reset'])
    cx.issue('mul_rows', accepted, accepted, keep)
    cx.issue('mul', accepted, accepted, current)
    cx.issue('mul', accepted, accepted, fields['motion_valid'])
    _math._release(cx, cameras, keep)

    def project(axis, size):
        motion = fields['displacement'].cols(axis)
        magnitude = op('abs', motion)
        usable = op('le', magnitude, 1.)
        cx.issue('mul', accepted, accepted, usable)
        safe = cx.select(usable, motion, 0.)
        cx.issue('scale', safe, safe, float(size))
        coord = op('sub', tables['centers'].cols(axis), safe)
        _math._release(cx, magnitude, usable, safe)
        low, high = op('ge', coord, 0.), op('lt', coord, float(size))
        inside = op('mul', low, high)
        cx.issue('mul', accepted, accepted, inside)
        bounded = cx.select(inside, coord, 0.)
        _math._release(cx, low, high, inside, coord)
        rounded = cx.temp(count, 1, nl.int32)
        cx.issue('copy', rounded, bounded)
        over = op('greater', rounded, bounded)
        integer = op('sub', rounded, over)
        _math._release(cx, rounded, bounded, over)
        return integer

    col, row = project(0, spec.width), project(1, spec.height)
    cx.issue('scale', row, row, float(spec.width))
    cx.issue('add', row, row, col)
    address = op('add', tables['base'], row)
    _math._release(cx, col, row)
    index = cx.temp(count, 1, nl.uint32)
    cx.issue('copy', index, address)
    sampled = custom('gather', old, index)
    identity = custom('gather', fields['old_instance_id'], index, nl.int32)
    depth = custom('gather', fields['old_depth'], index)
    cx.issue('sub', depth, depth, fields['depth'])
    delta = op('abs', depth)
    for test in (sampled, same(identity, fields['instance_id']), op('le', delta, float(spec.depth_tolerance))):
        cx.issue('mul', accepted, accepted, test)
        cx.release(test)
    _math._release(cx, identity, old, index, depth, delta)

    rgb_index = cx.temp(count, 3, nl.uint32)
    base = op('scale', address, 3.)
    for channel in range(3):
        cx.issue('offset', rgb_index.cols(channel), base, float(channel))
    history = custom('gather', fields['old_rgb'], rgb_index)
    _math._release(cx, base, address, rgb_index)
    rgb = fields['rgb']
    for kind, limit in (('min', 3.4028234663852886e38), ('max', -3.4028234663852886e38)):
        bound = cx.temp(count, 3)
        cx.issue('fill', bound, bound, limit)
        for channel in range(3):
            cx.issue('copy_if', bound.cols(channel), rgb.cols(channel), current)
        for axis in ('x', 'y'):
            left = custom('gather', bound, tables[axis + '-'])
            pair = custom(kind, bound, left)
            cx.release(left)
            right = custom('gather', bound, tables[axis + '+'])
            merged = custom(kind, pair, right)
            _math._release(cx, pair, bound, right)
            bound = merged
        clipped = custom('max' if kind == 'min' else 'min', history, bound)
        cx.release(bound)
        cx.release(history)
        history = clipped

    weight = np.float32(spec.history_weight)
    mixed = op('scale', rgb, float(1 - weight))
    cx.issue('scale', history, history, float(weight))
    cx.issue('add', mixed, mixed, history)
    cx.release(history)
    result = cx.temp(count, 3)
    cx.issue('fill', result, result, 0.)
    for channel in range(3):
        cx.issue('copy_if', result.cols(channel), rgb.cols(channel), current)
        cx.issue('copy_if', result.cols(channel), mixed.cols(channel), accepted)
    cx.release(mixed)
    next_depth = cx.select(current, fields['depth'], -1.)
    invalid = cx.temp(count, 1, nl.int32)
    cx.issue('offset', invalid, current, -1.)
    next_id = custom('or', fields['instance_id'], invalid, nl.int32)
    cx.release(invalid)
    masks = []
    for mask in (current, accepted):
        bits = cx.temp(count, 1, nl.int32)
        cx.issue('copy', bits, mask)
        masks.append(bits)
        cx.release(mask)
    return result, next_depth, next_id, masks[0], fields['camera_id'], masks[1]


def build(m: FrameSpec, G=1):
    if (min(m.cameras, m.height, m.width) < 1 or not 0 <= m.history_weight <= 1
            or not np.isfinite(m.depth_tolerance) or m.depth_tolerance < 0):
        raise ValueError('invalid temporal resolve specification')
    cx = _conv.Context(G)
    count = m.cameras * m.height * m.width
    frame = ((count, 3), (count, 1), (count, 1), (count, 1), (m.cameras, 1))
    sizes = frame * 2 + ((count, 2), (count, 1), (1, 1))
    types = (np.float32, np.float32, np.int32, np.int32, np.int32) * 2 + (np.float32, np.int32, np.int32)
    for name, shape, dtype in zip(BINDING.reads, sizes, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.float32 if dtype == np.float32 else nl.int32)
    values = {name: [] for name in ('camera', 'centers', 'base', 'x-', 'x+', 'y-', 'y+')}
    for pixel in range(count):
        camera, local = divmod(pixel, m.height * m.width)
        row, col = divmod(local, m.width)
        values['camera'].append((camera,))
        values['centers'].append((col + .5, row + .5))
        values['base'].append((pixel - local,))
        for axis, coord, size, stride in (('x', col, m.width, 1), ('y', row, m.height, m.width)):
            for side, step in (('-', -1), ('+', 1)):
                neighbor = pixel + step * stride if 0 <= coord + step < size else pixel
                values[axis + side].append((3 * neighbor, 3 * neighbor + 1, 3 * neighbor + 2))
    tables, constants = {}, []
    for name, value in values.items():
        real = name in ('centers', 'base')
        tile = tables[name] = cx.temp(count, len(value[0]), nl.float32 if real else nl.uint32)
        constants.append(np.broadcast_to(value, cx.shapes[tile.slot]).astype(np.float32 if real else np.uint32))
    targets = tuple(tile.slot for tile in emit(cx, m, tables))
    ops, shapes, dtypes = tuple(cx.ops), tuple(cx.shapes), tuple(cx.dtypes)
    constants = tuple(constants)
    cx.instructions['DMA'] = len(sizes) + len(constants) + len(targets)

    @nki.jit
    def kernel(rgb, depth, instance_id, valid, camera_id, old_rgb, old_depth, old_instance_id, old_valid,
               old_camera_id, displacement, motion_valid, reset):
        args = (rgb, depth, instance_id, valid, camera_id, old_rgb, old_depth, old_instance_id, old_valid,
                old_camera_id, displacement, motion_valid, reset)
        slots = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        for num, arg in enumerate(args):
            nisa.dma_copy(dst=slots[num], src=arg)
        for num, table in enumerate(constants):
            nisa.dma_copy(dst=slots[len(args) + num], src=_conv.shared_constant(table))
        _execute(slots, ops)
        outputs = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in targets)
        for num, slot in enumerate(targets):
            nisa.dma_copy(dst=outputs[num], src=slots[slot])
        return outputs

    return ResolveKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:len(sizes)], types, spec=m)


def temporal_resolve(current, previous, displacement, motion_valid, reset=False, *, depth_tolerance=.01,
                     history_weight=.9):
    spec = FrameSpec(*current.depth.shape[1:], depth_tolerance, history_weight)
    return build(spec).simulate(current, previous, displacement, motion_valid, reset)
