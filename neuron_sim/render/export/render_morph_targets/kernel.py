"""Sparse bind-space morphing with resident, frame-independent mesh records."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip, prim_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('render_morph_targets', ('weight',), ('position', 'normal', 'local_aabb'))
RenderMorphTargets = namedtuple('RenderMorphTargets', BINDING.writes)
_Frame = make_data_class(BINDING.reads)


@dataclass(frozen=True, eq=False)
class MorphSpec:
    vertices: int
    instances: int
    targets: int
    pairs: tuple
    records: np.ndarray
    _kernels: dict = field(default_factory=dict)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(position, normal, targetid, vertid, dpos, weight, dnormal=None):
    """Freeze shared records in input order; only weight belongs to the frame."""
    if position.ndim != 2 or position.shape[1] != 3 or normal.shape != position.shape or weight.ndim != 3:
        raise ValueError('expected mesh (V,3) and weight (E,I,T)')
    if (targetid.ndim != 1 or vertid.shape != targetid.shape or targetid.dtype.kind not in 'iu'
            or vertid.dtype.kind not in 'iu' or dpos.shape != (targetid.size, 3)):
        raise ValueError('expected integer indices (S,) and deltas (S,3)')
    if dnormal is None:
        dnormal = np.zeros_like(dpos)
    if dnormal.shape != dpos.shape:
        raise ValueError('expected dnormal (S,3)')
    if any(value.dtype != np.float32 for value in (position, normal, dpos, dnormal, weight)):
        raise TypeError('morph kernel requires float32')
    if not np.isfinite(position).all() or not np.isfinite(normal).all():
        raise ValueError('bind mesh must be finite')
    env, instances, targets = weight.shape
    valid = (targetid >= 0) & (targetid < targets) & (vertid >= 0) & (vertid < len(position))
    valid &= np.isfinite(dpos).all(1) & np.isfinite(dnormal).all(1)
    pairs = tuple((int(targetid[row]), int(vertid[row])) for row in np.flatnonzero(valid))
    size = max(1, len(position))
    records = np.zeros((size + len(pairs), 6), np.float32)
    records[:len(position), :3], records[:len(position), 3:] = position, normal
    records[size:, :3], records[size:, 3:] = dpos[valid], dnormal[valid]
    records.flags.writeable = False
    return MorphSpec(len(position), instances, targets, pairs, records), _Frame(env, np.float32, weight)


@dataclass(kw_only=True)
class MorphKernel(_conv.Kernel):
    spec: MorphSpec

    def batches(self, frame):
        if frame.weight.shape != (frame.nenv, self.spec.instances, self.spec.targets):
            raise ValueError('weight does not match bound mesh')
        if frame.weight.dtype != np.float32:
            raise TypeError('weight must be float32')
        if frame.weight.size:
            yield from super().batches(frame)
        else:
            for _ in range(0, frame.nenv, 128 * self.G):
                yield (np.zeros(self.shapes[0], np.float32),)

    def execute(self, frame, launch):
        size, count = self.spec.vertices, self.spec.instances
        tails = ((size, 3), (size, 3), (6,))
        output = RenderMorphTargets(*(np.empty((frame.nenv, count, *tail), np.float32) for tail in tails))
        batch = 128 * self.G
        for number, inputs in enumerate(self.batches(frame)):
            for array, result in zip(output, launch(*inputs), strict=True):
                part = array[number * batch:(number + 1) * batch]
                if part.size:
                    part[:] = result.reshape(batch, *part.shape[1:])[:len(part)]
        return output

    def simulate(self, frame):
        return self.execute(frame, self.simulate_batch)


def _execute(slots, ops):
    for kind, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        source = _conv._view(slots, left)
        if kind == 'base':
            nisa.tensor_copy(dst=dst, src=source.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif kind == 'delta':
            delta = _conv._view(slots, right).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=source.broadcast(3, 6), data2=delta,
                               op=nl.multiply, engine=nisa.vector_engine)
        elif kind == 'split':
            packed = slots[left[0]].reshape((128, dst.shape[1], dst.shape[2], 6))
            nisa.tensor_copy(dst=dst, src=packed[:, :, :, right:right + 3], engine=nisa.vector_engine)
        elif kind == 'lower' or kind == 'upper':
            points = slots[left[0]].reshape((128, dst.shape[1], dst.shape[2], right, 3))
            nisa.tensor_reduce(dst=dst, data=points.permute((0, 1, 2, 4, 3)), axis=(4,),
                               op=nl.min if kind == 'lower' else nl.max, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, [(kind, dest, left, right)])


def _normalize(cx, normal):
    magnitude = cx.binary('abs', normal)
    cx.issue('neg', magnitude, magnitude)
    scale = cx.temp(normal.shape[0], 1)
    cx.issue('min_cols', scale, magnitude)
    cx.release(magnitude)
    cx.issue('neg', scale, scale)
    zero = cx.binary('le', scale, 0.)
    one = cx.binary('fill', scale, 1.)
    cx.issue('copy_if', scale, one, zero)
    tiny = cx.binary('lt', scale, 2.**-126)
    boost = cx.binary('fill', scale, 2.**24)
    multiplier = cx.select(tiny, boost, one)
    cx.release(tiny)
    cx.release(boost)
    cx.issue('mul', scale, scale, multiplier)
    inverse = prim_recip.emit_recip(cx, scale)
    cx.release(scale)
    for axis in range(3):
        component = normal.cols(axis)
        cx.issue('mul', component, component, multiplier)
        cx.issue('mul', component, component, inverse)
    cx.release(multiplier)
    cx.release(inverse)
    squares = cx.binary('mul', normal, normal)
    length2 = cx.temp(normal.shape[0], 1)
    cx.issue('sum_cols', length2, squares)
    cx.release(squares)
    cx.issue('copy_if', length2, one, zero)
    cx.release(one)
    cx.release(zero)
    factor = prim_rsqrt.emit_rsqrt(cx, length2)
    cx.release(length2)
    for axis in range(3):
        component = normal.cols(axis)
        cx.issue('mul', component, component, factor)
    cx.release(factor)


def emit(cx, spec, records):
    def vector(kind, dst, source, operand=None):
        cx.ops.append((kind, dst.ref(), source.ref(), operand))
        cx.instructions['Vector'] += 1

    count, size = max(1, spec.instances), max(1, spec.vertices)
    weight = cx.fields['weight']
    exponent = cx.binary('mask_bits', weight, 0x7f800000)
    finite = cx.binary('lt', exponent, float('inf'))
    cx.release(exponent)
    clean = cx.select(finite, weight, 0.)
    cx.release(finite)
    mixed = cx.temp(count, size * 6)
    vector('base', mixed, records.cols(0, size * 6))
    contribution = cx.temp(count, 6)
    for row, (target, vertex) in enumerate(spec.pairs):
        vector('delta', contribution, clean.cols(target), records.cols((size + row) * 6, 6).ref())
        point = mixed.cols(vertex * 6, 6)
        cx.issue('add', point, point, contribution)
    cx.release(contribution)
    cx.release(clean)
    position, normal, bounds = (cx.fields[name] for name in BINDING.writes)
    vector('split', position, mixed, 0)
    vector('split', normal, mixed, 3)
    cx.release(mixed)
    _normalize(cx, normal)
    lower, upper = cx.temp(count, 3), cx.temp(count, 3)
    vector('lower', lower, position, size)
    vector('upper', upper, position, size)
    for limit in (lower, upper):
        cx.issue('scale', limit, limit, .5)
    cx.issue('add', bounds.cols(0, 3), lower, upper)
    cx.issue('sub', bounds.cols(3, 3), upper, lower)
    cx.release(lower)
    cx.release(upper)


def _build(spec, group):
    cx = _conv.Context(group)
    count, size = max(1, spec.instances), max(1, spec.vertices)
    cx.fields['weight'] = cx.temp(count, max(1, spec.targets))
    records = cx.temp(1, spec.records.size)
    table = np.broadcast_to(spec.records.ravel(), cx.shapes[records.slot]).copy()
    for name in ('position', 'normal'):
        cx.fields[name] = cx.temp(count * size, 3)
    cx.fields['local_aabb'] = cx.temp(count, 6)
    emit(cx, spec, records)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = 2 + len(targets)

    @nki.jit
    def kernel(weight):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=weight)
        nisa.dma_copy(dst=slots[1], src=_conv.shared_constant(table))
        _execute(slots, ops)
        results = tuple(nl.ndarray(shapes[num], nl.float32, buffer=nl.shared_hbm) for num in targets)
        for index, num in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[num])
        return results

    return MorphKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:1], spec=spec)


def build(m: MorphSpec, G=1) -> MorphKernel:
    return m.cache((__name__, G), lambda: _build(m, G))
