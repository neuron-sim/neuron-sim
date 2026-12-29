"""Gather rigid-body state and transport spatial motion to runtime point requests."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class


class MaterialPoints(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    valid: np.ndarray


BINDING = Binding('view_material_points', ('xpos', 'xmat', 'subtree_com', 'cvel', 'cacc',
                                           'body_ids', 'local_offsets', 'requested'), MaterialPoints._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(data, body_ids, local_offsets, valid=None):
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    ids = np.asarray(body_ids)
    offsets = np.asarray(local_offsets, np.float32)
    if ids.ndim != 2 or ids.shape[0] != data.nenv or offsets.shape != (*ids.shape, 3):
        raise ValueError('expected body_ids (nenv, npoint) and local_offsets (nenv, npoint, 3)')
    if ids.dtype.kind not in 'iu':
        raise TypeError('body_ids must be integers')
    mask = np.ones(ids.shape, bool) if valid is None else np.asarray(valid)
    if mask.shape != ids.shape or mask.dtype != np.bool_:
        raise ValueError('valid must be a boolean array matching body_ids')
    packed = ids.astype(np.int32)
    packed[packed != ids] = -1
    return _Data(data.nenv, data.dtype, data.xpos, data.xmat, data.subtree_com, data.cvel, data.cacc,
                 packed, offsets, mask, *(np.zeros_like(offsets) for _ in range(3)), np.zeros_like(mask))


def _masked(cx, source, mask):
    result = cx.temp(*source.shape)
    cx.issue('fill', result, result, 0.)
    for column in range(source.shape[1]):
        cx.issue('copy_if', result.cols(column), source.cols(column), mask)
    return result


def emit(cx, model, roots, moving):
    fields = cx.fields
    ids, valid = fields['body_ids'], fields['valid']
    keep = cx.binary('ge', ids, 0)
    upper = cx.binary('lt', ids, int(model.nbody))
    cx.issue('mul', keep, keep, upper)
    cx.issue('mul', valid, keep, fields['requested'])
    cx.release(upper)
    cx.release(keep)

    origin, rotation, motion, spatial, root, mobile = gather.emit(
        cx, valid, ids, fields['xpos'], fields['xmat'], fields['cvel'], fields['cacc'], roots, moving)
    center, = gather.emit(cx, valid, root, fields['subtree_com'])
    local = _masked(cx, fields['local_offsets'], valid)
    velocity_state = _masked(cx, motion, mobile)
    for tile in (root, mobile, motion):
        cx.release(tile)

    position, velocity, acceleration = (fields[name] for name in BINDING.writes[:3])
    rotated = _math.emit_mat_vec(cx, rotation, local)
    cx.issue('add', position, origin, rotated)
    arm = cx.binary('sub', position, center)
    for tile in (origin, rotation, center, local, rotated):
        cx.release(tile)
    omega = velocity_state.cols(0, 3)
    for state, output in ((velocity_state, velocity), (spatial, acceleration)):
        transport = _math.emit_cross(cx, state.cols(0, 3), arm)
        cx.issue('add', output, state.cols(3, 3), transport)
        cx.release(transport)
    correction = _math.emit_cross(cx, omega, velocity)
    cx.issue('add', acceleration, acceleration, correction)
    for tile in (correction, arm, velocity_state, spatial):
        cx.release(tile)


def build(model, npoint=1, G=1) -> _conv.Kernel:
    if npoint < 1:
        raise ValueError('physical tiles require at least one point')
    return model.cache((__name__, npoint, G), lambda: _build(model, npoint, G))


def _build(model, npoint, group):
    cx = _conv.Context(group)
    bodies = int(model.nbody)
    sizes = [(bodies, width) for width in (3, 9, 3, 6, 6)]
    sizes.extend((npoint, width) for width in (1, 3, 1, 3, 3, 3, 1))
    names = BINDING.reads + BINDING.writes
    integers = ('body_ids', 'requested', 'valid')
    for name, size in zip(names, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in integers else nl.float32)
    roots, moving = (cx.temp(bodies, 1, nl.int32) for _ in range(2))
    tables = (model.body_rootid, model.body_dofnum[model.body_weldid] != 0)
    constants = tuple(np.broadcast_to(table[:, None], cx.shapes[roots.slot]).astype(np.int32) for table in tables)
    emit(cx, model, roots, moving)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    nread, total = len(BINDING.reads), len(names)
    cx.instructions['DMA'] = total + len(constants)

    @nki.jit
    def kernel(xpos, xmat, subtree_com, cvel, cacc, body_ids, local_offsets, requested):
        inputs = (xpos, xmat, subtree_com, cvel, cacc, body_ids, local_offsets, requested)
        slots = [nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(nread):
            nisa.dma_copy(dst=slots[idx], src=inputs[idx])
        for idx in range(2):
            nisa.dma_copy(dst=slots[total + idx], src=_conv.shared_constant(constants[idx]))
        gather.execute_ops(slots, ops)
        outputs = tuple(nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm) for idx in range(nread, total))
        for idx in range(total - nread):
            nisa.dma_copy(dst=outputs[idx], src=slots[nread + idx])
        return outputs

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:nread], types)


def view_material_points(model, data, body_ids, local_offsets, valid=None):
    batch = bind(data, body_ids, local_offsets, valid)
    if batch.body_ids.size:
        batch = build(model, batch.body_ids.shape[1]).simulate(batch)
    return MaterialPoints(*(getattr(batch, name) for name in BINDING.writes))
