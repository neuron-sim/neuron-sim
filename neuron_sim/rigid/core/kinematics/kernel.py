"""Layered forward kinematics on resident environment-major tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as algebra
from neuron_sim.rigid.core.kinematics.static import BINDING, tables
from neuron_sim.types import EnableBit, JointType


class _Scratch:
    def __init__(self, cx):
        self.cx = cx
        self.tiles = []

    def keep(self, tile):
        self.tiles.append(tile)
        return tile

    def gather(self, source, indices):
        return self.keep(conv.gather_static(self.cx, source, indices))

    def release(self):
        for tile in self.tiles:
            self.cx.release(tile)


def _body_group(cx, constants, hinges, mapping, group):
    types, bodies, parents, joints, addresses, mocap, mocap_ids = group
    tmp = _Scratch(cx)
    fields = cx.fields
    pos = tmp.gather(constants['body_pos'], bodies)
    quat = tmp.gather(constants['body_quat'], bodies)
    if len(mocap):
        local = tmp.gather(fields['mocap_quat'], mocap_ids)
        conv.scatter_static(cx, quat, mocap, tmp.keep(algebra._normalize_quat(cx, local)))
        conv.scatter_static(cx, pos, mocap, tmp.gather(fields['mocap_pos'], mocap_ids))
    if any(parents):
        shifted = tmp.keep(algebra.emit_mat_vec(cx, tmp.gather(fields['xmat'], parents), pos))
        cx.issue('add', pos, tmp.gather(fields['xpos'], parents), shifted)
        quat = tmp.keep(algebra.emit_quat_mul(cx, tmp.gather(fields['xquat'], parents), quat))
    for kind, ids, qids in zip(types, joints, addresses, strict=True):
        local_axis = tmp.gather(constants['jnt_axis'], ids)
        if kind in (JointType.FREE, JointType.BALL):
            coord = cx.temp(len(ids), qids.shape[1])
            tmp.keep(coord)
            for col in range(qids.shape[1]):
                cx.issue('copy', coord.cols(col), tmp.gather(fields['qpos'], qids[:, col]))
        if kind == JointType.FREE:
            pos = coord.cols(0, 3)
            quat = tmp.keep(algebra._normalize_quat(cx, coord.cols(3, 4)))
            anchor, axis = pos, local_axis
        else:
            local_anchor = tmp.gather(constants['jnt_pos'], ids)
            anchor = tmp.keep(algebra.emit_rotate(cx, local_anchor, quat))
            cx.issue('add', anchor, anchor, pos)
            axis = tmp.keep(algebra.emit_rotate(cx, local_axis, quat))
            if kind == JointType.SLIDE:
                delta = tmp.gather(fields['qpos'], qids[:, 0])
                cx.issue('sub', delta, delta, tmp.gather(constants['qpos0'], qids[:, 0]))
                pos = tmp.keep(algebra.emit_scale_add(cx, pos, delta, axis))
            else:
                rotation = (tmp.keep(algebra._normalize_quat(cx, coord)) if kind == JointType.BALL
                            else tmp.gather(hinges, [mapping[index] for index in ids]))
                quat = tmp.keep(algebra.emit_quat_mul(cx, quat, rotation))
                offset = tmp.keep(algebra.emit_rotate(cx, local_anchor, quat))
                cx.issue('sub', pos, anchor, offset)
        conv.scatter_static(cx, fields['xanchor'], ids, anchor)
        conv.scatter_static(cx, fields['xaxis'], ids, axis)
    quat = tmp.keep(algebra._normalize_quat(cx, quat))
    conv.scatter_static(cx, fields['xpos'], bodies, pos)
    conv.scatter_static(cx, fields['xquat'], bodies, quat)
    conv.scatter_static(cx, fields['xmat'], bodies, tmp.keep(algebra.emit_quat_to_mat(cx, quat)))
    tmp.release()


def _frames(cx, constants, prefix, owners, groups, dst_pos, dst_mat):
    fields = cx.fields
    for kind, ids in enumerate(groups):
        if not len(ids):
            continue
        tmp = _Scratch(cx)
        bodies = owners[ids]
        pos = tmp.gather(fields['xipos' if kind == 2 else 'xpos'], bodies)
        if kind not in (1, 2):
            local = tmp.gather(constants[prefix + 'pos'], ids)
            offset = tmp.keep(algebra.emit_mat_vec(cx, tmp.gather(fields['xmat'], bodies), local))
            cx.issue('add', pos, pos, offset)
        if kind:
            matrix = tmp.gather(fields['ximat' if kind in (2, 4) else 'xmat'], bodies)
        else:
            quat = tmp.keep(algebra.emit_quat_mul(cx, tmp.gather(fields['xquat'], bodies),
                                                  tmp.gather(constants[prefix + 'quat'], ids)))
            matrix = tmp.keep(algebra.emit_quat_to_mat(cx, quat))
        conv.scatter_static(cx, fields[dst_pos], ids, pos)
        conv.scatter_static(cx, fields[dst_mat], ids, matrix)
        tmp.release()


def emit(cx, model, constants):
    """Append FK; constants map model field names to resident tiles."""
    if model.opt.enableflags & EnableBit.SLEEP or model.nflex:
        raise NotImplementedError('kinematics does not support sleep or flex')
    levels, frames = tables(model)
    for name in ('xpos', 'xquat', 'xmat', 'xipos', 'ximat'):
        world = cx.fields[name].rows(0, 1)
        cx.issue('fill', world, world, 0.)
        for col in ((0, 4, 8) if name.endswith('mat') else (0,) if name == 'xquat' else ()):
            cx.issue('fill', world.cols(col), world.cols(col), 1.)
    ids = [index for index, kind in enumerate(model.jnt_type) if kind == JointType.HINGE]
    mapping = {joint: row for row, joint in enumerate(ids)}
    hinges = None
    if ids:
        tmp = _Scratch(cx)
        addresses = model.jnt_qposadr[ids]
        angles = tmp.gather(cx.fields['qpos'], addresses)
        cx.issue('sub', angles, angles, tmp.gather(constants['qpos0'], addresses))
        hinges = algebra.emit_axis_angle_to_quat(cx, tmp.gather(constants['jnt_axis'], ids), angles)
        tmp.release()
    for level in levels:
        for group in level:
            _body_group(cx, constants, hinges, mapping, group)
    if hinges is not None:
        cx.release(hinges)
    _frames(cx, constants, 'body_i', frames['bodyid'], frames['body'], 'xipos', 'ximat')
    for name in ('geom', 'site'):
        _frames(cx, constants, name + '_', getattr(model, name + '_bodyid'), frames[name],
                name + '_xpos', name + '_xmat')


def _build(model, group):
    model = model.cast(np.float32)
    cx = conv.Context(group)
    bodies, joints = model.nbody, model.njnt
    shapes_in = ((model.nq, 1), (model.nmocap, 3), (model.nmocap, 4))
    shapes_out = ((bodies, 3), (bodies, 4), (bodies, 9), (bodies, 3), (bodies, 9),
                  (joints, 3), (joints, 3), (model.ngeom, 3), (model.ngeom, 9),
                  (model.nsite, 3), (model.nsite, 9))
    for name, shape in zip(BINDING.reads + BINDING.writes, shapes_in + shapes_out, strict=True):
        if shape[0]:
            cx.fields[name] = cx.temp(*shape)
    inputs, outputs = (tuple(name for name in names if name in cx.fields)
                       for names in (BINDING.reads, BINDING.writes))
    destinations = tuple(cx.fields[name].slot for name in outputs)
    constants, values = {}, []
    for name in ('body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'jnt_pos', 'jnt_axis', 'qpos0',
                 'geom_pos', 'geom_quat', 'site_pos', 'site_quat'):
        value = getattr(model, name)
        if len(value):
            value = value.reshape(len(value), -1)
            tile = cx.temp(*value.shape)
            constants[name] = tile
            values.append(np.broadcast_to(value, cx.shapes[tile.slot]).copy())
    indices = tuple(tile.slot for tile in constants.values())
    emit(cx, model, constants)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs) + len(indices)

    @nki.jit
    def kinematics_kernel(first=None, second=None, third=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (first, second, third)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index].reshape(shapes[index]))
        for index, slot in enumerate(indices):
            nisa.dma_copy(dst=slots[slot], src=conv.shared_constant(values[index]))
        conv.execute_ops(slots, ops)
        results = []
        for slot in destinations:
            result = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       kinematics_kernel, shapes[:len(inputs)], input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
