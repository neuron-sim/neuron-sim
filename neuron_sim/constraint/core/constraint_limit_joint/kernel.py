"""Joint-limit rows; emit operates on resident, family-local output views."""

from dataclasses import dataclass
from math import pi, tau

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.constraint.core.constraint_limit_joint.static import BINDING, slots
from neuron_sim.types import EnableBit


def execute_ops(buffers, ops):
    for op, dest, left, right in ops:
        if op == 'joint_sqrt':
            nisa.activation(dst=_conv._view(buffers, dest), data=_conv._view(buffers, left),
                            op=nl.sqrt, engine=nisa.engine.gpsimd)
        else:
            _conv.execute_ops(buffers, ((op, dest, left, right),))


def _normalize(cx, vector):
    """Compute the norm directly: angular error is amplified near the limit."""
    squares = cx.binary('mul', vector, vector)
    total = cx.binary('add', squares.cols(0), squares.cols(1))
    for col in range(2, vector.shape[1]):
        cx.issue('add', total, total, squares.cols(col))
    cx.release(squares)
    length = cx.temp(*total.shape)
    cx.ops.append(('joint_sqrt', length.ref(), total.ref(), None))
    cx.instructions['GpSimd'] += 1
    cx.release(total)
    tiny = cx.binary('lt', length, 1.e-15)
    fallback = cx.binary('fill', length, 1.)
    safe = cx.select(tiny, fallback, length)
    inverse = cx.binary('recip_exact', safe)
    cx.release(safe)
    unit = cx.temp(*vector.shape)
    for col in range(vector.shape[1]):
        cx.issue('mul', unit.cols(col), vector.cols(col), inverse)
        cx.issue('fill', fallback, fallback, float(col == 0))
        cx.issue('copy_if', unit.cols(col), fallback, tiny)
    for tile in (tiny, fallback, inverse):
        cx.release(tile)
    return unit, length


def _ball(cx, quat, direct_sqrt):
    if direct_sqrt:
        unit, norm = _normalize(cx, quat)
        cx.release(norm)
    else:
        unit = _math._normalize_quat(cx, quat)
    normalize = _normalize if direct_sqrt else emit_normalize3
    axis, sine = normalize(cx, unit.cols(1, 3))
    angle = emit_atan2(cx, sine, unit.cols(0))
    cx.release(unit)
    cx.release(sine)
    cx.issue('scale', angle, angle, 2.)
    limit = cx.binary('fill', angle, pi)
    above = cx.binary('greater', angle, limit)
    wrapped = cx.binary('offset', angle, -tau)
    cx.issue('copy_if', angle, wrapped, above)
    for tile in (limit, above, wrapped):
        cx.release(tile)
    for col in range(3):
        cx.issue('mul', axis.cols(col), axis.cols(col), angle)
    cx.release(angle)
    direction, magnitude = normalize(cx, axis)
    cx.release(axis)
    return direction, magnitude


def emit(cx, model, constants, *, direct_sqrt=False):
    """Use direct_sqrt with this module's lowering; generic fusion uses _conv ops."""
    group = slots(model)
    if group is None:
        return
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError('constraint_limit_joint: sleeping tree filtering')
    qpos = cx.fields['qpos']
    jac, pos, margin, friction, active, imp, weight, ref, impedance = (cx.fields[name] for name in BINDING.writes)
    cx.issue('fill', jac, jac, 0.)
    cx.issue('fill', friction, friction, 0.)
    for row, addresses, dofs in zip(group.ball, group.ball_qpos, group.ball_dof, strict=True):
        quat = cx.temp(1, 4)
        for col, address in enumerate(addresses):
            cx.issue('copy', quat.cols(col), qpos.rows(int(address), 1))
        direction, angle = _ball(cx, quat, direct_sqrt)
        cx.release(quat)
        row = int(row)
        cx.issue('sub', pos.rows(row, 1), constants.rows(row, 1).cols(0), angle)
        cx.release(angle)
        cx.issue('greater', active.rows(row, 1), constants.rows(row, 1).cols(1), pos.rows(row, 1))
        for col, dof in enumerate(dofs):
            target = jac.rows(row, 1).cols(int(dof))
            cx.issue('neg', target, direction.cols(col))
            cx.issue('mul', target, target, active.rows(row, 1))
        cx.release(direction)
    for row, address, dof, side in zip(group.scalar, group.scalar_qpos, group.scalar_dof, group.side, strict=True):
        row = int(row)
        dist, mask = pos.rows(row, 1), active.rows(row, 1)
        value, bound = qpos.rows(int(address), 1), constants.rows(row, 1).cols(0)
        cx.issue('sub', dist, bound if side else value, value if side else bound)
        cx.issue('greater', mask, constants.rows(row, 1).cols(1), dist)
        cx.issue('scale', jac.rows(row, 1).cols(int(dof)), mask, -1. if side else 1.)
    cx.issue('sub', imp, pos, constants.cols(1))
    for target in (pos, imp):
        cx.issue('mul', target, target, active)
    for target, first in ((margin, 1), (weight, 2), (ref, 3), (impedance, 5)):
        for col in range(target.shape[1]):
            cx.issue('mul', target.cols(col), constants.cols(first + col), active)


@dataclass
class _FamilyKernel(_conv.Kernel):
    rows: slice | None = None

    def batches(self, data):
        size = 128 * self.G
        field = data.qpos if self.rows is not None else data.time
        for start in range(0, data.nenv, size):
            indices = np.arange(start, start + size)
            indices[indices >= data.nenv] = 0
            yield (field[indices].reshape(self.shapes[0]),)

    def simulate(self, data):
        if data.dtype != np.float32:
            raise TypeError('kernel simulation requires float32 Data')
        fields = {name: getattr(data, name).copy() for name in self.writes} if self.rows is not None else {}
        size = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            outputs = nki.simulate(self.function)(*args)
            start = batch * size
            count = min(size, data.nenv - start)
            for name, array in zip(fields, outputs if fields else (), strict=True):
                target = fields[name][start:start + count, self.rows]
                target[:] = array.reshape(size, *target.shape[1:])[:count]
        return data.replace(**fields) if fields else data


def coefficients(model):
    group = slots(model)
    joint = group.joint
    bound = model.jnt_range[joint].max(axis=1)
    bound[group.scalar] = model.jnt_range[joint[group.scalar], group.side]
    weight = model.dof_invweight0[model.jnt_dofadr[joint]]
    return np.concatenate((bound[:, None], model.jnt_margin[joint, None], weight[:, None],
                           model.jnt_solref[joint], model.jnt_solimp[joint]), axis=1).astype(np.float32)


def _build(model, group_size):
    cx = _conv.Context(group_size)
    group = slots(model)
    if group is None:
        @nki.jit
        def identity(time):
            return time

        return _FamilyKernel(BINDING.segment, BINDING.reads, BINDING.writes, group_size, cx.instructions, 0,
                             identity, ((128, group_size, 1),), input_names=('time',), output_names=('time',))
    rows = len(group.joint)
    cx.fields['qpos'] = cx.temp(model.nq, 1)
    for name, width in zip(BINDING.writes, (model.nv, 1, 1, 1, 1, 1, 1, 2, 5), strict=True):
        cx.fields[name] = cx.temp(rows, width)
    constants = cx.temp(rows, 10)
    emit(cx, model, constants, direct_sqrt=True)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    constant_slot = constants.slot
    values = np.broadcast_to(coefficients(model), shapes[constant_slot]).copy()
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += 2 + len(targets)
    first, stop = group.rows.start, group.rows.stop
    total = make_constraint_layout(model).nefc_max
    banks = tuple((128, group_size, total, shapes[index][-1]) for index in targets)
    types = tuple(np.int32 if name == 'efc_active' else np.float32 for name in BINDING.writes)

    @nki.jit
    def joint_limits(qpos, jac=None, pos=None, margin=None, loss=None, active=None, imp=None, weight=None,
                     ref=None, impedance=None):
        buffers = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=buffers[0], src=qpos)
        nisa.dma_copy(dst=buffers[constant_slot], src=_conv.shared_constant(values))
        execute_ops(buffers, ops)
        if jac is not None:
            fields = (jac, pos, margin, loss, active, imp, weight, ref, impedance)
            for index in range(len(targets)):
                nisa.dma_copy(dst=fields[index][:, :, first:stop, :], src=buffers[targets[index]])
            return fields
        outputs = []
        for index in targets:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=buffers[index])
            outputs.append(result)
        return tuple(outputs)

    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _FamilyKernel(BINDING.segment, BINDING.reads, BINDING.writes, group_size, cx.instructions, cx.slot_bytes,
                         joint_limits, shapes[:1] + banks, input_dtypes=(np.float32, *types),
                         input_names=BINDING.reads + BINDING.writes, rows=group.rows)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    try:
        return m.cache((__name__, G), lambda: _build(m, G))
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'nq={m.nq} nv={m.nv} G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
