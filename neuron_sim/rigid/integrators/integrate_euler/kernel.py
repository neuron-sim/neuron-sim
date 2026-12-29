"""Semi-implicit Euler integration on resident environment-partitioned tiles."""

from math import exp

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_quat_integrate
from neuron_sim.rigid.core.factor_m.kernel import emit_factor
from neuron_sim.rigid.core.solve_m.kernel import emit_solve
from neuron_sim.rigid.core.factor_m.static import diagonal_addresses
from neuron_sim.rigid.integrators.integrate_euler.static import BINDING, integration_tables
from neuron_sim.types import DynType


class EulerContext(conv.Context):
    """Context with native Euler vector operations; lower it with execute_blocks."""

    def __init__(self, group):
        super().__init__(group)
        self.native = []

    def vector_pair(self, kind, dst, src, first, second):
        self.native.append((len(self.ops), (kind, dst.ref(), src.ref(), first, second)))
        self.instructions['Vector'] += 1

    def blocks(self):
        start = 0
        blocks = []
        for end, operation in self.native:
            blocks.append((tuple(self.ops[start:end]), operation))
            start = end
        blocks.append((tuple(self.ops[start:]), None))
        return tuple(blocks)


def execute_blocks(slots, blocks):
    for ops, operation in blocks:
        conv.execute_ops(slots, ops)
        if operation is not None:
            kind, dest, source, first, second = operation
            dst = slots[dest[0]].reshape(slots[dest[0]].shape[:3])[:, :, dest[1]:dest[2]]
            src = slots[source[0]].reshape(slots[source[0]].shape[:3])[:, :, source[1]:source[2]]
            if kind != 'advance':
                raise ValueError(f'unknown native Euler operation {kind!r}')
            nisa.scalar_tensor_tensor(dst=dst, data=src, op0=nl.multiply, operand0=first,
                                      op1=nl.add, operand1=dst)


def _axpy(cx, dst, step, direction):
    if isinstance(cx, EulerContext) and cx.shapes[dst.slot][-1] == cx.shapes[direction.slot][-1] == 1:
        cx.vector_pair('advance', dst, direction, step, None)
    else:
        delta = cx.binary('scale', direction, step)
        cx.issue('add', dst, dst, delta)
        cx.release(delta)


def _packed(cx, field, indices):
    tile = cx.temp(*indices.shape)
    for col, addresses in enumerate(indices.T):
        for offset, start, length in conv._runs(addresses):
            cx.issue('copy', tile.cols(col).rows(offset, length), field.rows(start, length))
    return tile


def _advance_activation(cx, act_dot, groups, step):
    model = cx.model
    for kind, limited, disabled, addresses, owners in groups:
        for address, owner in zip(addresses, owners, strict=True):
            value = cx.fields['act'].rows(int(address), 1)
            if not disabled:
                derivative = act_dot.rows(int(address), 1)
                scale = step
                if kind == DynType.FILTEREXACT:
                    tau = max(float(model.actuator_dynprm[owner, 0]), 1e-15)
                    scale = tau * (1. - exp(-step / tau))
                _axpy(cx, value, scale, derivative)
            if limited:
                # Compare-and-copy keeps a NaN activation NaN, as np.clip does. Vector max/min ignore
                # NaN and would return the lower limit instead.
                for op, bound in zip(('lt', 'ge'), model.actuator_actrange[owner], strict=True):
                    limit = cx.binary('fill', value, float(bound))
                    mask = cx.binary(op, value, float(bound))
                    cx.issue('copy_if', value, limit, mask)
                    cx.release(mask)
                    cx.release(limit)


def emit_advance(cx, qacc, act_dot, qvel=None):
    """Advance resident state. An optional velocity drives only position."""
    model = cx.model
    step = float(model.opt.timestep)
    joints, groups, _ = integration_tables(model)
    _advance_activation(cx, act_dot, groups, step)
    if model.nv:
        cx.issue('copy', cx.fields['qacc_warmstart'], cx.fields['qacc'])
        velocity = cx.fields['qvel']
        if qvel is None:
            _axpy(cx, velocity, step, qacc)
        direction = velocity if qvel is None else qvel
        position = cx.fields['qpos']
        for linear, dofs, quat, angular in joints:
            if len(linear):
                start = 0
                for end in range(1, len(linear) + 1):
                    if end == len(linear) or linear[end] != linear[end - 1] + 1 or dofs[end] != dofs[end - 1] + 1:
                        length = end - start
                        _axpy(cx, position.rows(int(linear[start]), length), step,
                              direction.rows(int(dofs[start]), length))
                        start = end
            if len(quat):
                current = _packed(cx, position, quat)
                spin = _packed(cx, direction, angular)
                dt = cx.temp(len(quat), 1)
                cx.issue('fill', dt, dt, step)
                result = emit_quat_integrate(cx, current, spin, dt)
                for col, addresses in enumerate(quat.T):
                    conv.scatter_static(cx, position, addresses, result.cols(col))
                for tile in (result, current, spin, dt):
                    cx.release(tile)
        if qvel is not None:
            _axpy(cx, velocity, step, qacc)
    time = cx.fields['time']
    cx.issue('offset', time, time, step)


def emit(cx, model, constants=()):
    cx.model = model
    _, _, damped = integration_tables(model)
    acceleration = cx.fields.get('qacc')
    if damped:
        matrix = cx.binary('copy', cx.fields['M'])
        addresses = diagonal_addresses(model)
        if constants:
            conv.scatter_add_static(cx, matrix, addresses, constants[0])
        else:
            for address, offset in zip(addresses, _damping(model), strict=True):
                entry = matrix.rows(int(address), 1)
                cx.issue('offset', entry, entry, float(offset))
        factors = cx.temp(model.nC, 1)
        inverse = cx.temp(model.nv, 1)
        emit_factor(cx, model, matrix, factors, inverse)
        cx.release(matrix)
        acceleration = cx.binary('add', cx.fields['qfrc_smooth'], cx.fields['qfrc_constraint'])
        emit_solve(cx, factors, inverse, acceleration, acceleration)
        cx.release(factors)
        cx.release(inverse)
    emit_advance(cx, acceleration, cx.fields.get('act_dot'))
    if damped:
        cx.release(acceleration)


def _damping(model):
    return np.float32(model.opt.timestep) * model.dof_damping.astype(np.float32)


def _build(model, group):
    cx = EulerContext(group)
    _, _, damped = integration_tables(model)
    sizes = (model.nq, model.nv, model.nv, model.na, model.na, 1,
             model.nC if damped else 0, model.nv if damped else 0, model.nv if damped else 0)
    for name, size in zip(BINDING.reads, sizes, strict=True):
        if size:
            cx.fields[name] = cx.temp(size, 1)
    inputs = tuple(cx.fields)
    if model.nv:
        cx.fields['qacc_warmstart'] = cx.temp(model.nv, 1)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    constants = (cx.temp(model.nv, 1),) if damped else ()
    const_index = constants[0].slot if damped else None
    offsets = (np.broadcast_to(_damping(model).reshape(1, 1, -1, 1), cx.shapes[const_index]).copy()
               if damped else None)
    emit(cx, model, constants)
    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f'{bound} bytes/partition exceeds {conv.CAPACITY}')
    shapes, blocks = tuple(cx.shapes), cx.blocks()
    destinations = tuple(cx.fields[name].slot for name in outputs)
    cx.instructions['DMA'] += len(inputs) + len(constants) + len(outputs)
    input_shapes = tuple(shapes[index][:2 if name == 'time' else 3] for index, name in enumerate(inputs))
    output_shapes = tuple(shapes[index][:2 if name == 'time' else 3]
                          for index, name in zip(destinations, outputs, strict=True))

    @nki.jit
    def euler_kernel(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None,
                     seventh=None, eighth=None, ninth=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=fields[index].reshape(shapes[index]))
        if damped:
            nisa.dma_copy(dst=slots[const_index], src=conv.shared_constant(offsets))
        execute_blocks(slots, blocks)
        results = []
        for output, index in enumerate(destinations):
            shape = output_shapes[output]
            result = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index].reshape(shape))
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound,
                       euler_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    """Budget 4 * G * rows * width bytes per partition for each emitted slot.

    Unlike the live peak, slot_bytes includes retired factor/solve and
    quaternion scratch shapes. Exact-shape reuse shares one slot. Reshapes
    are views, results live in HBM and damping offsets DMA into a counted
    slot, so the wrapper needs no extra SBUF staging allocation.
    """
    return build(m, G).sbuf_peak
