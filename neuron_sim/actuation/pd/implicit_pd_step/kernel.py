"""Fused end-velocity PD feedback and single transmission projection."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.drives.motor_envelope import kernel as motor_envelope
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.actuation.core.actuation.kernel import _clip
from neuron_sim.actuation.pd.implicit_orientation_pd.kernel import _world_error
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.actuation.pd.task_position_pd.kernel import _matmul, _view, execute_ops
from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.actuation.pd.implicit_pd_step.static import BINDING, HISTORY, fields, orientation
from neuron_sim.types import DisableBit


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _masked_rows(cx, matrix, mask):
    result = cx.binary('fill', matrix, 0.)
    _chol._binary(cx, 'masked_jac', _view(cx, result), _view(cx, matrix),
                  _view(cx, mask, *matrix.shape, 1, 0))
    return result


def _solve(cx, jac, velocity, error, active, dt):
    """Solve (I + sqrt(D) J M^-1 J.T sqrt(D)) y = feedback / sqrt(D)."""
    ports = cx.fields
    count, nv = jac.shape
    response = cx.temp(count, nv)
    system = cx.temp(count, count)
    _matmul(cx, response, jac, ports['mass_response'])
    _matmul(cx, system, response, jac, transpose_right=True)
    cx.release(response)
    diagonal = _view(cx, system, count, 1, count + 1, 0)
    diag = cx.temp(count, 1)
    _chol._binary(cx, 'strided_copy', _view(cx, diag), diagonal, None)
    valid = _positive(cx, diag)
    speed = cx.temp(count, 1)
    _matmul(cx, speed, jac, velocity)
    rhs = cx.binary('scale', speed, dt)
    cx.issue('sub', rhs, error, rhs)
    cx.issue('mul', rhs, ports['pd_kp'], rhs)
    cx.issue('sub', speed, ports['pd_target_velocity'], speed)
    cx.issue('mul', speed, ports['pd_kd'], speed)
    cx.issue('add', rhs, rhs, speed)
    cx.release(speed)
    weight = cx.binary('scale', ports['pd_kp'], dt)
    cx.issue('add', weight, weight, ports['pd_kd'])
    cx.issue('scale', weight, weight, dt)
    gain = _positive(cx, weight)
    cx.issue('mul', valid, valid, gain)
    cx.issue('mul', valid, valid, active)
    safe = cx.select(valid, weight, 1.)
    _release(cx, gain, weight)
    inv_root = emit_rsqrt(cx, safe)
    cx.issue('mul', safe, safe, inv_root)
    cx.release(inv_root)
    inverse = emit_recip(cx, safe, seed=lambda context, value: context.binary('recip_exact', value), steps=0)
    scale = cx.select(valid, safe, 0.)
    cx.issue('mul', rhs, rhs, inverse)
    solution = cx.select(valid, rhs, 0.)
    _release(cx, rhs, safe, inverse)
    for strides in ((1, 0), (0, 1)):
        _chol._binary(cx, 'broadcast_mul', _view(cx, system), _view(cx, system),
                      _view(cx, scale, count, count, *strides))
    _chol._binary(cx, 'strided_copy', _view(cx, diag), diagonal, None)
    cx.issue('offset', diag, diag, 1.)
    _chol._binary(cx, 'strided_copy', diagonal, _view(cx, diag), None)
    cx.release(diag)
    pivots, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, pivots, solution)
    cx.issue('mul', solution, solution, scale)
    _release(cx, system, pivots, failed, scale)
    return solution, valid


def emit(cx, model, constants=()):
    ports = cx.fields
    count, nv = model.nout, model.nv
    if not count or model.opt.disableflags & DisableBit.ACTUATION:
        for name in ('actuator_force', 'qfrc_actuator', 'pd_valid'):
            if name in ports:
                cx.issue('fill', ports[name], ports[name], 0.)
        return
    groups = tables(model)
    dt = float(model.opt.timestep)
    selected = ports['pd_selected']
    enabled = cx.binary('copy', ports['pd_enabled'])
    active = cx.select(selected, enabled, 0.)
    cx.release(enabled)
    force = ports['actuator_force']
    held = cx.binary('copy', force)
    zero = cx.binary('fill', force, 0.)
    cx.issue('copy_if', held, zero, selected)
    for slot in model.actuator_outadr[groups['disabled']]:
        for tile in (held, active):
            row = tile.rows(int(slot), 1)
            cx.issue('fill', row, row, 0.)
    if not nv:
        cx.issue('copy', force, held)
        cx.issue('copy', ports['pd_valid'], zero)
        _release(cx, held, active, zero)
        return
    magnitude = cx.binary('abs', held)
    loaded = _positive(cx, magnitude)
    used = cx.binary('add', loaded, active)
    moment = _masked_rows(cx, ports['actuator_moment'], used)
    _release(cx, magnitude, used)
    for dof in range(nv):
        fixed = cx.binary('le', ports['mass_response'].rows(dof, 1).cols(dof), 0.)
        _chol._binary(cx, 'masked_jac', _view(cx, moment.cols(dof)), _view(cx, zero),
                      _view(cx, fixed, count, 1, 0, 0))
        cx.release(fixed)
    cx.release(zero)
    jac = _masked_rows(cx, moment, active)
    total = ports['qfrc_actuator']
    _matmul(cx, total, moment, held, transpose_left=True)
    velocity = cx.temp(nv, 1)
    _matmul(cx, velocity, ports['mass_response'], total)
    cx.issue('scale', velocity, velocity, dt)
    cx.issue('add', velocity, velocity, ports['qvel'])
    error = cx.binary('sub', ports['pd_target_length'], ports['actuator_length'])
    for task, slots in enumerate(orientation(model)):
        rotation = cx.temp(3, 1)
        _world_error(cx, ports['pd_xquat'].rows(task, 1), ports['pd_target_xquat'].rows(task, 1), rotation)
        for axis, slot in enumerate(slots):
            cx.issue('copy', error.rows(int(slot), 1), rotation.rows(axis, 1))
        cx.release(rotation)
    command, valid = _solve(cx, jac, velocity, error, active, dt)
    _release(cx, active, velocity)
    for index in groups['force_limit']:
        _clip(cx, command.rows(int(model.actuator_outadr[index]), 1), model.actuator_forcerange[index])
    if constants:
        shaft = cx.temp(count, 1)
        _matmul(cx, shaft, jac, ports['qvel'])
        limit = motor_envelope._limit(cx, shaft, command, *constants)
        negative = cx.binary('neg', limit)
        for edge, left, right in ((negative, negative, command), (limit, command, limit)):
            outside = cx.binary('greater', left, right)
            cx.issue('copy_if', command, edge, outside)
            cx.release(outside)
        _release(cx, shaft, limit, negative)
    cx.issue('copy', force, held)
    cx.issue('copy_if', force, command, valid)
    cx.issue('copy', ports['pd_valid'], valid)
    for name, value in zip(HISTORY, (error, ports['pd_target_velocity'], force), strict=True):
        cx.issue('copy_if', ports[name], value, valid)
    _release(cx, command, error, held, jac)
    _matmul(cx, total, moment, force, transpose_left=True)
    cx.issue('add', loaded, loaded, valid)
    for index in groups['joint_limit']:
        dof = int(model.jnt_dofadr[index])
        value = total.rows(dof, 1)
        _clip(cx, value, model.jnt_actfrcrange[index])
        arms = cx.binary('abs', moment.cols(dof))
        driven = cx.temp(1, 1)
        _matmul(cx, driven, arms, loaded, transpose_left=True)
        idle = cx.binary('le', driven, 0.)
        cx.issue('copy_if', value, driven, idle)
        _release(cx, arms, driven, idle)
    _release(cx, valid, loaded, moment)


def _build(model, group):
    cx = _conv.Context(group)
    spec = fields(model)
    inputs = tuple(name for name in BINDING.reads if all(spec[name][0]))
    outputs = tuple(name for name in BINDING.writes if all(spec[name][0]))
    for name in dict.fromkeys(inputs + outputs):
        shape, dtype = spec[name]
        cx.fields[name] = cx.temp(shape[0], shape[1] if len(shape) == 2 else 1,
                                  nl.int32 if dtype == np.bool_ else nl.float32)
    curves = ('pd_speed', 'pd_drive', 'pd_brake')
    loads = []
    constants = []
    if any(name in model.arrays for name in curves):
        if not all(name in model.arrays for name in curves):
            raise ValueError('Expected pd_speed, pd_drive and pd_brake together')
        curves = tuple(model.arrays[name] for name in curves)
        speed, drive, brake = curves
        if (speed.ndim != 2 or speed.shape[0] != model.nout or speed.shape[1] < 2
                or any(values.shape != speed.shape or not np.isfinite(values).all() for values in curves)):
            raise ValueError('Expected matching finite (nout, nk) curves with at least two knots')
        if (speed[:, 0] != 0).any() or (speed[:, 1:] <= speed[:, :-1]).any():
            raise ValueError('Speed knots must increase strictly from zero')
        if (drive < 0).any() or (brake < 0).any() or (drive[:, -1] != 0).any():
            raise ValueError('Invalid drive or brake limits')
        for values in curves if model.nout else ():
            tile = cx.temp(*values.shape)
            constants.append(tile)
            loads.append((tile.slot, np.broadcast_to(values, cx.shapes[tile.slot]).copy()))
    emit(cx, model, constants)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple((cx.fields[name].slot, (128, group, *spec[name][0])) for name in outputs)
    input_shapes = tuple((128, group, *spec[name][0]) for name in inputs)
    input_types = tuple(np.int32 if spec[name][1] == np.bool_ else np.float32 for name in inputs)
    cx.instructions['DMA'] = len(inputs) + len(outputs) + len(loads)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index].reshape(shapes[index]))
        for slot, values in loads:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(values))
        execute_ops(slots, ops)
        results = []
        for slot, shape in destinations:
            out = nl.ndarray(shape, dtype=types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot].reshape(shape))
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, input_shapes, input_types, inputs, outputs)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def run(m, d):
    """Run the kernel on a host batch and return the batch with the written ports replaced.

    This is the device entry of ``ns.ops.run("implicit_pd_step", model, data, device=...)`` on
    ``"simulator"`` and ``"trainium"``. ``data`` is a float32 host batch that holds every port of
    ``static.fields(model)`` with the environment axis first; other fields are kept as they are.
    The kernel is launched on the device of the current standalone launch scope, one batch of 128
    environments at a time, like the simulator stage of the step.
    """
    if d.dtype != np.float32:
        raise TypeError('implicit_pd_step on a device needs a float32 batch; use device="cpu" for float64')
    ports = fields(m.cast(np.float32))
    missing = [name for name in ports if getattr(d, name, None) is None]
    if missing:
        raise ValueError(f'implicit_pd_step: the batch lacks the ports {missing}; '
                         'static.fields(model) lists every port with its shape and dtype')
    for name, (shape, dtype) in ports.items():
        value = getattr(d, name)
        if value.shape != (d.nenv, *shape) or value.dtype != dtype:
            raise ValueError(f'Invalid shape or dtype for {name}')
    return build(m, G=1).simulate(d)
