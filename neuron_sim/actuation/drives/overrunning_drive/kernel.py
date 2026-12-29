"""Torque-limited one-way rotor/load pairs on standalone drive ports."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding(
    "overrunning_drive",
    ("rotor_velocity", "qvel", "motor_torque", "qfrc_applied", "load_invweight", "history", "enabled", "reset"),
    ("rotor_velocity", "qvel", "engaged", "impulse", "actuator_force", "qfrc_actuator", "history"),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def bind(rotor_velocity, qvel, motor_torque, qfrc_applied, load_invweight, previous,
         timestep, gear, rotor_inertia, direction, torque_limit, *, enabled=True, reset=False):
    """Bind inputs. Subsequent launches consume the returned Data's history directly."""
    nenv, nu = qvel.shape
    for array in (rotor_velocity, qvel, motor_torque, qfrc_applied, load_invweight):
        if array.shape != qvel.shape or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("expected finite float32 drive arrays matching qvel")
    for array in (gear, rotor_inertia, torque_limit):
        if array.shape != (nu,) or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("expected finite float32 drive parameters per pair")
    if (gear == 0).any() or (rotor_inertia <= 0).any() or (load_invweight < 0).any() or (torque_limit < 0).any():
        raise ValueError("invalid gear, inertia, mobility or torque capacity")
    if direction.shape != (nu,) or not ((direction == 1) | (direction == -1)).all():
        raise ValueError("expected directions +1 or -1 per pair")
    dt = np.asarray(timestep, dtype=np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError("expected a positive finite timestep")
    enabled = np.broadcast_to(enabled, qvel.shape)
    reset = np.broadcast_to(np.broadcast_to(reset, (nenv,))[:, None], qvel.shape)
    if previous.shape != qvel.shape or any(mask.dtype != np.bool_ for mask in (previous, enabled, reset)):
        raise ValueError("expected boolean history and masks")
    params = dict(gear=gear, rotor_inertia=rotor_inertia, direction=direction, torque_limit=torque_limit)
    model = Model(Option(timestep=float(dt)), dict(nu=nu), params, {}, np.float32)
    data = _Data(nenv, np.float32, rotor_velocity, qvel, motor_torque, qfrc_applied, load_invweight,
                 previous, enabled, reset, np.empty_like(previous), *(np.empty_like(qvel) for _ in range(3)))
    return model, data


def emit(cx, model, constants):
    """Borrow inputs and constant tiles; return the seven output tiles in binding order."""
    rotor, load, motor, applied, mobility, history, enabled, reset = (cx.fields[name] for name in BINDING.reads)
    gear, inverse, direction, limit = constants
    dt = float(model.opt.timestep)
    free_rotor = cx.binary("scale", motor, dt)
    cx.issue("mul", free_rotor, free_rotor, inverse)
    cx.issue("add", free_rotor, rotor, free_rotor)
    free_load = cx.binary("scale", applied, dt)
    cx.issue("mul", free_load, free_load, mobility)
    cx.issue("add", free_load, load, free_load)
    closing = cx.binary("mul", gear, free_load)
    cx.issue("sub", closing, free_rotor, closing)
    cx.issue("mul", closing, closing, direction)

    zero = cx.binary("fill", closing, 0.)
    positive = cx.binary("greater", closing, zero)
    nonnegative = cx.binary("ge", closing, 0.)
    retained = cx.select(history, nonnegative, positive)
    cx.issue("copy_if", retained, positive, reset)
    cx.release(nonnegative)
    cx.release(positive)
    capacity = cx.binary("greater", limit, zero)
    cx.release(zero)
    cx.issue("mul", retained, retained, capacity)
    cx.release(capacity)
    active = cx.select(enabled, retained, 0.)
    cx.release(retained)

    response = cx.binary("mul", gear, gear)
    cx.issue("mul", response, response, mobility)
    cx.issue("add", response, response, inverse)
    reciprocal = emit_recip(cx, response, seed=lambda ctx, value: ctx.binary("recip_exact", value), steps=0)
    cx.release(response)
    trial = cx.binary("mul", closing, reciprocal)
    cx.release(reciprocal)
    cx.release(closing)
    cap = cx.binary("scale", limit, dt)
    saturated = cx.binary("greater", trial, cap)
    cx.issue("copy_if", trial, cap, saturated)
    cx.release(saturated)
    cx.release(cap)
    cx.issue("mul", trial, trial, direction)
    impulse = cx.select(active, trial, 0.)
    cx.release(trial)
    engaged = cx.temp(*active.shape, nl.int32)
    cx.issue("copy", engaged, active)
    cx.release(active)

    updated_rotor = cx.binary("mul", impulse, inverse)
    cx.issue("sub", updated_rotor, free_rotor, updated_rotor)
    cx.release(free_rotor)
    updated_load = cx.binary("mul", gear, impulse)
    cx.issue("mul", updated_load, updated_load, mobility)
    cx.issue("add", updated_load, free_load, updated_load)
    cx.release(free_load)
    force = cx.binary("scale", impulse, 1. / dt)
    generalized = cx.binary("mul", gear, force)
    return updated_rotor, updated_load, engaged, impulse, force, generalized, engaged


def build(m: Model, G=1) -> _conv.Kernel:
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    if model.nu < 1:
        raise ValueError("a drive tile requires at least one pair")
    cx = _conv.Context(group)
    inputs = (np.float32,) * 5 + (np.int32,) * 3
    for name, dtype in zip(BINDING.reads, inputs, strict=True):
        cx.fields[name] = cx.temp(1, model.nu, nl.int32 if dtype == np.int32 else nl.float32)
    params = (model.gear, 1 / model.rotor_inertia, model.direction, model.torque_limit)
    constants = tuple(cx.temp(1, model.nu) for _ in params)
    values = tuple(np.broadcast_to(param, cx.shapes[tile.slot]).astype(np.float32)
                   for param, tile in zip(params, constants, strict=True))
    outputs = tuple(tile.slot for tile in emit(cx, model, constants))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(inputs)
    cx.instructions["DMA"] = count + len(values) + len(outputs)

    @nki.jit
    def kernel(rotor_velocity, qvel, motor_torque, qfrc_applied, load_invweight, history, enabled, reset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (rotor_velocity, qvel, motor_torque, qfrc_applied, load_invweight, history, enabled, reset)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        for index, value in enumerate(values):
            nisa.dma_copy(dst=slots[count + index], src=_conv.shared_constant(value))
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            results.append(target)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:count], inputs)
