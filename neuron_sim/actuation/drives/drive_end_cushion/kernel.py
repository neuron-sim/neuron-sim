"""Unilateral actuator end cushions, with runtime side and damping selection."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class CushionResult(NamedTuple):
    actuator_velocity: np.ndarray
    cushion_force: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    stored_energy: np.ndarray
    dissipated_power: np.ndarray


BINDING = Binding('drive_end_cushion', ('actuator_moment', 'qvel', 'actuator_length', 'command', 'enabled'),
                  CushionResult._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _greater(cx, left, right):
    mask = cx.temp(*left.shape, nl.int32)
    cx.issue('greater', mask, left, right)
    return mask


def emit(cx, constants):
    fields = cx.fields
    moment, qvel, length, command, enabled = (fields[name] for name in BINDING.reads)
    nu, nv = moment.shape
    arms = cx.temp(nu, nv)
    cx.issue('fill', arms, arms, 0.)
    for axis in range(nv):
        cx.issue('copy_if', arms.cols(axis), moment.cols(axis), enabled)
    products = cx.binary('mul_rows', arms, qvel)
    projected = cx.temp(nu, 1)
    cx.issue('sum_cols', projected, products)
    cx.release(products)
    velocity = cx.select(enabled, projected, 0.)
    cx.release(projected)

    onset, *coefficients = constants
    upper = _greater(cx, length, onset.cols(1))
    high = cx.binary('sub', length, onset.cols(1))
    low = cx.binary('sub', onset.cols(0), length)
    penetration = cx.select(upper, high, low)
    cx.release(high)
    cx.release(low)
    masked = cx.select(enabled, penetration, 0.)
    cx.release(penetration)
    zero = cx.binary('fill', masked, 0.)
    active = _greater(cx, masked, zero)
    depth = cx.select(active, masked, 0.)
    cx.release(masked)
    speed = cx.binary('neg', velocity)
    cx.issue('copy_if', speed, velocity, upper)
    rate = cx.select(active, speed, 0.)
    cx.release(speed)
    cx.release(active)

    linear, cubic, compression, rebound = (cx.select(upper, pair.cols(1), pair.cols(0)) for pair in coefficients)
    square = cx.binary('mul', depth)
    cx.issue('mul', cubic, cubic, square)
    spring = cx.binary('add', linear, cubic)
    cx.issue('mul', spring, spring, depth)
    cx.release(depth)
    cx.issue('scale', linear, linear, 0.5)
    cx.issue('scale', cubic, cubic, 0.25)
    energy = cx.binary('add', linear, cubic)
    cx.issue('mul', energy, energy, square)
    for tile in (linear, cubic, square):
        cx.release(tile)

    entering = _greater(cx, rate, zero)
    cx.issue('copy_if', rebound, compression, entering)
    cx.release(entering)
    cx.release(compression)
    damping = cx.binary('mul', rebound, rate)
    cx.release(rebound)
    limit = cx.binary('neg', spring)
    clipped = _greater(cx, limit, damping)
    cx.issue('copy_if', damping, limit, clipped)
    cx.release(clipped)
    cx.release(limit)
    loss = cx.binary('mul', damping, rate)
    cx.release(rate)
    cushion = cx.binary('add', spring, damping)
    cx.release(spring)
    cx.release(damping)
    negative = cx.binary('sub', zero, cushion)
    cx.release(zero)
    cx.issue('copy_if', cushion, negative, upper)
    cx.release(negative)
    cx.release(upper)
    total = cx.binary('add', command, cushion)
    force = cx.select(enabled, total, 0.)
    cx.release(total)

    for axis in range(nv):
        cx.issue('mul', arms.cols(axis), arms.cols(axis), force)
    load = cx.binary('copy', arms.rows(0, 1))
    for motor in range(1, nu):
        cx.issue('add', load, load, arms.rows(motor, 1))
    cx.release(arms)
    fields.update(actuator_velocity=velocity, cushion_force=cushion, actuator_force=force,
                  qfrc_actuator=load, stored_energy=energy, dissipated_power=loss)


def build(nv, onset, stiffness, cubic, compression, rebound, G=1):
    """Specialize the standalone drive model; no environment state is captured."""
    model = onset, stiffness, cubic, compression, rebound
    nu = len(onset)
    if nv < 1 or nu < 1 or any(pair.shape != (nu, 2) or pair.dtype != np.float32 or not np.isfinite(pair).all()
                              for pair in model):
        raise ValueError('expected positive dimensions and finite float32 (nu, 2) parameters')
    if any(lower > upper for lower, upper in onset) or any(value < 0 for pair in model[1:] for value in pair.flat):
        raise ValueError('expected ordered onsets and nonnegative coefficients')
    cx = _conv.Context(G)
    sizes = ((nu, nv), (1, nv), (nu, 1), (nu, 1), (nu, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == 'enabled' else nl.float32)
    constants = tuple(cx.temp(nu, 2) for pair in model)
    values = tuple(np.broadcast_to(pair, (128, G, nu, 2)).copy() for pair in model)
    emit(cx, constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    ninputs = len(BINDING.reads)
    cx.instructions['DMA'] += ninputs + len(values) + len(outputs)

    @nki.jit
    def kernel(moment, qvel, length, command, enabled):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((moment, qvel, length, command, enabled)):
            nisa.dma_copy(dst=slots[index], src=source)
        for index in range(len(values)):
            nisa.dma_copy(dst=slots[ninputs + index], src=_conv.shared_constant(values[index]))
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:ninputs], (np.float32,) * 4 + (np.int32,))


def run(actuator_moment, qvel, actuator_length, command, onset, stiffness, cubic,
        compression, rebound, *, enabled=True) -> CushionResult:
    nenv, nu, nv = actuator_moment.shape
    if qvel.shape != (nenv, nv) or actuator_length.shape != (nenv, nu) or command.shape != (nenv, nu):
        raise ValueError('inconsistent transmission or drive shapes')
    inputs = actuator_moment, qvel, actuator_length, command
    if any(field.dtype != np.float32 for field in inputs):
        raise ValueError('expected float32 drive inputs')
    enabled = np.broadcast_to(enabled, command.shape)
    if enabled.dtype != np.bool_ or len(onset) != nu:
        raise ValueError('expected boolean enabled mask and matching model size')
    kernel = build(nv, onset, stiffness, cubic, compression, rebound)
    outputs = (np.empty_like(qvel if name == 'qfrc_actuator' else command) for name in BINDING.writes)
    result = kernel.simulate(_Data(nenv, qvel.dtype, *inputs, enabled, *outputs))
    return CushionResult(*(getattr(result, name) for name in BINDING.writes))
