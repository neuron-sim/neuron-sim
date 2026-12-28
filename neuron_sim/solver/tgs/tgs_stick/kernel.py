"""Resident TGS anchor history across a static sequence of runtime contact frames."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.friction_disk_projection.kernel import _square_scale
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "tgs_stick",
    ("contact_id", "valid", "tangent", "velocity", "response", "old_impulse", "normal_impulse",
     "friction", "timestep", "initial_id", "initial_valid", "initial_tangent", "initial_offset"),
    ("source", "target", "impulse", "delta", "sliding", "history_id", "history_valid",
     "history_tangent", "history_offset"),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_INTEGER = ("contact_id", "initial_id")
_MASKS = ("valid", "initial_valid")
# Each output's tail after [env, step, slot] and its host dtype; the kernel's rows are step-major.
_OUTPUTS = {"source": ((), np.int32), "target": ((2,), np.float32), "impulse": ((2,), np.float32),
            "delta": ((2,), np.float32), "sliding": ((), np.bool_), "history_id": ((), np.int32),
            "history_valid": ((), np.bool_), "history_tangent": ((2, 3), np.float32),
            "history_offset": ((2,), np.float32)}


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == "stick_xor":
            old = _conv._view(slots, left)
            current = _conv._view(slots, right).broadcast(2, old.shape[2])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=old, data2=current,
                               op=nl.bitwise_xor, engine=nisa.vector_engine)
        else:
            lower(slots, (instruction,))


def _claim(cx, ids, live, history, source):
    old_ids, old_valid, frame, offset = history
    rows = ids.shape[0]
    available = cx.binary("copy", old_valid)
    world = cx.temp(old_ids.shape[0], 3)
    for axis in range(3):
        first = cx.binary("mul", frame.cols(axis), offset.cols(0))
        second = cx.binary("mul", frame.cols(axis + 3), offset.cols(1))
        cx.issue("add", world.cols(axis), first, second)
        cx.release(first)
        cx.release(second)
    anchor = cx.temp(rows, 3)
    cx.issue("fill", anchor, anchor, 0.)
    cx.issue("fill", source, source, -1)
    difference = cx.temp(*old_ids.shape, nl.int32)
    index = cx.temp(1, 1, nl.int32)
    zero = cx.temp(*old_ids.shape)
    cx.issue("fill", zero, zero, 0.)
    for slot in range(rows):
        cx.ops.append(("stick_xor", difference.ref(), old_ids.ref(), ids.rows(slot, 1).ref()))
        cx.instructions["Vector"] += 1
        matches = cx.binary("mul_rows", available, live.rows(slot, 1))
        cx.issue("copy_if", matches, zero, difference)
        cx.issue("copy_if", available, zero, matches)
        for old in reversed(range(old_ids.shape[0])):
            match = matches.rows(old, 1)
            cx.issue("fill", index, index, old)
            cx.issue("copy_if", source.rows(slot, 1), index, match)
            for axis in range(3):
                cx.issue("copy_if", anchor.rows(slot, 1).cols(axis), world.rows(old, 1).cols(axis), match)
        cx.release(matches)
    for tile in (available, world, difference, index, zero):
        cx.release(tile)
    return anchor


def _project(cx, trial, normal, friction, live, impulse, sticking):
    radius = cx.binary("mul", normal, friction)
    zero = cx.binary("fill", radius, 0.)
    positive = cx.binary("greater", radius, zero)
    cx.release(zero)
    cx.issue("mul", positive, positive, live)
    components = [cx.select(positive, trial.cols(axis), 0.) for axis in range(2)]
    factor = _square_scale(cx, radius, components)
    cx.issue("mul", radius, radius, factor)
    squares = [cx.binary("mul", component, factor) for component in components]
    cx.release(factor)
    for square in squares:
        cx.issue("mul", square, square, square)
    length_sq = cx.binary("add", *squares)
    for square in squares:
        cx.release(square)
    radius_sq = cx.binary("mul", radius, radius)
    outside = cx.binary("greater", length_sq, radius_sq)
    cx.release(radius_sq)
    inside = cx.binary("lt", outside, 1.)
    cx.issue("mul", sticking, positive, inside)
    cx.release(inside)
    cx.release(positive)
    safe = cx.select(outside, length_sq, 1.)
    cx.release(length_sq)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue("mul", inverse, inverse, radius)
    cx.release(radius)
    scale = cx.select(outside, inverse, 1.)
    cx.release(inverse)
    cx.release(outside)
    for axis, component in enumerate(components):
        cx.issue("mul", component, component, scale)
        cx.issue("copy_if", impulse.cols(axis), component, live)
        cx.release(component)
    cx.release(scale)


def emit(cx, inputs, history, outputs):
    """Advance one substep; all input and output tiles belong to the caller."""
    ids, valid, frame, velocity, matrix, previous, normal, friction, duration = inputs
    source, target, impulse, delta, sliding, saved_id, sticking, saved_frame, saved_offset = outputs
    rows = ids.shape[0]
    first, cross, second = (matrix.cols(col) for col in (0, 1, 3))
    determinant = cx.binary("mul", first, second)
    square = cx.binary("mul", cross, cross)
    cx.issue("sub", determinant, determinant, square)
    cx.release(square)
    zero = cx.binary("fill", first, 0.)
    live = cx.binary("greater", first, zero)
    positive = cx.binary("greater", determinant, zero)
    cx.issue("mul", live, live, positive)
    cx.release(positive)
    invalid = cx.binary("lt", valid, 1.)
    cx.issue("copy_if", live, zero, invalid)
    cx.release(invalid)
    cx.release(zero)
    anchor = _claim(cx, ids, live, history, source)
    inverse_dt = emit_recip(cx, duration)
    offset = cx.temp(rows, 2)
    residual = cx.temp(rows, 2)
    for axis in range(2):
        direction = frame.cols(3 * axis, 3)
        speed = _math.emit_dot3(cx, direction, velocity)
        transported = _math.emit_dot3(cx, direction, anchor)
        travel = cx.binary("mul", speed, duration)
        cx.issue("add", offset.cols(axis), transported, travel)
        cx.release(travel)
        cx.release(transported)
        restoring = cx.binary("mul", offset.cols(axis), inverse_dt)
        cx.issue("neg", restoring, restoring)
        cx.issue("fill", target.cols(axis), target.cols(axis), 0.)
        cx.issue("copy_if", target.cols(axis), restoring, live)
        cx.issue("sub", residual.cols(axis), restoring, speed)
        cx.release(restoring)
        cx.release(speed)
    cx.release(anchor)
    cx.release(inverse_dt)
    safe = cx.select(live, determinant, 1.)
    cx.release(determinant)
    inverse = emit_recip(cx, safe)
    cx.release(safe)
    trial = cx.temp(rows, 2)
    cx.issue("fill", impulse, impulse, 0.)
    for axis, diagonal in enumerate((second, first)):
        cx.issue("copy_if", impulse.cols(axis), previous.cols(axis), valid)
        correction = cx.binary("mul", diagonal, residual.cols(axis))
        coupling = cx.binary("mul", cross, residual.cols(1 - axis))
        cx.issue("sub", correction, correction, coupling)
        cx.release(coupling)
        cx.issue("mul", correction, correction, inverse)
        cx.issue("add", trial.cols(axis), impulse.cols(axis), correction)
        cx.release(correction)
    cx.release(inverse)
    cx.release(residual)
    cx.issue("copy", delta, impulse)
    _project(cx, trial, normal, friction, live, impulse, sticking)
    cx.release(trial)
    cx.issue("sub", delta, impulse, delta)
    cx.issue("copy", sliding, live)
    cx.issue("sub", sliding, sliding, sticking)
    cx.release(live)
    for dest, value in ((saved_id, ids), (saved_frame, frame), (saved_offset, offset)):
        cx.issue("fill", dest, dest, 0)
        for col in range(dest.shape[1]):
            cx.issue("copy_if", dest.cols(col), value.cols(col), sticking)
    cx.release(offset)


def build(m=None, G=1, *, nslot=1, steps=1, nold=None):
    """Rows are step-major. Only the initial snapshot enters from HBM."""
    nold = nslot if nold is None else nold
    if any(type(size) is not int or size < 1 for size in (nslot, steps, nold)):
        raise ValueError("expected positive slot and step counts")
    if m is not None:
        return m.cache((__name__, G, nslot, steps, nold),
                       lambda: build(G=G, nslot=nslot, steps=steps, nold=nold))
    cx = _conv.Context(G)
    rows = nslot * steps
    widths = (1, 1, 6, 3, 4, 2, 1, 1, 1, 1, 1, 6, 2)
    types = tuple(np.int32 if index in (0, 1, 9, 10) else np.float32 for index in range(len(widths)))
    inputs = [cx.temp(rows if index < 9 else nold, width, nl.int32 if types[index] == np.int32 else nl.float32)
              for index, width in enumerate(widths)]
    outputs = [cx.temp(rows, width, nl.int32 if index in (0, 4, 5, 6) else nl.float32)
               for index, width in enumerate((1, 2, 2, 2, 1, 1, 1, 6, 2))]
    history = inputs[9:]
    for step in range(steps):
        current = [tile.rows(step * nslot, nslot) for tile in inputs[:9]]
        result = [tile.rows(step * nslot, nslot) for tile in outputs]
        emit(cx, current, history, result)
        history = result[5:]
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in outputs)
    cx.instructions["DMA"] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")

    @nki.jit
    def kernel(contact_id, valid, tangent, velocity, response, old_impulse, normal_impulse, friction,
               timestep, initial_id, initial_valid, initial_tangent, initial_offset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((contact_id, valid, tangent, velocity, response, old_impulse,
                                        normal_impulse, friction, timestep, initial_id, initial_valid,
                                        initial_tangent, initial_offset)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in indices:
            dest = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            results.append(dest)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def bind(contact_id, valid, tangent, velocity, response, old_impulse, normal_impulse, friction, timestep,
         history=None):
    """Pack [env, step, slot, ...] ports and one optional [env, old_slot, ...] snapshot.

    Returns the float32 batch of the kernel: its input ports (ids int32, masks boolean, the rest float32) and
    one zero array per output, ``[env, step, slot, ...]``, that ``Kernel.simulate`` fills (what ``ops.run``
    on a device returns, through the ``prepared`` adapter).
    """
    nenv, steps, nslot = valid.shape
    duration = np.broadcast_to(np.asarray(timestep, np.float32), (steps,))
    if not all(0 < value < float("inf") for value in duration):
        raise ValueError("expected finite positive substep durations")
    if history is None or not history[1].shape[1]:
        history = (np.zeros((nenv, nslot), np.int32), np.zeros((nenv, nslot), bool),
                   np.zeros((nenv, nslot, 2, 3), np.float32), np.zeros((nenv, nslot, 2), np.float32))
    values = (contact_id, valid, tangent, velocity, response, old_impulse,
              np.broadcast_to(normal_impulse, valid.shape), np.broadcast_to(friction, valid.shape),
              np.broadcast_to(duration[None, :, None], valid.shape), *history)
    fields = {}
    for name, value in zip(BINDING.reads, values, strict=True):
        dtype = np.int32 if name in _INTEGER else np.bool_ if name in _MASKS else np.float32
        fields[name] = np.asarray(value, dtype)
    for name, (tail, dtype) in _OUTPUTS.items():
        fields[name] = np.zeros((nenv, steps, nslot, *tail), dtype)
    return _Data(nenv, np.float32, **fields)
