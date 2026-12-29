"""Float32 group clocks with device-side event and sequence commits."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('sensor_clock_randomization', ('frame',), ('updated', 'events'))


class SensorClockState(NamedTuple):
    local_time: np.ndarray
    rate: np.ndarray
    phase: np.ndarray
    sequence: np.ndarray
    last_local: np.ndarray
    last_sim: np.ndarray


class SensorClockResult(NamedTuple):
    count: np.ndarray
    sequence: np.ndarray
    last_local: np.ndarray
    last_sim: np.ndarray
    state: SensorClockState


def _floor(cx, value):
    """Correct either rounded or truncated conversion; larger floats are integral."""
    op = cx.binary
    small = op('lt', op('abs', value), 2.**23)
    safe = cx.select(small, value, 0.)
    integer = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', integer, safe)
    rounded = op('copy', integer)
    return cx.select(small, op('sub', rounded, op('greater', rounded, safe)), value)


def _split(op, value):
    """Veltkamp split: ``value = high + low`` exactly, each half 12 significant bits, so products of halves are
    exact in float32."""
    scaled = op('scale', value, 4097.)
    high = op('sub', scaled, op('sub', scaled, value))
    return high, op('sub', value, high)


def _residual(op, numerator, quotient, denominator, halves):
    """``numerator - quotient * denominator``, exact for a faithful quotient (within an ulp of the true one).

    Dekker's product gives ``quotient * denominator = product + error`` exactly; ``numerator - product`` is exact
    (Sterbenz: the two are within a factor of two) and so is the final difference: a faithful quotient's residual is
    a float32 (under 2**24 units of ulp(quotient) * ulp(denominator)). For a quotient 1.5 ulp off it may round once,
    in its last bit."""
    high, low = _split(op, quotient)
    other_high, other_low = halves
    product = op('mul', quotient, denominator)
    error = op('sub', op('mul', high, other_high), product)
    for left, right in ((high, other_low), (low, other_high), (low, other_low)):
        error = op('add', error, op('mul', left, right))
    return op('sub', op('sub', numerator, product), error)


def _divide(cx, numerator, denominator):
    """``numerator / denominator`` rounded as float32 division rounds it, on every device.

    ``prim_recip.emit_div`` multiplies by a reciprocal. On Trainium2 that is the Scalar-engine table and one Newton
    step, 1 to 2 ulp off; the NKI simulator's is correctly rounded but the product still rounds twice, an ulp from
    the quotient in about a quarter of cases. ``last_sim`` subtracts ``age / speed`` from the step's end and
    cancels (0.002 - 0.0015), so one ulp of a quotient is two of the tick time: on chip day r2 the chip read
    0.00049810135, the simulator 0.00049810146, the reference 0.00049810135. Here every operation is a Vector-engine
    reciprocal (correctly rounded on Trainium2 and in the simulator), add, subtract, multiply or compare, each
    exactly rounded, and the result is the correctly rounded quotient, the reference's:

    1. ``q = numerator * (1 / denominator)``, within 1.5 ulp.
    2. One correction with the residual (:func:`_residual`, rounded at most in its last bit) leaves ``q`` within
       half an ulp and a few 2**-24 ulp of the quotient: faithful.
    3. The true quotient lies past the midpoint between ``q`` and its neighbour toward it exactly when the exact
       residual exceeds half that ulp times the denominator (a power-of-two scaling, exact); no quotient of two
       float32 values is a midpoint, so the comparison decides, and ``q`` moves one ulp (half an ulp's step below a
       power of two).

    Domain: numerator >= 0 and a positive normal denominator whose quotient's ulp times the denominator stays
    normal (phase / frequency and age / rate here); a zero numerator gives zero.
    """
    scratch = []

    def op(*arguments):
        scratch.append(cx.binary(*arguments))
        return scratch[-1]

    reciprocal = op('recip_exact', denominator)
    halves = _split(op, denominator)
    quotient = op('mul', numerator, reciprocal)
    for check in range(2):
        residual = _residual(op, numerator, quotient, denominator, halves)
        if check == 0:
            quotient = op('add', quotient, op('mul', residual, reciprocal))
    power = op('mask_bits', quotient, 0x7F800000)        # 2**exponent of the (nonnegative) quotient
    up_step = op('scale', power, 2.**-23)
    below = op('offset', op('scale', op('greater', quotient, power), .5), .5)   # 1/2 at a power of two, else 1
    down_step = op('mul', up_step, below)
    up_half = op('mul', op('scale', up_step, .5), denominator)
    down_half = op('mul', up_half, below)
    up = op('greater', residual, up_half)
    down = op('greater', op('neg', residual), down_half)
    quotient = op('add', quotient, op('mul', up, up_step))
    quotient = op('sub', quotient, op('mul', down, down_step))
    for tile in scratch[:-1]:
        cx.release(tile)
    return quotient


def _advance_sequence(cx, previous, redraw, count, output):
    """Add in radix 65536: no float operation rounds a sequence word."""
    op = cx.binary
    keep = op('le', redraw, 0.)
    carry = op('fill', count, 0.)
    for index in range(4):
        if index < 3:
            upper = _floor(cx, op('scale', count, 2.**-16))
            digit = op('sub', count, op('scale', upper, 65536.))
            count = upper
        else:
            digit = count
        prior = cx.select(keep, previous.cols(index), 0.)
        total = op('add', op('add', prior, digit), carry)
        if index < 3:
            carry = op('ge', total, 65536.)
            total = op('sub', total, op('scale', carry, 65536.))
        cx.issue('copy', output.cols(index), total)
    return op('ge', total, 32768.)


def emit(cx, groups):
    frame = cx.fields['frame']
    op = cx.binary
    start, duration, hz, active, reset, initial, override, rate = (frame.cols(index) for index in range(8))
    redraw = cx.select(initial, initial, op('mul', active, reset))

    def draw(index):
        unit, low, high = (frame.cols(index + offset) for offset in range(3))
        mapped = op('add', low, op('mul', unit, op('sub', high, low)))
        return cx.select(op('ge', unit, 1.), high, mapped)

    origin = op('add', start, draw(8))
    grid = op('mul', origin, hz)
    fraction = op('sub', grid, _floor(cx, grid))
    phase = cx.select(redraw, cx.select(op('lt', fraction, 1.), fraction, 0.), frame.cols(16))
    local = cx.select(redraw, origin, frame.cols(14))
    speed = cx.select(redraw, op('offset', draw(11), 1.), frame.cols(15))
    speed = cx.select(op('mul', active, override), rate, speed)
    elapsed = cx.select(active, op('mul', duration, speed), 0.)
    local = cx.select(active, op('add', local, elapsed), local)
    cycles = op('add', phase, op('mul', elapsed, hz))
    count = _floor(cx, cycles)
    phase = cx.select(active, op('sub', cycles, count), phase)
    due = op('ge', count, 1.)
    age = _divide(cx, phase, hz)
    stamp = op('sub', op('add', start, duration), _divide(cx, age, speed))
    updated = cx.temp(frame.shape[0], 11)
    for index, value in enumerate((local, speed, phase)):
        cx.issue('copy', updated.cols(index), value)
    for index, value in enumerate((op('sub', local, age), stamp)):
        previous = cx.select(redraw, frame.cols(23), frame.cols(17 + index))
        cx.issue('copy', updated.cols(3 + index), cx.select(due, value, previous))
    overflow = _advance_sequence(cx, frame.cols(19, 4), redraw, count, updated.cols(5, 4))
    cx.issue('copy', updated.cols(9), count)
    cx.issue('copy', updated.cols(10), overflow)
    return updated, _conv.gather_static(cx, updated.cols(3, 7), groups)


def build(m, G=1):
    """Static descriptor: (number of clocks, device-to-clock indices)."""
    clocks, groups = m
    cx = _conv.Context(G)
    cx.fields['frame'] = cx.temp(clocks, 24)
    updated, events = emit(cx, groups)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    state_slot, event_slot = updated.slot, events.slot
    cx.instructions['DMA'] = 3

    @nki.jit
    def kernel(frame):
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=frame)
        _conv.execute_ops(slots, ops)
        state_out = nl.ndarray(shapes[state_slot], dtype=nl.float32, buffer=nl.shared_hbm)
        event_out = nl.ndarray(shapes[event_slot], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=state_out, src=slots[state_slot])
        nisa.dma_copy(dst=event_out, src=slots[event_slot])
        return state_out, event_out

    leaf = _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:1])
    leaf.clock_layout = clocks, tuple(groups)
    return leaf


def _mask(value, shape, default):
    if value is None:
        return np.full(shape, default, bool)
    array = np.asarray(value)
    if array.shape != shape or array.dtype != bool:
        raise ValueError('expected boolean clock mask')
    return array


def _sequence(words):
    return np.ascontiguousarray(words, np.uint16).view(np.int64)[..., 0]


def sensor_clock_randomization(sim_time, dt, frequency, groups, *, state=None, samples=None,
                               bounds=0, reset=None, selected=None, rate=None, kernel=None):
    """Advance a batch, optionally reusing a leaf built for this device map."""
    initial = state is None
    if samples is not None:
        samples = np.asarray(samples)
        if samples.ndim != 3 or samples.shape[2] != 2 or samples.dtype != np.float32:
            raise ValueError('expected float32 samples (E, clocks, 2)')
    if initial and samples is None:
        raise ValueError('initialization requires samples')
    shape = samples.shape[:2] if initial else state.local_time.shape
    if not initial and (len(shape) != 2 or any(
        field.shape != shape or field.dtype != (np.int64 if index == 3 else np.float32)
        for index, field in enumerate(state)
    )):
        raise ValueError('incompatible clock state')
    nenv, clocks = shape
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.dtype.kind not in 'iu' or (groups < 0).any() or (groups >= clocks).any():
        raise ValueError('invalid group indices')
    active = _mask(selected, shape, True)
    reset = _mask(reset, shape, False)
    frame = np.zeros((*shape, 24), np.float32)
    for index, value in enumerate((sim_time, dt)):
        frame[..., index] = np.broadcast_to(np.asarray(value, np.float32), (nenv,))[:, None]
    frame[..., 2] = frequency
    if not np.isfinite(frame[..., :3]).all() or (frame[..., 1] < 0).any() or (frame[..., 2] <= 0).any():
        raise ValueError('expected finite times, nonnegative duration and positive frequency')
    frame[..., 3], frame[..., 4], frame[..., 5] = active, reset, initial
    if rate is not None:
        frame[..., 6], frame[..., 7] = 1, rate
        speeds = frame[..., 7][active]
        if not np.isfinite(speeds).all() or (speeds <= 0).any():
            raise ValueError('invalid rate')
    required = np.ones(shape, bool) if initial else active & reset
    if required.any():
        if samples is None or samples.shape[:2] != shape:
            raise ValueError('reset requires matching samples')
        unit = samples[required]
        limits = np.broadcast_to(np.asarray(bounds, np.float32), (clocks, 2, 2))
        if not ((unit >= 0) & (unit <= 1)).all() or not np.isfinite(limits).all() or (
            limits[..., 0] > limits[..., 1]
        ).any() or (limits[:, 1, 0] <= -1).any():
            raise ValueError('invalid samples or bounds')
        frame[..., 8:14:3] = samples
        frame[..., 9:11], frame[..., 12:14] = limits[:, 0], limits[:, 1]
    if not initial:
        frame[..., 14:17] = np.stack(state[:3], axis=-1)
        frame[..., 17:19] = np.stack(state[4:], axis=-1)
        frame[..., 19:23] = np.ascontiguousarray(state.sequence).view(np.uint16).reshape(*shape, 4)
    frame[..., 23] = np.nan
    layout = clocks, tuple(groups.tolist()) or (0,)
    kernel = kernel or build(layout)
    if kernel.clock_layout != layout:
        raise ValueError('kernel clock layout mismatch')
    updated = np.empty((*shape, 11), np.float32)
    events = np.empty((nenv, len(layout[1]), 7), np.float32)
    batch = 128 * kernel.G
    for index, inputs in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, frame=frame))):
        start = index * batch
        size = min(batch, nenv - start)
        for dest, result in zip((updated, events), kernel.simulate_batch(*inputs), strict=True):
            dest[start:start + size] = result.reshape(batch, *dest.shape[1:])[:size]
    if (updated[..., 9] >= 2.**63).any() or updated[..., 10].any():
        raise OverflowError('sample count or sequence outside int64')
    current = SensorClockState(updated[..., 0], updated[..., 1], updated[..., 2], _sequence(updated[..., 5:9]),
                               updated[..., 3], updated[..., 4])
    events = events[:, :len(groups)]
    return SensorClockResult(events[..., 6].astype(np.int64), _sequence(events[..., 2:6]),
                             events[..., 0], events[..., 1], current)
