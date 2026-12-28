"""Fixed-round adaptive Poly6 support on resident particle tiles.

``box = (box_size, periodic)`` (the periodic form, ``Options(advance='periodic')``) gives the pair offsets their
minimum images, as the reference's ``box``: each periodic coordinate is first reduced into ``[0, box_size)``
(``_wrap``), so the offset of two particles lies within one box and ``_nearest`` takes its nearest image.
"""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('sph_adaptive_support', ('pos', 'mass', 'valid', 'smoothing_length', 'h_min', 'h_max', 'eta'),
                  ('smoothing_length', 'density', 'omega', 'candidate_valid', 'neighbor_valid'))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _cbrt(cx, value):
    """Consume a positive tile. Reduce by powers of eight, then refine on [1,8)."""
    scale = cx.binary('fill', value, 1.)
    for power in (-42, 32, 16, 8, 4, 2, 1):
        mask = cx.binary('lt', value, 1.) if power < 0 else cx.binary('ge', value, 8.**power)
        factor = cx.binary('fill', value, 8.**-power)
        multiplier = cx.select(mask, factor, 1.)
        cx.issue('mul', value, value, multiplier)
        cx.issue('scale', factor, scale, 2.**power)
        cx.issue('copy_if', scale, factor, mask)
        _release(cx, mask, factor, multiplier)
    root = cx.binary('offset', value, 6.)
    cx.issue('scale', root, root, 1 / 7)
    for _ in range(4):
        square = cx.binary('mul', root)
        delta = _inverse(cx, square)
        cx.issue('mul', delta, delta, value)
        cx.issue('sub', delta, delta, root)
        cx.issue('scale', delta, delta, 1 / 3)
        cx.issue('add', root, root, delta)
        _release(cx, square, delta)
    cx.issue('mul', root, root, scale)
    _release(cx, value, scale)
    return root


# Binary long division removes up to 2**_TURNS - 1 whole boxes: a periodic coordinate within 2**24 boxes of the
# origin (beyond, one float32 ulp of the coordinate exceeds the box)
_TURNS = 24


def _axes(box):
    """The periodic axes of ``box = (box_size, periodic)`` as ``((axis, float32 length), ...)``; () for None."""
    if box is None:
        return ()
    length = np.asarray(box[0], np.float32)
    periodic = np.asarray(box[1], bool)
    if not length.shape == periodic.shape == (3,) or not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected positive finite xyz box_size and xyz periodic flags')
    return tuple((axis, float(length[axis])) for axis in range(3) if periodic[axis])


def _wrap(cx, tile, axes):
    """A copy of ``tile`` (rows, 3) with each periodic coordinate reduced into ``[0, length)``.

    Binary long division by the box, as ``sph_periodic_multires`` wraps positions: each subtraction of
    ``length * 2**bit`` is exact (the remainder is below twice it), so no large quotient is rounded.
    """
    wrapped = cx.binary('copy', tile)
    rows = tile.shape[0]
    remainder, trial, take = cx.temp(rows, 1), cx.temp(rows, 1), cx.temp(rows, 1)
    for axis, length in axes:
        value = wrapped.cols(axis)
        cx.issue('abs', remainder, value)
        for bit in reversed(range(_TURNS)):
            cx.issue('offset', trial, remainder, -length * 2.**bit)
            cx.issue('ge', take, trial, 0.)
            cx.issue('copy_if', remainder, trial, take)
        # a negative coordinate with a nonzero remainder lies length - remainder above the origin
        cx.issue('lt', take, value, 0.)
        cx.issue('gt', trial, remainder, 0.)
        cx.issue('mul', take, take, trial)
        cx.issue('offset', trial, remainder, -length)
        cx.issue('neg', trial, trial)
        cx.issue('copy', value, remainder)
        cx.issue('copy_if', value, trial, take)
    _release(cx, remainder, trial, take)
    return wrapped


def _nearest(cx, delta, axes):
    """Move ``delta`` (rows, 3), the offset of two wrapped points, to its nearest image on each periodic axis.

    An offset above half the box moves down one box and one below minus half moves up one: the reference's
    ``delta - length * round(delta / length)`` (a tie at exactly half the box stays).
    """
    rows = delta.shape[0]
    mask, moved = cx.temp(rows, 1), cx.temp(rows, 1)
    for axis, length in axes:
        value = delta.cols(axis)
        for test, limit, step in (('gt', .5 * length, -length), ('lt', -.5 * length, length)):
            cx.issue(test, mask, value, limit)
            cx.issue('offset', moved, value, step)
            cx.issue('copy_if', value, moved, mask)
    _release(cx, mask, moved)


def _clip(cx, radius, lower, upper):
    mask = cx.binary('greater', lower, radius)
    cx.issue('copy_if', radius, lower, mask)
    cx.issue('greater', mask, radius, upper)
    cx.issue('copy_if', radius, upper, mask)
    cx.release(mask)


def _pairs(cx, pos, active, upper, axes=()):
    count = pos.shape[0]
    clean = cx.binary('fill', pos, 0.)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), pos.cols(axis), active)
    if axes:
        wrapped = _wrap(cx, clean, axes)
        cx.release(clean)
        clean = wrapped
    ones = cx.binary('fill', pos, 1.)
    limit = cx.binary('mul', upper)
    distances = cx.temp(count, count)
    candidates = cx.temp(count, count, nl.int32)
    for source in range(count):
        delta = cx.binary('mul_rows', ones, clean.rows(source, 1))
        cx.issue('sub', delta, clean, delta)
        if axes:
            _nearest(cx, delta, axes)
        squared = emit_dot3(cx, delta, delta)
        cx.issue('copy', distances.cols(source), squared)
        mask = cx.binary('greater', limit, squared)
        cx.issue('mul', mask, mask, active)
        cx.issue('mul_rows', mask, mask, active.rows(source, 1))
        cx.issue('copy', candidates.cols(source), mask)
        _release(cx, delta, squared, mask)
    _release(cx, clean, ones, limit)
    return distances, candidates


def _reduce(cx, distances, candidates, mass, radius, neighbors):
    square = cx.binary('mul', radius)
    inverse = _inverse(cx, square)
    total = cx.binary('fill', mass, 0.)
    moment = cx.binary('fill', mass, 0.) if neighbors is not None else None
    ones = cx.binary('fill', mass, 1.)
    for source in range(mass.shape[0]):
        dist = distances.cols(source)
        inside = cx.binary('greater', square, dist)
        cx.issue('mul', inside, inside, candidates.cols(source))
        if neighbors is not None:
            cx.issue('copy', neighbors.cols(source), inside)
        ratio = cx.select(inside, dist, 0.)
        cx.issue('mul', ratio, ratio, inverse)
        factor = cx.binary('sub', ones, ratio)
        weight = cx.binary('mul_rows', inside, mass.rows(source, 1))
        cx.issue('mul', weight, weight, factor)
        cx.issue('mul', weight, weight, factor)
        cx.issue('mul', factor, weight, factor)
        cx.issue('add', total, total, factor)
        if moment is not None:
            cx.issue('mul', weight, weight, ratio)
            cx.issue('add', moment, moment, weight)
        _release(cx, inside, ratio, factor, weight)
    cx.issue('mul', square, square, radius)
    density = _inverse(cx, square)
    scaled = cx.binary('scale', total, 315 / (64 * pi))
    cx.issue('mul', density, density, scaled)
    _release(cx, ones, square, inverse, scaled)
    return density, total, moment


def emit(cx, pos, mass, valid, initial, lower, upper, eta, *, iterations, axes=()):
    count = mass.shape[0]
    zero = cx.binary('fill', mass, 0.)
    active = cx.binary('greater', mass, zero)
    finite = cx.binary('le', mass, float(np.finfo(np.float32).max))
    cx.issue('mul', active, active, finite)
    cx.issue('mul', active, active, valid)
    cx.release(finite)
    clean_mass = cx.select(active, mass, 0.)
    radius = cx.binary('copy', initial)
    _clip(cx, radius, lower, upper)
    distances, candidates = _pairs(cx, pos, active, upper, axes)
    neighbors = cx.temp(count, count, nl.int32)
    for step in range(iterations + 1):
        safe = cx.select(active, radius, 1.)
        cx.release(radius)
        final = step == iterations
        density, total, moment = _reduce(cx, distances, candidates, clean_mass, safe, neighbors if final else None)
        if final:
            break
        _release(cx, total, safe)
        denominator = cx.select(active, density, 1.)
        ratio = _inverse(cx, denominator)
        numerator = cx.select(active, mass, 1.)
        cx.issue('mul', ratio, ratio, numerator)
        _release(cx, denominator, numerator, density)
        radius = _cbrt(cx, ratio)
        cx.issue('mul_rows', radius, radius, eta)
        _clip(cx, radius, lower, upper)
    radius = cx.select(active, safe, initial)
    free = cx.binary('greater', moment, zero)
    for left, right in ((safe, lower), (upper, safe)):
        mask = cx.binary('greater', left, right)
        cx.issue('mul', free, free, mask)
        cx.release(mask)
    denominator = cx.select(free, total, 1.)
    inverse = _inverse(cx, denominator)
    cx.issue('add', moment, moment, moment)
    cx.issue('mul', moment, moment, inverse)
    omega = cx.select(free, moment, 1.)
    _release(cx, active, zero, clean_mass, safe, distances, free, denominator, inverse, total, moment)
    return radius, density, omega, candidates, neighbors


def _rounds(iterations):
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('iterations must be a nonnegative integer')
    return int(iterations)


def build(m=None, G=1, *, count=1, iterations=1, box=None):
    if type(count) is not int or count < 1:
        raise ValueError('expected positive particle count')
    iterations = _rounds(iterations)
    axes = _axes(box)
    if m is not None:
        return m.cache((__name__, G, count, iterations, axes),
                       lambda: build(G=G, count=count, iterations=iterations, box=box))
    cx = Context(G)
    inputs = (cx.temp(count, 3), cx.temp(count, 1), cx.temp(count, 1, nl.int32),
              cx.temp(count, 1), cx.temp(count, 1), cx.temp(count, 1), cx.temp(1, 1))
    indices = tuple(tile.slot for tile in emit(cx, *inputs, iterations=iterations, axes=axes))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    loads = len(inputs) if iterations else len(inputs) - 1
    cx.instructions['DMA'] = loads + len(indices)

    @nki.jit
    def kernel(pos, mass, valid, smoothing_length, h_min, h_max, eta):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        fields = (pos, mass, valid, smoothing_length, h_min, h_max, eta)
        for idx in range(loads):
            nisa.dma_copy(dst=slots[idx], src=fields[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    types = (np.float32, np.float32, np.int32, np.float32, np.float32, np.float32, np.float32)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], types)


def run(pos, mass, valid, smoothing_length, h_min, h_max, eta, iterations, *, box=None, G=1):
    """Simulate the float32 array interface, padding only the environment axis.

    ``box = (box_size, periodic)``: pair offsets take minimum images (the reference's ``box``).
    """
    pos = np.asarray(pos)
    mass, valid = np.asarray(mass, np.float32), np.asarray(valid, bool)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    if not mass.shape == valid.shape == pos.shape[:2]:
        raise ValueError('mass and valid must match pos')
    eta = np.asarray(eta, np.float32)
    if eta.ndim or not np.isfinite(eta) or eta <= 0:
        raise ValueError('expected positive finite scalar eta')
    initial, lower, upper = (np.broadcast_to(np.asarray(field, np.float32), mass.shape)
                             for field in (smoothing_length, h_min, h_max))
    if not ((lower > 0) & (lower <= upper) & np.isfinite(upper)).all():
        raise ValueError('expected finite 0 < h_min <= h_max')
    active = valid & np.isfinite(mass) & (mass > 0)
    if not np.isfinite(initial[active]).all() or not np.isfinite(pos[active]).all():
        raise ValueError('active positions and initial lengths must be finite')
    nenv, count = mass.shape
    iterations = _rounds(iterations)
    _axes(box)
    data = SimpleNamespace(nenv=nenv, pos=pos, mass=mass, valid=valid, smoothing_length=initial,
                           h_min=lower, h_max=upper, eta=np.broadcast_to(eta, (nenv,)))
    outputs = {name: np.empty(mass.shape + (count,), bool) if name.endswith('_valid') else np.empty_like(mass)
               for name in BINDING.writes}
    if count and nenv:
        kernel = build(G=G, count=count, iterations=iterations, box=box)
        width = 128 * G
        for batch, args in enumerate(kernel.batches(data)):
            for target, result in zip(outputs.values(), kernel.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
    return outputs
