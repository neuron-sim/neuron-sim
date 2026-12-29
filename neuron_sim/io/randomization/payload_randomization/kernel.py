"""Compose a complete installation snapshot against immutable body parameters."""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3, emit_mat_mat, emit_mat_t, emit_mat_vec
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

FIELDS = ('body_mass', 'body_ipos', 'body_inertia')
SLOTS = ('payload_mass', 'mount_pos', 'mount_mat', 'payload_ipos', 'payload_inertia', 'installed')
BINDING = Binding('payload_randomization', (*SLOTS, 'selected', *FIELDS), (*FIELDS, 'bad'))
TOL = 2.**-18


def _expand(cx, value, width):
    if width == 1:
        return value
    result = cx.temp(value.shape[0], width)
    for col in range(width):
        cx.issue('copy', result.cols(col), value)
    return result


def _minimum(cx, value):
    if value.shape[1] == 1:
        return value
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, value)
    return result


def _finite(cx, value):
    return _minimum(cx, cx.binary('le', cx.binary('abs', value), float(np.finfo(np.float32).max)))


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _physical(cx, inertia):
    """Triangle inequality iff (trace(I) + tol) Id - 2 I is PSD after normalization."""
    op = cx.binary
    scale = op('neg', _minimum(cx, op('neg', op('abs', inertia))))
    unit = emit_div(cx, inertia, _expand(cx, cx.select(_positive(cx, scale), scale, 1.), 9))
    skew = op('sub', unit, emit_mat_t(cx, unit))
    valid = _minimum(cx, op('le', op('abs', skew), TOL))
    trace = op('offset', op('add', op('add', unit.cols(0), unit.cols(4)), unit.cols(8)), TOL)
    matrix = op('scale', unit, -2.)
    diag = [op('add', trace, matrix.cols(index)) for index in (0, 4, 8)]
    edges = [matrix.cols(index) for index in (7, 6, 3)]
    for index in (1, 2):
        swap = op('greater', diag[index], diag[0])
        for values in (diag, edges):
            first, other = values[0], values[index]
            values[0], values[index] = cx.select(swap, other, first), cx.select(swap, first, other)
    pivot, second, third = diag
    cross, lower, upper = edges
    left = op('sub', op('mul', pivot, second), op('mul', upper))
    right = op('sub', op('mul', pivot, third), op('mul', lower))
    off = op('sub', op('mul', pivot, cross), op('mul', upper, lower))
    cx.issue('mul', valid, valid, _positive(cx, pivot))
    for minor in (left, right, op('sub', op('mul', left, right), op('mul', off))):
        cx.issue('mul', valid, valid, op('ge', minor, 0.))
    return valid


def _frame_valid(cx, frame, transpose):
    gram = emit_mat_mat(cx, transpose, frame)
    for index in (0, 4, 8):
        cx.issue('offset', gram.cols(index), gram.cols(index), -1.)
    orthogonal = _minimum(cx, cx.binary('le', cx.binary('abs', gram), TOL))
    normal = emit_cross(cx, frame.cols(0, 3), frame.cols(3, 3))
    return cx.binary('mul', orthogonal, _positive(cx, emit_dot3(cx, normal, frame.cols(6, 3))))


def _parallel_axis(cx, mass, offset):
    square = cx.binary('mul', offset)
    shift = cx.temp(mass.shape[0], 9)
    for axis in range(3):
        cx.issue('add', shift.cols(4 * axis), square.cols((axis + 1) % 3), square.cols((axis + 2) % 3))
        for other in range(axis + 1, 3):
            entry = shift.cols(3 * axis + other)
            cx.issue('mul', entry, offset.cols(axis), offset.cols(other))
            cx.issue('neg', entry, entry)
            cx.issue('copy', shift.cols(3 * other + axis), entry)
    return cx.binary('mul', _expand(cx, mass, 9), shift)


def emit(cx, model, constants):
    base_mass, base_pos, base_tensor = constants
    bodies = base_mass.shape[0]
    targets = tuple(body for body in range(bodies) for _ in range(max(1, model.capacity)))
    op = cx.binary
    selected = op('copy', cx.fields['selected'])
    active = op('mul', op('copy', cx.fields['installed']), conv.gather_static(cx, selected, (0,) * len(targets)))
    finite_input = op('copy', active)
    for name in SLOTS[:-1]:
        cx.issue('mul', finite_input, finite_input, _finite(cx, cx.fields[name]))
    masks = {width: _expand(cx, finite_input, width) for width in (1, 3, 9)}

    def masked(value):
        return cx.select(masks[value.shape[1]], value, 0.)

    def reduce_slots(initial, terms):
        result = op('copy', initial)
        conv.scatter_add_static(cx, result, targets, terms)
        return result

    mass, mount, frame, local, tensor = (masked(cx.fields[name]) for name in SLOTS[:-1])
    transpose = emit_mat_t(cx, frame)
    valid = _positive(cx, mass)
    for check in (_frame_valid(cx, frame, transpose), _physical(cx, tensor)):
        cx.issue('mul', valid, valid, check)
    slot_ok = cx.select(active, valid, 1.)
    commit = op('copy', selected)
    for index in range(len(targets)):
        cx.issue('mul', commit, commit, slot_ok.rows(index, 1))

    loaded = _positive(cx, reduce_slots(op('fill', base_mass, 0.), active))
    position = op('add', mount, emit_mat_vec(cx, frame, local))
    total = reduce_slots(base_mass, mass)
    moment = reduce_slots(op('mul', _expand(cx, base_mass, 3), base_pos), op('mul', _expand(cx, mass, 3), position))
    quotient = emit_div(cx, moment, _expand(cx, cx.select(loaded, total, 1.), 3))
    center = cx.select(_expand(cx, loaded, 3), quotient, base_pos)
    shifted = op('add', base_tensor, _parallel_axis(cx, base_mass, op('sub', base_pos, center)))
    rotated = emit_mat_mat(cx, emit_mat_mat(cx, frame, tensor), transpose)
    offset = masked(op('sub', position, conv.gather_static(cx, center, targets)))
    combined = reduce_slots(shifted, op('add', rotated, _parallel_axis(cx, mass, offset)))
    half = op('scale', combined, .5)
    inertia = cx.select(_expand(cx, loaded, 9), op('add', half, emit_mat_t(cx, half)), base_tensor)
    updates = (cx.select(loaded, total, base_mass), center, inertia)
    for value in updates:
        finite = _finite(cx, value)
        for body in range(bodies):
            cx.issue('mul', commit, commit, finite.rows(body, 1))
    cx.fields['bad'] = cx.temp(1, 1, nl.int32)
    cx.issue('copy', cx.fields['bad'], op('sub', selected, commit))
    accepted = conv.gather_static(cx, commit, (0,) * bodies)
    for name, value in zip(FIELDS, updates, strict=True):
        cx.issue('copy_if', cx.fields[name], value, _expand(cx, accepted, value.shape[1]))


@dataclass
class PayloadKernel(conv.Kernel):
    baseline: tuple = ()
    capacity: int = 0


def _valid_body(mass, tensor):
    """Check static model constants via all principal minors of the second moment."""
    scale = max(abs(float(entry)) for entry in tensor.flat)
    if mass < 0 or mass == 0 and scale:
        return False
    if not scale:
        return True
    unit = [float(entry) / scale for entry in tensor.flat]
    if any(abs(unit[row] - unit[col]) > TOL for row, col in ((1, 3), (2, 6), (5, 7))):
        return False
    trace = unit[0] + unit[4] + unit[8] + TOL
    first, second, third = (trace - 2 * unit[index] for index in (0, 4, 8))
    cross, lower, upper = (-2 * unit[index] for index in (7, 6, 3))
    determinant = (first * second * third + 2 * cross * lower * upper
                   - first * cross**2 - second * lower**2 - third * upper**2)
    return min(first, second, third, first * second - upper**2, second * third - cross**2,
               first * third - lower**2, determinant) >= 0


def build(m, G=1, *, capacity=None):
    """Bind body_mass, body_ipos, body_inertia and the static slot capacity per body.

    ``m`` is either an engine Model or a mapping or namespace with float32 ``body_mass`` (B,),
    ``body_ipos`` (B, 3) and ``body_inertia`` (B, 3, 3), the full central inertia in the body frame.
    From a Model the three tables are the starting tables of ``ns.rigid.Options(body_override=True)``
    in float32, ``capacity`` must be given as a keyword, and the kernel is kept on the model per
    (G, capacity). A mapping or namespace may carry ``capacity`` itself; the keyword wins when both
    are given. ``capacity`` is the number of payload slots per body, a nonnegative int.

    Raises
    ------
    ValueError
        ``capacity`` is missing or not a nonnegative int, or a table has a bad shape, dtype or value.
    """
    if hasattr(m, 'cache'):
        capacity = _capacity(capacity)

        def tables():
            from neuron_sim.rigid.solver import model_overrides
            values = model_overrides(m, 1, np.float32, FIELDS)
            return SimpleNamespace(capacity=capacity,
                                   **{name: np.ascontiguousarray(values[name][0]) for name in FIELDS})

        return m.cache((__name__, G, capacity), lambda: _build(tables(), G))
    if isinstance(m, dict):
        m = SimpleNamespace(**m)
    if capacity is None:
        capacity = getattr(m, 'capacity', None)
    missing = [name for name in FIELDS if not hasattr(m, name)]
    if missing:
        raise ValueError(f'payload_randomization build: missing {", ".join(missing)}')
    return _build(SimpleNamespace(capacity=_capacity(capacity), **{name: getattr(m, name) for name in FIELDS}), G)


def _capacity(value):
    if value is None:
        raise ValueError('payload_randomization build: capacity (payload slots per body) is required')
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'payload_randomization build: capacity must be a nonnegative int, got {value!r}')
    return int(value)


def _build(model, group):
    baseline = tuple(getattr(model, name).copy() for name in FIELDS)
    mass, _, tensor = baseline
    if mass.ndim != 1:
        raise ValueError('expected one shared body axis')
    bodies = len(mass)
    if not bodies or not isinstance(model.capacity, int) or model.capacity < 0:
        raise ValueError('expected positive body count and nonnegative slot capacity')
    for table, tail in zip(baseline, ((), (3,), (3, 3)), strict=True):
        if table.shape != (bodies, *tail) or table.dtype != np.float32 or not np.isfinite(table).all():
            raise ValueError('invalid baseline shape, dtype or nonfinite value')
        table.flags.writeable = False
    if not all(_valid_body(weight, matrix) for weight, matrix in zip(mass, tensor, strict=True)):
        raise ValueError('invalid baseline mass parameters')
    cx = conv.Context(group)
    count = bodies * max(1, model.capacity)
    sizes = [(count, width) for width in (1, 3, 9, 3, 9, 1)] + [(1, 1), (bodies, 1), (bodies, 3), (bodies, 9)]
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, dtype=nl.int32 if name in ('selected', 'installed') else nl.float32)
    constants = tuple(cx.temp(bodies, width) for width in (1, 3, 9))
    values = tuple(np.broadcast_to(table.reshape(bodies, -1), cx.shapes[tile.slot]).copy()
                   for table, tile in zip(baseline, constants, strict=True))
    emit(cx, model, constants)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)
    cx.instructions['DMA'] = len(sizes) + len(values) + len(outputs)

    @nki.jit
    def kernel(payload_mass, mount_pos, mount_mat, payload_ipos, payload_inertia, installed, selected,
               body_mass, body_ipos, body_inertia):
        args = (payload_mass, mount_pos, mount_mat, payload_ipos, payload_inertia, installed, selected,
                body_mass, body_ipos, body_inertia)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        for index in range(len(values)):
            nisa.dma_copy(dst=slots[len(args) + index], src=conv.shared_constant(values[index]))
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(sizes)])
    return PayloadKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                         cx.slot_bytes, kernel, shapes[:len(sizes)], types, baseline=baseline, capacity=model.capacity)


def run(kernel, *, payload_mass, mount_pos, mount_mat, payload_ipos, payload_inertia, installed, selected,
        current=None, launch=None):
    """Pack snapshots, launch physical batches and unpack the three body fields and row status."""
    count = len(selected)
    bodies = len(kernel.baseline[0])
    prefix = (count, bodies, kernel.capacity)
    inputs = (payload_mass, mount_pos, mount_mat, payload_ipos, payload_inertia, installed)
    tails = ((), (3,), (3, 3), (3,), (3, 3), ())
    for name, value, tail in zip(SLOTS, inputs, tails, strict=True):
        if value.shape != (*prefix, *tail) or value.dtype != (bool if name == 'installed' else np.float32):
            raise ValueError('invalid payload layout')
    if not kernel.capacity:
        inputs = tuple(np.zeros((count, bodies, 1, *tail), value.dtype)
                       for value, tail in zip(inputs, tails, strict=True))
    if selected.shape != (count,) or selected.dtype != bool:
        raise ValueError('invalid selection mask')
    data = SimpleNamespace(nenv=count, selected=selected, **dict(zip(SLOTS, inputs, strict=True)))
    result = {}
    for name, table in zip(FIELDS, kernel.baseline, strict=True):
        shape = (count, *table.shape)
        source = np.broadcast_to(table, shape) if current is None else current[name]
        if source.shape != shape or source.dtype != np.float32:
            raise ValueError(f'invalid current {name}')
        setattr(data, name, source)
        result[name] = np.empty(shape, np.float32)
    bad = np.empty(count, bool)
    batch = 128 * kernel.G
    for start, args in zip(range(0, count, batch), kernel.batches(data), strict=True):
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        length = min(batch, count - start)
        for target, output in zip((*result.values(), bad), outputs, strict=True):
            target[start:start + length] = output.reshape(batch, *target.shape[1:])[:length]
    return result, bad
