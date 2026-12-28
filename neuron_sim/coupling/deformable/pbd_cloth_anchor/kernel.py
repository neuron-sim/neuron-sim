"""Resident Jacobi XPBD with per-environment material triangle addresses, each link scaled by its nodes' link count."""

from collections import namedtuple
from functools import lru_cache
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _join, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.coupling.deformable.pbd_cloth_anchor.static import BINDING

AnchorStep = namedtuple('AnchorStep', BINDING.writes)
AnchorHistory = namedtuple('AnchorHistory', 'timestep constraint_id particle face_id face_nodes weights '
                           'compliance valid multiplier')
_READS = BINDING.reads[:-2] + tuple('old_' + name for name in AnchorHistory._fields)
_WRITES = BINDING.writes[:-1] + tuple('next_' + name for name in AnchorHistory._fields)
_IDS = ('constraint_id', 'face_id')


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op in ('gather', 'scatter', 'equal', 'xor', 'repeat'):
            dst = conv._view(slots, dest)
            src = conv._view(slots, left)
            if op == 'repeat':
                nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
            else:
                other = conv._view(slots, right)
                if op == 'gather':
                    other = other.permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
                elif op == 'scatter':
                    other = other.broadcast(3, dst.shape[3])
                func = nl.equal if op == 'equal' else nl.bitwise_xor if op == 'xor' else nl.multiply
                nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=func, engine=nisa.vector_engine)
        elif op == 'sum_links':
            nisa.tensor_reduce(dst=conv._view(slots, dest), data=conv._view(slots, left).permute((0, 1, 3, 2)),
                               axis=(3,), op=nl.add, engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, ((op, dest, left, right),))


def _map(cx, op, left, right=None, shape=None, dtype=nl.float32):
    result = cx.temp(*(shape or left.shape), dtype)
    cx.ops.append((op, result.ref(), left.ref(), right.ref() if right is not None else None))
    cx.instructions['Vector'] += 1
    return result


def _transfer(cx, matrix, field, transpose=False):
    links, nodes = matrix.shape
    parts = []
    for axis in range(field.shape[1]):
        terms = _map(cx, 'scatter' if transpose else 'gather', matrix, field.cols(axis))
        if transpose:
            part = _map(cx, 'sum_links', terms, shape=(nodes, 1))
        else:
            part = cx.temp(links, 1)
            cx.issue('sum_cols', part, terms)
        cx.release(terms)
        parts.append(part)
    return _join(cx, *parts) if len(parts) > 1 else parts[0]


def _address(cx, indices, count):
    matrix = cx.temp(indices.shape[0], count)
    for node in range(count):
        column = matrix.cols(node)
        cx.issue('fill', column, column, node)
        match = _map(cx, 'equal', indices, column)
        cx.issue('copy', column, match)
        cx.release(match)
    return matrix


def _select(cx, mask, vector, fallback=0.):
    return cx.select(_join(cx, mask, mask, mask), vector, fallback)


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda context, tile: context.binary('recip_exact', tile), steps=0)


def _regular(cx, corners):
    op = cx.binary
    first, second = (op('sub', vertex, corners[0]) for vertex in corners[1:])
    normal = emit_cross(cx, first, second)
    limit = op('mul', op('scale', emit_dot3(cx, first, first), 2.**-46), emit_dot3(cx, second, second))
    return op('greater', emit_dot3(cx, normal, normal), limit)


def _predict(cx, prefix, step):
    fields, op = cx.fields, cx.binary
    start, speed, accel, raw, mask = (fields[prefix + name] for name in BINDING.reads[1:6])
    valid = op('copy', mask)
    mass = cx.select(valid, raw, 0.)
    moving = op('greater', mass, op('fill', mass, 0.))
    predicted = op('add', start, op('mul_rows', op('add', speed, op('mul_rows', accel, step)), step))
    predicted = _select(cx, moving, predicted, _select(cx, valid, start))
    return SimpleNamespace(start=start, valid=valid, mass=mass, moving=moving, predicted=predicted,
                           current=op('copy', predicted), fixed=op('sub', valid, moving))


def _inherit(cx, solved, soft, rounds):
    fields, op = cx.fields, cx.binary
    links = solved.shape[0]
    claimed = cx.temp(links, 1, nl.int32)
    cx.issue('fill', claimed, claimed, -1)
    seed = op('fill', fields['weights'], 0.)
    if not rounds:
        return claimed, seed
    ratio = op('mul', fields['timestep'], _inverse(cx, fields['old_timestep']))
    square = op('mul', ratio, ratio)
    cx.issue('scale', square, square, 0.5)              # half the force-preserving seed, as the reference
    hard = op('le', soft, 0.)
    inverse = _inverse(cx, cx.select(hard, op('fill', soft, 1.), soft))
    for slot in range(fields['old_valid'].shape[0]):
        def previous(name, index=slot):
            source = fields['old_' + name].rows(index, 1)
            return _map(cx, 'repeat', source, shape=(links, source.shape[1]), dtype=cx.dtypes[source.slot])

        match = op('mul', solved, op('copy', previous('valid')))
        for name in (*_IDS, 'particle', 'face_nodes', 'weights'):
            current, old = fields[name], previous(name)
            if name in _IDS:
                bits = _map(cx, 'xor', current, old, dtype=nl.int32)
                same = op('mul', op('ge', bits, 0), op('le', bits, 0))
            else:
                same = _map(cx, 'equal', current, old)
            for axis in range(same.shape[1]):
                cx.issue('mul', match, match, same.cols(axis))
        before = previous('compliance')
        cx.issue('mul', match, match, _map(cx, 'equal', hard, op('le', before, 0.)))
        index = cx.temp(links, 1, nl.int32)
        cx.issue('fill', index, index, slot)
        cx.issue('copy_if', claimed, index, match)
        scale = cx.select(hard, op('fill', soft, 1.), op('mul', before, inverse))
        change = _scale(cx, op('mul_rows', scale, square), previous('multiplier'))
        cx.issue('copy_if', seed, change, _join(cx, match, match, match))
    return claimed, seed


def emit(cx, model, constants=()):
    fields, op = cx.fields, cx.binary
    step = fields['timestep']
    vector_step = _join(cx, step, step, step)
    free, cloth = (_predict(cx, prefix, vector_step) for prefix in ('', 'cloth_'))
    particle = _address(cx, op('copy', fields['particle']), model.npbd)
    nodes = op('copy', fields['face_nodes'])
    corners = [_address(cx, nodes.cols(axis), model.ncloth) for axis in range(3)]

    def regular():
        return _regular(cx, [_transfer(cx, corner, cloth.current) for corner in corners])

    active = op('mul', op('copy', fields['constraint_valid']), _transfer(cx, particle, free.valid))
    for corner in corners:
        cx.issue('mul', active, active, _transfer(cx, corner, cloth.valid))
    cx.issue('mul', active, active, regular())
    weights = _select(cx, active, fields['weights'])
    soft = cx.select(active, fields['compliance'], 0.)
    material = op('fill', corners[0], 0.)
    fabric_mass = op('fill', soft, 0.)
    for axis, corner in enumerate(corners):
        weight = weights.cols(axis)
        cx.issue('add', material, material, _map(cx, 'scatter', corner, weight))
        term = op('mul', _transfer(cx, corner, cloth.mass), weight)
        cx.issue('add', fabric_mass, fabric_mass, op('mul', term, weight))
    response = cx.select(active, op('add', _transfer(cx, particle, free.mass), fabric_mass), 0.)
    solved = op('greater', response, op('fill', response, 0.)) if model.iterations else op('fill', response, 0.)
    claimed, initial = _inherit(cx, solved, soft, model.iterations)
    inv_square = _inverse(cx, op('mul', step, step))
    alpha = op('mul_rows', soft, inv_square)
    inverse = _inverse(cx, cx.select(solved, op('add', response, alpha), 1.))
    sides = ((free, particle), (cloth, op('neg', material)))
    # Solved links at their particle and at each face node (addresses are per environment, so the counts are
    # one-hot sums like the corrections). A round scales each link's change by the reciprocal of the largest count
    # among its nodes, for the multiplier and the motion alike. The seed (half the last multiplier) moves all links
    # at once, so it takes the same fraction.
    free.count = _transfer(cx, particle, solved, True)
    cloth.count = _transfer(cx, corners[0], solved, True)
    for corner in corners[1:]:
        cx.issue('add', cloth.count, cloth.count, _transfer(cx, corner, solved, True))
    largest = _transfer(cx, particle, free.count)
    for corner in corners:
        candidate = _transfer(cx, corner, cloth.count)
        cx.issue('copy_if', largest, candidate, op('greater', candidate, largest))
    cx.issue('add', largest, largest, op('le', largest, 0.))
    row_scale = op('recip_exact', largest)
    initial = _scale(cx, row_scale, initial)
    multiplier = op('copy', initial)

    def apply(change):
        for side, gradient in sides:
            total = _transfer(cx, gradient, change, True)
            updated = op('add', side.current, _scale(cx, side.mass, total))
            side.current = _select(cx, side.moving, updated, side.current)

    links = response.shape[0]
    increments = cx.temp(max(model.iterations, 1) * links, 3)
    if model.iterations:
        apply(initial)
    else:
        cx.issue('fill', increments, increments, 0.)
    for sweep in range(model.iterations):
        gap = op('sub', _transfer(cx, particle, free.current), _transfer(cx, material, cloth.current))
        residual = op('add', gap, _scale(cx, alpha, multiplier))
        change = _scale(cx, row_scale, _select(cx, solved, _scale(cx, inverse, op('neg', residual))))
        cx.issue('copy', increments.rows(sweep * links, links), change)
        cx.issue('add', multiplier, multiplier, change)
        apply(change)
    anchor = _transfer(cx, material, cloth.current)
    keep = op('mul', solved, regular())
    force = op('mul_rows', multiplier, _join(cx, inv_square, inv_square, inv_square))
    inverse_step = _inverse(cx, vector_step)
    for side, gradient in sides:
        speed = op('mul_rows', op('sub', side.current, side.start), inverse_step)
        side.velocity = _select(cx, side.moving, speed)
        side.reaction = _select(cx, side.fixed, op('neg', _transfer(cx, gradient, force, True)))
    valid = cx.temp(links, 1, nl.int32)
    cx.issue('copy', valid, keep)
    return (free.predicted, cloth.predicted, free.current, cloth.current, free.velocity, cloth.velocity,
            free.reaction, cloth.reaction, anchor, response, claimed, initial, increments, multiplier,
            *(fields[name] for name in AnchorHistory._fields[:-2]), valid, _select(cx, keep, multiplier))


def build(m, G=1):
    return _build(m.npbd, m.ncloth, m.links, getattr(m, 'old_links', m.links), m.iterations, G)


@lru_cache(maxsize=16)
def _build(npbd, ncloth, links, old_links, iterations, G):
    cx = conv.Context(G)
    model = SimpleNamespace(npbd=npbd, ncloth=ncloth, iterations=iterations)
    for field in _READS:
        name = field.removeprefix('old_')
        rows = max(1, old_links if field.startswith('old_') else links)
        if name == 'timestep':
            rows = 1
        elif field in BINDING.reads[1:11]:
            rows = ncloth if name.startswith('cloth_') else npbd
        width = 2 if name in _IDS else 3 if name.endswith(('position', 'velocity', 'acceleration', 'nodes',
                                                           'weights', 'multiplier')) else 1
        integer = name.endswith('valid') or name in (*_IDS, 'particle', 'face_nodes')
        cx.fields[field] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, model))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(_READS) + len(outputs)

    @nki.jit
    def advance(timestep, position, velocity, acceleration, inv_mass, valid, cloth_position, cloth_velocity,
                cloth_acceleration, cloth_inv_mass, cloth_valid, particle, face_nodes, weights, compliance,
                constraint_valid, constraint_id, face_id, old_timestep, old_constraint_id, old_particle,
                old_face_id, old_face_nodes, old_weights, old_compliance, old_valid, old_multiplier):
        inputs = (timestep, position, velocity, acceleration, inv_mass, valid, cloth_position, cloth_velocity,
                  cloth_acceleration, cloth_inv_mass, cloth_valid, particle, face_nodes, weights, compliance,
                  constraint_valid, constraint_id, face_id, old_timestep, old_constraint_id, old_particle,
                  old_face_id, old_face_nodes, old_weights, old_compliance, old_valid, old_multiplier)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(_READS)])
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       advance, shapes[:len(_READS)], types, _READS, _WRITES)


def _pack(value, name, count, links):
    if name == 'timestep':
        if np.ndim(value) or not np.isfinite(value) or value <= 0:
            raise ValueError('expected positive finite timestep')
        return np.full(count, value, np.float32)
    shape = (count, links) + ((3,) if name in ('face_nodes', 'weights', 'multiplier') else ())
    if value.shape not in (shape, shape[1:]):
        raise ValueError(f'invalid {name} shape')
    value = np.broadcast_to(value, shape)
    if not links:
        value = np.zeros((count, 1, *shape[2:]), value.dtype)
    if name in (*_IDS, 'face_nodes', 'particle'):
        if value.dtype.kind not in 'iu':
            raise TypeError('integer link fields required')
        if name in _IDS:
            return value.astype(np.int64, order='C').view(np.int32).reshape(count, -1, 2)
    elif value.dtype != (np.bool_ if name.endswith('valid') else np.float32):
        raise TypeError(f'invalid {name} dtype')
    return value


def pbd_cloth_anchor(timestep, position, velocity, acceleration, inv_mass, valid,
                     cloth_position, cloth_velocity, cloth_acceleration, cloth_inv_mass, cloth_valid,
                     particle, face_nodes, weights, compliance, constraint_valid, constraint_id,
                     face_id, iterations, history=None, *, launch=None):
    """Pack a frame and launch the same resident kernel for each physical batch."""
    inputs = locals().copy()
    count, links = constraint_valid.shape
    if not count or isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonempty batch and nonnegative integer iterations')
    old_links = links if history is None else history.valid.shape[1]
    model = SimpleNamespace(npbd=position.shape[1], ncloth=cloth_position.shape[1], links=links,
                            old_links=old_links, iterations=int(iterations))
    data = SimpleNamespace(nenv=count)
    for name in BINDING.reads[1:11]:
        value = inputs[name]
        size = model.ncloth if name.startswith('cloth_') else model.npbd
        shape = (count, size) + (() if name.endswith(('valid', 'mass')) else (3,))
        if not size or value.shape != shape or value.dtype != (np.bool_ if name.endswith('valid') else np.float32):
            raise ValueError(f'invalid {name} shape or dtype')
        setattr(data, name, value)
    for name in ('timestep', *BINDING.reads[11:18]):
        setattr(data, name, _pack(inputs[name], name, count, links))
    for name in AnchorHistory._fields:
        if history is None:
            value = np.ones(count, np.float32) if name == 'timestep' else np.zeros_like(
                getattr(data, {'valid': 'constraint_valid', 'multiplier': 'weights'}.get(name, name)))
        else:
            value = _pack(getattr(history, name), name, count, old_links)
        setattr(data, 'old_' + name, value)
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
               for args in kernel.batches(data)]
    outputs = {name: np.concatenate(parts)[:count, 0] for name, parts in
               zip(_WRITES, zip(*batches, strict=True), strict=True)}

    def unpack(field):
        value = outputs[field]
        name = field.removeprefix('next_')
        if name == 'timestep':
            return value[0, 0, 0]
        if name == 'delta_multiplier':
            return value.reshape(count, max(1, iterations), max(1, links), 3)[:, :iterations, :links]
        value = value[:, :links]
        if name in _IDS:
            return value.view(np.int64)[..., 0].astype(inputs[name].dtype)
        if name in ('particle', 'face_nodes'):
            return (value if name == 'face_nodes' else value[..., 0]).astype(inputs[name].dtype)
        if name == 'valid':
            return value[..., 0].astype(bool)
        if name == 'claimed_slot':
            return value[..., 0].astype(np.int64)
        return value[..., 0] if value.shape[2] == 1 else value

    snapshot = AnchorHistory(*(unpack(name) for name in _WRITES[14:]))
    return AnchorStep(*(outputs[name] for name in _WRITES[:8]), *(unpack(name) for name in _WRITES[8:14]), snapshot)
