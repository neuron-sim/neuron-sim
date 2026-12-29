"""One device claim per environment, shared by state, caches and optional history."""

from dataclasses import dataclass
from math import prod
from numbers import Integral
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.io.reset.indexed_reset_step import static as contract
from neuron_sim.types import Data

BINDING = contract.BINDING


class ResetResult(NamedTuple):
    data: Data
    selected: np.ndarray
    request_index: np.ndarray


def emit(cx, model, current, rows, requests, initial, options, overrides, defaults, keys):
    """Select the last matching request, then publish exactly one complete row."""
    def vector(op, dst, src, operand=None):
        cx.ops.append((op, dst.ref(), src.ref(), operand))
        cx.instructions['Vector'] += 1

    matches = cx.temp(1, requests.shape[1], nl.int32)
    candidates = cx.temp(*matches.shape, nl.int32)
    winner = cx.temp(1, 1, nl.int32)
    selected = cx.temp(1, 1, nl.int32)
    vector('match', matches, requests.rows(0, 1), rows.ref())
    cx.issue('fill', candidates, candidates, -1)
    cx.issue('copy_if', candidates, requests.rows(1, 1), matches)
    vector('last', winner, candidates)
    cx.issue('ge', selected, winner, 0)

    reset = cx.temp(*current.shape, nl.int32)
    cx.issue('copy', reset, defaults)
    state = reset.cols(0, initial.shape[1])
    active = cx.temp(1, 1, nl.int32)
    for key in range(model.nkey):
        vector('key', active, options.cols(0), key)
        vector('replace', state, keys.rows(key, 1), active.ref())
    vector('replace', state, initial, options.cols(1).ref())

    if model.nq + model.nv:
        safe = cx.temp(1, 1, nl.int32)
        cx.issue('fill', safe, safe, 0)
        cx.issue('copy_if', safe, winner, selected)
        values = cx.temp(1, model.nq + model.nv, nl.int32)
        for column in range(values.shape[1]):
            cx.ops.append(('gather', values.cols(column).ref(), overrides.rows(column, 1).ref(), safe.ref()))
            cx.instructions['GpSimd'] += 1
        for flag, start, width in ((2, 0, model.nq), (3, model.nq, model.nv)):
            if width:
                vector('replace', state.cols(start, width), values.cols(start, width), options.cols(flag).ref())

    result = cx.temp(*current.shape, nl.int32)
    cx.issue('copy', result, current)
    vector('replace', result, reset, selected.ref())
    return result, selected, winner


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'match':
            row = _conv._view(slots, right).broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=src, data2=row, op=nl.equal, engine=nisa.vector_engine)
        elif op == 'last':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.max, axis=(3,), engine=nisa.vector_engine)
        elif op == 'key':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'replace':
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask.broadcast(3, dst.shape[3]))
        elif op == 'gather':
            nisa.nc_n_gather(dst=dst[:, 0, 0, :], data=src[:, 0, 0, :],
                             indices=slots[right[0]].view(nl.uint32)[:, 0, 0, :])
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _words(array):
    if array.dtype.itemsize < 4:
        array = array.astype(np.int32)
    return np.ascontiguousarray(array).reshape(len(array), -1).view(np.int32)


def _templates(model, fields):
    """Static model bank. Only the state prefix differs between keyframes."""
    constraints = make_constraint_layout(model)
    fixed = constraints.ne + constraints.nf + constraints.nl
    defaults, keys = [], []
    key_names = dict(contract.KEYFRAME)
    for name, (shape, dtype, fill) in fields.items():
        value = np.full((1, *shape), fill, dtype)
        if name == 'qpos':
            value[0] = model.qpos0
        elif name == 'eq_active':
            value[0] = model.eq_active0
        elif name in ('mocap_pos', 'mocap_quat'):
            for body, slot in enumerate(model.body_mocapid):
                if slot >= 0:
                    value[0, slot] = getattr(model, name.replace('mocap', 'body'))[body]
        elif name in contract.FIXED:
            value[0, :fixed] = getattr(constraints, name)[:fixed]
        defaults.append(_words(value))
        if name in contract.STATE:
            bank = np.broadcast_to(value, (max(1, model.nkey), *shape))
            if model.nkey and name in key_names:
                bank = np.asarray(getattr(model, key_names[name]), dtype=dtype).reshape(bank.shape)
            keys.append(_words(bank))
    return np.concatenate(defaults, axis=1), np.concatenate(keys, axis=1)


@dataclass(kw_only=True)
class _ResetKernel(_conv.Kernel):
    model: object
    fields: dict

    def simulate(self, data):
        return _launch(self, data, np.arange(data.nenv)).data


def build(m, G=1, *, capacity=256, history=()):
    """Specialize on request capacity and (name, tail shape, dtype) history layout only."""
    if type(G) is not int or G != 1 or type(capacity) is not int or not 0 < capacity < 2**24:
        raise ValueError('expected G=1 and a positive exact request capacity')
    history = tuple(history)
    return m.cache((__name__, G, capacity, history), lambda: _build(m, capacity, history))


def _build(model, capacity, history):
    ports = contract.binding(tuple(name for name, _, _ in history)) if history else BINDING
    specs = layout.table(model)
    types = {'real': np.float32, 'int': np.int32, 'bool': np.bool_}
    fields = {name: (layout.field_shapes(specs[name], model)[0], types[specs[name].kind], specs[name].zero)
              for name in contract.FIELDS}
    for name, shape, dtype in history:
        fields[name] = (shape, dtype, -1 if name in contract.EMPTY_STEP else 0)
    defaults, keys = _templates(model, fields)
    cx = _conv.Context(1)
    sizes = ((1, defaults.size), (1, 1), (2, capacity), (1, keys.shape[1]), (1, 4),
             (max(1, model.nq + model.nv), capacity))
    inputs = tuple(cx.temp(*size, nl.int32) for size in sizes)
    constants = tuple(cx.temp(*value.shape, nl.int32) for value in (defaults, keys))
    outputs = tuple(tile.slot for tile in emit(cx, model, *inputs, *constants))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    bank = tuple(np.broadcast_to(value, shapes[tile.slot]).copy() for value, tile in zip(
        (defaults, keys), constants, strict=True))
    cx.instructions['DMA'] = len(inputs) + len(constants) + len(outputs)

    @nki.jit
    def kernel(current, rows, requests, initial, options, overrides):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((current, rows, requests, initial, options, overrides)):
            nisa.dma_copy(dst=slots[index], src=value)
        for index in range(2):
            nisa.dma_copy(dst=slots[6 + index], src=_conv.shared_constant(bank[index]))
        _execute(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return _ResetKernel(ports.segment, ports.reads, ports.writes, 1, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.int32,) * len(inputs), model=model, fields=fields)


def _validate(data, fields):
    for name, (shape, dtype, _) in fields.items():
        value = getattr(data, name, None)
        if not isinstance(value, np.ndarray) or value.shape != (data.nenv, *shape) or value.dtype != dtype:
            raise ValueError(f'invalid layout for {name}')


def indexed_reset_step(model, data, env_ids=None, *, initial=None, keyframe=None, qpos=None, qvel=None,
                       history_fields=None):
    """Validate and pack raw requests; all blocks see the same unfiltered request stream."""
    ids = np.arange(data.nenv) if env_ids is None else np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or (
            env_ids is not None and not isinstance(env_ids, np.ndarray)
            and any(isinstance(item, (bool, np.bool_)) for item in env_ids)):
        raise ValueError('expected one-dimensional integer IDs')
    if (ids < 0).any() or (ids >= data.nenv).any():
        raise IndexError('environment ID outside batch')
    if keyframe is not None:
        if initial is not None:
            raise ValueError('conflicting reset sources')
        if isinstance(keyframe, (bool, np.bool_)) or not isinstance(keyframe, Integral):
            raise TypeError('expected integer keyframe')
        if not 0 <= keyframe < model.nkey:
            raise IndexError('keyframe out of range')
    ports = BINDING if history_fields is None else contract.binding(history_fields)
    history = []
    for name in ports.writes[len(contract.FIELDS):-len(contract.RECEIPT)]:
        value = getattr(data, name, None)
        if not isinstance(value, np.ndarray):
            raise ValueError(f'missing history {name}')
        if name in contract.EMPTY_STEP and value.dtype.kind != 'i':
            raise TypeError('step IDs must be signed')
        history.append((name, value.shape[1:], value.dtype))
    capacity = max(256, 1 << (len(ids) - 1).bit_length())
    kernel = build(model, capacity=capacity, history=history)
    return _launch(kernel, data, ids, initial, keyframe, qpos, qvel)


def _launch(kernel, data, ids, initial=None, keyframe=None, qpos=None, qvel=None):
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    model, capacity = kernel.model, kernel.shapes[2][-1]
    if len(ids) > capacity:
        raise _conv.CapacityError('request count exceeds reset capacity')
    if data.nenv > 2**31:
        raise ValueError('environment IDs must fit int32')
    _validate(data, kernel.fields)
    if initial is not None:
        if getattr(initial, 'nenv', None) != data.nenv:
            raise ValueError('initial must match the batch')
        _validate(initial, {name: kernel.fields[name] for name in contract.STATE})
    current, rows, requests, source, options, overrides = (np.zeros(shape, np.int32) for shape in kernel.shapes)
    requests[:, 0, 0] = -1
    requests[:, 0, 0, :len(ids)] = ids
    requests[:, 0, 1] = np.arange(capacity)
    options[:] = (-1 if keyframe is None else keyframe, initial is not None, qpos is not None, qvel is not None)
    for value, start, width in ((qpos, 0, model.nq), (qvel, model.nq, model.nv)):
        if value is not None:
            if not isinstance(value, np.ndarray) or value.dtype != data.dtype:
                raise TypeError('expected float32 override array')
            if value.shape != (len(ids), width):
                raise ValueError('expected one override per request')
            overrides[:, 0, start:start + width, :len(ids)] = value.view(np.int32).T

    updates = {name: np.empty_like(getattr(data, name), order='C') for name in kernel.fields}
    selected = np.empty(data.nenv, bool)
    winner = np.empty(data.nenv, np.int64)
    for start in range(0, data.nenv, 128):
        indices = np.arange(start, start + 128)
        indices[indices >= data.nenv] = 0
        rows[:, 0, 0, 0] = indices
        offset = 0
        for name in updates:
            words = _words(getattr(data, name)[indices])
            span = slice(offset, offset + words.shape[1])
            current[:, 0, 0, span] = words
            if initial is not None and name in contract.STATE:
                source[:, 0, 0, span] = _words(getattr(initial, name)[indices])
            offset = span.stop
        result, mask, order = kernel.simulate_batch(current, rows, requests, source, options, overrides)
        count = min(128, data.nenv - start)
        batch = slice(start, start + count)
        selected[batch] = mask.reshape(-1)[:count]
        winner[batch] = order.reshape(-1)[:count]
        offset = 0
        for array in updates.values():
            width = prod(array.shape[1:]) * max(1, array.itemsize // 4)
            words = result[:count, 0, 0, offset:offset + width]
            if array.itemsize >= 4:
                words = words.view(array.dtype)
            array[batch] = words.reshape(array[batch].shape)
            offset += width
    return ResetResult(data.replace(**updates), selected, winner)
