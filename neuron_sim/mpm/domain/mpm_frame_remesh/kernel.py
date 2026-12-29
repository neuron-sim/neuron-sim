"""Transactional world-space remeshing and zero-step APIC in a single NKI graph."""

from collections import namedtuple
from dataclasses import dataclass
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.domain.mpm_material_coarsen import kernel as merge
from neuron_sim.mpm.domain.mpm_moving_grid import kernel as moving
from neuron_sim.mpm.domain.mpm_particle_refine import kernel as refine
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.mpm.domain.mpm_frame_remesh.static import BINDING

Result = namedtuple('Result', BINDING.writes)
Transfer = namedtuple('Transfer', moving.BINDING.writes)
KINEMATIC = ('particle_position', 'particle_velocity', 'affine')
INPUTS = merge.RECORD + ('history_valid', 'frame', 'current', 'cell', 'request_material', 'survivors',
                         'parent_id', 'count', 'fraction', 'offset')
INTEGER = {'material', 'particle_valid', 'particle_id', 'history_valid', 'cell', 'request_material',
           'survivors', 'parent_id', 'count'}


@dataclass(frozen=True)
class Spec:
    merge: merge.Spec
    requests: int
    width: int
    grid_shape: tuple
    id_bits: int


def _frame(graph, packed, size):
    """Linearize the inverse norm about unity for nearly normalized frames."""
    cx = graph.cx
    quat = packed.cols(3, 4)
    squares = graph.mul(quat, quat)
    total = graph.total(squares.cols(axis) for axis in range(4))
    unit = graph.mul(quat, emit_rsqrt(cx, total))
    delta = cx.binary('offset', cx.binary('neg', total), 1.)
    near = cx.binary('lt', cx.binary('abs', delta), 2.**-13)
    length = graph.add(total, graph.mul(total, cx.binary('scale', delta, .5)))
    correction = cx.binary('offset', cx.binary('neg', length), 1.)
    graph.op('where', unit, graph.add(quat, graph.mul(quat, correction)), near)
    rotation = _math.emit_quat_to_mat(cx, unit)
    squares = graph.mul(unit, unit)
    for axis in (1, 2):
        diag = squares.cols(0)
        for component in range(3):
            operation = graph.add if axis == component else graph.sub
            diag = operation(diag, squares.cols(1 + component))
        cx.issue('copy', rotation.cols(4 * axis), diag)
    spin = graph.constant((1, 9), 0.)
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        cx.issue('copy', spin.cols(3 * tail + head), packed.cols(10 + axis))
        cx.issue('neg', spin.cols(3 * head + tail), packed.cols(10 + axis))
    return tuple(moving._expand(cx, tile, size, tile.shape[1])
                 for tile in (packed.cols(0, 3), rotation, packed.cols(7, 3), spin))


def _transport(graph, frame, position, velocity, affine):
    cx = graph.cx
    origin, rotation, speed, spin = frame
    arm = _math.emit_mat_vec(cx, rotation, position)
    drift = graph.add(speed, _math.emit_mat_vec(cx, spin, arm))
    rotated = _math.emit_mat_mat(cx, rotation, affine)
    return (graph.add(origin, arm), graph.add(drift, _math.emit_mat_vec(cx, rotation, velocity)),
            graph.add(spin, _math.emit_mat_mat(cx, rotated, _math.emit_mat_t(cx, rotation))))


def _reconstruct(graph, inputs):
    cx = graph.cx
    frame = _frame(graph, inputs['frame'], inputs['particle_mass'].shape[0])
    valid = cx.binary('copy', inputs['particle_valid'])
    values = _transport(graph, frame, *(graph.choose(valid, inputs[key]) for key in KINEMATIC))
    original = dict(inputs)
    for name, value in zip(KINEMATIC, values, strict=True):
        original[name] = graph.choose(valid, value, inputs[name])
    return original


def _transfer(graph, spec, offsets):
    cx = graph.cx
    fields = cx.fields
    borrowed = moving._live(cx)
    frame = _frame(graph, fields['frame'], spec.merge.nparticle)
    origin, rotation, speed, spin = frame
    active = fields['valid']
    moving._retain(cx, borrowed, *frame)
    borrowed = moving._live(cx)
    arm = graph.sub(graph.choose(active, fields['position'], origin), origin)
    slip = graph.sub(graph.choose(active, fields['velocity'], speed), speed)
    slip = graph.sub(slip, _math.emit_mat_vec(cx, spin, arm))
    gradient = graph.sub(graph.choose(active, fields['affine'], spin), spin)
    inverse = _math.emit_mat_t(cx, rotation)
    cx.issue('copy', fields['local_position'], _math.emit_mat_t_vec(cx, rotation, arm))
    cx.issue('copy', fields['relative_velocity'], _math.emit_mat_vec(cx, inverse, slip))
    relative = _math.emit_mat_mat(cx, _math.emit_mat_mat(cx, inverse, gradient), rotation)
    cx.issue('copy', fields['relative_affine'], relative)
    moving._retain(cx, borrowed)
    index, delta, updated = moving._stencil(cx, active, spec.grid_shape, spec.merge.spacing, offsets)
    if prod(spec.grid_shape):
        moving._scatter(cx, index, delta, active)
    moving._retain(cx, borrowed, updated, *delta)
    moving._fit(cx, delta, offsets)
    moving._retain(cx, borrowed, updated)
    cx.issue('copy', fields['local_position_new'], fields['local_position'])
    values = _transport(graph, frame, fields['local_position'], fields['relative_velocity_new'],
                        fields['relative_affine_new'])
    for name, source, value in zip(Transfer._fields[-3:], ('position', 'velocity', 'affine'), values, strict=True):
        cx.issue('copy', fields[name], fields[source])
        graph.op('where', fields[name], value, updated)
    moving._retain(cx, borrowed)


def _coarsen(graph, spec, original):
    cx, rows = graph.cx, graph.rows
    size = spec.nparticle
    fields = {}
    for name in merge.RECORD:
        source = original[name]
        fields[name] = cx.temp(*source.shape, cx.dtypes[source.slot])
        cx.issue('copy', fields[name], source)
    fields.update(cell=original['cell'], request_material=original['request_material'], count=original['survivors'],
                  target_slot=cx.temp(size, 1, nl.int32), retired=cx.temp(size, 1, nl.int32),
                  reason=cx.temp(spec.nrequest, 1, nl.int32))
    cx.fields = fields
    live = cx.binary('copy', original['particle_valid'])
    identity = cx.select(live, rows.ordinal(size), -1.)
    mass = original['particle_mass']
    good = graph.require(live, graph.mul(graph.finite(mass), graph.positive(mass)))
    history = cx.binary('copy', original['history_valid'])
    if spec.nrequest:
        merge.emit(cx, spec)
        retired = cx.binary('copy', fields['retired'])
        target = cx.binary('copy', fields['target_slot'])
        matches = rows.equal(rows.expand(target, size), rows.expand(rows.ordinal(size), size, size))
        inherited = rows.total(graph.mul(matches, rows.expand(history, size, size)), size)
        good = graph.mul(good, graph.require(retired, graph.mul(history, inherited)))
        history = graph.mul(history, graph.not_(retired))
    else:
        cx.issue('copy', fields['target_slot'], identity)
        cx.issue('fill', fields['retired'], fields['retired'], 0)
    ok = graph.not_(rows.total(graph.not_(good), size))
    if spec.nrequest:
        ok = graph.mul(ok, graph.not_(rows.total(cx.binary('copy', fields['reason']), spec.nrequest)))
    fields['history_valid'] = cx.temp(size, 1, nl.int32)
    cx.issue('copy', fields['history_valid'], history)
    return fields, identity, ok


def _next_ids(graph, spec, original, slots, ids, ok):
    cx = graph.cx
    size = spec.merge.nparticle
    highest = graph.constant((1, 4), 0.)
    for index in range(size):
        value = cx.binary('copy', original['particle_id'].rows(index, 1))
        greater = cx.binary('greater', value, highest)
        equal = graph.rows.equal(value, highest)
        larger = greater.cols(0)
        for digit in range(1, 4):
            larger = graph.add(greater.cols(digit), graph.mul(equal.cols(digit), larger))
        graph.op('where', highest, value, graph.mul(larger, original['particle_valid'].rows(index, 1)))
    ordinal = graph.rows.ordinal(size)
    for request in range(spec.requests):
        for child in range(1, spec.width):
            slot = cx.binary('copy', slots.rows(request, 1).cols(child))
            carry = cx.binary('ge', slot, 0.)
            for digit in range((spec.id_bits + 15) // 16):
                limit = float(1 << min(16, spec.id_bits - 1 - digit * 16))
                part = highest.cols(digit)
                cx.issue('add', part, part, carry)
                carry = cx.binary('ge', part, limit)
                cx.issue('sub', part, part, cx.binary('scale', carry, limit))
            ok = graph.mul(ok, graph.not_(carry))
            match = graph.rows.equal(ordinal, graph.rows.expand(slot, size))
            digits = cx.temp(1, 4, nl.int32)
            cx.issue('copy', digits, highest)
            graph.op('where', ids, digits, match)
    return ok


def _refine(graph, spec, original, fields, ok):
    cx, rows = graph.cx, graph.rows
    size, requests, width = spec.merge.nparticle, spec.requests, spec.width
    slots = cx.temp(requests, width, nl.int32)
    fields['child_slot'] = slots
    if not requests or not width:
        if requests:
            bad = graph.not_(graph.not_(original['count']))
            ok = graph.mul(ok, graph.not_(rows.total(bad, requests)))
        return ok
    ids = fields['particle_id']
    matches = graph.all_cols(rows.equal(rows.expand(original['parent_id'], size), rows.expand(ids, requests, size)))
    matches = graph.mul(matches, rows.expand(cx.binary('copy', fields['particle_valid']), requests, size))
    labels = cx.binary('offset', rows.ordinal(size), 1.)
    parent = cx.binary('offset', rows.total(graph.mul(matches, rows.expand(labels, requests, size)), size), -1.)
    payload = graph.join([fields['history'], fields['particle_fraction'], cx.binary('copy', fields['history_valid'])])
    failed = cx.temp(1, 1, nl.int32)
    cx.fields = dict(fields, parent_slot=parent, count=original['count'], fraction=original['fraction'],
                     offset=original['offset'], history=payload, unhandled=failed)
    refine.emit(cx)
    start = 0
    for name in ('history', 'particle_fraction', 'history_valid'):
        length = fields[name].shape[1]
        cx.issue('copy', fields[name], payload.cols(start, length))
        start += length
    ok = graph.mul(ok, graph.not_(failed))
    return _next_ids(graph, spec, original, slots, ids, ok)


def emit(cx, spec, offsets):
    graph = merge._Graph(cx)
    inputs = cx.fields
    borrowed = moving._live(cx)
    original = _reconstruct(graph, inputs)
    moving._retain(cx, borrowed, *original.values())
    fields, identity, ok = _coarsen(graph, spec.merge, original)
    moving._retain(cx, borrowed, *original.values(), *fields.values(), identity, ok)
    ok = _refine(graph, spec, original, fields, ok)
    rollback = graph.not_(ok)
    for name in (*merge.RECORD, 'history_valid'):
        graph.op('where', fields[name], original[name], rollback)
    before = cx.temp(*identity.shape, nl.int32)
    cx.issue('copy', before, identity)
    graph.op('where', fields['target_slot'], before, rollback)
    for name, value in (('retired', 0), ('child_slot', -1)):
        if prod(fields[name].shape):
            graph.op('where', fields[name], graph.constant((1, 1), value, nl.int32), rollback)
    fields['committed'] = cx.temp(1, 1, nl.int32)
    cx.issue('copy', fields['committed'], ok)
    valid = graph.mul(cx.binary('copy', fields['particle_valid']), ok)
    outputs = {name: fields[name] for name in (*merge.RECORD, *BINDING.writes[4:-1])}
    moving._retain(cx, borrowed, *outputs.values(), valid, rollback)
    cx.fields = dict(position=fields['particle_position'], mass=fields['particle_mass'],
                     velocity=fields['particle_velocity'], affine=fields['affine'], valid=valid,
                     frame=inputs['current'])
    widths = (3, 3, 9, 27, 27, 1, 27, 1, 1, 1, 3, 3, 3, 9, 3, 3, 3, 9)
    for name, width in zip(Transfer._fields, widths, strict=True):
        count = prod(spec.grid_shape) if name.startswith('grid_') else spec.merge.nparticle
        tile = cx.temp(count, width, nl.int32 if name in moving._INTEGER else nl.float32)
        cx.fields[name] = outputs['transfer_' + name] = tile
    _transfer(graph, spec, offsets)
    for name, relative in zip(KINEMATIC, Transfer._fields[:3], strict=True):
        local = graph.choose(valid, cx.fields[relative], fields[name])
        graph.op('where', local, inputs[name], rollback)
        outputs['local_' + name] = local
    cx.fields = outputs


def _execute(slots, ops):
    for op in ops:
        if op[0] == 'bits':
            refine._execute(slots, (op,))
        elif op[0] in ('gather', 'match', 'deposit') or (op[0] == 'expand' and op[3] is None):
            moving.execute_ops(slots, (op,))
        else:
            merge._execute(slots, (op,))


def build(m, G=1):
    cx = _conv.Context(G)
    size, groups = m.merge.nparticle, m.merge.nrequest
    requests, width = m.requests, m.width
    if min(size, m.merge.nhistory, m.merge.nfraction) < 1 or min(groups, requests, width) < 0:
        raise ValueError('expected positive particle and record widths, nonnegative request and child counts')
    widths = (3, 3, 1, 1, 1, 1, 9, 9, m.merge.nhistory, 4, m.merge.nfraction, 1, 13, 13, 3, 1, 1, 4, 1,
              width, 3 * max(1, width))
    counts = (size,) * 12 + (1, 1) + (groups,) * 3 + (requests,) * 4
    reads = tuple(index for index, (name, count) in enumerate(zip(INPUTS, counts, strict=True))
                  if count and (width or name not in ('parent_id', 'fraction', 'offset')))
    for name, count, length in zip(INPUTS, counts, widths, strict=True):
        cx.fields[name] = cx.temp(max(1, count), max(1, length), nl.int32 if name in INTEGER else nl.float32)
    offsets = [cx.temp(size, 27) for _ in range(3)]
    constants = tuple((tile.slot, np.broadcast_to((np.arange(27, dtype=np.float32) // stride) % 3,
                                                 cx.shapes[tile.slot]).copy())
                      for tile, stride in zip(offsets, (9, 3, 1), strict=True))
    emit(cx, m, offsets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = tuple(name for name, tile in cx.fields.items() if prod(tile.shape))
    results = tuple(cx.fields[name].slot for name in names)
    cx.instructions['DMA'] += len(reads) + len(constants) + len(names)

    @nki.jit
    def kernel(position, velocity, mass, volume, phase, valid, gradient, affine, history, ids, species, known,
               frame, current, cell, material, survivors, parents, count, fraction, offset):
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for num, shape in enumerate(shapes)]
        sources = (position, velocity, mass, volume, phase, valid, gradient, affine, history, ids, species, known,
                   frame, current, cell, material, survivors, parents, count, fraction, offset)
        for num in reads:
            nisa.dma_copy(dst=slots[num], src=sources[num])
        for slot, values in constants:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(values))
        _execute(slots, ops)
        outputs = []
        for slot in results:
            output = nl.ndarray(shapes[slot], dtype=types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in INTEGER else np.float32 for name in INPUTS)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(INPUTS)], dtypes, input_names=INPUTS, output_names=names)


def prepare(particles, particle_id, particle_fraction, history_valid, frame, current, cell, material, survivors,
            parent_id, count, fraction, offset, spacing, grid_shape, origin=(0, 0, 0)):
    geometry, packed = merge.prepare(particles, particle_id, particle_fraction, cell, material, survivors,
                                     origin, spacing)
    nenv = len(particle_id)
    if history_valid.dtype != np.bool_ or history_valid.shape != particle_id.shape or (
            history_valid & ~particles.particle_valid).any():
        raise ValueError('expected history validity on live slots')
    if (count.ndim != 2 or count.shape != parent_id.shape or count.shape[0] != nenv or fraction.ndim != 3
            or fraction.shape[:2] != count.shape or offset.shape != (*fraction.shape, 3)):
        raise ValueError('inconsistent refinement shapes')
    if (parent_id.dtype.kind != 'i' or count.dtype.kind != 'i' or fraction.dtype != np.float32
            or offset.dtype != np.float32):
        raise TypeError('expected signed requests and float32 child data')
    if count.min(initial=0) < -2147483648 or count.max(initial=0) > 2147483647:
        raise ValueError('count must fit int32')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0:
        raise ValueError('expected three nonnegative grid counts')
    if prod(map(int, shape)) > 2147483647:
        raise ValueError('node count exceeds int32 indexing')
    spec = Spec(geometry, count.shape[1], fraction.shape[2], tuple(map(int, shape)), particle_id.itemsize * 8)
    parents = parent_id.astype('<i8', order='C').view('<u2').reshape(*count.shape, 4).astype(np.int32)
    values = (*particles, packed.particle_id, particle_fraction, history_valid, moving.pack_frame(frame, nenv),
              moving.pack_frame(current, nenv), cell, material, survivors, parents, count, fraction, offset)
    data = SimpleNamespace(nenv=nenv, particles=particles, id_dtype=particle_id.dtype)
    for name, value in zip(INPUTS, values, strict=True):
        if name in ('frame', 'current') and (not np.isfinite(value).all() or (value[:, 3:7] == 0).all(axis=1).any()):
            raise ValueError('expected finite frame data and nonzero quaternion')
        if not value.size:
            value = np.zeros((nenv, *(max(1, axis) for axis in value.shape[1:])), value.dtype)
        setattr(data, name, value)
    return spec, data


def execute(program, spec, data, launch):
    batches = [launch(program, args) for args in program.batches(data)]
    outputs = dict(zip(program.output_names, zip(*batches, strict=True), strict=True)) if batches else {}
    size, nodes = spec.merge.nparticle, prod(spec.grid_shape)

    def read(name, tail, dtype=np.float32):
        if not data.nenv or not prod(tail):
            return np.empty((data.nenv, *tail), dtype)
        return np.concatenate(outputs[name]).reshape(-1, *tail)[:data.nenv].astype(dtype, copy=False)

    world = type(data.particles)(*(read(key, field.shape[1:], field.dtype)
                                   for key, field in zip(merge.PARTICLE, data.particles, strict=True)))
    local = type(world)(*(read('local_' + name, value.shape[1:]) if name in KINEMATIC else value.copy()
                          for name, value in zip(merge.PARTICLE, world, strict=True)))
    ids = read('particle_id', (size, 4), '<u2').view('<i8').reshape(data.nenv, size).astype(data.id_dtype)
    tails = ((3,), (3,), (3, 3), (27,), (27,), (), (27,), (), (), (), (3,), (3,), (3,), (3, 3), (3,), (3,),
             (3,), (3, 3))
    kinds = dict(node_index=np.int32, neighbor_valid=bool, status=np.uint8, updated=bool)
    transfer = Transfer(*(read('transfer_' + name, (nodes if name.startswith('grid_') else size, *tail),
                               kinds.get(name, np.float32))
                          for name, tail in zip(Transfer._fields, tails, strict=True)))
    return Result(local, world, ids, read('particle_fraction', data.particle_fraction.shape[1:]),
                  read('history_valid', (size,), bool), read('target_slot', (size,), np.int64),
                  read('retired', (size,), bool), read('child_slot', (spec.requests, spec.width), np.int64),
                  read('reason', (spec.merge.nrequest,), np.int64), read('committed', (), bool), transfer)


def run(particles, particle_id, particle_fraction, history_valid, frame, current, cell, material, survivors,
        parent_id, count, fraction, offset, spacing, grid_shape, origin=(0, 0, 0)):
    spec, data = prepare(particles, particle_id, particle_fraction, history_valid, frame, current, cell, material,
                         survivors, parent_id, count, fraction, offset, spacing, grid_shape, origin)
    return execute(build(spec), spec, data, lambda program, inputs: program.simulate_batch(*inputs))
