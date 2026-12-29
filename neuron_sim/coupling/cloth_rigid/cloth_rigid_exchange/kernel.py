"""Snapshot cloth reactions with device-resolved material and body routes."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
from neuron_sim.cloth.loads.cloth_attachment import kernel as cloth_attachment
from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel as cloth_rigid_coupling
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange.static import BINDING
from neuron_sim.coupling.cloth_rigid.cloth_wet_anchor.kernel import _routes, _scatter
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import same_bits as _same, vector_op as _op, zeros as _zeros

Exchange = namedtuple('Exchange', BINDING.writes)
_MASKS = ('active', 'face_active', 'seam_active')
_INTS = ('count', 'faces', 'face_id', 'seam_id', 'attachment_id', 'attachment_face', 'attachment_seam', 'body')


# The tables of a sheet stay in HBM (``cloth_batch_state.Table``): the node positions and velocities, the faces
# and their ids and flags. Faces are read a block of slots at a time and matched slot by slot, as one tile of
# every slot was before; the attachment corners read their nodes with one gather (``cloth_batch_state._gather``)
# and add their forces onto the nodes a block of nodes at a time, so the kernel holds a few bytes per link and
# per block row whatever the sheet. ``_BLOCKS`` are the block sizes ``build`` tries, in order, until the kernel
# fits a partition (None: every row at once).
_TABLES = ('position', 'velocity', 'faces', 'face_id', 'face_active')
_BLOCKS = (None, 4096, 2048, 1024, 512, 256)
# operations of execute_compare_ops; every other one runs through the cloth batch lowering
_COMPARE = frozenset(('zero_test', 'row_sum', 'put', 'xor', 'equal'))


def _rows(cx, value, start, count):
    """``(tile, loaded)``: rows ``start`` on of a tile or of a table, in its own type."""
    if isinstance(value, batch.Table):
        return batch._load(cx, value, start, count, convert=False), True
    return value.rows(start, count), False


def _resolve(cx, family, corners=None):
    """The number of enabled slots whose id is each link's ``attachment_<family>`` (1 where found, the -1 of an
    unsewn link counts as found for a seam), and, with ``corners``, the face rows of the slot found put there.
    The ids, flags and faces are read a block of slots at a time; a slot of the moved-back last block that the
    block before covered is skipped, so each slot counts once."""
    fields = cx.fields
    reference = fields['attachment_' + family]
    found = (_zeros(cx, reference.shape[0], 1) if corners is not None
             else cx.binary('lt', reference, 0))
    if family + '_id' not in fields:
        # a sheet without seams (``build`` with no seam slot): only the -1 of an unsewn link is found
        return found
    ids, enabled = fields[family + '_id'], fields[family + '_active']
    done = 0
    for start, count in batch._chunks(ids.shape[0], batch._block(cx)):
        loaded = [_rows(cx, ids, start, count), _rows(cx, enabled, start, count)]
        if corners is not None:
            loaded.append(_rows(cx, fields['faces'], start, count))
        tiles = [tile for tile, _ in loaded]
        for slot in range(max(done - start, 0), count):
            match = _same(cx, reference, tiles[0].rows(slot, 1))
            cx.issue('mul_rows', match, match, tiles[1].rows(slot, 1))
            cx.issue('add', found, found, match)
            if corners is not None:
                _op(cx, 'put', corners, tiles[2].rows(slot, 1), match)
            cx.release(match)
        done = start + count
        _math._release(cx, *(tile for tile, copied in loaded if copied))
    return found


def _read(cx, routes, source):
    result = _zeros(cx, routes[0].shape[0], source.shape[1])
    for slot, mask in enumerate(routes):
        _op(cx, 'put', result, source.rows(slot, 1), mask)
    return result


def _nodes(cx, corners, live, nodes):
    """``(rows, flags)``: the node of each corner of each link, a column of 3 x links rows (link by link), and
    1.0 where the link is live and the node is one of the ``nodes`` slots, else 0.0."""
    links = corners.shape[0]
    rows = cx.temp(3 * links, 1)
    flags = cx.temp(3 * links, 1)
    for row in range(links):
        for corner in range(3):
            offset = 3 * row + corner
            cx.issue('copy', rows.rows(offset, 1), corners.rows(row, 1).cols(corner))
            cx.issue('copy', flags.rows(offset, 1), live.rows(row, 1))
    inside = cx.binary('ge', rows, 0.)
    below = cx.binary('lt', rows, float(nodes))
    cx.issue('mul', inside, inside, below)
    cx.issue('mul', flags, flags, inside)
    _math._release(cx, inside, below)
    return rows, flags


def _gather_nodes(cx, source, rows, flags):
    """``source`` (a node table or tile) at ``rows``; 0.0 where ``flags`` is 0, as a link with no node reads."""
    safe = cx.select(flags, rows, 0.)
    values = batch._gather(cx, source, safe)
    result = batch._choose(cx, flags, values, 0.)
    _math._release(cx, safe, values)
    return result


def _scatter_nodes(cx, rows, flags, values, nodes):
    """The sum of ``values`` (3 x links, 3) onto the ``nodes`` node rows they name where ``flags`` is 1, written
    a block of nodes at a time to a table in HBM. A node row sums every corner row in order, each times its 0 or 1
    match, as the routed scatter of one node did (``cloth_wet_anchor._scatter``)."""
    output = batch._output(cx, nodes, 3)
    for start, count in batch._chunks(nodes, batch._block(cx)):
        index = batch._index(cx, count)
        if start:
            cx.issue('offset', index, index, float(start))
        total = _zeros(cx, count, 3)
        for row in range(rows.shape[0]):
            node = batch._issue(cx, 'expand', cx.temp(count, 1), rows.rows(row, 1))
            match = batch._issue(cx, 'same', cx.temp(count, 1), index, node)
            cx.issue('mul_rows', match, match, flags.rows(row, 1))
            value = batch._issue(cx, 'expand', cx.temp(count, 3), values.rows(row, 1))
            terms = _math._scale(cx, match, value)
            cx.issue('add', total, total, terms)
            _math._release(cx, node, match, value, terms)
        batch._store(cx, output, start, total)
        _math._release(cx, index, total)
    return output


def emit(cx):
    """Gather a private triangle and anchor per link, then transpose the routes.

    The fields of ``_TABLES`` may be tables in HBM; the node force is then a table too."""
    fields = cx.fields
    links = fields['active'].shape[0]
    corners = _zeros(cx, links, 3, nl.int32)
    live = _resolve(cx, 'face', corners)
    seams = _resolve(cx, 'seam')
    cx.issue('mul', live, live, seams)
    cx.issue('mul', live, live, fields['active'])
    cx.release(seams)
    count = _zeros(cx, links, 3, nl.int32)
    _op(cx, 'put', count, fields['count'], live)
    valid = cx.binary('greater', count, corners)
    complete = cx.temp(links, 1)
    cx.issue('min_cols', complete, valid)
    cx.issue('mul', live, live, complete)
    _math._release(cx, count, valid, complete)
    identity = cx.temp(links, 1, nl.int32)
    cx.issue('fill', identity, identity, -1)
    cx.issue('copy_if', identity, fields['attachment_id'], live)

    nnode = fields['position'].shape[0]
    rows, flags = _nodes(cx, corners, live, nnode)
    cx.release(corners)
    bodies = _routes(cx, fields['body'], fields['xpos'].shape[0], live)
    position, velocity = (_gather_nodes(cx, fields[name], rows, flags) for name in ('position', 'velocity'))
    state = {name: _read(cx, bodies, fields[name]) for name in ('xpos', 'xquat', 'body_velocity', 'omega')}
    local = tuple((3 * row, 3 * row + 1, 3 * row + 2, row) for row in range(links))
    target, speed, arm = cloth_rigid_coupling._targets(cx, local, dict(fields, **state, active=live))
    loads = cloth_attachment.emit(cx, local, position, velocity, fields['weights'], state['xpos'],
                                  state['body_velocity'], fields['stiffness'], fields['damping'], arm,
                                  state['omega'], live)
    _math._release(cx, position, velocity, arm, live, *state.values())
    force = _scatter_nodes(cx, rows, flags, loads.node_force, nnode)
    reaction = _scatter(cx, bodies, loads.anchor_force)
    torque = _scatter(cx, bodies, loads.anchor_torque)
    _math._release(cx, rows, flags, *bodies, *loads[3:])
    return Exchange(identity, loads.point_position, loads.point_velocity, target, speed, loads.point_force,
                    force, reaction, torque)


def _sizes(model):
    nodes, faces, seams, bodies, links = model
    return ((nodes, 3), (nodes, 3), (1, 1), (faces, 3), (faces, 1), (faces, 1), (seams, 1), (seams, 1),
            (bodies, 3), (bodies, 4), (bodies, 3), (bodies, 3), *((links, 1),) * 5,
            (links, 3), (links, 3), (links, 1), (links, 1))


# the seam ports, which a sheet without seams (seam capacity 0) does not have
_SEAMS = ('seam_id', 'seam_active')


def _ports(model):
    """``(name, (rows, width))`` of each input of the kernel ``build(model)`` makes, in its order: every read of
    ``BINDING``, without the seam ports when the seam capacity is 0."""
    return tuple((name, size) for name, size in zip(BINDING.reads, _sizes(model), strict=True)
                 if model[2] or name not in _SEAMS)


def _execute(slots, ops, tensors):
    for instruction in ops:
        if instruction[0] in _COMPARE:
            _conv.execute_compare_ops(slots, (instruction,))
        else:
            batch._execute_ops(slots, (instruction,), tensors)


def _program(m, G, block):
    """The kernel's trace with blocks of ``block`` rows: ``(cx, outputs)``."""
    cx = _conv.Context(G)
    cx.block = block
    inputs = _ports(m)
    types = tuple(np.int32 if name in _INTS + _MASKS else np.float32 for name, _ in inputs)
    for index, ((name, (rows, width)), dtype) in enumerate(zip(inputs, types, strict=True)):
        table = batch.Table(batch._hbm(cx, ('input', index)), 0, rows, width, dtype == np.int32)
        cx.fields[name] = table if name in _TABLES else batch._load(cx, table, convert=False)
    outputs = emit(cx)
    return cx, types, outputs


def build(m, G=1):
    """Specialize only on (node, face, seam, body, attachment) capacities: the first of ``_BLOCKS`` that fits
    one partition. A seam capacity of 0 (a sheet without seams) builds a kernel without the seam ports
    (``_ports``): every link must then be unsewn (``attachment_seam`` -1) to be found, as on cpu."""
    if min(m[:2] + m[3:]) < 1 or m[2] < 0:
        raise ValueError('physical capacities must be positive (the seam capacity may be 0)')
    for block in _BLOCKS:
        try:
            cx, types, outputs = _program(m, G, block)
        except _conv.CapacityError as error:
            failure = error
            continue
        if cx.slot_bytes <= _conv.CAPACITY:
            break
        failure = _conv.CapacityError(cx.slot_bytes)
    else:
        raise failure
    plan = tuple(('table', value.source) if isinstance(value, batch.Table) else ('tile', value.slot)
                 for value in outputs)
    entries, shapes, dtypes, ops = tuple(cx.hbm), tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += sum(kind == 'tile' for kind, _ in plan)
    inputs = tuple((128, G, *size) for _, size in _ports(m))

    def launch(args):
        tensors = batch._hbm_tensors(entries, args, G)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        _execute(slots, ops, tensors)
        result = []
        for kind, index in plan:
            if kind == 'table':
                result.append(tensors[index])
            else:
                out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
                nisa.dma_copy(dst=out, src=slots[index])
                result.append(out)
        return tuple(result)

    if m[2]:
        @nki.jit
        def kernel(position, velocity, count, faces, face_id, face_active, seam_id, seam_active,
                   xpos, xquat, body_velocity, omega, attachment_id, active, attachment_face,
                   attachment_seam, body, weights, local_offset, stiffness, damping):
            return launch((position, velocity, count, faces, face_id, face_active, seam_id, seam_active,
                         xpos, xquat, body_velocity, omega, attachment_id, active, attachment_face,
                         attachment_seam, body, weights, local_offset, stiffness, damping))
    else:
        @nki.jit
        def kernel(position, velocity, count, faces, face_id, face_active,
                   xpos, xquat, body_velocity, omega, attachment_id, active, attachment_face,
                   attachment_seam, body, weights, local_offset, stiffness, damping):
            return launch((position, velocity, count, faces, face_id, face_active,
                         xpos, xquat, body_velocity, omega, attachment_id, active, attachment_face,
                         attachment_seam, body, weights, local_offset, stiffness, damping))

    result = _conv.Kernel(BINDING.segment, tuple(name for name, _ in _ports(m)), BINDING.writes, G,
                          cx.instructions, cx.slot_bytes, kernel, inputs, types)
    result.cloth_block = block
    return result


def run(position, velocity, count, faces, face_id, face_active, seam_id, seam_active,
        xpos, xquat, body_velocity, omega, attachment_id, active, attachment_face,
        attachment_seam, body, weights, local_offset, stiffness, damping, *, G=1, program=None, launch=None):
    """Pack valid snapshots; use one disabled physical row for empty axes. With no seam slot and no ``program``
    (or a ``program`` built with seam capacity 0) the kernel without seam ports runs, as on trainium."""
    inputs = locals()
    batch, nodes, _ = position.shape
    bodies, links = xpos.shape[1], attachment_id.shape[1]
    model = (nodes, face_id.shape[1], seam_id.shape[1], bodies, links)
    physical = tuple(max(1, size) for size in model)
    if not model[2] and (program is None or 'seam_id' not in program.reads):
        physical = (*physical[:2], 0, *physical[3:])
    data = SimpleNamespace(nenv=batch)
    for name, (rows, width) in zip(BINDING.reads, _sizes(model), strict=True):
        value = np.asarray(inputs[name])
        if name in _MASKS and value.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        if name in _INTS and (value.dtype.kind not in 'iu' or (value >= 2**31).any() or (value < -(2**31)).any()):
            raise ValueError('expected int32-compatible indices and IDs')
        shape = (batch,) if name == 'count' else (batch, rows) if width == 1 else (batch, rows, width)
        if name in ('position', 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega'):
            if value.dtype != np.float32 or value.shape != shape:
                raise TypeError('expected matching float32 states')
        value = np.broadcast_to(value, shape)
        if name in _SEAMS and not physical[2]:
            continue
        if not rows:
            value = np.zeros((batch, 1, *shape[2:]), value.dtype)
        setattr(data, name, value)
    if program is None:
        program = build(physical, G)
    if program.shapes != tuple((128, program.G, *size) for _, size in _ports(physical)):
        raise ValueError('incompatible exchange capacities')
    tails = ((links,), *((links, 3),) * 5, (nodes, 3), (bodies, 3), (bodies, 3))
    result = Exchange(*(np.empty((batch, *tail), np.int64 if index == 0 else np.float32)
                        for index, tail in enumerate(tails)))
    chunk = 128 * program.G
    for index, args in enumerate(program.batches(data)):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        for dest, output in zip(result, outputs, strict=True):
            part = dest[index * chunk:(index + 1) * chunk]
            if part.size:
                part[:] = output.reshape(chunk, *dest.shape[1:])[:len(part)]
    return result
