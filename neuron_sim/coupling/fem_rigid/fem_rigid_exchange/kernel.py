"""Exchange current-frame loads at fixed material bindings without advancing state."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout import field_shapes, tile_shape, wide_rows
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.exchange_ops import kernel as _exchange, static as _exchange_static
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.fem.core.fem_embedded_surface.kernel import _zeros
from neuron_sim.coupling.fem_rigid.fem_rigid_attachment.kernel import _links, _masked
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange.static import BINDING, READS, WRITES


def _interpolate(cx, state, weights, nodes, bound, count):
    result = _zeros(cx, count, 3)
    for corner, indices in enumerate(nodes.T):
        values = _conv.gather_static(cx, state, indices)
        term = _math._scale(cx, weights.cols(corner), values)
        _conv.scatter_add_static(cx, result, bound, term)
        _math._release(cx, values, term)
    return result


def _distribute(cx, force, weights, nodes, bound, count):
    result = _zeros(cx, count, 3)
    loads = _conv.gather_static(cx, force, bound)
    terms = [_math._scale(cx, weights.cols(corner), loads) for corner in range(4)]
    for row, indices in enumerate(nodes.tolist()):
        for node, term in zip(indices, terms, strict=True):
            target = result.rows(node, 1)
            cx.issue('add', target, target, term.rows(row, 1))
    _math._release(cx, loads, *terms)
    return result


def _reaction(cx, fixed, force):
    opposite = cx.binary('neg', force)
    result = _masked(cx, fixed, opposite)
    cx.release(opposite)
    return result


def emit(cx, model, constants):
    """Append exchange ops; fem_rigid_attachment only uses the force and torque handles for their shapes."""
    if not model.nlink:
        for spec in WRITES:
            shape = field_shapes(spec, model)[1]
            if shape[0]:
                cx.fields[spec.name] = _zeros(cx, *shape)
        return
    fields = SimpleNamespace(**cx.fields)
    fields.local_anchor, valid, identities, *weights = constants
    fields.force, fields.torque = fields.xpos, fields.omega
    bound = np.flatnonzero(model.owner >= 0)
    nodes = model.tets[model.owner[bound]]
    if len(bound):
        points = tuple(_interpolate(cx, state, weights[0], nodes, bound, model.nlink)
                       for state in (fields.position, fields.velocity))
    else:
        points = (_zeros(cx, model.nlink, 3), _zeros(cx, model.nlink, 3))
    embedded = (None, valid, None, *points)
    links = _links(cx, fields, embedded, model.body_id.tolist())
    point_force, body_force, torque = links[2:]
    active_id = cx.temp(model.nlink, 1, nl.int32)
    cx.issue('fill', active_id, active_id, -1)
    enabled = _zeros(cx, model.nlink, 1, nl.int32)
    cx.issue('copy_if', enabled, fields.active, valid)
    cx.issue('copy_if', active_id, identities, enabled)
    cx.release(enabled)
    if model.nnode:
        nodal = (_distribute(cx, point_force, weights[0], nodes, bound, model.nnode) if len(bound)
                 else _zeros(cx, model.nnode, 3))
        cx.fields.update(node_force=nodal, node_reaction=_reaction(cx, fields.fixed, nodal))
    cx.fields.update(active_id=active_id, point_position=points[0], point_velocity=points[1],
                     anchor_position=links[0], anchor_velocity=links[1], point_force=point_force,
                     body_force=body_force, body_torque=torque,
                     body_reaction=_reaction(cx, fields.body_fixed, body_force),
                     torque_reaction=_reaction(cx, fields.body_fixed, torque))


def _constants(model):
    if not model.nlink:
        return ()
    if model.link_id.max() > np.iinfo(np.int32).max:
        raise OverflowError('link_id exceeds the int32 device layout')
    bound = model.owner >= 0
    arrays = [model.local_anchor.astype(np.float32), bound[:, None].astype(np.int32),
              model.link_id[:, None].astype(np.int32)]
    if bound.any():
        arrays.append(model.weights[bound].astype(np.float32))
    return arrays


def _build(model, group):
    cx = _conv.Context(group)
    reads = tuple(spec for spec in READS if field_shapes(spec, model)[1][0])
    writes = tuple(spec for spec in WRITES if field_shapes(spec, model)[1][0])
    for spec in reads:
        rows, *width = field_shapes(spec, model)[1]
        cx.fields[spec.name] = cx.temp(rows, width[0] if width else 1, nl.int32 if spec.kind == 'bool' else nl.float32)
    arrays = _constants(model)
    constants = tuple(cx.temp(*array.shape, nl.int32 if array.dtype == np.int32 else nl.float32) for array in arrays)
    values = tuple(np.broadcast_to(array, cx.shapes[tile.slot]).copy()
                   for array, tile in zip(arrays, constants, strict=True))
    emit(cx, model, constants)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[spec.name].slot for spec in writes)
    input_shapes = tuple(tile_shape(spec, model, group) for spec in reads)
    output_shapes = tuple(tile_shape(spec, model, group) for spec in writes)
    count = len(reads)
    cx.instructions['DMA'] = count + len(values) + len(outputs)

    @nki.jit
    def kernel(input0, input1, input2, input3=None, input4=None, input5=None, input6=None, input7=None,
               input8=None, input9=None, input10=None):
        inputs = (input0, input1, input2, input3, input4, input5, input6, input7, input8, input9, input10)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index].reshape(shapes[index]))
        for index in range(len(values)):
            nisa.dma_copy(dst=slots[count + index], src=_conv.shared_constant(values[index]))
        _conv.execute_ops(slots, ops)
        results = []
        for offset, index in enumerate(outputs):
            result = nl.ndarray(output_shapes[offset], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result.reshape(shapes[index]), src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, input_shapes, types, tuple(spec.name for spec in reads),
                        tuple(spec.name for spec in writes))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


# The wide exchange: the mesh of one environment spread over 128 partitions (the FEM wide path), the links and the
# bodies held whole in every partition.
#
# The mesh nodes are wide fields (node ``k`` in partition ``k % 128``, row ``k // 128``), as the wide FEM stages
# store them. The links and the bodies are few, so each partition holds all of them, one link or body per row, as
# today's kernel does (``"replicated"`` ports): the body side (anchor, spring, body sums) is today's code unchanged
# and every partition computes the same body sums. Only the two places where links meet nodes change, and they run
# on the matrix engine (``runtime.exchange_ops``):
#
# - the material point of a bound link reads its four corner nodes: one gather per corner, every partition of a
#   link row reading the same node (exact: one value per item), then today's weighted sum;
# - the link force goes back to the corner nodes: one scatter of four terms, the item of link row ``r`` live in
#   partition ``r % 128`` only (``NONE`` in the others), so each link adds once. Node sums add in the matrix
#   engine's order: float32 rounding of the summation order, not bit for bit.
#
# Non-finite values: the sources are not cleaned (``exchange_ops.kernel.emit_clean``), as at P = 128 in
# ``fem_resident``, and a 0/1 matmul turns ``0 * inf`` and ``0 * NaN`` into NaN. So one non-finite node makes every
# material point that reads its 128-node block NaN, and one non-finite link force (held in every partition of its
# row) makes all 128 nodes of each block its corners add into NaN, not only its four corners. It stays within the
# environment: one environment per launch.

_WIDE = 128                     # partitions per environment of the wide exchange: one environment per launch
_WIDE_NODE_PORTS = ('position', 'velocity', 'fixed', 'node_force', 'node_reaction')


def _wide_tables(model):
    """``(bound, gather, scatter, gather_schedules, scatter_schedule)`` of the wide exchange of ``model``.

    bound     the bound links (``owner >= 0``), in slot order: the rows of the item side.
    gather    ``(128, len(bound), 4)`` float32: corner ``j`` of bound link row ``r`` reads the node of local slot
              ``gather[c, r, j]`` in every partition ``c``.
    scatter   the same slots in partition ``r % 128`` of row ``r`` only, ``NONE`` elsewhere.
    gather_schedules   per corner, per link row, the node blocks it reads (``exchange_ops.static.gather_schedule``).
    scatter_schedule   per node block, the link rows that add into it.
    """
    bound = np.flatnonzero(model.owner >= 0)
    nodes = np.asarray(model.tets)[model.owner[bound]].astype(np.int64)
    slots = _exchange_static.index_table(nodes, _WIDE)
    gather = np.ascontiguousarray(np.broadcast_to(slots, (_exchange_static.BLOCK, *slots.shape)), dtype=np.float32)
    lanes = np.arange(_exchange_static.BLOCK)[:, None] == np.arange(len(bound))[None, :] % _WIDE
    scatter = np.where(lanes[..., None], slots[None], np.float32(_exchange_static.NONE)).astype(np.float32)
    rows = wide_rows(model.nnode, _WIDE)
    gathers = tuple(_exchange_static.gather_schedule(gather[:, :, corner:corner + 1], rows) for corner in range(4))
    return bound, gather, scatter, gathers, _exchange_static.scatter_schedule(scatter, rows)


def _wide_interpolate(cx, state, weights, index, schedules, bound, count):
    """``_interpolate`` with the corner nodes gathered from the wide node tile ``state`` on the matrix engine."""
    result = _zeros(cx, count, 3)
    for corner in range(4):
        values = cx.temp(len(bound), 3)
        _exchange.emit_gather(cx, values, state, index.cols(corner), schedules[corner])
        term = _math._scale(cx, weights.cols(corner), values)
        _conv.scatter_add_static(cx, result, bound, term)
        _math._release(cx, values, term)
    return result


def _wide_distribute(cx, force, weights, index, schedule, bound, rows):
    """``_distribute`` into a new wide ``(rows, 3)`` node tile: one scatter, the four corners as four terms."""
    loads = _conv.gather_static(cx, force, bound)
    terms = [_math._scale(cx, weights.cols(corner), loads) for corner in range(4)]
    result = cx.temp(rows, 3)
    _exchange.emit_scatter(cx, result, [(term, index.cols(corner)) for corner, term in enumerate(terms)], schedule)
    _math._release(cx, loads, *terms)
    return result


def _wide_emit(cx, model, constants, tables):
    """``emit`` on wide node tiles: the same link and body operations, the node side on the matrix engine."""
    bound, _, _, gathers, scatter = tables
    rows = wide_rows(model.nnode, _WIDE)
    fields = SimpleNamespace(**cx.fields)
    fields.local_anchor, valid, identities, *rest = constants
    fields.force, fields.torque = fields.xpos, fields.omega
    if len(bound):
        weights, gather_index, scatter_index = rest
        points = tuple(_wide_interpolate(cx, state, weights, gather_index, gathers, bound, model.nlink)
                       for state in (fields.position, fields.velocity))
    else:
        points = (_zeros(cx, model.nlink, 3), _zeros(cx, model.nlink, 3))
    embedded = (None, valid, None, *points)
    links = _links(cx, fields, embedded, model.body_id.tolist())
    point_force, body_force, torque = links[2:]
    active_id = cx.temp(model.nlink, 1, nl.int32)
    cx.issue('fill', active_id, active_id, -1)
    enabled = _zeros(cx, model.nlink, 1, nl.int32)
    cx.issue('copy_if', enabled, fields.active, valid)
    cx.issue('copy_if', active_id, identities, enabled)
    cx.release(enabled)
    nodal = (_wide_distribute(cx, point_force, weights, scatter_index, scatter, bound, rows) if len(bound)
             else _zeros(cx, rows, 3))
    cx.fields.update(node_force=nodal, node_reaction=_reaction(cx, fields.fixed, nodal), active_id=active_id,
                     point_position=points[0], point_velocity=points[1], anchor_position=links[0],
                     anchor_velocity=links[1], point_force=point_force, body_force=body_force, body_torque=torque,
                     body_reaction=_reaction(cx, fields.body_fixed, body_force),
                     torque_reaction=_reaction(cx, fields.body_fixed, torque))


def _wide_context(model):
    """The emission of the wide exchange of ``model``: ``(cx, reads, writes, constants)``.

    A node port tile holds ``ceil(nnode / 128)`` rows, a link or body port tile the whole count. Raises
    ``conv.CapacityError`` when the live tiles pass one partition.
    """
    if not model.nlink or not model.nnode:
        raise ValueError('the wide fem-rigid exchange needs links and nodes')
    cx = _conv.Context(1, _WIDE)
    reads = tuple(spec for spec in READS if field_shapes(spec, model)[1][0])
    writes = tuple(spec for spec in WRITES if field_shapes(spec, model)[1][0])
    for spec in reads:
        count, *width = field_shapes(spec, model)[1]
        rows = wide_rows(count, _WIDE) if spec.name in _WIDE_NODE_PORTS else count
        cx.fields[spec.name] = cx.temp(rows, width[0] if width else 1, nl.int32 if spec.kind == 'bool' else nl.float32)
    tables = _wide_tables(model)
    arrays = list(_constants(model))
    if len(tables[0]):
        arrays += [tables[1], tables[2]]
    constants = tuple(cx.temp(*array.shape[-2:], nl.int32 if array.dtype == np.int32 else nl.float32)
                      for array in arrays)
    # 2-D constants are the same in every partition; the 3-D index tables are already (128, rows, 4)
    values = tuple((np.broadcast_to(array, cx.shapes[tile.slot]) if array.ndim == 2
                    else array.reshape(cx.shapes[tile.slot])).copy()
                   for array, tile in zip(arrays, constants, strict=True))
    _wide_emit(cx, model, constants, tables)
    return cx, reads, writes, values


def _declared(cx):
    """SBUF bytes per partition a wide kernel declares: every slot, plus the ``nc_transpose`` identity when it
    gathers."""
    gathers = any(operation[0] in _exchange.TRANSPOSE_OPS for operation in cx.ops)
    return cx.slot_bytes + (_exchange.IDENTITY_BYTES if gathers else 0)


def _wide_bytes(model):
    """SBUF bytes per partition the wide exchange of ``model`` declares (``_declared``), or None when its live
    tiles already pass one partition while it is emitted."""
    try:
        return _declared(_wide_context(model)[0])
    except _conv.CapacityError:
        return None


def _build_wide(model):
    """The wide exchange kernel of ``model``: node ports ``"wide"``, link and body ports ``"replicated"``, one
    environment per launch (128 partitions). Refuses with ``conv.CapacityError`` above one partition."""
    cx, reads, writes, values = _wide_context(model)
    declared = _declared(cx)
    if declared > _conv.CAPACITY:
        raise _conv.CapacityError(f'{BINDING.segment}: {model.nlink} links over {model.nnode} nodes need {declared} '
                                  f'bytes/partition on the wide path, the nc_transpose identity included, more than '
                                  f'{_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[spec.name].slot for spec in writes)
    count = len(reads)
    cx.instructions['DMA'] += count + len(values) + len(outputs)

    @nki.jit
    def kernel(input0, input1, input2, input3=None, input4=None, input5=None, input6=None, input7=None,
               input8=None, input9=None, input10=None):
        inputs = (input0, input1, input2, input3, input4, input5, input6, input7, input8, input9, input10)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index].reshape(shapes[index]))
        for index in range(len(values)):
            nisa.dma_copy(dst=slots[count + index], src=_conv.shared_constant(values[index]))
        _exchange.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:count])
    ports = tuple(spec.name for spec in (*reads, *writes) if spec.name in _WIDE_NODE_PORTS)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, 1, cx.instructions, declared, kernel,
                        shapes[:count], types, tuple(spec.name for spec in reads), tuple(spec.name for spec in writes),
                        partitions=_WIDE, port_tiles=dict.fromkeys(ports, 'wide'))


def _cached_wide(m):
    """The wide exchange kernel of the exchange model ``m`` (``_build_wide``), built once per model."""
    return m.cache((__name__, 'wide', _WIDE), lambda: _build_wide(m))
