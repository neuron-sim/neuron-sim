"""Device-resident MPM/PBD heat exchange via direct attachments or a shared grid."""

from collections import namedtuple
from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import kernel as curve
from neuron_sim.pbd.scheduling.pbd_frame_history import kernel as history
from neuron_sim.pbd.material.pbd_thermal_strain import kernel as strain
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.coupling.deformable.mpm_pbd_heat.static import BINDING
from neuron_sim.types import Binding, make_data_class

GRID_BINDING = Binding('mpm_pbd_heat', (
    'mass', 'specific_heat', 'temperature', 'valid', 'node_index', 'weight', 'neighbor_valid',
    'pbd_capacity', 'pbd_temperature', 'pbd_valid', 'fixed', 'weights', 'point_valid', 'point_index',
    'point_weight', 'point_neighbor_valid', 'resistance', 'dt'), (
    'grid_capacity', 'grid_heat', 'grid_temperature', 'local_temperature', 'point_temperature', 'exchange',
    'grid_delta', 'grid_temperature_new', 'particle_heat', 'temperature', 'pbd_heat', 'pbd_temperature',
    'reaction', 'no_response'))
HeatExchange = namedtuple('HeatExchange', GRID_BINDING.writes)
HeatData = make_data_class(dict.fromkeys(GRID_BINDING.reads + GRID_BINDING.writes))
MASKS = ('valid', 'neighbor_valid', 'pbd_valid', 'fixed', 'point_valid', 'point_neighbor_valid')


@dataclass(frozen=True)
class Model:
    particles: int
    slots: int
    grid_shape: tuple
    nodes: int
    bindings: tuple
    point_slots: int

    def layout(self):
        rows = (self.particles,) * 7 + (self.nodes,) * 4 + (len(self.bindings),) * 6 + (1,)
        widths = (1,) * 4 + (self.slots,) * 3 + (1,) * 4 + (len(self.bindings[0]), 1) + (self.point_slots,) * 3 + (1, 1)
        return zip(GRID_BINDING.reads, rows, widths, strict=True)


def _columns(cx, matrix, column):
    result = cx.temp(*matrix.shape)
    cx.ops.append(('columns', result.ref(), matrix.ref(), column.ref()))
    cx.instructions['Vector'] += 1
    return result


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'columns':
            source = _conv._view(slots, left)
            column = _conv._view(slots, right)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=source,
                               data2=column.broadcast(3, source.shape[3]), op=nl.multiply, engine=nisa.vector_engine)
        elif op == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _sum_cols(cx, matrix):
    total = cx.binary('copy', matrix.cols(0))
    for column in range(1, matrix.shape[1]):
        cx.issue('add', total, total, matrix.cols(column))
    return total


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _sum_rows(cx, matrix):
    total = cx.binary('copy', matrix.rows(0, 1))
    for row in range(1, matrix.shape[0]):
        cx.issue('add', total, total, matrix.rows(row, 1))
    return total


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _support(cx, count, index, weight, mask, active, occupied=None):
    keep = _positive(cx, weight)
    cx.issue('mul', keep, keep, mask)
    clean = cx.select(keep, weight, 0.)
    cx.release(keep)
    dense = cx.temp(index.shape[0], count)
    match = cx.temp(*index.shape)
    for node in range(count):
        cx.ops.append(('match', match.ref(), index.ref(), node))
        cx.instructions['Vector'] += 1
        cx.issue('mul', match, match, clean)
        cx.issue('sum_cols', dense.cols(node), match)
    cx.release(match)
    cx.release(clean)
    if occupied is not None:
        cx.issue('mul_rows', dense, dense, occupied)
    total = _sum_cols(cx, dense)
    supported = _positive(cx, total)
    cx.issue('mul', supported, supported, active)
    inverse = emit_recip_or(cx, total, supported, 0., seed=_exact, steps=0)
    fraction = _columns(cx, dense, inverse)
    _release(cx, dense, total, inverse)
    return fraction, supported


def _update(cx, temperature, heat, capacity, divide=emit_div):
    magnitude = cx.binary('abs', heat)
    unchanged = cx.binary('le', magnitude, 0.)
    cx.release(magnitude)
    one = cx.binary('fill', capacity, 1.)
    safe = cx.select(unchanged, one, capacity)
    cx.release(one)
    change = divide(cx, heat, safe)
    result = cx.binary('add', temperature, change)
    cx.issue('copy_if', result, temperature, unchanged)
    _release(cx, unchanged, safe, change)
    return result


def _return_heat(cx, contribution, delta):
    shares = cx.binary('mul_rows', contribution, delta)
    heat = _sum_cols(cx, shares)
    cx.release(shares)
    return heat


def emit(cx, model):
    fields = cx.fields
    count = max(1, prod(model.grid_shape))
    active = _positive(cx, fields['mass'])
    positive_heat = _positive(cx, fields['specific_heat'])
    cx.issue('mul', active, active, positive_heat)
    cx.release(positive_heat)
    cx.issue('mul', active, active, fields['valid'])
    fraction, deposited = _support(cx, count, fields['node_index'], fields['weight'], fields['neighbor_valid'], active)
    capacity = cx.binary('mul', fields['mass'], fields['specific_heat'])
    masked_capacity = cx.select(deposited, capacity, 0.)
    contribution = _columns(cx, fraction, masked_capacity)
    _release(cx, masked_capacity, fraction, active)
    grid_capacity = _sum_rows(cx, contribution)
    temperature = cx.select(deposited, fields['temperature'], 0.)
    heat = _columns(cx, contribution, temperature)
    grid_heat = _sum_rows(cx, heat)
    _release(cx, deposited, temperature, heat)
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    occupied = _positive(cx, grid_capacity, NODE_TINY)
    inverse = emit_recip_or(cx, grid_capacity, occupied, 0., seed=_exact, steps=0)
    initial = cx.binary('mul', grid_heat, inverse)

    usable = _positive(cx, fields['pbd_capacity'])
    cx.issue('copy_if', usable, fields['fixed'], fields['fixed'])
    cx.issue('mul', usable, usable, fields['pbd_valid'])
    enabled = cx.binary('copy', fields['point_valid'])
    bound = cx.binary('fill', enabled, 0.)
    for column, indices in enumerate(zip(*model.bindings, strict=True)):
        valid = _conv.gather_static(cx, usable, indices)
        cx.issue('mul', enabled, enabled, valid)
        sample = _conv.gather_static(cx, fields['pbd_temperature'], indices)
        cx.issue('mul', sample, sample, fields['weights'].cols(column))
        cx.issue('add', bound, bound, sample)
        cx.release(sample)
        cx.release(valid)
    coeff, supported = _support(cx, count, fields['point_index'], fields['point_weight'],
                                fields['point_neighbor_valid'], enabled, occupied)
    _release(cx, occupied, enabled)
    samples = cx.binary('mul_rows', coeff, initial)
    local = _sum_cols(cx, samples)
    cx.release(samples)
    raw_bound = bound
    bound = cx.select(supported, raw_bound, 0.)
    cx.release(raw_bound)
    difference = cx.binary('sub', local, bound)
    cx.issue('mul_rows', difference, difference, fields['dt'])
    resistance = cx.select(supported, fields['resistance'], 1.)
    exchange = emit_div(cx, difference, resistance)
    outgoing = _columns(cx, coeff, exchange)
    grid_delta = _sum_rows(cx, outgoing)
    _release(cx, difference, resistance, coeff, outgoing)
    zero = cx.binary('fill', grid_delta, 0.)
    cx.issue('sub', grid_delta, zero, grid_delta)
    cx.release(zero)
    delta = cx.binary('mul', grid_delta, inverse)
    particle_heat = _return_heat(cx, contribution, delta)
    _release(cx, inverse, contribution)

    received = cx.binary('fill', usable, 0.)
    for column, indices in enumerate(zip(*model.bindings, strict=True)):
        share = cx.select(supported, fields['weights'].cols(column), 0.)
        cx.issue('mul', share, share, exchange)
        _conv.scatter_add_static(cx, received, indices, share)
        cx.release(share)
    reaction = cx.select(fields['fixed'], received, 0.)
    pbd_heat = cx.binary('sub', received, reaction)
    no_response = cx.temp(*supported.shape, nl.int32)
    cx.issue('lt', no_response, supported, 1.)
    return (grid_capacity, grid_heat, initial, local, bound, exchange, grid_delta, cx.binary('add', initial, delta),
            particle_heat, _update(cx, fields['temperature'], particle_heat, capacity), pbd_heat,
            _update(cx, fields['pbd_temperature'], pbd_heat, fields['pbd_capacity']), reaction, no_response)


def build(m, G=1):
    if isinstance(m, AttachmentModel):
        return build_attached(m, G)
    cx = _conv.Context(G)
    for name, size, width in m.layout():
        integer = name in MASKS or name.endswith('_index')
        cx.fields[name] = cx.temp(size, width, nl.int32 if integer else nl.float32)
    for name in MASKS:
        cx.fields[name] = cx.binary('copy', cx.fields[name])
    results = tuple(tile.slot for tile in emit(cx, m))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(GRID_BINDING.reads)
    cx.instructions['DMA'] = inputs + len(results)

    @nki.jit
    def kernel(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, pbd_capacity,
               pbd_temperature, pbd_valid, fixed, weights, point_valid, point_index, point_weight,
               point_neighbor_valid, resistance, dt):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
                                        pbd_capacity, pbd_temperature, pbd_valid, fixed, weights, point_valid,
                                        point_index, point_weight, point_neighbor_valid, resistance, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        outputs = []
        for index in results:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    dtypes = tuple(np.int32 if kind == nl.int32 else np.float32 for kind in types[:inputs])
    return _conv.Kernel(GRID_BINDING.segment, GRID_BINDING.reads, GRID_BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:inputs], dtypes)


def prepare(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape,
            pbd_capacity, pbd_temperature, pbd_valid, fixed, bindings, weights, point_valid,
            point_index, point_weight, point_neighbor_valid, resistance, dt):
    nenv, particles = mass.shape
    nodes = pbd_capacity.shape[1]
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0:
        raise ValueError('expected three nonnegative grid dimensions')
    if bindings.ndim != 2 or bindings.dtype.kind not in 'iu' or not bindings.size:
        raise ValueError('expected nonempty integer (point, binding) indices')
    model = Model(particles, weight.shape[2], tuple(map(int, grid_shape)), nodes,
                  tuple(tuple(map(int, row)) for row in bindings), point_weight.shape[2])
    if any(not 0 <= index < nodes for row in model.bindings for index in row):
        raise IndexError('binding outside PBD nodes')
    dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    inputs = locals()
    fields = {name: inputs[name] for name in GRID_BINDING.reads}
    for name, rows, width in model.layout():
        value = fields[name]
        if name == 'dt':
            continue
        slots = name.endswith(('_index', 'weight', 'neighbor_valid')) or name == 'weights'
        if value.shape != ((nenv, rows, width) if slots else (nenv, rows)):
            raise ValueError(f'inconsistent shape for {name}')
        if name.endswith('_index'):
            if value.dtype.kind not in 'iu':
                raise TypeError('expected integer grid indices')
        elif value.dtype != (np.bool_ if name in MASKS else np.float32):
            raise TypeError(f'expected float32 heat fields and boolean masks: {name}')
    for name in GRID_BINDING.writes:
        if name not in fields:
            size = max(1, prod(model.grid_shape)) if name.startswith('grid_') else len(bindings)
            if name in ('pbd_heat', 'reaction', 'particle_heat'):
                size = particles if name == 'particle_heat' else nodes
            fields[name] = np.empty((nenv, size), bool if name == 'no_response' else np.float32)
    return model, HeatData(nenv, np.float32, **fields)


def run(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape,
        pbd_capacity, pbd_temperature, pbd_valid, fixed, bindings, weights, point_valid,
        point_index, point_weight, point_neighbor_valid, resistance, dt):
    model, data = prepare(**locals())
    result = build(model).simulate(data)
    return HeatExchange(*(getattr(result, name)[:, :prod(model.grid_shape)] if name.startswith('grid_')
                          else getattr(result, name) for name in GRID_BINDING.writes))


AttachmentHeat = namedtuple('AttachmentHeat', BINDING.writes)
AttachmentData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
ATTACHED_MASKS = ('particle_valid', 'node_valid', 'segment_valid', 'fixed_temperature', 'attached')


@dataclass(frozen=True)
class AttachmentModel:
    particles: int
    nodes: int
    segments: int
    attachments: int
    materials: int
    knots: int

    def layout(self):
        particle, node = (1, self.particles), (self.nodes, 1)
        segment, attach = (self.segments, 1), (self.attachments, 1)
        table = (self.materials, self.knots)
        shapes = ((1, 1),) + (particle,) * 5 + (table, table, (self.materials, 1))
        shapes += (node,) * 5 + ((self.nodes, 3), node, segment, segment, (self.segments, 2))
        shapes += (segment,) * 5 + (attach,) * 3 + ((self.attachments, 2), attach)
        return zip(BINDING.reads, shapes, strict=True)


def _live(cx, group):
    ids = cx.fields[group + '_id']
    return cx.select(cx.fields[group + '_valid'], cx.binary('ge', ids, 0.), 0.)


def _match(cx, identity, requested, valid):
    match = cx.binary('copy', valid)
    with history._scratch(cx):
        history._identity(cx, identity, requested, match)
    return match


def _endpoints(cx, model):
    fields = cx.fields
    nodes = _live(cx, 'node')
    enabled = _live(cx, 'segment')
    routes = []
    for edge in range(model.segments):
        pair = fields['endpoint_id'].rows(edge, 1)
        live = enabled.rows(edge, 1)
        same = _match(cx, pair.cols(0), pair.cols(1), live)
        cx.issue('copy_if', live, cx.binary('fill', live, 0.), same)
        sides = []
        for side in range(2):
            matches = [_match(cx, fields['node_id'].rows(index, 1), pair.cols(side), nodes.rows(index, 1))
                       for index in range(model.nodes)]
            found = cx.binary('fill', live, 0.)
            for mask in matches:
                cx.issue('copy_if', found, mask, mask)
            cx.issue('mul', live, live, found)
            sides.append(matches)
        routes.append(sides)
    return enabled, routes


def _particle_curve(cx):
    fields = cx.fields
    knots = fields['knot_temperature']
    anchors, _ = curve._tables(cx, knots, fields['specific_heat'], knots.cols(0), fields['reference_enthalpy'])
    columns = [column for anchor in anchors for column in anchor]
    selected = curve._gather(cx, fields['material'], [*columns, fields['reference_enthalpy']])
    return [curve._Anchor(*selected[start:start + 4]) for start in range(0, len(columns), 4)], selected[-1]


def _recover(cx, anchors, reference, enthalpy, live):
    result = cx.temp(*enthalpy.shape)
    with history._scratch(cx):
        increment = cx.binary('sub', cx.select(live, enthalpy, reference), reference)
        index, target = curve._locate(cx, anchors, increment, anchors[0].cumulative)
        offset = cx.binary('sub', increment, target.cumulative)
        value = curve._invert(cx, target, curve._op(cx, 'equal_scalar', index, 0.), anchors[0].temperature,
                              anchors[0].capacity, increment, offset)
        cx.issue('copy', result, cx.select(live, value, 0.))
    return result


def _exchange(cx, model, slot, initial, particles, enabled, routes):
    fields = cx.fields
    request = fields['attachment_particle_id'].rows(slot, 1)
    sources = [_match(cx, fields['particle_id'].cols(index), request, particles.cols(index))
               for index in range(model.particles)]
    active = fields['active'].rows(slot, 1)
    source = cx.binary('fill', active, 0.)
    for index, mask in enumerate(sources):
        cx.issue('copy_if', source, initial.cols(index), mask)
        cx.issue('copy_if', active, mask, mask)
    cx.issue('mul', active, active, fields['attached'].rows(slot, 1))
    request = fields['attachment_segment_id'].rows(slot, 1)
    edges = [_match(cx, fields['segment_id'].rows(edge, 1), request, enabled.rows(edge, 1))
             for edge in range(model.segments)]
    found = cx.binary('fill', active, 0.)
    for mask in edges:
        cx.issue('copy_if', found, mask, mask)
    cx.issue('mul', active, active, found)
    point = fields['point_temperature'].rows(slot, 1)
    shares = []
    for side in range(2):
        weight = cx.select(active, fields['weights'].rows(slot, 1).cols(side), 0.)
        value = cx.binary('fill', point, 0.)
        for node in range(model.nodes):
            hit = cx.binary('fill', point, 0.)
            for edge, mask in enumerate(edges):
                cx.issue('copy_if', hit, routes[edge][side][node], mask)
            cx.issue('copy_if', value, fields['node_temperature'].rows(node, 1), hit)
            shares.append((node, hit, weight))
        cx.issue('add', point, point, cx.binary('mul', weight, value))
    rate = cx.select(active, fields['conductance'].rows(slot, 1), 0.)
    heat = fields['exchange'].rows(slot, 1)
    transfer = cx.binary('mul', cx.binary('mul', fields['timestep'], rate), cx.binary('sub', source, point))
    cx.issue('copy_if', heat, transfer, active)
    for index, mask in enumerate(sources):
        total = fields['particle_heat'].cols(index)
        cx.issue('sub', total, total, cx.select(mask, heat, 0.))
    for node, hit, weight in shares:
        total = fields['node_heat'].rows(node, 1)
        cx.issue('add', total, total, cx.select(hit, cx.binary('mul', weight, heat), 0.))


def _project_edge(cx, edge, enabled, sides, inv_dt2):
    """Gather a virtual two-node chain, then scatter before the next edge reads it."""
    fields = cx.fields
    local = {name: fields[name].rows(edge, 1) for name in ('original_length', 'reference_temperature', 'expansion',
                                                           'compliance', 'effective_length', 'multiplier')}
    local.update(permanent_length=fields['rest_length'].rows(edge, 1), rest_length=cx.temp(1, 1),
                 constraint_valid=enabled.rows(edge, 1), valid=cx.temp(2, 1))
    cx.issue('fill', local['valid'], local['valid'], 1.)
    for name in ('position', 'reaction', 'inv_mass', 'node_temperature'):
        source = fields[name]
        pair = cx.temp(2, source.shape[1])
        cx.issue('fill', pair, pair, 0.)
        for side, masks in enumerate(sides):
            for node, mask in enumerate(masks):
                for axis in range(source.shape[1]):
                    cx.issue('copy_if', pair.rows(side, 1).cols(axis), source.rows(node, 1).cols(axis), mask)
        local[name] = pair
    local['temperature'] = local['node_temperature']
    mass = local['inv_mass']
    cx.fields = local
    active, alpha, inverse = strain._targets(cx, ((0, 1),), mass, inv_dt2)
    strain._project(cx, 0, (0, 1), mass, _positive(cx, mass), active, alpha, inverse, inv_dt2)
    cx.fields = fields
    for name in ('position', 'reaction'):
        for side, masks in enumerate(sides):
            for node, mask in enumerate(masks):
                for axis in range(3):
                    target = fields[name].rows(node, 1).cols(axis)
                    cx.issue('copy_if', target, local[name].rows(side, 1).cols(axis), mask)


def _compensate(cx, fixed, heat):
    return cx.select(fixed, cx.binary('sub', cx.binary('fill', heat, 0.), heat), 0.)


def emit_attached(cx, model):
    """Accumulate from frozen temperatures, commit both ledgers, then sweep in slot order."""
    fields = cx.fields
    for name in ATTACHED_MASKS:
        fields[name] = cx.binary('copy', fields[name])
    for name, like in (('active', 'attached'), ('point_temperature', 'conductance'), ('exchange', 'conductance'),
                       ('particle_heat', 'mass'), ('node_heat', 'capacity'), ('reaction', 'position'),
                       ('multiplier', 'rest_length')):
        fields[name] = cx.binary('fill', fields[like], 0.)
    particles = cx.binary('mul', _live(cx, 'particle'), _positive(cx, fields['mass']))
    enabled, routes = _endpoints(cx, model)
    anchors, reference = _particle_curve(cx)
    initial = _recover(cx, anchors, reference, fields['specific_enthalpy'], particles)
    for slot in range(model.attachments):
        with history._scratch(cx):
            _exchange(cx, model, slot, initial, particles, enabled, routes)
    fields['specific_enthalpy'] = _update(cx, fields['specific_enthalpy'], fields['particle_heat'], fields['mass'],
                                          curve._divide)
    fields['particle_temperature'] = _recover(cx, anchors, reference, fields['specific_enthalpy'], particles)
    heat = fields['node_heat']
    fixed = fields['fixed_temperature']
    fields['compensation'] = _compensate(cx, fixed, heat)
    fields['external_heat'] = _sum_rows(cx, fields['compensation'])
    net = cx.binary('add', heat, fields['compensation'])
    fields['node_temperature'] = _update(cx, fields['node_temperature'], net, fields['capacity'], curve._divide)
    fields['effective_length'] = cx.binary('copy', fields['rest_length'])
    inv_dt2 = strain._inverse(cx, cx.binary('mul', fields['timestep'], fields['timestep']))
    for edge, sides in enumerate(routes):
        with history._scratch(cx):
            _project_edge(cx, edge, enabled, sides, inv_dt2)
    active = cx.temp(model.attachments, 1, nl.int32)
    cx.issue('copy', active, fields['active'])
    fields['active'] = active


def _execute_attached(slots, ops):
    for instruction in ops:
        if instruction[0] == 'xor':
            history._execute(slots, (instruction,))
        else:
            curve._execute(slots, (instruction,))


def build_attached(model, G=1):
    cx = _conv.Context(G)
    for name, shape in model.layout():
        integer = name in ATTACHED_MASKS or name.endswith('_id') or name == 'material'
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit_attached(cx, model)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(dt, pid, pvalid, mass, enthalpy, material, knots, capacity_curve, reference, nid, nvalid,
               temperature, capacity, fixed, position, inv_mass, sid, svalid, endpoints, original, rest,
               reference_temp, expansion, compliance, attached, source, segment, weights, conductance):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (dt, pid, pvalid, mass, enthalpy, material, knots, capacity_curve, reference, nid, nvalid,
                  temperature, capacity, fixed, position, inv_mass, sid, svalid, endpoints, original, rest,
                  reference_temp, expansion, compliance, attached, source, segment, weights, conductance)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute_attached(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    dtypes = tuple(np.int32 if kind == nl.int32 else np.float32 for kind in types[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G,
                        cx.instructions, cx.peak, kernel, shapes[:count], dtypes)


def prepare_attached(*args, **kwargs):
    fields = dict(zip(BINDING.reads[:len(args)], args, strict=True))
    if fields.keys() & kwargs.keys():
        raise TypeError('duplicate attachment input')
    fields.update(kwargs)
    if fields.keys() != set(BINDING.reads):
        raise TypeError('expected attachment binding inputs')
    count, particles = fields['mass'].shape
    model = AttachmentModel(particles, fields['node_id'].shape[1], fields['segment_id'].shape[1],
                            fields['attached'].shape[1], *fields['knot_temperature'].shape)
    dt = np.asarray(fields['timestep'], np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0 or model.knots < 2:
        raise ValueError('expected positive finite timestep and at least two knots')
    fields['timestep'] = np.broadcast_to(dt, (count,))
    for name in ('knot_temperature', 'specific_heat', 'reference_enthalpy'):
        fields[name] = np.broadcast_to(fields[name], (count, *fields[name].shape))
    for name, shape in model.layout():
        value = fields[name]
        matrix = name in ('position', 'endpoint_id', 'weights', 'knot_temperature', 'specific_heat')
        tail = shape if matrix else (prod(shape),)
        if value.shape != ((count,) if name == 'timestep' else (count, *tail)):
            raise ValueError(f'inconsistent shape for {name}')
        if name.endswith('_id') or name == 'material':
            if value.dtype.kind not in 'iu' or not np.array_equal(value, value.astype(np.int32)):
                raise ValueError(f'expected int32 representable {name}')
        elif value.dtype != (np.bool_ if name in ATTACHED_MASKS else np.float32):
            raise TypeError(f'unexpected dtype for {name}')
    for group in ('particle', 'node', 'segment'):
        ids = fields[group + '_id']
        valid = fields[group + '_valid'] & (ids >= 0)
        if group == 'particle':
            valid &= fields['mass'] > 0
            materials = fields['material'][valid]
            if (materials < 0).any() or (materials >= model.materials).any():
                raise ValueError('invalid material')
        elif group == 'node':
            capacity = fields['capacity'][valid & ~fields['fixed_temperature']]
            if not np.isfinite(capacity).all() or (capacity <= 0).any():
                raise ValueError('invalid thermal capacity')
        for row, mask in zip(ids, valid, strict=True):
            live = row[mask]
            if len(np.unique(live)) != len(live):
                raise ValueError('duplicate live identity')
    for name, like in (('active', 'attached'), ('point_temperature', 'conductance'), ('exchange', 'conductance'),
                       ('particle_heat', 'mass'), ('particle_temperature', 'mass'), ('node_heat', 'capacity'),
                       ('compensation', 'capacity'), ('external_heat', 'timestep'), ('effective_length', 'rest_length'),
                       ('multiplier', 'rest_length'), ('reaction', 'position')):
        fields[name] = np.empty_like(fields[like])
    return model, AttachmentData(count, np.float32, **fields)


def run_attached(*args, **kwargs):
    model, data = prepare_attached(*args, **kwargs)
    result = build(model).simulate(data)
    return AttachmentHeat(*(getattr(result, name) for name in BINDING.writes))
