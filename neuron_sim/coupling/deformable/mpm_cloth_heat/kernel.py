"""Ordered grid transfer and simultaneous particle/triangle enthalpy exchange."""

from collections import namedtuple
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from math import isfinite, prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import kernel as curves
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.deformable.mpm_cloth_heat.static import BINDING
from neuron_sim.types import Binding, make_data_class

GRID_BINDING = Binding('mpm_cloth_heat', (
    'position', 'mass', 'specific_heat', 'temperature', 'valid', 'cloth_position', 'cloth_capacity',
    'cloth_temperature', 'face_active', 'conductance', 'dt'), (
    'grid_capacity', 'grid_heat', 'grid_temperature', 'sample_position', 'sample_area',
    'sample_grid_temperature', 'sample_cloth_temperature', 'sample_heat', 'grid_heat_change',
    'node_heat', 'grid_temperature_new', 'cloth_temperature', 'particle_temperature'))
ClothHeat = namedtuple('ClothHeat', GRID_BINDING.writes)
HeatData = make_data_class(dict.fromkeys(GRID_BINDING.reads + GRID_BINDING.writes))


@dataclass(frozen=True)
class Model:
    nparticle: int
    nvertex: int
    origin: tuple
    spacing: tuple | float
    grid_shape: tuple
    face: np.ndarray
    barycentric: np.ndarray | None = None

    def sizes(self):
        return dict(particle=self.nparticle, node=self.nvertex, sample=len(self.face),
                    grid=prod(map(int, self.grid_shape)))


@contextmanager
def _scratch(cx):
    live = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - cx.free - live:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _reduce(cx, source, op='sum'):
    result = cx.temp(1, 1)
    cx.ops.append((op, result.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _positive(cx, value, floor=0.):
    return cx.binary('greater', value, cx.binary('fill', value, floor))


def _inverse(cx, value, floor=0.):
    return emit_recip_or(cx, value, _positive(cx, value, floor), 0.)


def _distance(cx, nodes, coord):
    distance = cx.temp(*nodes.shape)
    cx.ops.append(('distance', distance.ref(), nodes.ref(), coord.ref()))
    cx.instructions['Vector'] += 1
    return distance


def _basis(cx, coordinates, offset, spacing, mask, target):
    op = cx.binary
    cx.issue('fill', target, target, 1.)
    for axis in range(3):
        with _scratch(cx):
            coord = op('scale', offset.cols(axis), float(1 / spacing[axis]))
            nodes = coordinates.cols(axis)
            distance = _distance(cx, nodes, coord)
            center = op('offset', op('scale', op('mul', distance), -1.), .75)
            shift = op('sub', op('le', distance, -.5), op('greater', distance, op('fill', distance, .5)))
            local = _distance(cx, op('add', nodes, shift), coord)
            tail = op('offset', op('mul', local, shift), .5)
            outer = op('scale', op('mul', tail), .5)
            outer = cx.select(_positive(cx, tail), outer, 0.)
            weight = cx.select(op('abs', shift), outer, center)
            cx.issue('mul', target, target, weight)
    cx.issue('mul_rows' if mask.shape != target.shape else 'mul', target, target, mask)
    total = _reduce(cx, target)
    cx.issue('mul_rows', target, target, _inverse(cx, total))
    return _positive(cx, total)


def _relative(cx, position, origin):
    offset = cx.temp(1, 3)
    for axis, start in enumerate(origin):
        cx.issue('offset', offset.cols(axis), position.cols(axis), -float(start))
    return offset


def _sample(cx, index, vertices, coefficients, origin):
    fields, op = cx.fields, cx.binary
    points = [fields['cloth_position'].rows(vertex, 1) for vertex in vertices]
    normal = emit_cross(cx, op('sub', points[1], points[0]), op('sub', points[2], points[0]))
    square = emit_dot3(cx, normal, normal)
    enabled = op('mul', _positive(cx, square), fields['face_active'].rows(index, 1))
    offset = cx.temp(1, 3)
    cx.issue('fill', offset, offset, 0.)
    for vertex, point, coeff in zip(vertices, points, coefficients, strict=True):
        if coeff > 0:
            capacity = fields['cloth_capacity'].rows(vertex, 1)
            cx.issue('mul', enabled, enabled, _positive(cx, capacity))
        cx.issue('add', offset, offset, op('scale', _relative(cx, point, origin), coeff))
    for axis, start in enumerate(origin):
        cx.issue('offset', fields['sample_position'].rows(index, 1).cols(axis), offset.cols(axis), float(start))
    length = op('mul', square, emit_rsqrt(cx, cx.select(enabled, square, 1.)))
    area = fields['sample_area'].rows(index, 1)
    cx.issue('scale', area, cx.select(enabled, length, 0.), .5)
    return offset, area


def _exchange(cx, index, vertices, coefficients, basis, supported, inverse, cloth_inverse):
    fields, op = cx.fields, cx.binary
    change = fields['grid_heat_change']
    grid_temp = op('add', fields['grid_temperature'], op('mul', change, inverse))
    grid = fields['sample_grid_temperature'].rows(index, 1)
    cx.issue('copy', grid, _reduce(cx, op('mul', grid_temp, basis)))
    response = op('mul', basis, inverse)
    budget = _reduce(cx, op('mul', response, basis))
    peak = _reduce(cx, response, 'max')
    cloth = fields['sample_cloth_temperature'].rows(index, 1)
    cx.issue('fill', cloth, cloth, 0.)
    for vertex, coeff in zip(vertices, coefficients, strict=True):
        inv = cloth_inverse.rows(vertex, 1)
        delta = op('mul', fields['node_heat'].rows(vertex, 1), inv)
        current = op('add', fields['cloth_temperature'].rows(vertex, 1), delta)
        cx.issue('add', cloth, cloth, op('scale', current, coeff))
        local = op('scale', inv, coeff)
        cx.issue('add', budget, budget, op('scale', local, coeff))
        peak = cx.select(op('greater', local, peak), local, peak)
    cx.issue('mul', cloth, cloth, supported)
    limit = emit_recip_or(cx, cx.select(op('greater', peak, budget), peak, budget), supported, 0.)
    rate = op('mul', fields['conductance'].rows(index, 1), fields['dt'])
    amount = op('mul', rate, fields['sample_area'].rows(index, 1))
    flow = fields['sample_heat'].rows(index, 1)
    cx.issue('mul', flow, op('sub', grid, cloth), cx.select(op('greater', amount, limit), limit, amount))
    cx.issue('sub', change, change, op('mul_rows', basis, flow))
    for vertex, coeff in zip(vertices, coefficients, strict=True):
        node = fields['node_heat'].rows(vertex, 1)
        cx.issue('add', node, node, op('scale', flow, coeff))


def _update(cx, dst, source, increment):
    changed = _positive(cx, cx.binary('abs', increment))
    result = cx.binary('add', source, increment)
    cx.issue('copy', dst, cx.select(changed, result, source))


def emit(cx, model, coordinates, bary):
    fields, op = cx.fields, cx.binary
    spacing = np.broadcast_to(np.asarray(model.spacing, np.float32), (3,))
    nodes = model.sizes()['grid']
    if not nodes:
        for index, triangle in enumerate(model.face):
            with _scratch(cx):
                _sample(cx, index, tuple(map(int, triangle)), tuple(map(float, bary[index])), model.origin)
        for name in ('node_heat', 'sample_grid_temperature', 'sample_cloth_temperature', 'sample_heat'):
            cx.issue('fill', fields[name], fields[name], 0.)
        cx.issue('copy', fields['particle_temperature'], fields['temperature'])
        return
    capacity, heat = fields['grid_capacity'], fields['grid_heat']
    for name in ('grid_capacity', 'grid_heat', 'grid_heat_change', 'node_heat'):
        cx.issue('fill', fields[name], fields[name], 0.)
    fractions = []
    for particle in range(model.nparticle):
        fraction = cx.temp(nodes, 1)
        fractions.append(fraction)
        with _scratch(cx):
            mass = fields['mass'].rows(particle, 1)
            specific = fields['specific_heat'].rows(particle, 1)
            live = op('mul', fields['valid'].rows(particle, 1), op('mul', _positive(cx, mass), _positive(cx, specific)))
            offset = _relative(cx, fields['position'].rows(particle, 1), model.origin)
            _basis(cx, coordinates, offset, spacing, live, fraction)
            deposit = op('mul_rows', fraction, cx.select(live, op('mul', mass, specific), 0.))
            cx.issue('add', capacity, capacity, deposit)
            temp = cx.select(live, fields['temperature'].rows(particle, 1), 0.)
            cx.issue('add', heat, heat, op('mul_rows', deposit, temp))
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    inverse = _inverse(cx, capacity, NODE_TINY)
    cloth_inverse = _inverse(cx, fields['cloth_capacity'])
    cx.issue('mul', fields['grid_temperature'], heat, inverse)
    occupied = _positive(cx, capacity, NODE_TINY)
    for index, triangle in enumerate(model.face):
        with _scratch(cx):
            vertices = tuple(map(int, triangle))
            coefficients = tuple(map(float, bary[index]))
            offset, area = _sample(cx, index, vertices, coefficients, model.origin)
            basis = cx.temp(nodes, 1)
            supported = _basis(cx, coordinates, offset, spacing, occupied, basis)
            enabled = _positive(cx, area)
            cx.issue('mul_rows', basis, basis, enabled)
            cx.issue('mul', supported, supported, enabled)
            _exchange(cx, index, vertices, coefficients, basis, supported, inverse, cloth_inverse)
    delta = op('mul', fields['grid_heat_change'], inverse)
    cx.issue('add', fields['grid_temperature_new'], fields['grid_temperature'], delta)
    for particle, fraction in enumerate(fractions):
        with _scratch(cx):
            increment = _reduce(cx, op('mul', fraction, delta))
            _update(cx, fields['particle_temperature'].rows(particle, 1), fields['temperature'].rows(particle, 1),
                    increment)
    cloth = fields['cloth_temperature']
    _update(cx, cloth, cloth, op('mul', fields['node_heat'], cloth_inverse))


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'distance':
            nodes = _conv._view(slots, left)
            coord = _conv._view(slots, right).broadcast(2, nodes.shape[2])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=nodes, data2=coord, op=nl.subtract,
                               engine=nisa.vector_engine)
        elif op in ('sum', 'max'):
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left), axis=(2, 3),
                               op=nl.add if op == 'sum' else nl.max, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _shape(name, sizes):
    group = name.split('_')[0]
    if name == 'dt':
        return (1,)
    if group == 'cloth':
        group = 'node'
    elif name in ('face_active', 'conductance'):
        group = 'sample'
    elif group not in sizes:
        group = 'particle'
    return (sizes[group], 3) if name.endswith('position') else (sizes[group],)


def build(m, G=1):
    if isinstance(m, EnthalpyModel):
        return _build_enthalpy(m, G)
    sizes = m.sizes()
    shape = np.asarray(m.grid_shape)
    origin = np.asarray(m.origin, np.float32)
    spacing = np.asarray(m.spacing, np.float32)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0 or sizes['grid'] > np.iinfo('i').max:
        raise ValueError('expected three nonnegative grid sizes within int32 indexing')
    if (origin.shape != (3,) or not np.isfinite(origin).all() or spacing.shape not in ((), (3,))
            or not np.isfinite(spacing).all() or (spacing <= 0).any()):
        raise ValueError('expected finite xyz origin and positive scalar or xyz spacing')
    face = np.asarray(m.face)
    if (face.shape != (len(face), 3) or face.dtype.kind not in 'iu'
            or any(not 0 <= vertex < m.nvertex for vertex in face.flat)):
        raise ValueError('invalid triangles')
    bary = np.broadcast_to(np.asarray(1 / 3 if m.barycentric is None else m.barycentric, np.float32), face.shape)
    if any(not isfinite(value) or value < 0 for value in bary.flat) or any(
            abs(sum(row) - 1) > 16 * np.finfo('f').eps for row in bary):
        raise ValueError('invalid barycentric coordinates')
    cx = _conv.Context(G)
    for name in dict.fromkeys(GRID_BINDING.reads + GRID_BINDING.writes):
        rows, *width = _shape(name, sizes)
        cx.fields[name] = cx.temp(max(1, rows), width[0] if width else 1)
    coordinates = cx.temp(sizes['grid'], 3) if sizes['grid'] else None
    coord_slot = coordinates.slot if coordinates else None
    constants = None
    if coordinates:
        indices = np.asarray(list(product(*map(range, shape))), np.float32)
        constants = np.broadcast_to(indices, cx.shapes[coord_slot]).copy()
    reads = tuple(name for name in GRID_BINDING.reads if _shape(name, sizes)[0])
    inputs = tuple(cx.fields[name].slot for name in reads)
    for name in GRID_BINDING.reads:
        if name not in reads:
            cx.issue('fill', cx.fields[name], cx.fields[name], 0.)
    emit(cx, m, coordinates, bary)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    writes = tuple(name for name in GRID_BINDING.writes if _shape(name, sizes)[0])
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] = len(inputs) + len(outputs) + int(coordinates is not None)

    @nki.jit
    def kernel(position, mass=None, specific_heat=None, temperature=None, valid=None, cloth_position=None,
               cloth_capacity=None, cloth_temperature=None, face_active=None, conductance=None, dt=None):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (position, mass, specific_heat, temperature, valid, cloth_position, cloth_capacity, cloth_temperature,
                face_active, conductance, dt)
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        if coord_slot is not None:
            nisa.dma_copy(dst=slots[coord_slot], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(GRID_BINDING.segment, GRID_BINDING.reads, GRID_BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, tuple(shapes[slot] for slot in inputs), input_names=reads, output_names=writes)


def prepare(position, mass, specific_heat, temperature, valid, origin, spacing, grid_shape,
            cloth_position, cloth_capacity, cloth_temperature, face, face_active, conductance, dt, *, barycentric=None):
    nenv, count = mass.shape
    model = Model(count, cloth_capacity.shape[1], origin, spacing, grid_shape, np.asarray(face), barycentric)
    samples = (nenv, len(face))
    inputs = (position, mass, specific_heat, temperature, valid, cloth_position, cloth_capacity, cloth_temperature,
              np.broadcast_to(face_active, samples), np.broadcast_to(np.asarray(conductance, 'f'), samples),
              np.broadcast_to(np.asarray(dt, 'f'), (nenv,))[:, None])
    fields = dict(zip(GRID_BINDING.reads, inputs, strict=True))
    sizes = model.sizes()
    for name, value in fields.items():
        dtype = np.bool_ if name in ('valid', 'face_active') else np.float32
        if value.dtype != dtype or value.shape != (nenv, *_shape(name, sizes)):
            raise ValueError(f'invalid {name} shape or dtype')
        if name in ('dt', 'conductance') and (not np.isfinite(value).all() or (value < 0).any()):
            raise ValueError(f'expected finite nonnegative {name}')
    for name in GRID_BINDING.writes:
        if name not in fields:
            fields[name] = np.empty((nenv, *_shape(name, sizes)), np.float32)
    return model, HeatData(nenv, np.float32, **fields)


def run(*args, **kwargs):
    if 'knot_temperature' in kwargs:
        model, data = prepare_enthalpy(*args, **kwargs)
        result = build(model).simulate(data)
        return EnthalpyExchange(*(getattr(result, name) for name in BINDING.writes))
    model, data = prepare(*args, **kwargs)
    result = build(model).simulate(data)
    return ClothHeat(*(getattr(result, name) for name in GRID_BINDING.writes))


EnthalpyExchange = namedtuple('EnthalpyExchange', BINDING.writes)
ExchangeData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_MASKS = ('valid', 'particle_fixed', 'cloth_fixed', 'face_active')
_INTEGERS = ('material', 'face', *_MASKS)


@dataclass(frozen=True)
class EnthalpyModel:
    nparticle: int
    nvertex: int
    nface: int
    knot_temperature: np.ndarray
    specific_heat: np.ndarray
    reference_temperature: np.ndarray
    reference_enthalpy: np.ndarray

    def __post_init__(self):
        if min(self.nparticle, self.nvertex, self.nface) < 1:
            raise ValueError('expected positive particle, node and face counts')
        knots = self.knot_temperature
        tables = knots, self.specific_heat, self.reference_temperature, self.reference_enthalpy
        if any(value.dtype != np.float32 for value in tables):
            raise TypeError('expected float32 material tables')
        if (knots.ndim != 2 or not len(knots) or knots.shape[1] < 2 or self.specific_heat.shape != knots.shape
                or any(value.shape != (len(knots),) for value in tables[2:])):
            raise ValueError('expected matching material curves and reference states')
        if (not all(np.isfinite(value).all() for value in tables) or np.any(knots[:, 1:] <= knots[:, :-1])
                or np.any(self.specific_heat <= 0)):
            raise ValueError('expected finite tables, increasing knots and positive specific heat')

    def tails(self):
        particles, nodes, faces = self.nparticle, self.nvertex, self.nface
        inputs = [(particles, 3)] + [(particles, 1)] * 5 + [(nodes, 3)] + [(nodes, 1)] * 3
        inputs += [(faces, 3)] + [(faces, 1)] * 3 + [(1, 1)]
        outputs = [(particles, 1), (faces, 3), (faces, 1), (faces, 1)] + [(particles, faces)] * 2
        outputs += [(particles, 1), (nodes, 1)] * 2 + [(particles, 1), (particles, 1), (nodes, 1)]
        return dict(zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True))


def _transpose(cx, source):
    result = cx.temp(*reversed(source.shape), dtype=cx.dtypes[source.slot])
    cx.ops.append(('transpose', result.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _material_recovery(cx, table, live):
    op = cx.binary
    count = (table.shape[1] - 2) // 2
    knots, capacity = table.cols(0, count), table.cols(count, count)
    ref_temp, ref_h = table.cols(2 * count), table.cols(2 * count + 1)
    curve, _ = curves._tables(cx, knots, capacity, ref_temp, ref_h)
    material = _transpose(cx, cx.fields['material'])
    temp, base, *values = curves._gather(cx, material, [ref_temp, ref_h, *(item for knot in curve for item in knot)])
    anchors = [curves._Anchor(*values[start:start + 4]) for start in range(0, len(values), 4)]
    source, first = curves._locate(cx, anchors, temp)
    partial, local = curves._integrate(cx, first, temp)

    def recover(enthalpy):
        delta = _transpose(cx, cx.select(live, enthalpy, 0.))
        increment = op('sub', delta, base)
        relative = op('add', partial, increment)
        index, target = curves._locate(cx, anchors, relative, first.cumulative)
        offset = op('sub', relative, op('sub', target.cumulative, first.cumulative))
        same = curves._op(cx, 'equal', source, index)
        final = curves._invert(cx, target, same, temp, local, increment, offset)
        committed = cx.select(curves._op(cx, 'equal_scalar', increment, 0.), temp, final)
        return cx.select(live, _transpose(cx, committed), 0.)

    return recover


def _length(cx, vector):
    square = emit_dot3(cx, vector, vector)
    safe = cx.select(_positive(cx, square), square, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    return cx.binary('mul', square, inverse)


def _face_heat(cx, index, node_ids, live, position):
    fields, op = cx.fields, cx.binary

    def sample(name):
        return fields[name].rows(index, 1)

    enabled = sample('face_active')
    masks, vertices, temperatures = [], [], []
    for corner in range(3):
        match = curves._op(cx, 'node_match', node_ids, sample('face').cols(corner))
        mask = op('mul_rows', match, sample('face_active'))
        masks.append(mask)
        point = cx.temp(1, 3)
        for axis in range(3):
            selected = cx.select(mask, fields['cloth_position'].cols(axis), 0.)
            cx.issue('copy', point.cols(axis), _reduce(cx, selected))
        vertices.append(point)
        temperatures.append(_reduce(cx, cx.select(mask, fields['cloth_temperature'], 0.)))
        capacity = _reduce(cx, cx.select(mask, fields['cloth_capacity'], 0.))
        enabled = op('mul', enabled, _positive(cx, capacity))
    first, second, third = vertices
    normal = emit_cross(cx, op('sub', second, first), op('sub', third, first))
    area = sample('sample_area')
    cx.issue('scale', area, _length(cx, normal), .5)
    enabled = op('mul', enabled, _positive(cx, area))
    for name, parts in (('sample_position', vertices), ('sample_temperature', temperatures)):
        total = op('add', op('add', parts[0], parts[1]), parts[2])
        cx.issue('scale', sample(name), total, 1 / 3)
    distance = _length(cx, _distance(cx, position, sample('sample_position')))
    margin = op('neg', _distance(cx, distance, sample('radius')))
    supported = op('mul', op('mul_rows', live, enabled), _positive(cx, margin))
    raw = cx.select(supported, margin, 0.)
    total = _reduce(cx, raw)
    inverse = emit_recip_or(cx, total, _positive(cx, total), 0.,
                            seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    weight, pair = fields['weight'].cols(index), fields['pair_heat'].cols(index)
    cx.issue('mul_rows', weight, raw, inverse)
    amount = op('mul', op('mul', fields['dt'], sample('conductance')), area)
    difference = _distance(cx, fields['initial_temperature'], sample('sample_temperature'))
    cx.issue('mul', pair, op('mul_rows', weight, amount), difference)
    share = op('scale', _reduce(cx, pair), 1 / 3)
    for mask in masks:
        cx.issue('add', fields['node_heat'], fields['node_heat'], op('mul_rows', mask, share))


def emit_enthalpy(cx, table, node_ids):
    fields, op = cx.fields, cx.binary
    live = cx.select(fields['valid'], _positive(cx, fields['mass']), 0.)
    fields['face_active'] = op('copy', fields['face_active'])
    recover = _material_recovery(cx, table, live)
    fields['initial_temperature'] = recover(fields['specific_enthalpy'])
    position = cx.temp(*fields['position'].shape)
    for axis in range(3):
        cx.issue('copy', position.cols(axis), cx.select(live, fields['position'].cols(axis), 0.))
    fields['node_heat'] = op('fill', fields['cloth_capacity'], 0.)
    for index in range(fields['face'].shape[0]):
        with _scratch(cx):
            _face_heat(cx, index, node_ids, live, position)
    outgoing = cx.temp(*live.shape)
    cx.issue('sum_cols', outgoing, fields['pair_heat'])
    fields['particle_heat'] = op('neg', outgoing)
    for side, name, capacity, heat in (
            ('particle', 'specific_enthalpy', 'mass', 'particle_heat'),
            ('cloth', 'cloth_temperature', 'cloth_capacity', 'node_heat')):
        fixed, received = fields[side + '_fixed'], fields[heat]
        fields[side + '_fixed_heat'] = cx.select(fixed, op('neg', received), 0.)
        changing = cx.select(fixed, op('fill', received, 0.), _positive(cx, op('abs', received)))
        increment = curves._divide(cx, received, cx.select(changing, fields[capacity], 1.))
        fields[name] = cx.select(changing, op('add', fields[name], increment), fields[name])
    fields['particle_temperature'] = recover(fields['specific_enthalpy'])


def _execute_enthalpy(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'node_match':
            ids = _conv._view(slots, left)
            node = _conv._view(slots, right).broadcast(2, ids.shape[2])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=ids, data2=node, op=nl.equal,
                               engine=nisa.vector_engine)
        elif op == 'transpose':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left).permute((0, 1, 3, 2)),
                             engine=nisa.vector_engine)
        elif op in ('distance', 'sum'):
            execute_ops(slots, (instruction,))
        else:
            curves._execute(slots, (instruction,))


def _build_enthalpy(model, G):
    cx = _conv.Context(G)
    tails = model.tails()
    for name in (*BINDING.reads, *BINDING.writes[1:6]):
        cx.fields[name] = cx.temp(*tails[name], dtype=nl.int32 if name in _INTEGERS else nl.float32)
    table = np.column_stack((model.knot_temperature, model.specific_heat,
                             model.reference_temperature, model.reference_enthalpy))
    material_table = cx.temp(*table.shape)
    nodes = cx.temp(model.nvertex, 1, nl.int32)
    constants = (np.broadcast_to(table, cx.shapes[material_table.slot]).copy(),
                 np.broadcast_to(np.arange(model.nvertex, dtype='i')[:, None], cx.shapes[nodes.slot]).copy())
    constant_slots = material_table.slot, nodes.slot
    emit_enthalpy(cx, material_table, nodes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(constants) + len(outputs)

    @nki.jit
    def kernel(position, mass, specific_enthalpy, material, valid, particle_fixed, cloth_position, cloth_capacity,
               cloth_temperature, cloth_fixed, face, face_active, radius, conductance, dt):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, mass, specific_enthalpy, material, valid, particle_fixed, cloth_position, cloth_capacity,
                  cloth_temperature, cloth_fixed, face, face_active, radius, conductance, dt)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        for index, slot in enumerate(constant_slots):
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(constants[index]))
        _execute_enthalpy(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in _INTEGERS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], dtypes)


def prepare_enthalpy(position, mass, specific_enthalpy, material, valid, particle_fixed, cloth_position,
                     cloth_capacity, cloth_temperature, cloth_fixed, face, face_active, radius, conductance, dt,
                     *, knot_temperature, specific_heat, reference_temperature, reference_enthalpy):
    nenv, particles = mass.shape
    face = np.asarray(face)
    samples = nenv, face.shape[-2]
    model = EnthalpyModel(particles, cloth_capacity.shape[1], samples[1], knot_temperature, specific_heat,
                          reference_temperature, reference_enthalpy)
    inputs = (position, mass, specific_enthalpy, material, valid, particle_fixed, cloth_position, cloth_capacity,
              cloth_temperature, cloth_fixed, np.broadcast_to(face, (*samples, 3)),
              np.broadcast_to(face_active, samples),
              np.broadcast_to(np.asarray(radius, 'f'), samples), np.broadcast_to(np.asarray(conductance, 'f'), samples),
              np.broadcast_to(np.asarray(dt, 'f'), (nenv,)))
    fields = dict(zip(BINDING.reads, inputs, strict=True))
    for name, tail in model.tails().items():
        matrix = name.endswith('position') or name in ('face', 'weight', 'pair_heat')
        shape = (nenv, *tail) if matrix else (nenv, tail[0])
        if name == 'dt':
            shape = (nenv,)
        if name not in fields:
            fields[name] = np.empty(shape, np.float32)
        value = fields[name]
        if value.shape != shape:
            raise ValueError(f'invalid {name} shape')
        if name in ('material', 'face'):
            if value.dtype.kind not in 'iu':
                raise TypeError(f'expected integer {name}')
        else:
            if value.dtype != (np.bool_ if name in _MASKS else np.float32):
                raise TypeError(f'invalid {name} dtype')
    ids = material[valid & (mass > 0)]
    nodes = fields['face'][fields['face_active']]
    if np.any(ids < 0) or np.any(ids >= len(knot_temperature)) or np.any(nodes < 0) or np.any(nodes >= model.nvertex):
        raise ValueError('invalid live material or active triangle index')
    for name in ('radius', 'conductance', 'dt'):
        if not np.isfinite(fields[name]).all() or np.any(fields[name] < 0):
            raise ValueError(f'expected finite nonnegative {name}')
    if np.any(fields['radius'] == 0):
        raise ValueError('expected positive radius')
    return model, ExchangeData(nenv, np.float32, **fields)
