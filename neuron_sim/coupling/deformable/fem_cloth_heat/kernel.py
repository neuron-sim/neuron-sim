"""NKI heat exchange on statically paired, dynamically deforming surfaces."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _products, _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.deformable.fem_cloth_heat.static import BINDING
from neuron_sim.types import Binding


class HeatSide(NamedTuple):
    area: np.ndarray
    point_temperature: np.ndarray
    point_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray


class FixedHeatSide(NamedTuple):
    area: np.ndarray
    point_temperature: np.ndarray
    point_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray
    fixed_heat: np.ndarray


class FemClothHeat(NamedTuple):
    fem: HeatSide | FixedHeatSide
    cloth: HeatSide | FixedHeatSide
    valid: np.ndarray
    area: np.ndarray
    power: np.ndarray


LEGACY_BINDING = Binding('fem_cloth_heat', (
    'fem_position', 'fem_temperature', 'fem_weights', 'fem_capacity', 'fem_fraction',
    'cloth_position', 'cloth_temperature', 'cloth_weights', 'cloth_capacity', 'cloth_fraction',
    'conductance', 'dt', 'joined', 'active'),
    tuple(f'{side}_{field}' for side in ('fem', 'cloth') for field in HeatSide._fields) + ('valid', 'area', 'power'))


def _bound(cx, valid, weights):
    total = cx.binary('copy', weights.cols(0))
    for col in range(1, weights.shape[1]):
        cx.issue('add', total, total, weights.cols(col))
    cx.issue('offset', total, total, -1.)
    cx.issue('abs', total, total)
    cx.issue('le', total, total, weights.shape[1] * 2.**-23)
    cx.issue('mul', valid, valid, total)
    for col in range(weights.shape[1]):
        cx.issue('ge', total, weights.cols(col), 0.)
        cx.issue('mul', valid, valid, total)
    cx.release(total)


def _embed(cx, valid, corners, weights, basis):
    faces = []
    for index in range(3):
        row = basis.cols(4 * index, 4)
        _bound(cx, valid, row)
        corner = _scale(cx, row.cols(0), corners[0])
        for col in range(1, 4):
            term = _scale(cx, row.cols(col), corners[col])
            cx.issue('add', corner, corner, term)
            cx.release(term)
        faces.append(corner)
    _release(cx, *corners)
    mapped = cx.temp(weights.shape[0], 4)
    for col in range(4):
        _products(cx, mapped.cols(col), ((weights.cols(idx), basis.cols(4 * idx + col)) for idx in range(3)))
    return faces, mapped


def _area(cx, valid, corners):
    first, second, third = corners
    cx.issue('sub', second, second, first)
    cx.issue('sub', third, third, first)
    normal = emit_cross(cx, second, third)
    _release(cx, *corners)
    square = emit_dot3(cx, normal, normal)
    cx.release(normal)
    zero = cx.binary('fill', square, 0.)
    positive = cx.binary('greater', square, zero)
    cx.release(zero)
    finite = cx.binary('le', square, float(np.finfo(np.float32).max))
    cx.issue('mul', valid, valid, positive)
    cx.issue('mul', valid, valid, finite)
    safe = cx.select(valid, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', square, square, inverse)
    cx.issue('scale', square, square, .5)
    _release(cx, positive, finite, safe, inverse)
    return square


def _sample(cx, valid, exchange, nodes, fields, basis=None, fixed=None):
    position, temperature, raw, capacity, fraction = fields
    _bound(cx, valid, raw)
    corners = [gather_static(cx, position, indices) for indices in nodes.T]
    if basis is not None:
        corners, raw = _embed(cx, valid, corners, raw, basis)
    area = _area(cx, valid, corners)
    weights = cx.binary('fill', raw, 0.)
    for col in range(raw.shape[1]):
        cx.issue('copy_if', weights.cols(col), raw.cols(col), valid)
    if basis is not None:
        cx.release(raw)
    anchor = gather_static(cx, temperature, nodes[:, 0])
    point = cx.binary('fill', anchor, 0.)
    zero = cx.binary('fill', capacity, 0.)
    positive = cx.binary('greater', capacity, zero)
    safe = cx.select(positive, capacity, 1.)
    inverse = emit_recip(cx, safe)
    _release(cx, safe, zero)
    if fixed is not None:
        held = cx.binary('copy', fixed)
        cx.issue('copy_if', positive, held, held)
        cx.release(held)
    for col, indices in enumerate(nodes.T):
        weight = weights.cols(col)
        local = gather_static(cx, positive, indices)
        unused = cx.binary('le', weight, 0.)
        cx.issue('copy_if', local, unused, unused)
        cx.issue('mul', exchange, exchange, local)
        _release(cx, local, unused)
        if col:
            delta = gather_static(cx, temperature, indices)
            cx.issue('sub', delta, delta, anchor)
            cx.issue('mul', delta, delta, weight)
            cx.issue('add', point, point, delta)
            cx.release(delta)
    cx.issue('add', point, anchor, point)
    _release(cx, anchor, positive)
    if fixed is not None:
        finite = cx.binary('abs', point)
        cx.issue('le', finite, finite, float(np.finfo(np.float32).max))
        cx.issue('mul', valid, valid, finite)
        cx.release(finite)

    def scatter(amount):
        result = cx.binary('fill', temperature, 0.)
        terms = _scale(cx, amount, weights)
        for row, face in enumerate(nodes):
            for col, index in enumerate(face):
                target = result.rows(int(index), 1)
                cx.issue('add', target, target, terms.rows(row, 1).cols(col))
        cx.release(terms)
        return result

    def response(trial):
        load = scatter(trial)
        total = cx.binary('fill', trial, 0.)
        for col, indices in enumerate(nodes.T):
            term = gather_static(cx, load, indices)
            factor = gather_static(cx, inverse, indices)
            cx.issue('mul', term, term, weights.cols(col))
            cx.issue('mul', term, term, factor)
            cx.issue('add', total, total, term)
            _release(cx, term, factor)
        cx.release(load)
        return total

    def advance(heat):
        delta = scatter(heat)
        change = cx.binary('mul', delta, inverse)
        cx.issue('add', change, change, temperature)
        magnitude = cx.binary('abs', delta)
        cx.issue('le', magnitude, magnitude, 0.)
        cx.issue('copy_if', change, temperature, magnitude)
        _release(cx, magnitude, inverse, weights)
        outputs = cx.select(valid, area, 0.), cx.select(valid, point, 0.), heat, delta, change
        _release(cx, area, point)
        if fixed is not None:
            cx.issue('copy_if', change, temperature, fixed)
            opposite = cx.binary('neg', delta)
            supply = cx.select(fixed, opposite, 0.)
            cx.release(opposite)
            return *outputs, supply
        return outputs

    if fixed is not None:
        safe = cx.select(valid, fraction, 1.)
        ratio = emit_recip(cx, safe)
        cx.issue('mul', ratio, ratio, area)
        cx.release(safe)
        return ratio, point, advance
    return cx.binary('mul', area, fraction), point, response, advance


def _valid(cx, active, invalid):
    valid = cx.binary('copy', active)
    for index in invalid:
        target = valid.rows(index, 1)
        cx.issue('fill', target, target, 0.)
    return valid


def emit(cx, fem_nodes, cloth_nodes, fields, basis=None, invalid=()):
    """Borrow the reference-area ports and return resident tiles in Binding order."""
    (fp, ft, fw, cp, ct, cw, fc, cc, step, active, quadrature, fem_ref, cloth_ref,
     resistance, fem_fixed, cloth_fixed) = fields
    valid = _valid(cx, active, invalid)
    zero = cx.binary('fill', valid, 0.)
    for value in (quadrature, fem_ref, cloth_ref, resistance):
        good = cx.binary('greater', value, zero)
        cx.issue('mul', valid, valid, good)
        cx.issue('le', good, value, float(np.finfo(np.float32).max))
        cx.issue('mul', valid, valid, good)
        cx.release(good)
    cx.release(zero)
    fem, body_temp, body_update = _sample(cx, valid, valid, fem_nodes, (fp, ft, fw, fc, fem_ref), basis, fem_fixed)
    cloth, sheet_temp, sheet_update = _sample(cx, valid, valid, cloth_nodes, (cp, ct, cw, cc, cloth_ref),
                                             fixed=cloth_fixed)
    smaller = cx.binary('greater', fem, cloth)
    cx.issue('copy_if', fem, cloth, smaller)
    cx.issue('mul', fem, fem, quadrature)
    area = cx.select(valid, fem, 0.)
    _release(cx, smaller, fem, cloth)
    safe = cx.select(valid, resistance, 1.)
    inverse = emit_recip(cx, safe)
    gap = cx.binary('sub', sheet_temp, body_temp)
    power = cx.select(valid, gap, 0.)
    cx.issue('mul', power, power, area)
    cx.issue('mul', power, power, inverse)
    _release(cx, safe, inverse, gap)
    return _commit(cx, valid, area, power, step, body_update, sheet_update)


def _emit_legacy(cx, fem_nodes, cloth_nodes, fields, basis, invalid):
    conductance, step, joined, active = fields[10:]
    valid = _valid(cx, active, invalid)
    exchange = cx.binary('fill', valid, 1.)
    fem, body_temp, body_response, body_update = _sample(cx, valid, exchange, fem_nodes, fields[:5], basis)
    cloth, sheet_temp, sheet_response, sheet_update = _sample(cx, valid, exchange, cloth_nodes, fields[5:10])
    smaller = cx.binary('greater', fem, cloth)
    cx.issue('copy_if', fem, cloth, smaller)
    cx.issue('mul', fem, fem, joined)
    area = cx.select(valid, fem, 0.)
    _release(cx, smaller, fem, cloth)
    cx.issue('mul', exchange, exchange, valid)
    rate = cx.select(exchange, conductance, 0.)
    cx.issue('mul', rate, rate, area)
    trial = cx.binary('mul_rows', rate, step)
    limit = body_response(trial)
    other = sheet_response(trial)
    cx.issue('add', limit, limit, other)
    below = cx.binary('lt', limit, 1.)
    cx.issue('copy_if', limit, below, below)
    _release(cx, trial, other, below)
    inverse = emit_recip(cx, limit)
    gap = cx.binary('sub', sheet_temp, body_temp)
    stopped = cx.binary('le', rate, 0.)
    power = cx.binary('mul', rate, inverse)
    cx.issue('mul', power, power, gap)
    zero = cx.binary('fill', rate, 0.)
    cx.issue('copy_if', power, zero, stopped)
    _release(cx, limit, inverse, gap, stopped, zero, rate, exchange)
    return _commit(cx, valid, area, power, step, body_update, sheet_update)


def _commit(cx, valid, area, power, step, body_update, sheet_update):
    heat = cx.binary('mul_rows', power, step)
    opposite = cx.binary('neg', heat)
    mask = cx.temp(*valid.shape, nl.int32)
    cx.issue('copy', mask, valid)
    outputs = *body_update(heat), *sheet_update(opposite), mask, area, power
    cx.release(valid)
    return outputs


def build(m=None, G=1, *, fem_nodes, cloth_nodes, fem_size, cloth_size, fem_embedding=None, legacy=False):
    """Specialize the sparse incidence tables, never the moving geometry."""
    fem_nodes, cloth_nodes = np.asarray(fem_nodes), np.asarray(cloth_nodes)
    rows = len(fem_nodes)
    width = 4 if fem_embedding is not None else 3
    if fem_nodes.shape != (rows, width) or cloth_nodes.shape != (rows, 3):
        raise ValueError('expected paired surface rows')
    if m is not None:
        key = tuple((value.shape, value.dtype.str, value.tobytes())
                    for value in (fem_nodes, cloth_nodes, np.asarray(fem_embedding, np.float32)))
        return m.cache((__name__, G, fem_size, cloth_size, key, legacy), lambda: build(
            G=G, fem_nodes=fem_nodes, cloth_nodes=cloth_nodes, fem_size=fem_size,
            cloth_size=cloth_size, fem_embedding=fem_embedding, legacy=legacy))
    cx = Context(G)
    binding = LEGACY_BINDING if legacy else BINDING
    shapes = {'dt': (1, 1)}
    for side, size in (('fem', max(1, fem_size)), ('cloth', max(1, cloth_size))):
        shapes[side + '_position'] = (size, 3)
        shapes[side + '_weights'] = (rows, 3)
        for name in ('temperature', 'capacity', 'fixed'):
            shapes[side + '_' + name] = (size, 1)
    masks = ('active', 'fem_fixed', 'cloth_fixed')
    fields = [cx.temp(*shapes.get(name, (rows, 1)), nl.int32 if name in masks else nl.float32)
              for name in binding.reads]
    basis = None
    constants = None
    if fem_embedding is not None:
        basis = cx.temp(rows, 12)
        embedding = np.broadcast_to(np.asarray(fem_embedding, np.float32), (rows, 3, 4))
        constants = np.broadcast_to(embedding.reshape(rows, 12), cx.shapes[basis.slot]).copy()
    tables = []
    invalid = set()
    for nodes, size in ((fem_nodes, fem_size), (cloth_nodes, cloth_size)):
        if nodes.dtype.kind not in 'iu':
            raise TypeError('expected integer node indices')
        table = nodes.copy()
        for index, face in enumerate(table):
            if any(not 0 <= node < size for node in face):
                face[:] = 0
                invalid.add(index)
        tables.append(table)
    emitter = _emit_legacy if legacy else emit
    outputs = tuple(tile.slot for tile in emitter(cx, *tables, fields, basis, sorted(invalid)))
    layouts, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(fields)
    cx.instructions['DMA'] = ports + len(outputs) + int(basis is not None)

    @nki.jit
    def kernel(fp, ft, fw, cp, ct, cw, fc, cc, dt, active, reference, fem_ref, cloth_ref, resistance,
               fem_fixed=None, cloth_fixed=None):
        slots = [nl.ndarray(shape, dtype=types[idx], buffer=nl.sbuf) for idx, shape in enumerate(layouts)]
        inputs = (fp, ft, fw, cp, ct, cw, fc, cc, dt, active, reference, fem_ref, cloth_ref, resistance,
                  fem_fixed, cloth_fixed)
        for idx in range(ports):
            nisa.dma_copy(dst=slots[idx], src=inputs[idx])
        if constants is not None:
            nisa.dma_copy(dst=slots[ports], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(layouts[idx], dtype=types[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in masks else np.float32 for name in binding.reads)
    return Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, layouts[:ports], dtypes)


def prepare(fem_position, fem_temperature, fem_nodes, fem_weights,
            cloth_position, cloth_temperature, cloth_nodes, cloth_weights,
            fem_capacity, cloth_capacity, conductance=None, dt=None, *,
            fem_fraction=None, cloth_fraction=None, joined=None, active=True, fem_embedding=None,
            reference_area=None, fem_reference_area=None, cloth_reference_area=None, resistance=None,
            fem_fixed=None, cloth_fixed=None, G=1):
    """Broadcast dynamic input ports without evaluating physics."""
    count = len(fem_position)
    shape = count, len(fem_nodes)
    legacy = conductance is not None
    parameters = (reference_area, fem_reference_area, cloth_reference_area, resistance)
    if legacy and any(value is not None for value in (*parameters, fem_fixed, cloth_fixed)):
        raise ValueError('cannot mix conductance and reference-area inputs')
    if not legacy and (any(value is None for value in parameters) or
                       any(value is not None for value in (fem_fraction, cloth_fraction, joined))):
        raise ValueError('expected reference areas and resistance without fractions')
    if np.ndim(dt) == 1:
        dt = np.broadcast_to(dt, (count,))[:, None]
    data = SimpleNamespace(nenv=count, rows=shape[1], sizes=(fem_temperature.shape[1], cloth_temperature.shape[1]),
                           active=np.broadcast_to(active, shape), dt=np.broadcast_to(dt, (count, 1)))
    if legacy:
        data.conductance = np.broadcast_to(conductance, shape)
        data.joined = np.broadcast_to(1 if joined is None else joined, shape)
    else:
        for name, value in zip(('reference_area', 'fem_reference_area', 'cloth_reference_area', 'resistance'),
                               parameters, strict=True):
            setattr(data, name, np.broadcast_to(value, shape))
    if data.active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    for name, position, temperature, weights, capacity, fraction, fixed in (
        ('fem', fem_position, fem_temperature, fem_weights, fem_capacity, fem_fraction, fem_fixed),
        ('cloth', cloth_position, cloth_temperature, cloth_weights, cloth_capacity, cloth_fraction, cloth_fixed),
    ):
        if position.dtype != np.float32 or temperature.dtype != np.float32:
            raise TypeError('expected float32 state')
        if temperature.ndim != 2 or len(temperature) != count or position.shape != (*temperature.shape, 3):
            raise ValueError('expected matching positions and temperatures')
        setattr(data, name + '_position', position)
        setattr(data, name + '_temperature', temperature)
        setattr(data, name + '_weights', np.broadcast_to(weights, (*shape, 3)))
        setattr(data, name + '_capacity', np.broadcast_to(capacity, temperature.shape))
        if legacy:
            setattr(data, name + '_fraction', np.broadcast_to(1 if fraction is None else fraction, shape))
        else:
            mask = np.broadcast_to(False if fixed is None else fixed, temperature.shape)
            if mask.dtype != np.bool_:
                raise TypeError('expected boolean fixed mask')
            setattr(data, name + '_fixed', mask)
    for field in ('dt', 'fem_capacity', 'cloth_capacity'):
        value = np.asarray(getattr(data, field), np.float32)
        if not (np.isfinite(value) & (value >= 0)).all():
            raise ValueError(f'expected finite nonnegative {field}')
    for field in (LEGACY_BINDING if legacy else BINDING).reads:
        value = getattr(data, field)
        if not value.shape[1]:
            setattr(data, field, np.zeros((count, 1, *value.shape[2:]), value.dtype))
    if not data.rows:
        fem_nodes = np.full((1, 3), -1, np.int32)
        cloth_nodes = fem_nodes
        fem_embedding = None
    program = build(G=G, fem_nodes=fem_nodes, cloth_nodes=cloth_nodes, fem_size=data.sizes[0],
                    cloth_size=data.sizes[1], fem_embedding=fem_embedding, legacy=legacy)
    return program, data


def fem_cloth_heat(*args, **kwargs):
    program, data = prepare(*args, **kwargs)
    batches = [program.simulate_batch(*batch) for batch in program.batches(data)]
    side = FixedHeatSide if program.writes == BINDING.writes else HeatSide
    length = len(side._fields)
    widths = [width for size in data.sizes for width in ([data.rows] * 3 + [size] * (length - 3))]
    values = []
    for index, width in enumerate(widths + [data.rows] * 3):
        if not batches:
            values.append(np.empty((0, width), np.float32))
        else:
            parts = [batch[index] for batch in batches]
            values.append(np.concatenate(parts).reshape(-1, parts[0].shape[2])[:data.nenv, :width])
    valid = values[-3].astype(bool)
    if side is HeatSide:
        for field in ('conductance', 'joined', 'fem_fraction', 'cloth_fraction'):
            value = np.asarray(getattr(data, field)[:, :data.rows][valid], np.float32)
            upper = np.inf if field == 'conductance' else 1
            if not (np.isfinite(value) & (value >= 0) & (value <= upper)).all():
                raise ValueError(f'invalid {field}')
    return FemClothHeat(side(*values[:length]), side(*values[length:-3]), valid, *values[-2:])
