"""Resident SPH / tetrahedral surface heat exchange with runtime sample addresses."""

from collections import Counter
from contextlib import contextmanager
from itertools import combinations
from math import factorial
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, Tile, execute_ops
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding

BINDING = Binding(
    'sph_fem_heat_exchange',
    ('pos', 'temperature', 'heat_capacity', 'valid', 'position', 'node_temperature', 'node_capacity',
     'faces', 'weights', 'smoothing_length', 'conductance', 'dt', 'fixed', 'node_fixed', 'max_heat_rate'),
    ('boundary_valid', 'boundary_pos', 'fluid_weights', 'fluid_temperature', 'surface_temperature',
     'requested_heat', 'sample_heat', 'heat', 'node_heat', 'temperature', 'node_temperature',
     'fixed_heat', 'node_fixed_heat', 'boundary_heat'))


def _triple(first, second, third):
    return sum(first[axis] * (second[head] * third[tail] - second[tail] * third[head])
               for axis, head, tail in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))


def _exterior(reference, tets):
    if (reference.ndim != 2 or reference.shape[1] != 3 or reference.dtype != np.float32
            or not np.isfinite(reference).all()):
        raise ValueError('expected finite float32 reference (node,3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedra (tet,4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node out of bounds')
    incidence, opposite = Counter(), {}
    for tet in tets.tolist():
        nodes = sorted(tet)
        base, first, second, third = reference[nodes]
        volume = _triple(first - base, second - base, third - base)
        if volume and len(set(nodes)) == 4:
            for face in combinations(nodes, 3):
                incidence[face] += 1
                opposite[face] = sum(nodes) - sum(face)
    exterior = []
    for face, owners in incidence.items():
        if owners == 1:
            start, middle, end = reference[list(face)]
            inward = _triple(reference[opposite[face]] - start, middle - start, end - start)
            exterior.append(face[::-1] if inward > 0 else face)
    return tuple(exterior)


@contextmanager
def _scratch(cx):
    """Return temporary slots to the enclosing emitter, except explicit results."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    keep = []
    yield keep
    for slot in set(range(len(cx.shapes))) - borrowed - cx.free - {tile.slot for tile in keep}:
        cx.release(Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _finite(cx, value):
    return cx.binary('le', cx.binary('abs', value), float(np.finfo(np.float32).max))


def _inverse(cx, value, mask):
    return emit_recip_or(cx, value, mask, 0., seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _side(cx, temp, capacity, fixed):
    op = cx.binary
    usable = op('mul', _finite(cx, temp), op('mul', _finite(cx, capacity), _positive(cx, capacity)))
    free = op('mul', usable, op('lt', fixed, .5))
    return usable, cx.select(usable, temp, 0.), _inverse(cx, capacity, free)


def _surface(cx, exterior, data, side):
    op = cx.binary
    usable, temp, inverse = side
    faces, weights = data.faces, data.weights
    zero = op('fill', weights.cols(0), 0.)
    point = op('fill', weights, 0.)
    solid, response, bad = (op('copy', zero) for _ in range(3))
    membership, scatter = [], []
    for node in range(temp.shape[0]):
        with _scratch(cx) as keep:
            hits = op('mul', op('ge', faces, float(node)), op('lt', faces, float(node + 1)))
            membership.append(_columns(cx, hits))
            weight = _columns(cx, op('mul', hits, weights))
            scatter.append(weight)
            keep.extend((membership[-1], weight))
            for axis in range(3):
                term = op('mul_rows', weight, data.position.rows(node, 1).cols(axis))
                cx.issue('add', point.cols(axis), point.cols(axis), term)
            cx.issue('add', solid, solid, op('mul_rows', weight, temp.rows(node, 1)))
            cx.issue('add', response, response, op('mul_rows', op('mul', weight), inverse.rows(node, 1)))
            invalid = op('lt', usable.rows(node, 1), .5)
            cx.issue('add', bad, bad, op('mul_rows', weight, invalid))

    valid = op('copy', zero)
    for start, middle, end in exterior:
        with _scratch(cx):
            origin = data.position.rows(start, 1)
            normal = emit_cross(cx, op('sub', data.position.rows(middle, 1), origin),
                                op('sub', data.position.rows(end, 1), origin))
            live = _positive(cx, emit_dot3(cx, normal, normal))
            match = op('mul', membership[start], op('mul', membership[middle], membership[end]))
            cx.issue('add', valid, valid, op('mul_rows', match, live))
    for axis in range(3):
        cx.issue('mul', point.cols(axis), point.cols(axis), valid)
    enabled = op('mul', valid, op('le', bad, 0.))
    return enabled, point, op('mul', enabled, solid), response, scatter


def _columns(cx, tile):
    result = cx.temp(tile.shape[0], 1)
    cx.issue('sum_cols', result, tile)
    return result


def _fluid(cx, data, enabled, point):
    op = cx.binary
    active, temp, inverse = _side(cx, data.temperature, data.heat_capacity, data.fixed)
    cx.issue('mul', active, active, op('copy', data.valid))
    for axis in range(3):
        cx.issue('mul', active, active, _finite(cx, data.pos.cols(axis)))
    radius2 = op('mul', data.smoothing_length)
    recip = _inverse(cx, radius2, _positive(cx, radius2))
    ones = op('fill', point, 1.)
    total = op('fill', enabled, 0.)
    fluid = cx.temp(enabled.shape[0], temp.shape[0])
    for particle in range(temp.shape[0]):
        with _scratch(cx):
            pos = op('mul_rows', ones, data.pos.rows(particle, 1))
            delta = op('sub', pos, point)
            distance = op('mul_rows', emit_dot3(cx, delta, delta), recip)
            base = op('sub', ones.cols(0), distance)
            eligible = op('mul_rows', enabled, active.rows(particle, 1))
            base = cx.select(op('mul', eligible, _positive(cx, base)), base, 0.)
            cx.issue('mul', fluid.cols(particle), op('mul', base), base)
            cx.issue('add', total, total, fluid.cols(particle))
    neighbors = _positive(cx, total)
    norm = _inverse(cx, total, neighbors)
    average, response = op('fill', enabled, 0.), op('fill', enabled, 0.)
    for particle in range(temp.shape[0]):
        with _scratch(cx):
            weight = fluid.cols(particle)
            cx.issue('mul', weight, weight, norm)
            cx.issue('add', average, average, op('mul_rows', weight, temp.rows(particle, 1)))
            cx.issue('add', response, response, op('mul_rows', op('mul', weight), inverse.rows(particle, 1)))
    return neighbors, fluid, average, response, inverse


def _factor(cx, exposure, response):
    """Use the regular Taylor branch of (1-exp(-x))/x near zero, including two reservoirs."""
    op = cx.binary
    argument = op('mul', exposure, response)
    small = op('le', argument, 1.)
    local = cx.select(small, argument, 0.)
    series = op('fill', local, 1 / factorial(11))
    for order in range(10, 0, -1):
        series = op('offset', op('mul', series, local), (-1.)**(order - 1) / factorial(order))
    decay = emit_exp(cx, op('neg', argument))
    large = op('mul', op('sub', op('fill', decay, 1.), decay), _inverse(cx, response, _positive(cx, response)))
    return cx.select(small, op('mul', exposure, series), large)


def _sum_rows(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(row, 1))
    return total


def _commit(cx, weights, actual, temp, inverse, fixed):
    op = cx.binary
    heat = cx.temp(*temp.shape)
    for index, weight in enumerate(weights):
        with _scratch(cx):
            cx.issue('copy', heat.rows(index, 1), _sum_rows(cx, op('mul', weight, actual)))
    delta = op('mul', heat, inverse)
    updated = cx.select(_positive(cx, op('abs', delta)), op('add', temp, delta), temp)
    return heat, updated, cx.select(fixed, heat, 0.)


def emit(cx, exterior, data):
    """Borrow the raw input tiles and return the fourteen resident fields."""
    with _scratch(cx) as keep:
        keep.extend(_exchange(cx, exterior, data))
    return tuple(keep)


def _exchange(cx, exterior, data):
    op = cx.binary
    with _scratch(cx) as keep:
        side = _side(cx, data.node_temperature, data.node_capacity, data.node_fixed)
        enabled, point, solid, response, scatter = _surface(cx, exterior, data, side)
        keep.extend((side[2], enabled, point, solid, response, *scatter))
    with _scratch(cx) as keep:
        neighbors, fluid, average, liquid_response, inverse = _fluid(cx, data, enabled, point)
        keep.extend((neighbors, fluid, average, liquid_response, inverse))
    exposure = op('mul_rows', data.conductance, data.dt)
    factor = _factor(cx, exposure, op('add', liquid_response, response))
    requested = cx.select(neighbors, op('mul', factor, op('sub', solid, average)), 0.)
    running = op('mul_rows', op('fill', enabled, 1.), _positive(cx, data.dt))
    bound = op('mul_rows', cx.select(running, data.max_heat_rate, 0.), data.dt)
    lower = op('neg', bound)
    actual = cx.select(op('greater', requested, bound), bound, requested)
    actual = cx.select(op('greater', lower, actual), lower, actual)
    columns = (fluid.cols(index) for index in range(fluid.shape[1]))
    heat, temp, fixed = _commit(cx, columns, actual, data.temperature, inverse, data.fixed)
    nodes, updated, reservoir = _commit(cx, scatter, op('neg', actual), data.node_temperature, side[2], data.node_fixed)
    boundary = op('sub', op('neg', _sum_rows(cx, fixed)), _sum_rows(cx, reservoir))
    flag = cx.temp(enabled.shape[0], 1, nl.int32)
    cx.issue('copy', flag, enabled)
    return flag, point, fluid, average, solid, requested, actual, heat, nodes, temp, updated, fixed, reservoir, boundary


def build(m=None, G=1, *, reference, tets, count, samples):
    reference, tets = np.asarray(reference), np.asarray(tets)
    exterior = _exterior(reference, tets)
    nodes = len(reference)
    if min(count, samples, nodes) < 1:
        raise ValueError('expected positive particle, sample and node capacities')
    if m is not None:
        key = (__name__, G, nodes, exterior, count, samples)
        return m.cache(key, lambda: build(G=G, reference=reference, tets=tets, count=count, samples=samples))
    cx = Context(G)
    sizes = (count, count, count, count, nodes, nodes, nodes, samples, samples, 1, samples, 1, count, nodes, samples)
    dtypes = tuple(np.int32 if name in ('valid', 'faces', 'fixed', 'node_fixed') else np.float32
                   for name in BINDING.reads)
    inputs = {name: cx.temp(size, 3 if name in ('pos', 'position', 'faces', 'weights') else 1,
                            nl.int32 if dtype == np.int32 else nl.float32)
              for name, size, dtype in zip(BINDING.reads, sizes, dtypes, strict=True)}
    indices = tuple(tile.slot for tile in emit(cx, exterior, SimpleNamespace(**inputs)))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(pos, temperature, heat_capacity, valid, position, node_temperature, node_capacity, faces, weights,
               smoothing_length, conductance, dt, fixed, node_fixed, max_heat_rate):
        slots = [nl.ndarray(shapes[idx], dtype=types[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        args = (pos, temperature, heat_capacity, valid, position, node_temperature, node_capacity, faces, weights,
                smoothing_length, conductance, dt, fixed, node_fixed, max_heat_rate)
        for idx in range(len(args)):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=types[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], dtypes)


def prepare(kernel, *, fixed=False, node_fixed=False, max_heat_rate=np.inf, **fields):
    """Broadcast raw frame inputs for Kernel.batches; topology belongs to build."""
    fields.update(fixed=fixed, node_fixed=node_fixed, max_heat_rate=max_heat_rate)
    nenv = len(fields['pos'])
    data = SimpleNamespace(nenv=nenv)
    for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        rows, width = shape[2:]
        tail = (rows, width) if width > 1 else (rows,)
        if name in ('dt', 'smoothing_length'):
            tail = ()
        value = np.asarray(fields[name])
        if name in ('pos', 'position') and value.dtype != np.float32:
            raise TypeError('expected float32 coordinates')
        if name in ('temperature', 'node_temperature', 'pos', 'position') and value.shape != (nenv, *tail):
            raise ValueError(f'wrong shape for {name}')
        if name == 'faces':
            if value.dtype.kind not in 'iu':
                raise TypeError('expected integer faces')
            if (value < 0).any() or (value >= fields['position'].shape[1]).any():
                raise IndexError('face node out of bounds')
        if name in ('valid', 'fixed', 'node_fixed'):
            value = value.astype(bool)
        value = np.broadcast_to(value.astype(dtype, copy=False), (nenv, *tail))
        if name in ('position', 'dt', 'smoothing_length', 'conductance', 'weights') and not np.isfinite(value).all():
            raise ValueError(f'nonfinite {name}')
        if name in ('dt', 'conductance', 'max_heat_rate', 'weights') and not (value >= 0).all():
            raise ValueError(f'expected nonnegative {name}')
        if name == 'smoothing_length' and (value <= 0).any():
            raise ValueError('expected positive smoothing length')
        if name == 'weights' and (abs(value.sum(axis=-1) - 1) > 8 * np.finfo(np.float32).eps).any():
            raise ValueError('expected barycentric weights')
        setattr(data, name, value)
    return data


def sph_fem_heat_exchange(pos, temperature, heat_capacity, valid, reference, tets, position, node_temperature,
                          node_capacity, faces, weights, smoothing_length, conductance, dt, *, fixed=False,
                          node_fixed=False, max_heat_rate=np.inf):
    """The reference's call on the kernel: the same arguments, broadcast by :func:`prepare`.

    Returns ``{output: array}`` with the entries of the reference's result: float32 in the reference's shapes,
    ``boundary_valid`` boolean.
    """
    from neuron_sim.ops.adapters import launch_ports

    pos, faces = np.asarray(pos), np.asarray(faces)
    nenv, count = pos.shape[:2]
    kernel = build(reference=reference, tets=tets, count=count, samples=len(faces))
    data = prepare(kernel, pos=pos, temperature=temperature, heat_capacity=heat_capacity, valid=valid,
                   position=position, node_temperature=node_temperature, node_capacity=node_capacity, faces=faces,
                   weights=weights, smoothing_length=smoothing_length, conductance=conductance, dt=dt, fixed=fixed,
                   node_fixed=node_fixed, max_heat_rate=max_heat_rate)
    tiles = launch_ports(kernel, {name: getattr(data, name) for name in kernel.reads})
    result = {}
    for name in BINDING.writes:
        value = tiles[name]
        if name == 'boundary_valid':
            value = value.astype(bool)
        if name not in ('boundary_pos', 'fluid_weights'):
            value = value.reshape(nenv, -1)
        result[name] = value.reshape(nenv) if name == 'boundary_heat' else value
    return result
