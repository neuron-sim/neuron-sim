"""Resident warp/weft XPBD blocks on triangular material charts, each face scaled by its nodes' face count."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class Model(NamedTuple):
    particles: int
    triangles: np.ndarray
    iterations: int


class WovenResponseStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    branch: np.ndarray
    stretch: np.ndarray


BINDING = Binding('pbd_woven_response',
                  ('initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'material', 'direction',
                   'tension_compliance', 'compression_compliance', 'cross_compliance', 'timestep',
                   'valid', 'constraint_valid', 'direction_valid'), WovenResponseStep._fields)


@contextmanager
def _scratch(cx):
    resident = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - resident - cx.free:
        cx.release(conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))


def _pair(cx, first, second):
    result = cx.temp(first.shape[0], 2)
    cx.issue('copy', result.cols(0), first)
    cx.issue('copy', result.cols(1), second)
    return result


def _both(cx, scalar):
    return _pair(cx, scalar, scalar)


def _swap(cx, pair):
    return _pair(cx, pair.cols(1), pair.cols(0))


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _inverse_length(cx, squared):
    positive = _positive(cx, squared)
    return cx.select(positive, emit_rsqrt(cx, cx.select(positive, squared, 1.)), 0.)


def _chart_reciprocal(cx, value, enabled):
    """Keep unit UV scales exact across the tension/compression boundary."""
    return emit_recip_or(cx, value, enabled, 0., seed=lambda context, tile: context.binary('recip_exact', tile),
                         steps=0)


def _coefficients(cx, nodes, result):
    fields = cx.fields
    op = cx.binary
    one = op('fill', fields['cross_compliance'], 1.)
    face = cx.select(fields['constraint_valid'], one, 0.)
    for indices in nodes.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        face = cx.select(valid, face, 0.)
    mask = cx.select(fields['direction_valid'], _both(cx, face), 0.)
    directions = fields['direction']
    first, second = [cx.select(mask, _pair(cx, directions.cols(col), directions.cols(col + 2)), 0.)
                     for col in range(2)]
    left, right = op('abs', first), op('abs', second)
    scale = cx.select(op('greater', left, right), left, right)
    enabled = _positive(cx, scale)
    inverse = _chart_reciprocal(cx, scale, enabled)
    first, second = op('mul', first, inverse), op('mul', second, inverse)
    length_inv = _inverse_length(cx, op('add', op('mul', first), op('mul', second)))
    first, second = op('mul', first, length_inv), op('mul', second, length_inv)
    uv = fields['material']
    used = op('add', enabled.cols(0), enabled.cols(1))
    edges = [cx.select(used, op('sub', uv.cols(col), uv.cols(col % 2)), 0.) for col in range(2, 6)]
    du1, dv1, du2, dv2 = edges
    det = op('sub', op('mul', du1, dv2), op('mul', dv1, du2))
    reciprocal = _chart_reciprocal(cx, det, _positive(cx, op('abs', det)))

    def product(component, cofactor):
        return op('mul', component, _both(cx, op('mul', cofactor, reciprocal)))

    cx.issue('sub', result[1], product(first, dv2), product(second, du2))
    cx.issue('sub', result[2], product(second, du1), product(first, dv1))
    cx.issue('neg', result[0], op('add', result[1], result[2]))


def _dot(cx, left, right):
    terms = [cx.binary('mul', lhs, rhs) for lhs, rhs in zip(left, right, strict=True)]
    return cx.binary('add', cx.binary('add', terms[0], terms[1]), terms[2])


def _sample(cx, nodes, coefficients, final):
    op = cx.binary
    origin, second, third = [conv.gather_static(cx, cx.fields['position'], indices) for indices in nodes.T]
    edges = op('sub', second, origin), op('sub', third, origin)
    tangent = [op('add', op('mul', coefficients[1], _both(cx, edges[0].cols(col))),
                  op('mul', coefficients[2], _both(cx, edges[1].cols(col)))) for col in range(3)]
    squared = _dot(cx, tangent, tangent)
    inverse = _inverse_length(cx, squared)
    cx.issue('mul', cx.fields['stretch'], squared, inverse)
    if not final:
        unit = [op('mul', component, inverse) for component in tangent]
        return [[op('mul', coeff, component) for component in unit] for coeff in coefficients]


def _cross_response(cx, gradients, weights):
    terms = []
    for gradient, weight in zip(gradients, weights, strict=True):
        dot = _dot(cx, [part.cols(0) for part in gradient], [part.cols(1) for part in gradient])
        terms.append(cx.binary('mul', weight, dot))
    return cx.binary('add', cx.binary('add', terms[0], terms[1]), terms[2])


def _solve(cx, nodes, gradients, weights, alpha):
    op = cx.binary
    fields = cx.fields
    stretch, multiplier = fields['stretch'], fields['multiplier']
    tension, compression, cross = alpha
    tensile = op('ge', stretch, 1.)
    response = op('fill', stretch, 0.)
    for gradient, weight in zip(gradients, weights, strict=True):
        term = op('mul', _both(cx, weight), _dot(cx, gradient, gradient))
        cx.issue('add', response, response, term)
    enabled = _positive(cx, response)
    paired = op('mul', enabled.cols(0), enabled.cols(1))
    coupling = cx.select(paired, cross, 0.)
    off = op('add', coupling, _cross_response(cx, gradients, weights))
    diagonal = cx.select(enabled, cx.select(tensile, tension, compression), 0.)
    main = cx.select(enabled, op('add', response, diagonal), 1.)
    product = op('mul', main.cols(0), main.cols(1))
    determinant = op('sub', product, op('mul', off))
    solvable = op('greater', determinant, op('scale', product, 2.**-19))
    active = op('mul', enabled, _both(cx, solvable))
    rhs = op('sub', op('fill', stretch, 1.), stretch)
    cx.issue('sub', rhs, rhs, op('mul', diagonal, multiplier))
    cx.issue('sub', rhs, rhs, op('mul', _both(cx, coupling), _swap(cx, multiplier)))
    numerator = op('sub', op('mul', _swap(cx, main), rhs), op('mul', _both(cx, off), _swap(cx, rhs)))
    inverse = emit_recip_or(cx, determinant, solvable, 0.)
    delta = cx.select(active, op('mul', numerator, _both(cx, inverse)), 0.)
    sign = cx.select(tensile, op('fill', stretch, 1.), -1.)
    cx.issue('copy', fields['branch'], cx.select(active, sign, 0.))
    # Both axes are one joint solve: a face counts once at its nodes when either axis is solved, and both axes'
    # changes are scaled by the reciprocal of the largest count among its nodes, for the multipliers and the motion.
    solved = op('gt', op('add', active.cols(0), active.cols(1)), .5)
    count = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, count, solved, nodes)
    scale = emit_row_scale(cx, count, nodes)
    for axis in range(2):
        cx.issue('mul', delta.cols(axis), delta.cols(axis), scale)
    cx.issue('add', multiplier, multiplier, delta)
    return delta


def _project(cx, nodes, gradients, weights, delta):
    position = cx.fields['position']
    total = cx.binary('fill', position, 0.)
    corrections = []
    for gradient, weight in zip(gradients, weights, strict=True):
        correction = cx.temp(len(nodes), 3)
        for col, component in enumerate(gradient):
            terms = cx.binary('mul', component, delta)
            combined = cx.binary('add', terms.cols(0), terms.cols(1))
            cx.issue('mul', correction.cols(col), weight, combined)
        corrections.append(correction)
    for face, triangle in enumerate(nodes):
        for node, correction in zip(triangle, corrections, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, correction.rows(face, 1))
    cx.issue('copy_if', position, cx.binary('add', position, total), _positive(cx, cx.binary('abs', total)))


def emit(cx, model, constants):
    fields = cx.fields
    op = cx.binary
    nodes = model.triangles
    with _scratch(cx):
        dt = fields['timestep']
        mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
        dynamic = _positive(cx, mass)
        initial = fields['initial_position']
        prediction = fields['predicted_position']
        with _scratch(cx):
            speed = op('add', fields['initial_velocity'], op('mul_rows', fields['acceleration'], dt))
            free = op('add', initial, op('mul_rows', speed, dt))
            for col in range(3):
                base = cx.select(fields['valid'], initial.cols(col), 0.)
                cx.issue('copy', prediction.cols(col), cx.select(dynamic, free.cols(col), base))
        cx.issue('copy', fields['position'], prediction)
        for name in ('multiplier', 'branch'):
            cx.issue('fill', fields[name], fields[name], 0.)
        with _scratch(cx):
            coefficients = [cx.temp(len(nodes), 2) for _ in range(3)]
            with _scratch(cx):
                _coefficients(cx, nodes, coefficients)
            if model.iterations:
                weights = [conv.gather_static(cx, mass, indices) for indices in nodes.T]
                squared = op('mul', dt.cols(0))
                inverse = emit_recip_or(cx, squared, _positive(cx, squared), 0.)
                paired_inverse = _both(cx, inverse)
                alpha = (op('mul_rows', fields['tension_compliance'], paired_inverse),
                         op('mul_rows', fields['compression_compliance'], paired_inverse),
                         op('mul_rows', fields['cross_compliance'], inverse))
                for _ in range(model.iterations):
                    with _scratch(cx):
                        gradients = _sample(cx, nodes, coefficients, final=False)
                        delta = _solve(cx, nodes, gradients, weights, alpha)
                        _project(cx, nodes, gradients, weights, delta)
            _sample(cx, nodes, coefficients, final=True)
        change = op('sub', fields['position'], initial)
        speed = op('mul_rows', change, emit_recip_or(cx, dt, _positive(cx, dt), 0.))
        for col in range(3):
            cx.issue('copy', fields['velocity'].cols(col), cx.select(dynamic, speed.cols(col), 0.))


def build(m, G=1):
    cx = conv.Context(G)
    particles, faces = m.particles, len(m.triangles)
    vector, pair = (particles, 3), (faces, 2)
    inputs = (vector, vector, vector, (particles, 1), (faces, 6), (faces, 4), pair, pair, (faces, 1),
              (1, 3), (particles, 1), (faces, 1), pair)
    outputs = (vector, vector, vector, pair, pair, pair)
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        integer = name.endswith('valid') or name == 'branch'
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def woven_kernel(position, velocity, acceleration, inv_mass, material, direction, tension, compression,
                     cross, timestep, valid, constraint_valid, direction_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, velocity, acceleration, inv_mass, material, direction, tension,
                                       compression, cross, timestep, valid, constraint_valid, direction_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in indices:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       woven_kernel, shapes[:len(inputs)], (np.float32,) * 10 + (np.int32,) * 3)


def prepare(timestep, position, velocity, acceleration, inv_mass, material, direction, tension_compliance,
            compression_compliance, cross_compliance, triangles, valid, constraint_valid, iterations,
            direction_valid=None):
    """Validate the step without baking material data or activity into the model."""
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive timestep')
    if position.ndim != 3 or position.shape[2] != 3:
        raise ValueError('expected particle vectors')
    envs, particles = position.shape[:2]
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if (triangles < 0).any() or (triangles >= particles).any():
        raise ValueError('particle index out of range')
    faces = (envs, len(triangles))
    axes = (*faces, 2)
    if direction_valid is None:
        direction_valid = np.ones(axes, bool)
    for mask, shape in ((valid, position.shape[:2]), (constraint_valid, faces), (direction_valid, axes)):
        if mask.shape != shape or mask.dtype != bool:
            raise ValueError('invalid activity mask')
    arrays = (position, velocity, acceleration, inv_mass, material, direction, tension_compliance,
              compression_compliance, cross_compliance)
    shapes = (position.shape,) * 3 + (valid.shape, (*faces, 3, 2), (*axes, 2), axes, axes, faces)
    for array, shape in zip(arrays, shapes, strict=True):
        if array.shape != shape:
            raise ValueError(f'expected shape {shape}')
        if array.dtype != np.float32:
            raise TypeError('kernel requires float32 arrays')
    if (inv_mass[valid] < 0).any() or not all(np.isfinite(array[valid]).all() for array in arrays[:4]):
        raise ValueError('expected finite particle data and nonnegative inverse masses')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    enabled = direction_valid & active[..., None]
    if not np.isfinite(direction[enabled]).all():
        raise ValueError('expected finite directions')
    enabled &= (direction != 0).any(axis=-1)
    if (not np.isfinite(material[enabled.any(axis=-1)]).all()
            or not all(np.isfinite(array[enabled]).all() for array in arrays[6:8])):
        raise ValueError('expected finite material data')
    if (tension_compliance[enabled] < 0).any() or (compression_compliance[enabled] < 0).any():
        raise ValueError('expected nonnegative compliance')
    paired = enabled.all(axis=-1)
    for tensile, compressive, cross in zip(tension_compliance[paired], compression_compliance[paired],
                                           cross_compliance[paired], strict=True):
        low, high = sorted((min(tensile[0], compressive[0]), min(tensile[1], compressive[1])))
        if not np.isfinite(cross) or abs(cross) > high or (high > 0 and cross / high * cross > low):
            raise ValueError('expected positive semidefinite compliance blocks')
    data = SimpleNamespace(nenv=envs, **dict(zip(BINDING.reads[:9], arrays, strict=True)),
                           timestep=np.broadcast_to(dt, (envs, 3)), valid=valid, constraint_valid=constraint_valid,
                           direction_valid=direction_valid)
    if not len(triangles):
        triangles = np.zeros((1, 3), np.int32)
        for name in (*BINDING.reads[4:9], 'constraint_valid', 'direction_valid'):
            array = getattr(data, name)
            setattr(data, name, np.zeros((envs, 1, *array.shape[2:]), array.dtype))
        if not particles:
            for name in (*BINDING.reads[:4], 'valid'):
                array = getattr(data, name)
                setattr(data, name, np.zeros((envs, 1, *array.shape[2:]), array.dtype))
    return Model(max(1, particles), triangles, int(iterations)), data


def pbd_woven_response(timestep, position, velocity, acceleration, inv_mass, material, direction, tension_compliance,
                       compression_compliance, cross_compliance, triangles, valid, constraint_valid, iterations,
                       direction_valid=None) -> WovenResponseStep:
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, material, direction, tension_compliance,
                          compression_compliance, cross_compliance, triangles, valid, constraint_valid, iterations,
                          direction_valid)
    if not data.nenv:
        return WovenResponseStep(*(np.empty_like(position) for _ in range(3)), np.empty_like(tension_compliance),
                                 np.empty(tension_compliance.shape, np.int8), np.empty_like(tension_compliance))
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    sizes = (position.shape[1],) * 3 + (len(triangles),) * 3
    results = [np.concatenate(parts)[:data.nenv, 0, :size] for parts, size in
               zip(zip(*batches, strict=True), sizes, strict=True)]
    results[4] = results[4].astype(np.int8)
    return WovenResponseStep(*results)
