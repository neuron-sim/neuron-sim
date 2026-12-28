"""Resident two-row XPBD projection in a runtime tetrahedral material frame, each tet scaled by its nodes' tet count."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.pbd.scheduling.pbd_frame_history.kernel import _scratch
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pbd_transverse_contraction',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'reference',
                   'material_axes', 'contraction', 'compliance', 'constraint_valid'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'multiplier', 'reaction',
                   'no_response', 'bad_env', 'strain'))


class TransverseContractionStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray
    bad_env: np.ndarray


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _mask(cx, present, value):
    result = cx.binary('fill', value, 0.)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), present)
    return result


def _validate(cx, nodes):
    fields = cx.fields
    valid = cx.binary('copy', fields['valid'])
    enabled = cx.binary('copy', fields['constraint_valid'])
    for indices in nodes.T:
        cx.issue('mul', enabled, enabled, conv.gather_static(cx, valid, indices))
    good = cx.binary('fill', fields['bad_env'], 1.)
    for present, names, nonnegative in ((valid, ('position', 'velocity', 'acceleration', 'inv_mass'), 'inv_mass'),
                                        (enabled, ('contraction', 'compliance'), 'compliance')):
        with _scratch(cx):
            ok = cx.binary('fill', present, 1.)
            for name in names:
                tile = fields[name]
                finite = cx.binary('lt', cx.binary('abs', tile), float('inf'))
                if name == nonnegative:
                    cx.issue('mul', finite, finite, cx.binary('ge', tile, 0.))
                for col in range(tile.shape[1]):
                    cx.issue('mul', ok, ok, finite.cols(col))
            checked = cx.select(present, ok, 1.)
            for index in range(checked.shape[0]):
                cx.issue('mul', good, good, checked.rows(index, 1))
    cx.issue('mul_rows', valid, valid, good)
    cx.issue('mul_rows', enabled, enabled, good)
    cx.issue('lt', fields['bad_env'], good, .5)
    return valid, enabled


def _edges(cx, points, nodes):
    origin, *ends = [conv.gather_static(cx, points, indices) for indices in nodes.T]
    return [cx.binary('sub', end, origin) for end in ends]


def _basis(cx, nodes):
    edges = _edges(cx, cx.fields['reference'], nodes)
    cofactors = [_math.emit_cross(cx, edges[index - 2], edges[index - 1]) for index in range(3)]
    determinant = _math.emit_dot3(cx, edges[0], cofactors[0])
    regular = _positive(cx, cx.binary('abs', determinant))
    inverse = cx.select(regular, _inverse(cx, cx.select(regular, determinant, 1.)), 0.)
    rows = [_math._scale(cx, inverse, cofactor) for cofactor in cofactors]
    slopes = _math.emit_mat_mat(cx, cx.fields['material_axes'], _math.emit_mat_t(cx, _math._join(cx, *rows)))
    bases = []
    for axis in range(3):
        tail = [slopes.cols(3 * axis + col) for col in range(3)]
        total = cx.binary('add', cx.binary('add', tail[0], tail[1]), tail[2])
        bases.append([cx.binary('neg', total), *tail])
    return slopes, bases


def _measure(cx, nodes, slopes, enabled, project):
    edges = _edges(cx, cx.fields['projected_position'], nodes)
    mapped = _math.emit_mat_mat(cx, slopes, _math._join(cx, *edges))
    units, defined = [], []
    for axis in range(3):
        vector = mapped.cols(3 * axis, 3)
        square = _math.emit_dot3(cx, vector, vector)
        live = _positive(cx, square)
        safe = cx.select(live, square, 1.)
        inverse = emit_rsqrt(cx, safe, seed=lambda ctx, tile: ctx.binary('rsqrt_exact', tile), steps=0)
        strain = cx.binary('offset', cx.binary('mul', square, inverse), -1.)
        cx.issue('copy', cx.fields['strain'].cols(axis), cx.select(enabled, strain, 0.))
        if project:
            units.append(_math._scale(cx, inverse, vector))
            defined.append(live)
    return units, defined


def _response(cx, weighted, gradient):
    result = cx.binary('fill', weighted[0].cols(0), 0.)
    for left, right in zip(weighted, gradient, strict=True):
        product = cx.binary('mul', left, right)
        for col in range(3):
            cx.issue('add', result, result, product.cols(col))
        cx.release(product)
    return result


def _solve(cx, gradients, weights, enabled, defined, coefficients, alpha, nodes, mass):
    strain = cx.fields['strain']
    multiplier = cx.fields['multiplier']
    diagonal, rhs, mobile = [], [], []
    for row, gradient in enumerate(gradients):
        weighted = [_math._scale(cx, weight, part) for weight, part in zip(weights, gradient, strict=True)]
        if row == 0:
            cross = _response(cx, weighted, gradients[1])
        norm = _response(cx, weighted, gradient)
        coefficient = coefficients.cols(row)
        axial = cx.select(_positive(cx, cx.binary('abs', coefficient)), defined[0], 1.)
        live = cx.binary('mul', enabled, defined[row + 1])
        cx.issue('mul', live, live, axial)
        cx.issue('mul', live, live, _positive(cx, norm))
        mobile.append(live)
        diagonal.append(cx.select(live, cx.binary('add', norm, alpha.cols(row)), 1.))
        residual = cx.binary('add', strain.cols(row + 1), cx.binary('mul', coefficient, strain.cols(0)))
        load = cx.binary('mul', alpha.cols(row), multiplier.cols(row))
        rhs.append(cx.select(live, cx.binary('sub', cx.binary('neg', residual), load), 0.))
    cross = cx.select(cx.binary('mul', *mobile), cross, 0.)
    inverse = _inverse(cx, diagonal[0])
    ratio = cx.binary('mul', cross, inverse)
    pivot = cx.binary('sub', diagonal[1], cx.binary('mul', ratio, cross))
    regular = cx.binary('greater', pivot, cx.binary('scale', diagonal[1], 2.**-19))
    numerator = cx.binary('sub', rhs[1], cx.binary('mul', ratio, rhs[0]))
    right = cx.binary('mul', numerator, _inverse(cx, cx.select(regular, pivot, 1.)))
    left = cx.binary('sub', cx.binary('mul', rhs[0], inverse), cx.binary('mul', ratio, right))
    delta, rows = [], None
    for row, value in enumerate((left, right)):
        solved = cx.binary('mul', regular, mobile[row])
        rows = solved if rows is None else cx.binary('add', rows, solved)
        skipped = cx.binary('sub', enabled, solved)
        flag = cx.fields['no_response'].cols(row)
        cx.issue('copy_if', flag, cx.fields['constraint_valid'], skipped)
        delta.append(cx.select(solved, value, 0.))
    # The two rows are one joint solve: a tet counts once at its nodes when either row is solved, and both rows'
    # changes are scaled by the reciprocal of the largest count among its nodes, for the multipliers, the moves and
    # the reaction alike.
    count = cx.binary('fill', mass, 0.)
    emit_count(cx, count, cx.binary('gt', rows, .5), nodes)
    scale = emit_row_scale(cx, count, nodes)
    for row in range(2):
        cx.issue('mul', delta[row], delta[row], scale)
        cx.issue('add', multiplier.cols(row), multiplier.cols(row), delta[row])
    return delta


def _round(cx, nodes, slopes, bases, enabled, coefficients, alpha, mass, fixed, weights):
    units, defined = _measure(cx, nodes, slopes, enabled, True)
    gradients = [[], []]
    for corner in range(4):
        axial = _math._scale(cx, bases[0][corner], units[0])
        for row in range(2):
            transverse = _math._scale(cx, bases[row + 1][corner], units[row + 1])
            gradients[row].append(_math.emit_scale_add(cx, transverse, coefficients.cols(row), axial))
    delta = _solve(cx, gradients, weights, enabled, defined, coefficients, alpha, nodes, mass)
    position, reaction = cx.fields['projected_position'], cx.fields['reaction']
    load = cx.binary('fill', position, 0.)
    moves = [_math.emit_scale_add(cx, _math._scale(cx, delta[0], first), delta[1], second)
             for first, second in zip(*gradients, strict=True)]
    for cell, corners in enumerate(nodes):
        for node, move in zip(corners, moves, strict=True):
            target = load.rows(int(node), 1)
            cx.issue('add', target, target, move.rows(cell, 1))
    change = _math._scale(cx, mass, load)
    updated = cx.binary('add', position, change)
    cx.issue('copy_if', position, updated, cx.binary('mask_bits', change, 0x7fffffff))
    cx.issue('sub', reaction, reaction, _mask(cx, fixed, load))


def emit(cx, model, constants):
    nodes, iterations = model
    fields = cx.fields
    with _scratch(cx):
        valid, enabled = _validate(cx, nodes)
        mass = cx.select(valid, fields['inv_mass'], 0.)
        dynamic = _positive(cx, mass)
        fixed = cx.binary('sub', valid, dynamic)
        step = fields['timestep']
        inv_step = _inverse(cx, step)
        inv_square = _inverse(cx, cx.binary('mul', step, step))
        predicted, position = fields['predicted_position'], fields['projected_position']
        cx.issue('copy', predicted, _mask(cx, valid, fields['position']))
        work = cx.binary('mul_rows', fields['acceleration'], step)
        cx.issue('add', work, fields['velocity'], work)
        cx.issue('mul_rows', work, work, step)
        cx.issue('add', work, fields['position'], work)
        for col in range(3):
            cx.issue('copy_if', predicted.cols(col), work.cols(col), dynamic)
        cx.issue('copy', position, predicted)
        for name in ('reaction', 'multiplier', 'no_response'):
            cx.issue('fill', fields[name], fields[name], 0.)
        coefficients = _mask(cx, enabled, fields['contraction'])
        alpha = cx.binary('mul_rows', _mask(cx, enabled, fields['compliance']), inv_square.cols(0, 2))
        slopes, bases = _basis(cx, nodes)
        weights = [conv.gather_static(cx, mass, indices) for indices in nodes.T]
        for _ in range(iterations):
            with _scratch(cx):
                _round(cx, nodes, slopes, bases, enabled, coefficients, alpha, mass, fixed, weights)
        _measure(cx, nodes, slopes, enabled, False)
        speed = cx.binary('mul_rows', cx.binary('sub', position, fields['position']), inv_step)
        cx.issue('copy', fields['recovered_velocity'], _mask(cx, dynamic, speed))
        cx.issue('mul_rows', fields['reaction'], fields['reaction'], inv_square)


def build(tets, nparticle, iterations, G=1):
    """Specialize connectivity and round count, not geometry or material values."""
    nodes = np.asarray(tets)
    if nodes.ndim != 2 or nodes.shape[1] != 4 or nodes.dtype.kind not in 'iu' or any(
            not 0 <= node < nparticle for node in nodes.flat):
        raise ValueError('expected in-range integer tetrahedra (T,4)')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if not len(nodes):
        nodes = np.zeros((1, 4), np.int32)
    count = len(nodes)
    sizes = dict(timestep=(1, 3), inv_mass=(nparticle, 1), valid=(nparticle, 1), material_axes=(count, 9),
                 contraction=(count, 2), compliance=(count, 2), constraint_valid=(count, 1), multiplier=(count, 2),
                 no_response=(count, 2), bad_env=(1, 1), strain=(count, 3))
    cx = conv.Context(G)
    types = []
    for name in BINDING.reads + BINDING.writes:
        integer = name in ('valid', 'constraint_valid', 'no_response', 'bad_env')
        types.append(np.int32 if integer else np.float32)
        cx.fields[name] = cx.temp(*sizes.get(name, (nparticle, 3)), nl.int32 if integer else nl.float32)
    emit(cx, (nodes, int(iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def kernel(timestep, position, velocity, acceleration, inv_mass, valid, reference,
               material_axes, contraction, compliance, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, inv_mass, valid, reference,
                material_axes, contraction, compliance, constraint_valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], tuple(types[:inputs]), BINDING.reads, BINDING.writes)


def prepare(timestep, position, velocity, acceleration, inv_mass, reference, contraction, compliance, tets,
            valid, constraint_valid, iterations, material_axes=None):
    """Validate shared inputs and pack runtime fields for either simulator."""
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape or (
            acceleration.shape != position.shape or inv_mass.shape != position.shape[:2]
            or valid.shape != inv_mass.shape):
        raise ValueError('expected particle fields (E,P,3) and (E,P)')
    count, particles = valid.shape
    kernel = build(tets, particles, iterations)
    cells = len(tets)
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_ or constraint_valid.shape != (count, cells):
        raise ValueError('expected boolean particle and element masks')
    if contraction.shape != (count, cells, 2) or compliance.shape != contraction.shape:
        raise ValueError('expected contraction and compliance (E,T,2)')
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, inv_mass, reference,
                                                   contraction, compliance)):
        raise TypeError('expected float32 fields')
    if reference.shape != (particles, 3) or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (P,3)')
    if material_axes is None:
        material_axes = np.broadcast_to(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32), (cells, 3, 3))
    if (material_axes.shape != (cells, 3, 3) or material_axes.dtype != np.float32
            or not np.isfinite(material_axes).all()):
        raise ValueError('expected finite float32 material axes (T,3,3)')
    gram = material_axes @ material_axes.swapaxes(-1, -2)
    for index in range(3):
        for other in range(index + 1):
            if (abs(gram[:, index, other] - (index == other)) > 2.**-19).any():
                raise ValueError('expected orthonormal material axes')
    if not cells:
        material_axes = np.zeros((1, 3, 3), np.float32)
        contraction = compliance = np.zeros((count, 1, 2), np.float32)
        constraint_valid = np.zeros((count, 1), bool)
    data = SimpleNamespace(nenv=count, timestep=np.full((count, 3), step, np.float32), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, valid=valid,
                           reference=np.broadcast_to(reference, (count, particles, 3)),
                           material_axes=np.broadcast_to(material_axes, (count, *material_axes.shape)),
                           contraction=contraction, compliance=compliance, constraint_valid=constraint_valid)
    return kernel, data


def pbd_transverse_contraction(timestep, position, velocity, acceleration, inv_mass, reference, contraction,
                               compliance, tets, valid, constraint_valid, iterations, material_axes=None):
    kernel, data = prepare(timestep, position, velocity, acceleration, inv_mass, reference, contraction,
                           compliance, tets, valid, constraint_valid, iterations, material_axes)
    if not data.nenv:
        return TransverseContractionStep(position.copy(), position.copy(), velocity.copy(), compliance.copy(),
                                         position.copy(), np.empty(compliance.shape, bool), np.empty(0, bool))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    outputs = [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]
    return TransverseContractionStep(*outputs[:3], outputs[3][:, :len(tets)], outputs[4],
                                     outputs[5][:, :len(tets)].astype(bool), outputs[6][:, 0, 0].astype(bool))
