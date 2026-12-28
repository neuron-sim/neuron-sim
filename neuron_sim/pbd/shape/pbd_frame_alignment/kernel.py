"""Resident Jacobi projection of weighted material frames, each group scaled by its nodes' group count."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import _join, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.pbd.shape.pbd_cluster_targets.kernel import _choose, _scratch
from neuron_sim.pbd.boundary.pbd_orientation_anchor.kernel import _predict, _scale
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('pbd_frame_alignment',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'weights',
                   'target_frame', 'locked', 'valid', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'frame', 'error', 'gradient', 'correction'))
EPS = 2. ** -23


def _root(cx, square):
    safe = cx.select(cx.binary('greater', square, cx.binary('fill', square, 0.)), square, 1.)
    inverse = emit_rsqrt(cx, safe)
    return cx.binary('mul', square, inverse), inverse


def _material(cx, nodes):
    fields = cx.fields
    op = cx.binary
    one = op('fill', fields['constraint_valid'], 1.)
    enabled = cx.select(fields['constraint_valid'], one, 0.)
    for indices in nodes.T:
        enabled = cx.select(conv.gather_static(cx, fields['valid'], indices), enabled, 0.)
    locks = [cx.select(fields['locked'].cols(axis), enabled, 0.) for axis in range(2)]
    enabled = op('ge', op('add', *locks), 1.)
    target = [_choose(cx, mask, fields['target_frame'].cols(3 * axis, 3)) for axis, mask in enumerate(locks)]
    masses, coeff = [], []
    reach = op('fill', enabled, 0.)
    for index, indices in enumerate(nodes.T):
        masses.append(cx.select(enabled, conv.gather_static(cx, fields['inv_mass'], indices), 0.))
        weights = [cx.select(enabled, fields['weights'].cols(index + row * nodes.shape[1]), 0.) for row in range(3)]
        coeff.append([op('sub', weight, weights[0]) for weight in weights[1:]])
        # A regular group's Jacobian moves this node when it is mobile with a nonzero first-edge coefficient
        # (pitch and yaw) or, with the second axis locked, a nonzero second-edge coefficient (roll).
        lever = op('add', op('abs', coeff[-1][0]), op('mul', locks[1], op('abs', coeff[-1][1])))
        cx.issue('add', reach, reach, op('mul', op('gt', masses[-1], 0.), op('gt', lever, 0.)))
    return locks, target, masses, coeff, op('gt', reach, 0.)


def _geometry(cx, nodes, coeff):
    op = cx.binary
    points = cx.fields['position']
    origin = conv.gather_static(cx, points, nodes[:, 0])
    edges = [op('fill', origin, 0.) for _ in range(2)]
    for index in range(1, len(coeff)):
        with _scratch(cx):
            arm = op('sub', conv.gather_static(cx, points, nodes[:, index]), origin)
            for edge, factor in zip(edges, coeff[index], strict=True):
                cx.issue('add', edge, edge, _scale(cx, arm, factor))
    first, second = edges
    _, inverse = _root(cx, emit_dot3(cx, first, first))
    primary = _scale(cx, first, inverse)
    cross = emit_cross(cx, primary, second)
    height, reciprocal = _root(cx, emit_dot3(cx, cross, cross))
    length, _ = _root(cx, emit_dot3(cx, second, second))
    regular = op('greater', height, op('scale', length, 8 * EPS))
    primary = _choose(cx, regular, primary)
    normal = _choose(cx, regular, _scale(cx, cross, reciprocal))
    secondary = _choose(cx, regular, emit_cross(cx, normal, primary))
    along = emit_dot3(cx, primary, second)
    slope = [cx.select(regular, op('mul', head, inverse), 0.) for head, _ in coeff]
    tilt = [cx.select(regular, op('mul', op('sub', side, op('mul', along, rate)), reciprocal), 0.)
            for rate, (_, side) in zip(slope, coeff, strict=True)]
    return (primary, secondary, normal), regular, slope, tilt


def _rotation(cx, axes, target, locks):
    """Log of the local rotation, with a deterministic axis at the antipode."""
    op = cx.binary
    first, second = [_join(cx, *(emit_dot3(cx, row, axis) for axis in axes)) for row in target]
    third = emit_cross(cx, first, second)
    both = op('mul', *locks)
    diagonal = [row.cols(index) for index, row in enumerate((first, second, third))]
    trace = op('add', op('add', *diagonal[:2]), diagonal[2])
    cosine = cx.select(both, op('scale', op('offset', trace, -1.), .5), op('add', *diagonal[:2]))
    single = [second.cols(2), op('neg', first.cols(2)), op('sub', first.cols(1), second.cols(0))]
    skew = [op('sub', second.cols(2), third.cols(1)), op('sub', third.cols(0), first.cols(2)), single[2]]
    turn = _join(cx, *(cx.select(both, op('scale', skew[col], .5), single[col]) for col in range(3)))
    sine, _ = _root(cx, emit_dot3(cx, turn, turn))
    best = diagonal[0]
    pivot = op('copy', first)
    cx.issue('offset', pivot.cols(0), best, 1.)
    for index, row in enumerate((second, third), start=1):
        candidate = op('copy', row)
        cx.issue('offset', candidate.cols(index), row.cols(index), 1.)
        larger = op('greater', diagonal[index], best)
        pivot = _choose(cx, larger, candidate, pivot)
        best = cx.select(larger, diagonal[index], best)
    fallback = _join(cx, locks[1], locks[0], op('fill', both, 0.))
    reverse = _choose(cx, op('lt', cosine, 0.), _choose(cx, both, pivot, fallback))
    turn = _choose(cx, op('le', sine, 8 * EPS), reverse, turn)
    _, inverse = _root(cx, emit_dot3(cx, turn, turn))
    return _scale(cx, turn, op('mul', emit_atan2(cx, sine, cosine), inverse))


def _solve(cx, axes, slope, tilt, masses, locks, rotation):
    """Diagonalize the two normal rows by a Jacobi rotation; yaw is orthogonal.

    The common normalization of the rotated rows cancels in J^+ b. Measure
    their norms after rotation to avoid subtracting nearly equal eigenvalues.
    """
    op = cx.binary

    def gram(left, right):
        result = op('fill', masses[0], 0.)
        for mass, lhs, rhs in zip(masses, left, right, strict=True):
            with _scratch(cx):
                cx.issue('add', result, result, op('mul', mass, op('mul', lhs, rhs)))
        return result

    roll = [cx.select(locks[1], value, 0.) for value in tilt]
    pitch = [cx.select(locks[0], op('neg', value), 0.) for value in slope]
    gap = op('sub', gram(roll, roll), gram(pitch, pitch))
    coupling = op('scale', gram(roll, pitch), 2.)
    radius, _ = _root(cx, op('add', op('mul', gap, gap), op('mul', coupling, coupling)))
    denom = op('add', op('abs', gap), radius)
    zero = op('fill', gap, 0.)
    tangent = op('mul', coupling, emit_recip_or(cx, denom, op('greater', denom, zero), 0.))
    tangent = cx.select(op('lt', gap, 0.), op('neg', tangent), tangent)

    def rotate(left, right):
        return op('add', left, op('mul', tangent, right)), op('sub', right, op('mul', tangent, left))

    rows = list(zip(*(rotate(left, right) for left, right in zip(roll, pitch, strict=True)), strict=True))
    rhs = rotate(rotation.cols(0), rotation.cols(1))
    energy = [gram(row, row) for row in rows]
    yaw = gram(slope, slope)
    scale = op('offset', op('mul', tangent, tangent), 1.)
    largest = cx.select(op('greater', *energy), *energy)
    scaled_yaw = op('mul', yaw, scale)
    largest = cx.select(op('greater', largest, scaled_yaw), largest, scaled_yaw)
    cutoff = op('scale', largest, (3 * len(masses) * EPS) ** 2)
    dual = [op('mul', value, emit_recip_or(cx, norm, op('greater', norm, cutoff), 0.))
            for value, norm in zip(rhs, energy, strict=True)]
    spin = op('mul', rotation.cols(2), emit_recip_or(cx, yaw, op('greater', scaled_yaw, cutoff), 0.))
    moves = []
    for index, mass in enumerate(masses):
        normal = op('add', *(op('mul', rows[row][index], dual[row]) for row in range(2)))
        delta = emit_scale_add(cx, _scale(cx, axes[2], normal), op('mul', slope[index], spin), axes[1])
        moves.append(_scale(cx, delta, mass))
    return moves


def _commit(cx, nodes, moves, moving, solved):
    """Scale each group's jointly solved displacement by the reciprocal of the largest solved-group count among its
    nodes, then move every node by the sum of its groups' scaled displacements."""
    position = cx.fields['position']
    count = cx.binary('fill', cx.fields['inv_mass'], 0.)
    emit_count(cx, count, solved, nodes)
    factor = emit_row_scale(cx, count, nodes)
    moves = [_scale(cx, move, factor) for move in moves]
    total = cx.binary('fill', position, 0.)
    for index, move in enumerate(moves):
        block = cx.fields['correction'].cols(3 * index, 3)
        cx.issue('add', block, block, move)
    for group, indices in enumerate(nodes):
        for index, particle in enumerate(indices):
            part = total.rows(int(particle), 1)
            cx.issue('add', part, part, moves[index].rows(group, 1))
    updated = cx.binary('add', position, total)
    nonzero = cx.binary('greater', cx.binary('abs', total), cx.binary('fill', total, 0.))
    for col in range(3):
        mask = cx.binary('mul', moving, nonzero.cols(col))
        cx.issue('copy_if', position.cols(col), updated.cols(col), mask)


def _report(cx, axes, regular, slope, tilt, target, locks):
    primary, secondary, normal = axes
    for index, axis in enumerate(axes):
        cx.issue('copy', cx.fields['frame'].cols(3 * index, 3), axis)
    for axis in range(2):
        enabled = cx.binary('mul', regular, locks[axis])
        error = _choose(cx, enabled, cx.binary('sub', axes[axis], target[axis]))
        cx.issue('copy', cx.fields['error'].cols(3 * axis, 3), error)
        for index, rate in enumerate(slope):
            with _scratch(cx):
                yaw = _scale(cx, secondary, rate)
                other = _scale(cx, normal, tilt[index] if axis else rate)
                for col in range(3):
                    with _scratch(cx):
                        if axis:
                            value = cx.binary('sub', _scale(cx, other, normal.cols(col)),
                                              _scale(cx, yaw, primary.cols(col)))
                        else:
                            value = emit_scale_add(cx, _scale(cx, yaw, secondary.cols(col)), normal.cols(col), other)
                        offset = ((3 * axis + col) * len(slope) + index) * 3
                        cx.issue('copy', cx.fields['gradient'].cols(offset, 3), _choose(cx, enabled, value))


def emit(cx, model, constants):
    nodes, iterations = model
    fields = cx.fields
    with _scratch(cx):
        original = cx.binary('copy', fields['position'])
        moving = _predict(cx)
        cx.issue('copy', fields['position'], fields['predicted_position'])
        cx.issue('fill', fields['correction'], fields['correction'], 0.)
        locks, target, masses, coeff, reach = _material(cx, nodes)
        for _ in range(iterations):
            with _scratch(cx):
                axes, regular, slope, tilt = _geometry(cx, nodes, coeff)
                rotation = _rotation(cx, axes, target, locks)
                moves = _solve(cx, axes, slope, tilt, masses, locks, rotation)
                _commit(cx, nodes, moves, moving, cx.binary('mul', regular, reach))
        _report(cx, *_geometry(cx, nodes, coeff), target, locks)
        displacement = cx.binary('sub', fields['position'], _choose(cx, fields['valid'], original))
        step = cx.binary('mul_rows', cx.binary('fill', displacement, 1.), fields['timestep'])
        speed = emit_div(cx, displacement, step, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
        cx.issue('copy', fields['velocity'], _choose(cx, moving, speed))


def build(nodes, nparticle, iterations, G=1):
    """Specialize the incidence table and round count, never the geometry."""
    nodes = np.asarray(nodes)
    if (nodes.ndim != 2 or not len(nodes) or nodes.shape[1] < 3 or nodes.dtype.kind not in 'iu'
            or any(not 0 <= index < nparticle for index in nodes.flat)):
        raise ValueError('expected nonempty groups of in-range nodes')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    groups, width = nodes.shape
    cx = conv.Context(G)
    sizes = dict(timestep=(1, 3), inv_mass=(nparticle, 1), valid=(nparticle, 1), weights=(groups, 3 * width),
                 target_frame=(groups, 6), locked=(groups, 2), constraint_valid=(groups, 1), frame=(groups, 9),
                 error=(groups, 6), gradient=(groups, 18 * width), correction=(groups, 3 * width))
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        dtype = nl.int32 if name in ('valid', 'locked', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (nparticle, 3)), dtype)
    emit(cx, (nodes, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def alignment(timestep, position, velocity, acceleration, inv_mass, weights, target_frame, locked,
                  valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, weights,
                                       target_frame, locked, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       alignment, shapes[:len(BINDING.reads)], (np.float32,) * 7 + (np.int32,) * 3)
