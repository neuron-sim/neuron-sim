"""NKI orthotropic cloth swelling relative to immutable dry UV coordinates."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _join, _products, _release, emit_dot3
from neuron_sim.cloth.thermal.cloth_thermal_relaxation.kernel import _forces, _material, _reference, _repeat
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothHygrostrain(NamedTuple):
    stretch: np.ndarray
    reference_metric: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    energy: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_hygrostrain', (
    'position', 'moisture', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear', 'fixed', 'enabled',
), ClothHygrostrain._fields)


def _finite(cx, field):
    exponent = cx.binary('mask_bits', field, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    if field.shape[1] == 1:
        return exponent
    result = cx.temp(field.shape[0], 1)
    cx.issue('min_cols', result, exponent)
    cx.release(exponent)
    return result


def _masked(cx, valid, field):
    mask = _repeat(cx, valid, field.shape[1])
    clean = cx.select(mask, field, 0.)
    cx.release(mask)
    return clean


def _wet(cx, dry, moisture, coefficients, valid):
    rows = dry.shape[0]
    ratios = cx.temp(rows, 2)
    zero = cx.binary('fill', moisture, 0.)
    for axis, alpha in enumerate(coefficients):
        ratio = ratios.cols(axis)
        cx.issue('mul', ratio, alpha, moisture)
        cx.issue('offset', ratio, ratio, 1.)
        positive = cx.binary('greater', ratio, zero)
        cx.issue('mul', valid, valid, positive)
        cx.release(positive)
    cx.release(zero)
    safe = _masked(cx, valid, ratios)
    cx.release(ratios)
    edges = []
    for start in (2, 4):
        edge = cx.temp(rows, 3)
        cx.issue('sub', edge.cols(0, 2), dry.cols(start, 2), dry.cols(0, 2))
        cx.issue('mul', edge.cols(0, 2), edge.cols(0, 2), safe)
        cx.issue('fill', edge.cols(2), edge.cols(2), 0.)
        edges.append(edge)
    first, second = edges
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.issue('abs', det, det)
    scale, length = _norm(cx, first), _norm(cx, second)
    cx.issue('mul', scale, scale, length)
    cx.issue('scale', scale, scale, float(np.finfo(np.float32).eps))
    cx.issue('greater', det, det, scale)
    cx.issue('mul', valid, valid, det)
    _release(cx, det, cross, scale, length)
    stretch = _masked(cx, valid, safe)
    cx.release(safe)
    entries = [emit_dot3(cx, edges[left], edges[right]) for left, right in ((0, 0), (0, 1), (1, 1))]
    metric = _join(cx, entries[0], entries[1], entries[1], entries[2])
    result = _masked(cx, valid, metric)
    _release(cx, metric, *entries, *edges)
    return stretch, result


def _elastic(cx, corners, material, stretch, valid, moduli):
    rows = valid.shape[0]
    for end in corners[1:]:
        cx.issue('sub', end, end, corners[0])
    raw = cx.temp(rows, 6)
    for axis in range(3):
        for mode in range(2):
            _products(cx, raw.cols(2 * axis + mode), ((corners[edge + 1].cols(axis), material.cols(2 * edge + mode))
                                                       for edge in range(2)))
    gradient = _masked(cx, valid, raw)
    cx.release(raw)
    strain = cx.temp(rows, 4)
    for left, right in ((0, 0), (0, 1), (1, 1)):
        entry = strain.cols(2 * left + right)
        _products(cx, entry, ((gradient.cols(2 * axis + left), gradient.cols(2 * axis + right)) for axis in range(3)))
        if left == right:
            square = cx.binary('mul', stretch.cols(left))
            cx.issue('sub', entry, entry, square)
            cx.release(square)
    cx.issue('copy', strain.cols(2), strain.cols(1))
    cx.issue('scale', strain, strain, .5)
    warp, weft, shear = moduli
    stiffness = _join(cx, warp, shear, shear, weft)
    stress = _masked(cx, valid, stiffness)
    cx.release(stiffness)
    cx.issue('scale', stress.cols(1, 2), stress.cols(1, 2), 2.)
    cx.issue('mul', stress, stress, strain)
    work = cx.binary('mul', strain, stress)
    energy = cx.temp(rows, 1)
    cx.issue('sum_cols', energy, work)
    cx.issue('mul', energy, energy, material.cols(4))
    cx.issue('scale', energy, energy, .5)
    cx.release(work)
    return gradient, strain, stress, energy


def emit(cx, faces, reference, position, moisture, alpha_warp, alpha_weft, warp, weft, shear, fixed, enabled):
    valid = _finite(cx, reference)
    dry = _masked(cx, valid, reference)
    material = _material(cx, dry)
    cx.issue('mul', valid, valid, material.cols(5))
    cx.issue('mul', valid, valid, enabled)
    corners = [gather_static(cx, position, indices) for indices in faces.T]
    for field in (moisture, alpha_warp, alpha_weft, *corners):
        finite = _finite(cx, field)
        cx.issue('mul', valid, valid, finite)
        cx.release(finite)
    nonnegative = cx.binary('ge', moisture, 0.)
    cx.issue('mul', valid, valid, nonnegative)
    cx.release(nonnegative)
    stretch, metric = _wet(cx, dry, moisture, (alpha_warp, alpha_weft), valid)
    cx.release(dry)
    gradient, strain, stress, energy = _elastic(cx, corners, material, stretch, valid, (warp, weft, shear))
    _release(cx, *corners)
    modes = _join(cx, stress.cols(0), stress.cols(3), stress.cols(1))
    force, nodes = _forces(cx, faces, position.shape[0], material, gradient, modes)
    _release(cx, modes, material, gradient)
    reaction = _masked(cx, fixed, nodes)
    cx.issue('neg', reaction, reaction)
    return stretch, metric, strain, stress, energy, force, nodes, reaction, valid


def build(reference, faces, vertices, G=1):
    coordinates = _reference(reference, faces, vertices)
    cx = Context(G)
    count = len(faces)
    inputs = [cx.temp(vertices, 3), *(cx.temp(count, 1) for _ in range(6)), cx.temp(vertices, 1), cx.temp(count, 1)]
    dry = cx.temp(count, 6)
    values = np.broadcast_to(coordinates, cx.shapes[dry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, faces, dry, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(position, moisture, alpha_warp, alpha_weft, warp, weft, shear, fixed, enabled):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((position, moisture, alpha_warp, alpha_weft, warp, weft, shear, fixed, enabled)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[9], src=_conv.shared_constant(values))
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def cloth_hygrostrain(reference, position, faces, moisture, alpha_warp, alpha_weft, warp, weft, shear,
                      fixed=False, enabled=True, *, G=1):
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if position.dtype != np.float32 or moisture.dtype != np.float32:
        raise TypeError('expected float32 coordinates and moisture')
    nenv, vertices = position.shape[:2]
    scalar = (nenv, len(faces))
    if moisture.shape != scalar:
        raise ValueError('expected moisture (env, face)')
    fixed = np.broadcast_to(fixed, position.shape[:2])
    enabled = np.broadcast_to(enabled, scalar)
    if fixed.dtype != np.bool_ or enabled.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    data = SimpleNamespace(nenv=nenv, position=position, moisture=moisture, fixed=fixed, enabled=enabled)
    for name, value in zip(BINDING.reads[2:7], (alpha_warp, alpha_weft, warp, weft, shear), strict=True):
        setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), scalar))
    matrix = (*scalar, 2, 2)
    sizes = ((*scalar, 2), matrix, matrix, matrix, scalar, (*scalar, 3, 3), position.shape, position.shape)
    result = ClothHygrostrain(*(np.empty(size, np.float32) for size in sizes), np.empty(scalar, bool))
    if not nenv or not len(faces):
        _reference(reference, faces, vertices)
        result.node_force.fill(0)
        result.reaction.fill(0)
        return result
    program = build(reference, faces, vertices, G)
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for target, output in zip(result, program.simulate_batch(*args), strict=True):
            chunk = target[start:start + 128 * G]
            chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    for field in (data.warp, data.weft, data.shear):
        values = field[result.valid]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('expected finite nonnegative stiffness')
    return result
