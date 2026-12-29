"""Orthotropic membrane on a static material mesh, with dynamic stiffness.

``tension_field=True`` relaxes the material stress as ``cloth_tension_field`` does (its emitter, ``_relax``) before
the forces: the energies stay unrelaxed and the forces are the tension-only forces, as in the reference.
"""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.cloth_tension_field.kernel import _relax
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.core.surface_tangent_green_strain import emit as emit_strain
from neuron_sim.types import Binding


class ClothOrthotropic(NamedTuple):
    warp_energy: np.ndarray
    weft_energy: np.ndarray
    shear_energy: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_orthotropic', ('current', 'warp', 'weft', 'shear'), ClothOrthotropic._fields)


def _material(cx, reference, valid):
    count = reference.shape[0]
    first, second = cx.temp(count, 3), cx.temp(count, 3)
    for edge, offset in ((first, 2), (second, 4)):
        cx.issue('sub', edge.cols(0, 2), reference.cols(offset, 2), reference.cols(0, 2))
        cx.issue('fill', edge.cols(2), edge.cols(2), 0.)
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    area = cx.binary('abs', det)
    threshold, length = _norm(cx, first), _norm(cx, second)
    cx.issue('mul', threshold, threshold, length)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    cx.issue('greater', valid, area, threshold)
    cx.release(threshold)
    cx.release(length)
    cx.issue('scale', area, area, 0.5)
    reciprocal = emit_recip_or(cx, det, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    inverse = cx.temp(count, 4)
    for index, entry in enumerate((second.cols(1), second.cols(0), first.cols(1), first.cols(0))):
        cx.issue('mul', inverse.cols(index), entry, reciprocal)
        if index in (1, 2):
            cx.issue('neg', inverse.cols(index), inverse.cols(index))
    for tile in (first, second, det, reciprocal):
        cx.release(tile)
    return inverse, area


def _combine(cx, dst, left, right, first, second):
    term = cx.binary('mul', right, second)
    cx.issue('mul', dst, left, first)
    cx.issue('add', dst, dst, term)
    cx.release(term)


def _tension_field(cx, stress, plain, area, valid):
    """Replace the area-weighted stress with the area-weighted effective stress of the material stress ``plain``.

    ``plain`` holds the stress without the area factor as a symmetric (2, 2) row (warp, shear, shear, weft);
    ``stress`` holds (warp, weft, shear) columns, the layout of the force assembly.
    """
    cx.issue('copy', plain.cols(2), plain.cols(1))
    principal, projector, effective = _relax(cx, plain, valid)
    for tile in (principal, projector, plain):
        cx.release(tile)
    for index, column in enumerate((0, 3, 1)):
        cx.issue('mul', stress.cols(index), effective.cols(column), area)
    cx.release(effective)


def emit(cx, faces, reference, *, tension_field=False):
    count = len(faces)
    current = cx.fields['current']
    valid = cx.fields['valid']
    inverse, area = _material(cx, reference, valid)
    origin = gather_static(cx, current, faces[:, 0])
    edges = []
    for indices in faces.T[1:]:
        edge = gather_static(cx, current, indices)
        cx.issue('sub', edge, edge, origin)
        edges.append(edge)
    cx.release(origin)
    gradient = cx.temp(count, 6)
    for axis in range(3):
        for mode in range(2):
            _combine(cx, gradient.cols(2 * axis + mode), edges[0].cols(axis), edges[1].cols(axis),
                     inverse.cols(mode), inverse.cols(2 + mode))
    for edge in edges:
        cx.release(edge)

    strain = emit_strain(cx, gradient, valid)
    cx.issue('scale', strain.cols(1), strain.cols(1), 2.)
    stress = cx.temp(count, 3)
    plain = cx.temp(count, 4) if tension_field else None
    for index, (name, column) in enumerate(zip(BINDING.reads[1:], (0, 3, 1), strict=True)):
        mode = strain.cols(column)
        value = stress.cols(index)
        energy = cx.fields[name + '_energy']
        cx.issue('mul', value, cx.fields[name], mode)
        if plain is not None:
            # the stress without the area factor, (0, 0), (1, 1) and (0, 1) of the symmetric row
            cx.issue('copy', plain.cols(column), value)
        cx.issue('mul', value, value, area)
        cx.issue('scale', energy, value, 0.5)
        cx.issue('mul', energy, energy, mode)
    cx.release(strain)
    if plain is not None:
        _tension_field(cx, stress, plain, area, valid)
    cx.release(area)

    corners = [cx.temp(count, 3) for _ in range(3)]
    flux = cx.temp(count, 2)
    for axis in range(3):
        tangent = gradient.cols(2 * axis, 2)
        for mode, pair in enumerate(((0, 2), (2, 1))):
            _combine(cx, flux.cols(mode), tangent.cols(0), tangent.cols(1), stress.cols(pair[0]), stress.cols(pair[1]))
        for row in range(2):
            _combine(cx, corners[row + 1].cols(axis), flux.cols(0), flux.cols(1),
                     inverse.cols(2 * row), inverse.cols(2 * row + 1))
    for tile in (flux, stress, gradient, inverse):
        cx.release(tile)
    cx.issue('add', corners[0], corners[1], corners[2])
    for corner in corners[1:]:
        cx.issue('neg', corner, corner)
    force = cx.fields['force']
    for face in range(count):
        for index, corner in enumerate(corners):
            cx.issue('copy', force.rows(3 * face + index, 1), corner.rows(face, 1))
    for corner in corners:
        cx.release(corner)
    nodes = cx.fields['node_force']
    cx.issue('fill', nodes, nodes, 0.)
    scatter_add_static(cx, nodes, faces.ravel(), force)


def build(reference, faces, nvertex, G=1, *, tension_field=False):
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if (faces < 0).any() or (faces >= nvertex).any():
        raise IndexError('face vertex out of bounds')
    count = len(faces)
    if reference.shape != (count, 3, 2):
        raise ValueError('expected material coordinates (face, 3, 2)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 coordinates')
    cx = Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        if name in ('current', 'node_force'):
            cx.fields[name] = cx.temp(nvertex, 3)
        elif name == 'force':
            cx.fields[name] = cx.temp(3 * count, 3)
        else:
            cx.fields[name] = cx.temp(count, 1)
    material = cx.temp(count, 6)
    reference_slot = material.slot
    output_slots = tuple(cx.fields[name].slot for name in BINDING.writes)
    constants = np.broadcast_to(reference.reshape(count, 6), cx.shapes[reference_slot]).copy()
    emit(cx, faces, material, tension_field=tension_field)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(cx.fields) + 1

    @nki.jit
    def kernel(current, warp, weft, shear):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((current, warp, weft, shear)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[reference_slot], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        outputs = []
        for index in output_slots:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel, shapes[:4])


def cloth_orthotropic(reference, current, faces, warp, weft, shear, *, tension_field=False, G=1):
    if current.ndim != 3 or current.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if current.dtype != np.float32:
        raise TypeError('expected float32 coordinates')
    nenv, nvertex = current.shape[:2]
    program = build(reference, faces, nvertex, G, tension_field=tension_field)
    shape = (nenv, len(faces))
    data = SimpleNamespace(nenv=nenv, current=current)
    for name, value in zip(BINDING.reads[1:], (warp, weft, shear), strict=True):
        field = np.broadcast_to(np.asarray(value, np.float32), shape)
        if (field < 0).any():
            raise ValueError('expected nonnegative stiffness')
        setattr(data, name, field)
    result = ClothOrthotropic(*(np.empty(shape, np.float32) for _ in range(3)),
                              np.empty((*shape, 3, 3), np.float32), np.zeros_like(current), np.empty(shape, bool))
    if len(faces):
        batch = 128 * G
        for start, args in zip(range(0, nenv, batch), program.batches(data), strict=True):
            for field, output in zip(result, program.simulate_batch(*args), strict=True):
                chunk = field[start:start + batch]
                chunk[:] = output.reshape(batch, *field.shape[1:])[:len(chunk)]
    return result
