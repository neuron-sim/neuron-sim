"""Two-sided cloth loads with static triangle connectivity and runtime node states."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding

BINDING = Binding('cloth_aero_load',
                  ('position', 'velocity', 'wind', 'density', 'normal_coeff', 'tangent_coeff', 'active'),
                  ('area', 'normal', 'relative_wind', 'face_force', 'node_force', 'valid'))


def _distinct(elements):
    """True when no node is named twice in ``elements`` (rows of node numbers)."""
    nodes = [int(node) for element in elements for node in element]
    return len(set(nodes)) == len(nodes)


def _masked(cx, mask, vector, result=None):
    if result is None:
        result = cx.temp(*vector.shape)
    cx.issue('fill', result, result, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _corner(cx, field, indices, mask):
    gathered = conv.gather_static(cx, field, indices)
    result = _masked(cx, mask, gathered)
    cx.release(gathered)
    return result


def _geometry(cx, corners):
    fields = cx.fields
    origin, first, second = (_corner(cx, fields['position'], indices, fields['active']) for indices in corners)
    cx.issue('sub', first, first, origin)
    cx.issue('sub', second, second, origin)
    cx.release(origin)
    cross = emit_cross(cx, first, second)
    _release(cx, first, second)
    length = _norm(cx, cross)
    cx.issue('scale', fields['area'], length, 0.5)
    zero = cx.binary('fill', length, 0.)
    cx.issue('greater', fields['valid'], fields['area'], zero)
    cx.release(zero)
    inverse = emit_recip_or(cx, length, fields['valid'], 0., steps=0,
                            seed=lambda ctx, value: ctx.binary('recip_exact', value))
    unit = _scale(cx, inverse, cross)
    _release(cx, length, inverse, cross)
    _masked(cx, fields['valid'], unit, fields['normal'])
    cx.release(unit)


def _relative_wind(cx, corners):
    fields = cx.fields
    wind = _masked(cx, fields['valid'], fields['wind'])
    relative = fields['relative_wind']
    for index, indices in enumerate(corners):
        velocity = _corner(cx, fields['velocity'], indices, fields['valid'])
        if index == 0:
            cx.issue('sub', relative, wind, velocity)
        else:
            cx.issue('sub', velocity, wind, velocity)
            cx.issue('add', relative, relative, velocity)
        cx.release(velocity)
    cx.release(wind)
    cx.issue('scale', relative, relative, 1 / 3)


def emit(cx, faces):
    """Write six resident output fields, accumulating corners in face order."""
    fields = cx.fields
    corners = tuple(zip(*faces, strict=True))
    _geometry(cx, corners)
    _relative_wind(cx, corners)
    normal, relative = fields['normal'], fields['relative_wind']
    speed = emit_dot3(cx, relative, normal)
    tangent = _scale(cx, speed, normal)
    cx.issue('sub', tangent, relative, tangent)
    pressure, drag, factor = (cx.select(fields['valid'], fields[name], 0.)
                              for name in ('normal_coeff', 'tangent_coeff', 'density'))
    magnitude = cx.binary('abs', speed)
    cx.issue('mul', pressure, pressure, speed)
    cx.issue('mul', pressure, pressure, magnitude)
    _release(cx, magnitude, speed)
    length = _norm(cx, tangent)
    cx.issue('mul', drag, drag, length)
    cx.release(length)
    cx.issue('scale', factor, factor, 0.5)
    cx.issue('mul', factor, factor, fields['area'])
    force = fields['face_force']
    for axis in range(3):
        component = force.cols(axis)
        cx.issue('mul', component, pressure, normal.cols(axis))
        cx.issue('mul', tangent.cols(axis), drag, tangent.cols(axis))
        cx.issue('add', component, component, tangent.cols(axis))
        cx.issue('mul', component, component, factor)
    _release(cx, pressure, drag, factor, tangent)
    share = cx.binary('scale', force, 1 / 3)
    nodes = fields['node_force']
    cx.issue('fill', nodes, nodes, 0.)
    if _distinct(faces):
        # each node is the corner of one face: its one share is added whatever the order, a run of rows at a time
        for indices in corners:
            conv.scatter_add_static(cx, nodes, indices, share)
    else:
        for index, face in enumerate(faces):
            for vertex in face:
                target = nodes.rows(int(vertex), 1)
                cx.issue('add', target, target, share.rows(index, 1))
    cx.release(share)


def build(faces, nvertex, G=1):
    """Build one fixed mesh; all per-face inputs are dense, including activity."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu' or not len(faces):
        raise ValueError('expected nonempty integer faces (face, 3)')
    if any(not 0 <= int(vertex) < nvertex for vertex in faces.flat):
        raise IndexError('face vertex out of bounds')
    cx = conv.Context(G)
    vectors = ('position', 'velocity', 'wind', 'normal', 'relative_wind', 'face_force', 'node_force')
    for name in (*BINDING.reads, *BINDING.writes):
        rows = nvertex if name in ('position', 'velocity', 'node_force') else len(faces)
        width = 3 if name in vectors else 1
        dtype = nl.int32 if name in ('active', 'valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, faces)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, wind, density, normal_coeff, tangent_coeff, active):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (position, velocity, wind, density, normal_coeff, tangent_coeff, active)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(BINDING.reads)], (np.float32,) * 6 + (np.int32,))
