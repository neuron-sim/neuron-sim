"""Resident cloth loads and semi-implicit node update on a shared mesh."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.cloth.loads.cloth_aero_load import kernel as cloth_aero_load
from neuron_sim.cloth.core.cloth_hinge_bending import kernel as cloth_hinge_bending
from neuron_sim.cloth.core.cloth_node_step import kernel as cloth_node_step
from neuron_sim.cloth.core import surface_tangent_green_strain
from neuron_sim.primitives.vector_math.kernel import _join, _products, _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _edges, _norm
from neuron_sim.types import Binding

BINDING = Binding('cloth_full_step', (
    'position', 'velocity', 'mass', 'fixed', 'dt', 'damping', 'target_position', 'target_velocity',
    'reference', 'wind', 'density', 'normal_coeff', 'tangent_coeff', 'lame_lambda', 'lame_mu',
    'rest_angle', 'bending_stiffness',
), cloth_node_step.BINDING.writes)


def _inverse(cx, length, valid):
    return emit_recip_or(cx, length, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _gradient(cx, faces):
    reference = cx.fields['reference']
    corners = [conv.gather_static(cx, reference, indices) for indices in faces.T]
    rest = _join(cx, *corners)
    _release(cx, *corners)
    edge, side, area = _edges(cx, rest)
    cx.release(rest)
    base = _norm(cx, edge)
    threshold = _norm(cx, side)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    cx.issue('mul', threshold, base, threshold)
    valid = cx.binary('greater', area, threshold)
    cx.release(threshold)
    inverse = _inverse(cx, base, valid)
    axis = _scale(cx, inverse, edge)
    projection = emit_dot3(cx, axis, side)
    cx.release(axis)
    height = cx.binary('mul', area, inverse)
    cx.release(area)
    inv_height = _inverse(cx, height, valid)

    origin, first, second = (conv.gather_static(cx, cx.fields['position'], indices) for indices in faces.T)
    for moved, original in ((first, edge), (second, side)):
        cx.issue('sub', moved, moved, origin)
        cx.issue('sub', original, moved, original)
        cx.issue('abs', original, original)
    cx.issue('add', edge, edge, side)
    change = cx.temp(len(faces), 1)
    cx.issue('sum_cols', change, edge)
    translated = cx.binary('le', change, 0.)
    cx.issue('copy_if', valid, change, translated)
    _release(cx, origin, edge, side, change, translated)
    gradient = cx.temp(len(faces), 6)
    for axis in range(3):
        left, right = gradient.cols(2 * axis), gradient.cols(2 * axis + 1)
        cx.issue('mul', left, first.cols(axis), inverse)
        cx.issue('mul', right, left, projection)
        cx.issue('sub', right, second.cols(axis), right)
        cx.issue('mul', right, right, inv_height)
    _release(cx, first, second, inverse, inv_height)
    return gradient, valid, base, projection, height


def _corners(cx, packed, width):
    count = packed.shape[0]
    rows = cx.temp(count * width, 3)
    for row in range(count):
        for corner in range(width):
            cx.issue('copy', rows.rows(row * width + corner, 1), packed.rows(row, 1).cols(3 * corner, 3))
    return rows


def _membrane(cx, faces):
    """The membrane force at each corner, (3 F, 3): corner j of face s at row 3 s + j."""
    forces = _membrane_forces(cx, faces)
    rows = _corners(cx, forces, 3)
    cx.release(forces)
    return rows


def _membrane_forces(cx, faces):
    """The membrane forces of ``_membrane`` as (F, 9): the three corners of face s in row s."""
    gradient, valid, base, projection, height = _gradient(cx, faces)
    strain = surface_tangent_green_strain.emit(cx, gradient, valid)
    cx.release(valid)
    trace = cx.binary('add', strain.cols(0), strain.cols(3))
    cx.issue('mul', trace, trace, cx.fields['lame_lambda'])
    shear = cx.binary('scale', cx.fields['lame_mu'], 2.)
    stress = _scale(cx, shear, strain)
    for index in (0, 3):
        cx.issue('add', stress.cols(index), stress.cols(index), trace)
    _release(cx, trace, shear, strain)
    forces = cx.temp(len(faces), 9)
    origin, first, second = (forces.cols(index, 3) for index in (0, 3, 6))
    for axis in range(3):
        for column, target in enumerate((first, second)):
            _products(cx, target.cols(axis), ((gradient.cols(2 * axis + mode), stress.cols(2 * mode + column))
                                               for mode in range(2)))
        cx.issue('mul', origin.cols(axis), projection, second.cols(axis))
        cx.issue('mul', first.cols(axis), height, first.cols(axis))
        cx.issue('mul', second.cols(axis), base, second.cols(axis))
    _release(cx, gradient, stress, base, projection, height)
    cx.issue('sub', first, origin, first)
    cx.issue('scale', first, first, 0.5)
    cx.issue('scale', second, second, -0.5)
    cx.issue('add', origin, first, second)
    cx.issue('neg', origin, origin)
    return forces


def emit(cx, model):
    """Accumulate all loads from the same borrowed state before updating it."""
    nodes, faces, hinges = model
    fields = cx.fields
    if not len(faces):
        fields['external_force'] = cx.binary('fill', fields['position'], 0.)
        result = cloth_node_step.emit(cx, model)
        cx.release(fields.pop('external_force'))
        return result
    fields['triangle_force'] = _membrane(cx, faces)
    if len(hinges):
        active = cx.binary('fill', fields['rest_angle'], 1.)
        angle, energy, force, assembled, valid = cloth_hinge_bending.emit(
            cx, fields['position'], fields['rest_angle'], fields['bending_stiffness'], active, hinges.tolist())
        _release(cx, active, angle, energy, assembled, valid)
        fields['bending_force'] = _corners(cx, force, 4)
        cx.release(force)
    fields['active'] = cx.binary('fill', fields['density'], 1.)
    for name in cloth_aero_load.BINDING.writes:
        fields[name] = cx.temp(nodes if name == 'node_force' else len(faces), 1 if name in ('area', 'valid') else 3)
    cloth_aero_load.emit(cx, faces.tolist())
    fields['external_force'] = fields.pop('node_force')
    for name in ('active', 'area', 'normal', 'relative_wind', 'face_force', 'valid'):
        cx.release(fields.pop(name))
    result = cloth_node_step.emit(cx, model)
    for name in ('external_force', 'triangle_force', 'bending_force'):
        if name in fields:
            cx.release(fields.pop(name))
    return result


def build(m, G=1):
    """Specialize for (node count, face indices, hinge indices)."""
    nodes, faces, hinges = m
    for topology, width in ((faces, 3), (hinges, 4)):
        if topology.ndim != 2 or topology.shape[1] != width or topology.dtype.kind not in 'iu':
            raise ValueError(f'expected integer topology (element, {width})')
        if any(not 0 <= int(vertex) < nodes for vertex in topology.flat):
            raise IndexError('cloth node index out of bounds')
    if len(hinges) and not len(faces):
        raise ValueError('cloth hinges require faces')
    cx = conv.Context(G)
    reads = BINDING.reads if len(hinges) else BINDING.reads[:-2]
    if not len(faces):
        reads = reads[:8]
    for name in reads:
        rows = nodes
        if name in ('wind', 'density', 'normal_coeff', 'tangent_coeff', 'lame_lambda', 'lame_mu'):
            rows = len(faces)
        if name in ('rest_angle', 'bending_stiffness'):
            rows = len(hinges)
        vector = name in ('reference', 'position', 'velocity', 'target_position', 'target_velocity', 'wind')
        cx.fields[name] = cx.temp(rows, 3 if vector else 1)
    outputs = tuple(tile.slot for tile in emit(cx, m))
    shapes, ops, count = tuple(cx.shapes), tuple(cx.ops), len(reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(position, velocity, mass, fixed, dt, damping, target_position, target_velocity,
               reference=None, wind=None, density=None, normal_coeff=None, tangent_coeff=None,
               lame_lambda=None, lame_mu=None, rest_angle=None, bending_stiffness=None):
        inputs = (position, velocity, mass, fixed, dt, damping, target_position, target_velocity,
                  reference, wind, density, normal_coeff, tangent_coeff, lame_lambda, lame_mu,
                  rest_angle, bending_stiffness)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:count], input_names=reads)


def cloth_full_step(reference, faces, hinges, position, velocity, mass, fixed, dt, *, lame_lambda, lame_mu,
                    bending_stiffness, wind, density, normal_coeff, tangent_coeff, rest_angle=0.,
                    target_position=None, target_velocity=0., damping=0., G=1):
    """Run the fused float32 NKI kernel with broadcast node and element inputs."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching states (env, node, 3)')
    if reference.shape != position.shape[1:]:
        raise ValueError('expected one reference xyz per vertex')
    if any(value.dtype != np.float32 for value in (reference, position, velocity)):
        raise TypeError('expected float32 reference and states')
    nenv, nodes, _ = position.shape
    program = build((nodes, faces, hinges), G)
    fixed = np.broadcast_to(fixed, (nenv, nodes))
    if fixed.dtype != np.bool_:
        raise TypeError('expected a boolean fixed mask')

    def scalar(value, rows):
        return np.broadcast_to(np.asarray(value, np.float32), (nenv, rows))

    mass = scalar(mass, nodes)
    if not all(value > 0 for value in mass[~fixed]):
        raise ValueError('free nodes require positive mass')
    lam, mu = scalar(lame_lambda, len(faces)), scalar(lame_mu, len(faces))
    if any(shear < 0 or bulk < -shear for bulk, shear in zip(lam.flat, mu.flat, strict=True)):
        raise ValueError('expected nonnegative shear and area moduli')
    wind = np.asarray(wind, np.float32)
    if wind.shape[-1:] != (3,):
        raise ValueError('expected xyz wind')
    if wind.ndim == 2:
        wind = wind[:, None, :]
    data = SimpleNamespace(
        nenv=nenv, position=position, velocity=velocity, mass=mass, fixed=fixed, dt=scalar(dt, nodes),
        damping=scalar(damping, nodes), reference=np.broadcast_to(reference, position.shape),
        target_position=position if target_position is None else np.broadcast_to(target_position, position.shape),
        target_velocity=np.broadcast_to(target_velocity, position.shape), lame_lambda=lam, lame_mu=mu,
        wind=np.broadcast_to(wind, (nenv, len(faces), 3)), density=scalar(density, len(faces)),
        normal_coeff=scalar(normal_coeff, len(faces)), tangent_coeff=scalar(tangent_coeff, len(faces)),
        rest_angle=scalar(rest_angle, len(hinges)), bending_stiffness=scalar(bending_stiffness, len(hinges)),
    )
    result = cloth_node_step.ClothNodeStep(*(np.empty_like(position) for name in program.writes))
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for field, tile in zip(result, program.simulate_batch(*args), strict=True):
            chunk = field[start:start + 128 * G]
            chunk[:] = tile.reshape(128 * G, nodes, 3)[:len(chunk)]
    return result
