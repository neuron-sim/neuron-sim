"""Resident bilayer targets and simultaneous compliant dihedral projection, each hinge scaled by its nodes' hinge
count."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.pbd.core.pbd_dihedral.kernel import _geometry, _recover
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding


class BilayerStep(NamedTuple):
    rest_angle: np.ndarray
    curvature: np.ndarray
    target_angle: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray


BINDING = Binding('pbd_bilayer_curvature',
                  ('timestep', 'position', 'predicted_position', 'inv_mass', 'temperature',
                   'reference_temperature', 'expansion', 'thickness', 'dual_length', 'rest_angle',
                   'compliance', 'valid', 'constraint_valid'), BilayerStep._fields)


def _thermal(cx, enabled):
    fields = cx.fields
    strain = cx.binary('sub', fields['temperature'], fields['reference_temperature'])
    cx.issue('mul', strain, strain, fields['expansion'])
    difference = cx.binary('sub', strain.cols(1), strain.cols(0))
    cx.release(strain)
    spacing = cx.select(enabled, fields['thickness'], 1.)
    ratio = emit_div(cx, difference, spacing)
    curvature = cx.select(enabled, ratio, 0.)
    _release(cx, difference, spacing, ratio)
    offset = cx.binary('mul', curvature, fields['dual_length'])
    cx.issue('add', offset, fields['rest_angle'], offset)
    target = cx.select(enabled, offset, fields['rest_angle'])
    cx.release(offset)
    return curvature, target


def _project(cx, hinges, enabled, weights, alpha, multiplier):
    fields = cx.fields
    points = [conv.gather_static(cx, fields['projected_position'], indices) for indices in hinges.T]
    active, gradients = _geometry(cx, points, enabled)
    response = cx.binary('fill', active, 0.)
    for weight, gradient in zip(weights, gradients, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    cx.issue('add', response, response, alpha)
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    cx.issue('mul', active, active, positive)
    count = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, count, active, hinges)
    divisor = cx.select(active, response, 1.)
    residual = cx.binary('mul', alpha, multiplier)
    cx.issue('add', residual, fields['error'], residual)
    cx.issue('neg', residual, residual)
    numerator = cx.select(active, residual, 0.)
    _release(cx, active, positive, zero, response, residual)
    change = emit_div(cx, numerator, divisor)
    _release(cx, numerator, divisor)
    # A hinge's change is scaled by the reciprocal of the largest solved-hinge count among its nodes, for the
    # multiplier, the reaction and the motion alike.
    scale = emit_row_scale(cx, count, hinges)
    cx.release(count)
    cx.issue('mul', change, change, scale)
    cx.release(scale)
    cx.issue('add', multiplier, multiplier, change)
    impulses = [_scale(cx, change, gradient) for gradient in gradients]
    _release(cx, change, *gradients)
    total = cx.binary('fill', fields['projected_position'], 0.)
    for slot, nodes in enumerate(hinges):
        for node, impulse in zip(nodes, impulses, strict=True):
            row = total.rows(int(node), 1)
            cx.issue('add', row, row, impulse.rows(slot, 1))
    _release(cx, *impulses)
    return total


def _commit(cx, total, points, mass, fixed, reaction, dt_squared):
    """Move each dynamic node by its summed (row-scaled) correction; the support reaction takes the same impulse."""
    correction = _scale(cx, mass, total)
    updated = cx.binary('add', points, correction)
    magnitude = cx.binary('abs', correction)
    zero = cx.binary('fill', points, 0.)
    changed = cx.binary('greater', magnitude, zero)
    cx.issue('copy_if', points, updated, changed)
    _release(cx, correction, updated, magnitude, zero, changed)
    force = emit_div(cx, total, dt_squared)
    cx.issue('sub', force, reaction, force)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), force.cols(axis), fixed)
    _release(cx, total, force)


def emit(cx, model, constants=()):
    hinges, iterations = model
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    fixed = cx.select(dynamic, zero, fields['valid'])
    cx.release(zero)
    points = cx.binary('fill', fields['position'], 0.)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), fields['position'].cols(axis), fields['valid'])
        cx.issue('copy_if', points.cols(axis), fields['predicted_position'].cols(axis), dynamic)
    enabled = cx.binary('copy', fields['constraint_valid'])
    for indices in hinges.T:
        if len(indices):
            valid = conv.gather_static(cx, fields['valid'], indices)
            cx.issue('mul', enabled, enabled, valid)
            cx.release(valid)
    curvature, target = _thermal(cx, enabled)
    multiplier = cx.binary('fill', enabled, 0.)
    reaction = cx.binary('fill', points, 0.)
    velocity = cx.temp(*points.shape)
    cx.fields = dict(fields, projected_position=points, recovered_velocity=velocity, rest_angle=target)
    if iterations and len(hinges):
        scratch = {name: cx.temp(len(hinges), 1) for name in ('active', 'angle', 'error')}
        cx.fields.update(scratch)
        weights = [conv.gather_static(cx, mass, indices) for indices in hinges.T]
        square = cx.binary('mul', fields['timestep'])
        step = cx.binary('fill', enabled, 1.)
        cx.issue('mul_rows', step, step, square.cols(0))
        compliance = cx.select(enabled, fields['compliance'], 0.)
        alpha = emit_div(cx, compliance, step)
        dt_squared = cx.binary('fill', points, 1.)
        cx.issue('mul_rows', dt_squared, dt_squared, square)
        _release(cx, step, square, compliance)
        for _ in range(iterations):
            total = _project(cx, hinges, enabled, weights, alpha, multiplier)
            _commit(cx, total, points, mass, fixed, reaction, dt_squared)
        _release(cx, alpha, dt_squared, *weights, *scratch.values())
    _release(cx, mass, enabled, fixed)
    _recover(cx, dynamic)
    cx.fields = fields
    return fields['rest_angle'], curvature, target, points, velocity, multiplier, reaction


def build(hinges, nparticle, iterations=1, G=1):
    hinges = np.asarray(hinges)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinge quadruples')
    if (hinges < 0).any() or (hinges >= nparticle).any():
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    rows = max(1, len(hinges))
    sizes = [(1, 3), (nparticle, 3), (nparticle, 3), (nparticle, 1), *[(rows, 2)] * 3,
             *[(rows, 1)] * 4, (nparticle, 1), (rows, 1)]
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('valid', 'constraint_valid') else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, (hinges, iterations)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(timestep, position, predicted_position, inv_mass, temperature, reference_temperature,
               expansion, thickness, dual_length, rest_angle, compliance, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, position, predicted_position, inv_mass, temperature, reference_temperature,
                  expansion, thickness, dual_length, rest_angle, compliance, valid, constraint_valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(sizes)], (np.float32,) * 11 + (np.int32,) * 2)


def pbd_bilayer_curvature(timestep, position, predicted_position, inv_mass, temperature,
                          reference_temperature, expansion, thickness, dual_length, rest_angle,
                          compliance, hinges, valid, constraint_valid, iterations, *, G=1, launch=None):
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or predicted_position.shape != position.shape:
        raise ValueError('expected matching (E,P,3) positions')
    count, particles = position.shape[:2]
    program = build(hinges, particles, iterations, G)
    shape = count, len(hinges)
    layers = temperature, reference_temperature, expansion
    materials = thickness, dual_length, rest_angle, compliance
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape:
        raise ValueError('expected particle fields')
    if any(field.shape != (*shape, 2) for field in layers):
        raise ValueError('expected two layers per hinge')
    if any(field.shape != shape for field in (*materials, constraint_valid)):
        raise ValueError('expected hinge fields')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if any(field.dtype != np.float32 for field in (position, predicted_position, inv_mass, *layers, *materials)):
        raise TypeError('expected float32 inputs')
    active = constraint_valid & valid[:, hinges].all(axis=-1)
    if (not np.isfinite(position[valid]).all() or not np.isfinite(predicted_position[valid & (inv_mass > 0)]).all()
            or not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any()):
        raise ValueError('invalid particle state')
    if (any(not np.isfinite(field[active]).all() for field in (*layers, *materials))
            or (thickness[active] <= 0).any() or (dual_length[active] <= 0).any() or (compliance[active] < 0).any()):
        raise ValueError('invalid active material')
    if not len(hinges):
        layers = (np.zeros((count, 1, 2), np.float32),) * 3
        materials = (np.zeros((count, 1), np.float32),) * 4
        constraint_valid = np.zeros((count, 1), bool)
    inputs = (np.full((count, 3), dt), position, predicted_position, inv_mass, *layers, *materials,
              valid, constraint_valid)
    data = SimpleNamespace(nenv=count, **dict(zip(BINDING.reads, inputs, strict=True)))
    results = BilayerStep(*(np.empty_like(field) for field in
                            (rest_angle, rest_angle, rest_angle, position, position, rest_angle, position)))
    for batch, args in enumerate(program.batches(data)):
        values = program.simulate_batch(*args) if launch is None else launch(program, *args)
        start = batch * 128 * G
        for output, value in zip(results, values, strict=True):
            dest = output[start:start + 128 * G]
            if dest.size:
                dest[:] = value.reshape(128 * G, *dest.shape[1:])[:len(dest)]
    if not np.isfinite(results.target_angle[active]).all():
        raise ValueError('nonfinite thermal target')
    return results
