"""Fused Jacobi volume step on resident particle and tetrahedron tiles, each element scaled by its nodes' count."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_volume import kernel as pbd_volume
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pbd_volume_step',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'rest_volume', 'strength', 'valid'),
                  ('projected_position', 'recovered_velocity', 'residual', 'solvable'))


def _vector_seed(cx, value):
    return cx.binary('recip_exact', value)


def _project(cx, nodes, iterations):
    fields = cx.fields
    position = fields['projected_position']
    weights = [conv.gather_static(cx, fields['inv_mass'], indices) for indices in nodes.T]
    cx.fields = dict(fields, xpos=position, volume=fields['residual'])
    for step in range(iterations + 1):
        gradients = pbd_volume._geometry(cx, nodes)
        norm = cx.binary('fill', fields['residual'], 0.)
        for gradient, weight in zip(gradients, weights, strict=True):
            term = emit_dot3(cx, gradient, gradient)
            cx.issue('mul', term, term, weight)
            cx.issue('add', norm, norm, term)
            cx.release(term)
        zero = cx.binary('fill', norm, 0.)
        positive = cx.binary('greater', norm, zero)
        cx.release(zero)
        active = cx.select(fields['valid'], positive, 0.)
        cx.release(positive)
        if step == iterations:
            cx.issue('copy', fields['solvable'], active)
            cx.release(active)
            cx.release(norm)
            for gradient in gradients:
                cx.release(gradient)
            break
        safe = cx.select(active, norm, 1.)
        cx.release(norm)
        # Each element's strength is scaled by the reciprocal of the largest responsive-element count among its
        # nodes (the reference's strength * scale): a plain sum over-shoots by up to a node's element count.
        count = cx.binary('fill', fields['inv_mass'], 0.)
        emit_count(cx, count, active, nodes)
        share = emit_row_scale(cx, count, nodes)
        cx.release(count)
        cx.issue('mul', share, share, fields['strength'])
        error = cx.binary('sub', fields['rest_volume'], fields['residual'])
        cx.issue('mul', error, error, share)
        cx.release(share)
        numerator = cx.select(active, error, 0.)
        cx.release(error)
        cx.release(active)
        scale = emit_div(cx, numerator, safe, seed=_vector_seed, steps=0)
        cx.release(numerator)
        cx.release(safe)
        for gradient, weight in zip(gradients, weights, strict=True):
            factor = cx.binary('mul', weight, scale)
            for axis in range(3):
                cx.issue('mul', gradient.cols(axis), gradient.cols(axis), factor)
            cx.release(factor)
        cx.release(scale)
        total = cx.binary('fill', position, 0.)
        for cell, corners in enumerate(nodes):
            for node, move in zip(corners, gradients, strict=True):
                target = total.rows(int(node), 1)
                cx.issue('add', target, target, move.rows(cell, 1))
        for gradient in gradients:
            cx.release(gradient)
        cx.issue('add', position, position, total)
        cx.release(total)
    cx.fields = fields
    for weight in weights:
        cx.release(weight)
    cx.issue('sub', fields['residual'], fields['residual'], fields['rest_volume'])


def emit(cx, model, constants):
    nodes, iterations = model
    fields = cx.fields
    position = fields['projected_position']
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    free = cx.binary('greater', mass, zero)
    cx.release(zero)
    work = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', work, fields['velocity'], work)
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', work, fields['position'], work)
    cx.issue('copy', position, fields['position'])
    for axis in range(3):
        cx.issue('copy_if', position.cols(axis), work.cols(axis), free)
    cx.release(work)
    if len(nodes):
        _project(cx, nodes, iterations)
    inverse = emit_recip(cx, fields['timestep'], seed=_vector_seed, steps=0)
    delta = cx.binary('sub', position, fields['position'])
    cx.issue('mul_rows', delta, delta, inverse)
    cx.release(inverse)
    speed = fields['recovered_velocity']
    cx.issue('fill', speed, speed, 0.)
    for axis in range(3):
        cx.issue('copy_if', speed.cols(axis), delta.cols(axis), free)
    cx.release(delta)
    cx.release(free)


def build(endpoints, nparticle, iterations, G=1):
    """Specialize topology and iteration count; timestep is broadcast over xyz."""
    nodes = np.asarray(endpoints)
    if nodes.ndim != 2 or nodes.shape[1] != 4 or nodes.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices')
    if any(not 0 <= node < nparticle for node in nodes.flat):
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    cx = conv.Context(G)
    reads = BINDING.reads if len(nodes) else BINDING.reads[:5]
    writes = BINDING.writes if len(nodes) else BINDING.writes[:2]
    for name in (*reads, *writes):
        if name in ('valid', 'strength', 'rest_volume', 'residual', 'solvable'):
            dtype = nl.int32 if name in ('valid', 'solvable') else nl.float32
            cx.fields[name] = cx.temp(len(nodes), 1, dtype)
        else:
            cx.fields[name] = cx.temp(1 if name == 'timestep' else nparticle, 1 if name == 'inv_mass' else 3)
    emit(cx, (nodes, int(iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def step_kernel(timestep, position, velocity, acceleration, inv_mass, rest_volume=None, strength=None, valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, inv_mass, rest_volume, strength, valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        if len(outputs) == 2:
            return result[0], result[1]
        return result[0], result[1], result[2], result[3]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       step_kernel, shapes[:inputs], ((np.float32,) * 7 + (np.int32,))[:inputs], reads, writes)
