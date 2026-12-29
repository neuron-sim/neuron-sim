"""Objective material viscosity on a static tetrahedral mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_mat_mat, emit_mat_t, emit_mat_vec
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.core.fem_mass_load.kernel import _fold_rows
from neuron_sim.types import Binding


class FemViscousForce(NamedTuple):
    gradient: np.ndarray
    gradient_rate: np.ndarray
    strain_rate: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


BINDING = Binding('fem_viscous_force', ('current', 'velocity', 'bulk', 'shear', 'valid'),
                  (*FemViscousForce._fields, 'valid_out', 'bad_env'))


def _gradient(cx, nodes, tets, inverse, valid):
    vertices = cx.temp(len(tets), 12)
    cx.issue('fill', vertices, vertices, 0.)
    for row, indices in enumerate(tets.tolist()):
        for corner, node in enumerate(indices):
            for axis in range(3):
                target = vertices.rows(row, 1).cols(3 * corner + axis)
                cx.issue('copy_if', target, nodes.rows(node, 1).cols(axis), valid.rows(row, 1))
    edges = cx.temp(len(tets), 9)
    for offset in (0, 3, 6):
        cx.issue('sub', edges.cols(offset, 3), vertices.cols(offset + 3, 3), vertices.cols(0, 3))
    cx.release(vertices)
    moved = emit_mat_t(cx, edges)
    cx.release(edges)
    result = emit_mat_mat(cx, moved, inverse)
    cx.release(moved)
    return result


def _stress(cx, rate, bulk, shear, valid):
    trace = cx.binary('add', rate.cols(0), rate.cols(4))
    cx.issue('add', trace, trace, rate.cols(8))
    spherical = cx.binary('scale', trace, 0.)
    volume = cx.select(valid, bulk, 0.)
    twice = cx.select(valid, shear, 0.)
    cx.issue('scale', twice, twice, 2.)
    stress = cx.temp(*rate.shape)
    for component, columns in ((trace, (0, 4, 8)), (spherical, (1, 2, 3, 5, 6, 7))):
        pressure = cx.binary('mul', volume, component)
        mean = cx.binary('scale', component, 1. / 3.)
        for col in columns:
            entry = stress.cols(col)
            cx.issue('sub', entry, rate.cols(col), mean)
            cx.issue('mul', entry, entry, twice)
            cx.issue('add', entry, entry, pressure)
        _release(cx, pressure, mean)
    _release(cx, trace, spherical, volume, twice)
    return stress


def _bad_env(cx, fields):
    """1 when any field holds a NaN or an infinity, else 0.

    The count of non-finite entries is a sum of 0/1 values, exact in any order below 2**24, so folding
    the rows by halving (ceil(log2 rows) instructions instead of rows) gives the same flag. The tiles
    allocated and released are those of the row loop it replaces, so the live peak is unchanged.
    """
    count = cx.temp(1, 1)
    cx.issue('fill', count, count, 0.)
    for field in fields:
        exponent = cx.binary('mask_bits', field, 0x7f800000)
        cx.issue('ge', exponent, exponent, float(np.finfo(np.float32).max))
        rows = cx.temp(field.shape[0], 1)
        cx.issue('sum_cols', rows, exponent)
        cx.release(exponent)
        cx.issue('add', count, count, _fold_rows(cx, rows, 'add'))
        cx.release(rows)
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('ge', bad, count, 1.)
    cx.release(count)
    return bad


def _rate(cx, gradient, tangent, *, done=None):
    """Strain rate sym(F^T dF/dt) as a new row-major tile.

    done, when given, is called with tangent once it is read for the last time, so the caller may
    release it; it changes no operation.
    """
    transpose = emit_mat_t(cx, gradient)
    product = emit_mat_mat(cx, transpose, tangent)
    cx.release(transpose)
    if done is not None:
        done(tangent)
    rate = emit_mat_t(cx, product)
    cx.issue('add', rate, rate, product)
    cx.release(product)
    cx.issue('scale', rate, rate, .5)
    return rate


def _corner_forces(cx, local, first, geometry):
    """Write the four corner forces -V0 P grad N into the twelve columns of local."""
    for corner in range(4):
        column = emit_mat_vec(cx, first, geometry.cols(3 * corner, 3))
        force = _scale(cx, geometry.cols(12), column)
        cx.issue('copy', local.cols(3 * corner, 3), force)
        _release(cx, column, force)


def emit(cx, current, velocity, bulk, shear, valid, tets, geometry):
    """Borrow resident inputs and shape gradients; return seven fields and two diagnostics."""
    inverse = geometry.cols(3, 9)
    gradient = _gradient(cx, current, tets, inverse, valid)
    tangent = _gradient(cx, velocity, tets, inverse, valid)
    rate = _rate(cx, gradient, tangent)
    second = _stress(cx, rate, bulk, shear, valid)
    first = emit_mat_mat(cx, gradient, second)
    local = cx.temp(len(tets), 12)
    nodal = cx.temp(*current.shape)
    cx.issue('fill', nodal, nodal, 0.)
    _corner_forces(cx, local, first, geometry)
    for row, indices in enumerate(tets.tolist()):
        for corner, node in enumerate(indices):
            total = nodal.rows(node, 1)
            cx.issue('add', total, total, local.rows(row, 1).cols(3 * corner, 3))
    fields = gradient, tangent, rate, second, first, local, nodal
    bits = cx.temp(len(tets), 1, nl.int32)
    cx.issue('copy', bits, valid)
    return *fields, bits, _bad_env(cx, fields)


def build(reference, tets, G=1):
    """Specialize only the static reference mesh; viscosities remain runtime inputs."""
    volume, values = _reference(reference, tets)
    inverse = values[:, :9]
    base = -(inverse[:, :3] + inverse[:, 3:6] + inverse[:, 6:])
    cx = Context(G)
    nodes, rows = len(reference), len(tets)
    inputs = (cx.temp(nodes, 3), cx.temp(nodes, 3), cx.temp(rows, 1), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32))
    geometry = cx.temp(rows, 13)
    constants = np.broadcast_to(np.concatenate((base, inverse, -volume[:, None]), axis=1),
                                cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, tets, geometry))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(current, velocity, bulk, shear, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((current, velocity, bulk, shear, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[5], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:5], (np.float32,) * 4 + (np.int32,))


def fem_viscous_force(reference, tets, current, velocity, bulk, shear, valid=True, *, G=1):
    """Simulate the mesh and return the seven physical fields in the order of the reference."""
    program = build(reference, tets, G)
    if current.ndim != 3 or current.shape[1:] != reference.shape or velocity.shape != current.shape:
        raise ValueError('expected matching current and velocity (env, node, 3)')
    nenv, rows = len(current), len(tets)
    if bulk.shape != (rows,) or shear.shape != (rows,):
        raise ValueError('expected one viscosity per tetrahedron')
    if any(field.dtype != np.float32 for field in (current, velocity, bulk, shear)):
        raise TypeError('expected float32 states and viscosities')
    valid = np.broadcast_to(valid, (nenv, rows))
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean validity')
    data = SimpleNamespace(nenv=nenv, current=current, velocity=velocity, valid=valid,
                           bulk=np.broadcast_to(bulk, valid.shape), shear=np.broadcast_to(shear, valid.shape))
    fields = FemViscousForce(*(np.empty((nenv, rows, 3, 3), np.float32) for _ in range(5)),
                             np.empty((nenv, rows, 4, 3), np.float32), np.zeros_like(current))
    if rows:
        width = 128 * G
        for batch, args in enumerate(program.batches(data)):
            for target, result in zip(fields, program.simulate_batch(*args)[:7], strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
    return fields
