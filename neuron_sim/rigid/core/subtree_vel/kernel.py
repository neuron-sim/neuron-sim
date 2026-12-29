"""Subtree momentum, vectorized across bodies and independent environments."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.rigid.core.body_override_com_pos.static import body_records
from neuron_sim.rigid.core.subtree_vel.static import BINDING, MIN_MASS, coefficients

# Reads of the body-record variant: the body frame (xmat) turns the record inertia, given in body axes.
_RECORD_STATE = ('cvel', 'xipos', 'xmat', 'subtree_com')


def _cross(cx, left, right):
    """One component at a time, but all bodies and environments in parallel."""
    result = cx.temp(left.shape[0], 3)
    for col in range(3):
        first, second = (col + 1) % 3, (col + 2) % 3
        plus = cx.binary("mul", left.cols(first), right.cols(second))
        minus = cx.binary("mul", left.cols(second), right.cols(first))
        cx.issue("sub", result.cols(col), plus, minus)
        cx.release(plus)
        cx.release(minus)
    return result


def _matvec(cx, matrix, vector, transpose=False):
    result = cx.temp(vector.shape[0], 3)
    for row in range(3):
        target = result.cols(row)
        for col in range(3):
            entry = matrix.cols(col * 3 + row if transpose else row * 3 + col)
            if col == 0:
                cx.issue("mul", target, entry, vector.cols(col))
            else:
                term = cx.binary("mul", entry, vector.cols(col))
                cx.issue("add", target, target, term)
                cx.release(term)
    return result


def _sum_tree(cx, model, dst, edge=None):
    for ids in conv.for_levels_up(model):
        if ids[0] == 0:
            continue
        children = conv.gather_static(cx, dst, ids)
        if edge is not None:
            shifted = conv.gather_static(cx, edge, ids)
            cx.issue("add", children, children, shifted)
            cx.release(shifted)
        conv.scatter_add_static(cx, dst, model.body_parentid[ids], children)
        cx.release(children)


def _widen(cx, column):
    """A ``(rows, 3)`` tile holding the ``(rows, 1)`` tile ``column`` in each column."""
    wide = cx.temp(column.shape[0], 3)
    for col in range(3):
        cx.issue("copy", wide.cols(col), column)
    return wide


def _record_constants(cx, model, mass):
    """Mass, subtree mass and clamped inverse subtree mass, ``(nbody, 3)`` each, from the record mass column."""
    subtree = cx.binary("copy", mass)
    _sum_tree(cx, model, subtree)
    small = cx.binary("lt", subtree, MIN_MASS)
    floor = cx.temp(*subtree.shape)
    cx.issue("fill", floor, floor, MIN_MASS)
    bounded = cx.binary("copy", subtree)
    cx.issue("copy_if", bounded, floor, small)
    inverse = cx.binary("recip_exact", bounded)
    for tile in (small, floor, bounded):
        cx.release(tile)
    wide = tuple(_widen(cx, column) for column in (mass, subtree, inverse))
    cx.release(subtree)
    cx.release(inverse)
    return wide


def emit(cx, model, constants, *, records=False):
    """Append both sweeps; field and constant tiles must already be resident.

    ``constants`` is ``(mass, subtree_mass, inverse, inertia)``, the model's values as ``(nbody, 3)`` tiles,
    ``inertia`` the principal moments in ``ximat`` axes. With ``records``, ``constants`` is ``(mass, inertia)``:
    each environment's record mass ``(nbody, 1)`` and record central inertia in body axes ``(nbody, 9)``,
    row-major; the subtree mass is summed from the record masses, its inverse clamped at ``MIN_MASS``, and
    the body spin is ``xmat @ inertia @ xmat^T @ omega``, so ``cx.fields`` holds ``xmat`` in place of
    ``ximat`` (``_RECORD_STATE``).
    """
    cvel, position, matrix, com = (cx.fields[name] for name in (_RECORD_STATE if records else BINDING.reads))
    linvel, angmom = (cx.fields[name] for name in BINDING.writes)
    if records:
        record_mass, record_inertia = constants
        mass, subtree_mass, inverse = _record_constants(cx, model, record_mass)
    else:
        mass, subtree_mass, inverse, inertia = constants
    root = conv.gather_static(cx, com, model.body_rootid)
    delta = cx.binary("sub", position, root)
    correction = _cross(cx, delta, cvel.cols(0, 3))
    velocity = cx.binary("sub", cvel.cols(3, 3), correction)
    for tile in (root, delta, correction):
        cx.release(tile)
    cx.issue("mul", linvel, velocity, mass)
    _sum_tree(cx, model, linvel)
    cx.issue("mul", linvel, linvel, inverse)

    local = _matvec(cx, matrix, cvel.cols(0, 3), transpose=True)
    if records:
        turned = _matvec(cx, record_inertia, local)
        cx.release(local)
        local = turned
    else:
        cx.issue("mul", local, local, inertia)
    spin = _matvec(cx, matrix, local)
    cx.issue("copy", angmom, spin)
    cx.release(spin)
    cx.release(local)

    def transfer(pos, origin, vel, frame, weight):
        dx = cx.binary("sub", pos, origin)
        dv = cx.binary("sub", vel, frame)
        cx.issue("mul", dv, dv, weight)
        moment = _cross(cx, dx, dv)
        cx.release(dx)
        cx.release(dv)
        return moment

    own = transfer(position, com, velocity, linvel, mass)
    cx.release(velocity)
    if model.nbody > 1:
        nonworld = angmom.rows(1, model.nbody - 1)
        cx.issue("add", nonworld, nonworld, own.rows(1, model.nbody - 1))
    cx.release(own)
    parent_com = conv.gather_static(cx, com, model.body_parentid)
    parent_vel = conv.gather_static(cx, linvel, model.body_parentid)
    edge = transfer(com, parent_com, linvel, parent_vel, subtree_mass)
    cx.release(parent_com)
    cx.release(parent_vel)
    _sum_tree(cx, model, angmom, edge)
    cx.release(edge)
    if records:
        for tile in (mass, subtree_mass, inverse):
            cx.release(tile)


def _build(model, G):
    cx = conv.Context(G)
    bodies = model.nbody
    input_shapes = tuple((128, G, bodies, *tail) for tail in ((6,), (3,), (3, 3), (3,)))
    for name, shape in zip(BINDING.reads, input_shapes, strict=True):
        cx.fields[name] = cx.temp(bodies, prod(shape[3:]))
    for name in BINDING.writes:
        cx.fields[name] = cx.temp(bodies, 3)
    constants = tuple(cx.temp(bodies, 3) for _ in range(4))
    values = tuple(np.broadcast_to(value.reshape((1, 1, bodies, -1)), (128, G, bodies, 3)).copy()
                   for value in coefficients(model.cast(np.float32)))
    emit(cx, model, constants)
    shapes = tuple(cx.shapes)
    ops = tuple(cx.ops)
    cx.instructions["DMA"] += 10

    @nki.jit
    def subtree_kernel(cvel, position, matrix, com):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((cvel, position, matrix, com)):
            nisa.dma_copy(dst=slots[index], src=field.reshape(shapes[index]))
        for index in range(4):
            nisa.dma_copy(dst=slots[6 + index], src=conv.shared_constant(values[index]))
        conv.execute_ops(slots, ops)
        linvel = nl.ndarray(shapes[4], dtype=nl.float32, buffer=nl.shared_hbm)
        angmom = nl.ndarray(shapes[5], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=linvel, src=slots[4])
        nisa.dma_copy(dst=angmom, src=slots[5])
        return linvel, angmom

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                       cx.slot_bytes, subtree_kernel, input_shapes)


def _build_records(model, G, fields):
    """The variant for per-environment body records: the record mass and inertia are inputs, not constants."""
    cx = conv.Context(G)
    bodies = model.nbody
    names = (*_RECORD_STATE, *fields)
    input_shapes = tuple((128, G, bodies, *tail) for tail in ((6,), (3,), (3, 3), (3,), (), (3, 3)))
    for name, shape in zip(names, input_shapes, strict=True):
        cx.fields[name] = cx.temp(bodies, prod(shape[3:]))
    for name in BINDING.writes:
        cx.fields[name] = cx.temp(bodies, 3)
    emit(cx, model, tuple(cx.fields[name] for name in fields), records=True)
    shapes = tuple(cx.shapes)
    ops = tuple(cx.ops)
    cx.instructions["DMA"] += 8

    @nki.jit
    def subtree_records_kernel(cvel, position, matrix, com, mass, inertia):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((cvel, position, matrix, com, mass, inertia)):
            nisa.dma_copy(dst=slots[index], src=field.reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        linvel = nl.ndarray(shapes[6], dtype=nl.float32, buffer=nl.shared_hbm)
        angmom = nl.ndarray(shapes[7], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=linvel, src=slots[6])
        nisa.dma_copy(dst=angmom, src=slots[7])
        return linvel, angmom

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                       cx.slot_bytes, subtree_records_kernel, input_shapes, input_names=names)


def build(m, G=1):
    """The subtree momentum kernel of ``m``, packing ``G`` environments per partition.

    When the step uses per-environment body records (``ns.rigid.Options(body_override=...)`` or
    ``ns.randomize`` body ranges), the kernel reads ``xmat`` and the batch fields of the record mass and
    central inertia (``body_override_com_pos.static.body_records``) by name, in place of baking the model's
    mass and inertia in as constants, so it matches the host reference on the same records. Otherwise it
    reads ``BINDING.reads``.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    found = body_records(m, strict=False)
    if found is None:
        return m.cache((__name__, G), lambda: _build(m, G))
    mass, _, inertia = found[1]
    fields = (mass, inertia)
    return m.cache((__name__, G, fields), lambda: _build_records(m, G, fields))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
