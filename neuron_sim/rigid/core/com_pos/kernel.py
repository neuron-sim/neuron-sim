"""Mass properties and motion axes in each kinematic tree's CoM frame."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.rigid.core.com_pos.static import BINDING, leaves, tables
from neuron_sim.types import EnableBit, JointType


def _centers(cx, model, position, com, mass, inverse):
    own = cx.binary("mul", position, mass)
    cx.issue("fill", com, com, 0.)
    for ids in conv.for_levels_up(model):
        children = conv.gather_static(cx, com, ids)
        moments = conv.gather_static(cx, own, ids)
        cx.issue("add", children, moments, children)
        cx.release(moments)
        conv.scatter_static(cx, com, ids, children)
        if ids[0] != 0:
            conv.scatter_add_static(cx, com, model.body_parentid[ids], children)
        cx.release(children)
    cx.release(own)
    cx.issue("mul", com, com, inverse)
    direct = sorted(set(leaves(model)).union(np.flatnonzero(model.body_subtreemass < np.float32(1e-15))))
    for body in direct:
        cx.issue("copy", com.rows(int(body), 1), position.rows(int(body), 1))


def _inertias(cx, rotation, delta, dst, mass, inertia):
    weighted = [cx.binary("mul", rotation.cols(3 * row, 3), inertia) for row in range(3)]
    for col, (row, other) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        local = emit_dot3(cx, weighted[row], rotation.cols(3 * other, 3))
        if row == other:
            first, second = delta.cols((row + 1) % 3), delta.cols((row + 2) % 3)
            shift = cx.binary("mul", first, first)
            term = cx.binary("mul", second, second)
            cx.issue("add", shift, shift, term)
            cx.release(term)
        else:
            shift = cx.binary("mul", delta.cols(row), delta.cols(other))
        cx.issue("mul", shift, shift, mass.cols(0))
        cx.issue("add" if row == other else "sub", dst.cols(col), local, shift)
        cx.release(local)
        cx.release(shift)
    for tile in weighted:
        cx.release(tile)
    cx.issue("mul", dst.cols(6, 3), delta, mass)
    cx.issue("copy", dst.cols(9), mass.cols(0))
    cx.issue("fill", dst.rows(0, 1), dst.rows(0, 1), 0.)


def _axes(cx, model, com, dst):
    cx.issue("fill", dst, dst, 0.)
    for kind, joints, bodies, roots, dofs in tables(model):
        if kind == JointType.SLIDE:
            axes = conv.gather_static(cx, cx.fields["xaxis"], joints)
            conv.scatter_static(cx, dst.cols(3, 3), dofs[:, 0], axes)
            cx.release(axes)
            continue
        centers = conv.gather_static(cx, com, roots)
        anchors = conv.gather_static(cx, cx.fields["xanchor"], joints)
        cx.issue("sub", centers, centers, anchors)
        cx.release(anchors)
        if kind == JointType.FREE:
            for direction in range(3):
                for index in dofs[:, direction]:
                    unit = dst.rows(int(index), 1).cols(3 + direction)
                    cx.issue("fill", unit, unit, 1.)
            dofs = dofs[:, 3:]
        if kind != JointType.HINGE:
            matrices = conv.gather_static(cx, cx.fields["xmat"], bodies)
        for direction in range(dofs.shape[1]):
            if kind == JointType.HINGE:
                axis = conv.gather_static(cx, cx.fields["xaxis"], joints)
            else:
                axis = cx.temp(len(joints), 3)
                for row in range(3):
                    cx.issue("copy", axis.cols(row), matrices.cols(3 * row + direction))
            linear = emit_cross(cx, axis, centers)
            conv.scatter_static(cx, dst.cols(0, 3), dofs[:, direction], axis)
            conv.scatter_static(cx, dst.cols(3, 3), dofs[:, direction], linear)
            cx.release(linear)
            cx.release(axis)
        if kind != JointType.HINGE:
            cx.release(matrices)
        cx.release(centers)


def emit(cx, model, constants):
    """Append vector ops; constants are (mass, inverse subtree mass, inertia), each B×3."""
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("com_pos: enableflags SLEEP (awake-body filtering)")
    mass, inverse, inertia = constants
    position, com = cx.fields["xipos"], cx.fields["subtree_com"]
    _centers(cx, model, position, com, mass, inverse)
    root = conv.gather_static(cx, com, model.body_rootid)
    delta = cx.binary("sub", position, root)
    cx.release(root)
    _inertias(cx, cx.fields["ximat"], delta, cx.fields["cinert"], mass, inertia)
    cx.release(delta)
    if model.nv:
        _axes(cx, model, com, cx.fields["cdof"])


def _build(model, group):
    model = model.cast(np.float32)
    cx = conv.Context(group)
    bodies, joints = model.nbody, model.njnt
    tails = ((bodies, 3), (bodies, 3), (bodies, 3, 3), (bodies, 3, 3), (joints, 3), (joints, 3))
    inputs = tuple(name for name, tail in zip(BINDING.reads, tails, strict=True) if tail[0])
    input_shapes = tuple((128, group, *tail) for tail in tails if tail[0])
    for name, shape in zip(inputs, input_shapes, strict=True):
        cx.fields[name] = cx.temp(shape[2], prod(shape[3:]))
    outputs = BINDING.writes if model.nv else BINDING.writes[:2]
    destinations = []
    for name, shape in zip(outputs, ((bodies, 3), (bodies, 10), (model.nv, 6))[:len(outputs)], strict=True):
        cx.fields[name] = cx.temp(*shape)
        destinations.append(cx.fields[name].slot)
    constants = tuple(cx.temp(bodies, 3) for _ in range(3))
    minimum = np.float32(1e-15)
    inverse = np.asarray([1 / max(value, minimum) for value in model.body_subtreemass], dtype=np.float32)
    values = tuple(np.broadcast_to(value.reshape(1, 1, bodies, -1), (128, group, bodies, 3)).copy()
                   for value in (model.body_mass, inverse, model.body_inertia))
    indices = tuple(tile.slot for tile in constants)
    emit(cx, model, constants)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] += len(inputs) + len(constants) + len(outputs)

    @nki.jit
    def com_pos_kernel(xpos, xipos, ximat, xmat, xanchor=None, xaxis=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (xpos, xipos, ximat, xmat, xanchor, xaxis)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=fields[index].reshape(shapes[index]))
        for index in range(3):
            nisa.dma_copy(dst=slots[indices[index]], src=conv.shared_constant(values[index]))
        conv.execute_ops(slots, ops)
        results = []
        for index in destinations:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f"{bound} bytes/partition exceeds {conv.CAPACITY}")
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound,
                       com_pos_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
