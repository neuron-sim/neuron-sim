"""Standalone float32 NKI tetrahedron kinematics following the NumPy reference."""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3, emit_mat_mat, emit_mat_t
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="fem_deformation_gradient",
    summary="Deformation gradient, rest volume and volume ratio of linear tetrahedra on the device.",
    reference=(),
    kernel=("build", "BINDING", "emit", "TetKernel", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)

BINDING = Binding("fem_deformation_gradient", ("current",), ("gradient", "determinant"))


def _reference(reference, tets):
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("expected reference (node, 3)")
    if reference.dtype != np.float32:
        raise TypeError("expected float32 coordinates")
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in "iu":
        raise ValueError("expected integer tetrahedron indices (tet, 4)")
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError("tetrahedron node index out of bounds")

    def cross(left, right):
        return np.stack([left[:, head] * right[:, tail] - left[:, tail] * right[:, head]
                         for head, tail in ((1, 2), (2, 0), (0, 1))], axis=1)

    base, node1, node2, node3 = reference[tets.T]
    first, second, third = node1 - base, node2 - base, node3 - base
    normal = cross(second, third)
    signed = sum(first[:, axis] * normal[:, axis] for axis in range(3))
    volume = abs(signed) / 6
    if (volume == 0).any() or not np.isfinite(volume).all():
        raise ValueError("zero or non-finite reference volume")
    adjugate = np.concatenate((normal, cross(third, first), cross(first, second)), axis=1)
    return volume, np.concatenate((adjugate / signed[:, None], signed[:, None]), axis=1)


def emit(cx, current, tets, geometry):
    """Borrow node and reference tiles; return row-major F and signed det(F)."""
    edges = cx.temp(len(tets), 9)
    for row, indices in enumerate(tets.tolist()):
        base = current.rows(indices[0], 1)
        for col, node in enumerate(indices[1:]):
            cx.issue("sub", edges.rows(row, 1).cols(3 * col, 3), current.rows(node, 1), base)
    moved = emit_mat_t(cx, edges)
    gradient = emit_mat_mat(cx, moved, geometry.cols(0, 9))
    cx.release(moved)
    normal = emit_cross(cx, edges.cols(3, 3), edges.cols(6, 3))
    signed = emit_dot3(cx, edges.cols(0, 3), normal)
    _release(cx, edges, normal)
    ratio = emit_div(cx, signed, geometry.cols(9), seed=lambda ctx, value: ctx.binary("recip_exact", value), steps=0)
    cx.release(signed)
    return gradient, ratio


@dataclass(kw_only=True)
class TetKernel(Kernel):
    reference_volume: np.ndarray

    def run(self, current):
        if current.ndim != 3 or current.shape[1:] != self.shapes[0][2:]:
            raise ValueError("expected current (env, node, 3)")
        if current.dtype != np.float32:
            raise TypeError("expected float32 coordinates")
        shape = (len(current), len(self.reference_volume))
        gradient = np.empty((*shape, 3, 3), np.float32)
        ratio = np.empty(shape, np.float32)
        width = 128 * self.G
        if len(self.reference_volume):
            data = SimpleNamespace(nenv=len(current), current=current)
            for batch, args in enumerate(self.batches(data)):
                start = batch * width
                for target, result in zip((gradient, ratio), self.simulate_batch(*args), strict=True):
                    chunk = target[start:start + width]
                    chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
        return gradient, self.reference_volume.copy(), ratio


def build(reference, tets, G=1):
    """Specialize a reusable kernel to the static mesh, never to a current pose."""
    volume, values = _reference(reference, tets)
    cx = Context(G)
    current = cx.temp(len(reference), 3)
    geometry = cx.temp(len(tets), 10)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, current, tets, geometry))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] = 4

    @nki.jit
    def kernel(current):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=current)
        nisa.dma_copy(dst=slots[1], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return TetKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                     kernel, shapes[:1], reference_volume=volume)


def run(reference, tets, current, *, G=1):
    """Return F (env,tet,3,3), positive rest volume (tet,), det(F) (env,tet)."""
    return build(reference, tets, G).run(current)
