"""Mesh-local Pluecker intersection. P indexes rays, not environments;
each G lane holds an independent 128-ray tile. Within 1e-4 of an edge,
float32 dot-product rounding can change the sign compared to the NumPy reference.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_prim.kernel import _Work
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.types import Binding

BINDING = Binding("_ray_mesh", ("ray_pnt", "ray_vec"), ("ray_dist",))
RAY_MISS_T = float("inf")
BLOCK = 102


def _extreme(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
    cx.instructions["Vector"] += 1


def _reduce_faces(cx, best, mask, distance):
    width = mask.shape[1]
    while width > 1:
        half = width // 2
        next_width = width - half
        work = _Work(cx)
        pair = (mask, distance)
        work.merge(tuple(tile.cols(0, half) for tile in pair), tuple(tile.cols(next_width, half) for tile in pair))
        work.finish()
        width = next_width
    work = _Work(cx)
    work.merge(best, (mask.cols(0), distance.cols(0)))
    work.finish()


def emit_ray_mesh_hit(cx, pnt, vec, coefficients):
    """Return an independent any-face predicate and the nearest face distance."""
    if pnt.shape != (1, 3) or vec.shape != (1, 3):
        raise ValueError("expected local 3-component origins and directions")
    nearest = cx.temp(1, 1)
    cx.issue("fill", nearest, nearest, 0.)
    hit = cx.binary("fill", nearest, 0.)
    if not coefficients.shape[1]:
        return hit, nearest
    features = cx.temp(1, 10)
    cx.issue("copy", features.cols(0, 3), vec)
    cx.issue("copy", features.cols(6, 3), pnt)
    cx.issue("fill", features.cols(9), features.cols(9), 1.)
    for axis in range(3):
        first, second = (axis + 1) % 3, (axis + 2) % 3
        moment = features.cols(3 + axis)
        cx.issue("mul", moment, pnt.cols(first), vec.cols(second))
        other = cx.binary("mul", pnt.cols(second), vec.cols(first))
        cx.issue("sub", moment, moment, other)
        cx.release(other)
    stationary = cx.temp(1, 128)
    cx.ops.append(("transpose", stationary.slot, features.slot, None))
    cx.instructions["Tensor"] += cx.G
    cx.instructions["Vector"] += cx.G
    cx.release(features)
    for start in range(0, coefficients.shape[1], 5 * BLOCK):
        table = coefficients[:, start:start + 5 * BLOCK].astype(np.float32, order="C", copy=True)
        count = table.shape[1] // 5
        moving = cx.temp(1, 5 * count)
        values = [cx.temp(1, count) for _ in range(5)]
        cx.ops.append(("intersect", tuple(tile.slot for tile in values),
                       (stationary.slot, moving.slot), table))
        cx.instructions["Tensor"] += cx.G
        cx.instructions["DMA"] += 1
        cx.instructions["Vector"] += 5 * cx.G
        cx.release(moving)
        low, high, third, numerator, denominator = values
        middle = cx.temp(1, count)
        _extreme(cx, "maximum", middle, low, high)
        _extreme(cx, "minimum", low, low, high)
        _extreme(cx, "maximum", high, middle, third)
        _extreme(cx, "minimum", low, low, third)
        cx.release(middle)
        cx.release(third)
        cx.issue("ge", low, low, 0.)
        cx.issue("le", high, high, 0.)
        _extreme(cx, "maximum", low, low, high)
        cx.release(high)
        magnitude = cx.binary("abs", denominator)
        cx.issue("ge", magnitude, magnitude, 1e-15)
        cx.issue("mul", low, low, magnitude)
        safe = cx.select(magnitude, denominator, 1.)
        cx.release(magnitude)
        cx.release(denominator)
        inverse = emit_recip(cx, safe)
        cx.release(safe)
        cx.issue("mul", numerator, numerator, inverse)
        cx.issue("ge", inverse, numerator, 0.)
        cx.issue("mul", low, low, inverse)
        cx.issue("le", inverse, numerator, float(np.finfo(np.float32).max))
        cx.issue("mul", low, low, inverse)
        cx.release(inverse)
        _reduce_faces(cx, (hit, nearest), low, numerator)
        cx.release(numerator)
        cx.release(low)
    cx.release(stationary)
    return hit, nearest


def emit_ray_mesh(cx, pnt, vec, coefficients):
    hit, distance = emit_ray_mesh_hit(cx, pnt, vec, coefficients)
    encoded = cx.select(hit, distance, RAY_MISS_T)
    cx.release(hit)
    cx.release(distance)
    return encoded


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == "transpose":
            for group in range(slots[left].shape[1]):
                transposed = nl.ndarray((10, 128), nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=transposed, data=slots[left][:, group, 0, :])
                nisa.tensor_copy(dst=slots[dest][:10, group, 0, :], src=transposed)
        elif op == "intersect":
            fixed, moving = left
            width = right.shape[1]
            nisa.dma_copy(dst=slots[moving][:10, 0, 0, :], src=_conv.shared_constant(right))
            for group in range(slots[fixed].shape[1]):
                result = nl.ndarray((128, width), nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=result, stationary=slots[fixed][:10, group, 0, :],
                               moving=slots[moving][:10, 0, 0, :], accumulate=False)
                for field in range(5):
                    nisa.tensor_copy(dst=slots[dest[field]][:, group, 0, :], src=result[:, field:width:5])
        elif op in ("minimum", "maximum"):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.minimum if op == "minimum" else nl.maximum,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def build(m, G=1, *, mesh_id=0):
    return m.cache((__name__, G, mesh_id), lambda: _build(mesh_coef(m, mesh_id), G, mesh_id))


def _build(coefficients, G, mesh_id):
    cx = _conv.Context(G)
    try:
        pnt, vec = cx.temp(1, 3), cx.temp(1, 3)
        output = emit_ray_mesh(cx, pnt, vec, coefficients).slot
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f"mesh_id={mesh_id}, T={coefficients.shape[1] // 5}, G={G}: {error}") from error
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] += 3

    @nki.jit
    def kernel(ray_pnt, ray_vec):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=ray_pnt)
        nisa.dma_copy(dst=slots[1], src=ray_vec)
        execute_ops(slots, ops)
        distance = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=distance, src=slots[output])
        return distance

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:2])
