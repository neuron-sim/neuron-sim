"""Material binding and transpose interpolation on resident tetrahedral mesh tiles."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_cross, emit_dot3
from neuron_sim.runtime.conv import (
    CAPACITY,
    CapacityError,
    Context,
    Kernel,
    execute_ops,
    gather_static,
    scatter_add_static,
)
from neuron_sim.types import Binding


class FemEmbeddedSurface(NamedTuple):
    owner: np.ndarray
    valid: np.ndarray
    weights: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    external_force: np.ndarray


BINDING = Binding("fem_embedded_surface", ("position", "velocity", "surface_force"), FemEmbeddedSurface._fields)
_TOL = 2.**-20


def _minimum(cx, values):
    result = cx.temp(values.shape[0], 1)
    cx.issue("min_cols", result, values)
    return result


def _sum(cx, values):
    total = cx.binary("add", values.cols(0), values.cols(1))
    for col in range(2, values.shape[1]):
        cx.issue("add", total, total, values.cols(col))
    return total


def _divide(cx, values, denominator, mask):
    safe = cx.select(mask, denominator, 1.)
    inverse = emit_recip(cx, safe, seed=lambda ctx, value: ctx.binary("recip_exact", value), steps=0)
    result = _scale(cx, inverse, values)
    _release(cx, safe, inverse)
    return result


def _coordinates(cx, geometry):
    """One row per (sample, candidate), with four vertices followed by the sample."""
    exponent = cx.binary("mask_bits", geometry, 0x7f800000)
    finite = cx.binary("le", exponent, float(np.finfo(np.float32).max))
    clean = cx.select(finite, geometry, 0.)
    regular = _minimum(cx, finite)
    _release(cx, exponent, finite)
    edges = [cx.binary("sub", clean.cols(col, 3), clean.cols(0, 3)) for col in (3, 6, 9, 12)]
    cx.release(clean)
    offset = edges.pop()
    numerators = cx.temp(geometry.shape[0], 3)
    for axis, edge in enumerate(edges):
        normal = emit_cross(cx, edges[(axis + 1) % 3], edges[(axis + 2) % 3])
        numerator = emit_dot3(cx, normal, offset)
        cx.issue("copy", numerators.cols(axis), numerator)
        magnitude = cx.binary("abs", edge)
        cx.issue("neg", magnitude, magnitude)
        largest = _minimum(cx, magnitude)
        cx.issue("neg", largest, largest)
        if axis == 0:
            determinant = emit_dot3(cx, edge, normal)
            scale = largest
        else:
            cx.issue("mul", scale, scale, largest)
            cx.release(largest)
        _release(cx, magnitude, numerator, normal)
    _release(cx, *edges, offset)
    cx.issue("scale", scale, scale, _TOL)
    absolute = cx.binary("abs", determinant)
    passes = cx.binary("greater", absolute, scale)
    cx.issue("mul", regular, regular, passes)
    tail = _divide(cx, numerators, determinant, regular)
    _release(cx, numerators, determinant, absolute, passes, scale)
    first = _sum(cx, tail)
    cx.issue("neg", first, first)
    cx.issue("offset", first, first, 1.)
    local = _join(cx, first, tail)
    _release(cx, first, tail)
    lower = cx.binary("ge", local, -_TOL)
    upper = cx.binary("le", local, 1. + _TOL)
    cx.issue("mul", lower, lower, upper)
    inside = _minimum(cx, lower)
    cx.issue("mul", inside, inside, regular)
    _release(cx, regular, lower, upper)
    positive = cx.binary("ge", local, 0.)
    clipped = cx.select(positive, local, 0.)
    below = cx.binary("le", clipped, 1.)
    bounded = cx.select(below, clipped, 1.)
    _release(cx, local, positive, clipped, below)
    total = _sum(cx, bounded)
    weights = _divide(cx, bounded, total, inside)
    _release(cx, bounded, total)
    return inside, weights


def _zeros(cx, rows, width, dtype=nl.float32):
    tile = cx.temp(rows, width, dtype)
    cx.issue("fill", tile, tile, 0)
    return tile


def _gather_active(cx, state, indices, active):
    values = gather_static(cx, state, indices)
    masked = cx.select(active, values, 0.)
    cx.release(values)
    return masked


def emit(cx, position, velocity, surface_force, geometry, elements, samples, nodes):
    """Candidates for each point arrive in increasing static element order."""
    inside, local = _coordinates(cx, geometry)
    count = surface_force.shape[0]
    owner = cx.temp(count, 1, nl.int32)
    cx.issue("fill", owner, owner, -1)
    taken = _zeros(cx, count, 1)
    weights = _zeros(cx, count, 4)
    selected = cx.temp(len(samples), 1)
    for row, sample in enumerate(samples):
        occupied = taken.rows(sample, 1)
        hit = selected.rows(row, 1)
        cx.issue("greater", hit, inside.rows(row, 1), occupied)
        cx.issue("add", occupied, occupied, hit)
        cx.issue("copy_if", owner.rows(sample, 1), elements.rows(row, 1), hit)
        for col in range(4):
            cx.issue("copy_if", weights.rows(sample, 1).cols(col), local.rows(row, 1).cols(col), hit)
    valid = cx.temp(count, 1, nl.int32)
    cx.issue("copy", valid, taken)
    _release(cx, inside, taken)
    active = _join(cx, selected, selected, selected)
    mask = _join(cx, active, selected)
    factors = cx.select(mask, local, 0.)
    _release(cx, selected, mask, local)
    outputs = []
    for state in (position, velocity):
        for col in range(4):
            values = _gather_active(cx, state, nodes[:, col], active)
            term = _scale(cx, factors.cols(col), values)
            cx.release(values)
            if col == 0:
                interpolated = term
            else:
                cx.issue("add", interpolated, interpolated, term)
                cx.release(term)
        result = _zeros(cx, count, 3)
        scatter_add_static(cx, result, samples, interpolated)
        outputs.append(result)
        cx.release(interpolated)
    loads = _gather_active(cx, surface_force, samples, active)
    contributions = [_scale(cx, factors.cols(col), loads) for col in range(4)]
    external = _zeros(cx, position.shape[0], 3)
    for row, indices in enumerate(nodes.tolist()):
        for node, contribution in zip(indices, contributions, strict=True):
            target = external.rows(node, 1)
            cx.issue("add", target, target, contribution.rows(row, 1))
    _release(cx, *contributions, factors, loads, active)
    return owner, valid, weights, *outputs, external


@dataclass(kw_only=True)
class SurfaceKernel(Kernel):
    node_count: int
    point_count: int

    def run(self, position, velocity, surface_force):
        if position.ndim != 3 or position.shape[1:] != (self.node_count, 3) or velocity.shape != position.shape:
            raise ValueError("expected matching nodal states (env, node, 3)")
        if surface_force.shape != (len(position), self.point_count, 3):
            raise ValueError("expected surface force (env, point, 3)")
        data = SimpleNamespace(nenv=max(len(position), 1))
        for name, array, shape in zip(self.reads, (position, velocity, surface_force), self.shapes, strict=True):
            if array.dtype != np.float32:
                raise TypeError("expected float32 state and loads")
            setattr(data, name, array if array.size else np.zeros((data.nenv, *shape[2:]), np.float32))
        chunks = [[], [], []]
        for args in self.batches(data):
            owner, valid, weights, *fields = self.simulate_batch(*args)
            for parts, field in zip(chunks, fields, strict=True):
                parts.append(field.reshape(-1, *field.shape[2:]))
        points = self.point_count
        return FemEmbeddedSurface(owner[0, 0, :points, 0].astype(int), valid[0, 0, :points, 0].astype(bool),
                                  weights[0, 0, :points], *(np.concatenate(parts)[:len(position), :size]
                                  for parts, size in zip(chunks, (points, points, self.node_count), strict=True)))


def build(reference, tets, points, candidates, G=1):
    if reference.ndim != 2 or reference.shape[1] != 3 or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("expected reference (node, 3) and points (point, 3)")
    if reference.dtype != np.float32 or points.dtype != np.float32:
        raise TypeError("expected float32 geometry")
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in "iu":
        raise ValueError("expected integer tets (tet, 4)")
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError("tetrahedron node index out of bounds")
    if candidates.ndim == 1:
        candidates = candidates[:, None]
    if candidates.ndim != 2 or len(candidates) != len(points) or candidates.dtype.kind not in "iu":
        raise ValueError("expected integer candidates per point")
    pairs = [(sample, element) for sample, row in enumerate(candidates.tolist())
             for element in sorted(set(row)) if 0 <= element < len(tets)]
    if pairs:
        samples, ids = np.asarray(pairs, np.int32).T
        nodes = tets[ids]
        packed = np.concatenate((reference[nodes].reshape(len(pairs), 12), points[samples]), axis=1)
    else:
        samples = ids = np.zeros(1, np.int32)
        nodes = np.zeros((1, 4), np.int32)
        packed = np.zeros((1, 15), np.float32)
    cx = Context(G)
    inputs = [cx.temp(max(1, size), 3) for size in (len(reference), len(reference), len(points))]
    geometry = cx.temp(len(samples), 15)
    elements = cx.temp(len(samples), 1, nl.int32)
    constants = np.broadcast_to(packed, cx.shapes[geometry.slot]).copy()
    indices = np.broadcast_to(ids[:, None], cx.shapes[elements.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, geometry, elements, samples.tolist(), nodes))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {CAPACITY}")
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = 5 + len(outputs)

    @nki.jit
    def kernel(position, velocity, surface_force):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=position)
        nisa.dma_copy(dst=slots[1], src=velocity)
        nisa.dma_copy(dst=slots[2], src=surface_force)
        nisa.dma_copy(dst=slots[3], src=_conv.shared_constant(constants))
        nisa.dma_copy(dst=slots[4], src=_conv.shared_constant(indices))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return SurfaceKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:3], node_count=len(reference), point_count=len(points))


def run(reference, tets, points, candidates, position, velocity, surface_force, *, G=1):
    return build(reference, tets, points, candidates, G).run(position, velocity, surface_force)
