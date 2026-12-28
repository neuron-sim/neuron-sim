"""Interphase drag and FLIP/thermal feedback on resident MPM tiles."""

from itertools import combinations

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle.kernel import execute_ops
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding(
    "mpm_interface_dissipation",
    ("mass", "momentum", "capacity", "impulse_limit", "velocity", "temperature", "material",
     "node_index", "weight", "particle_valid", "neighbor_valid"),
    ("momentum", "impulse", "grid_velocity", "pair_heat", "phase_heat", "temperature_delta",
     "velocity", "temperature"),
)


def _positive(cx, value, floor=0.):
    zero = cx.binary("fill", value, floor)
    result = cx.binary("greater", value, zero)
    cx.release(zero)
    return result


def _held(cx, value):
    """Above the smallest normal float32 (mpm_grid_update.static.held): a node mass or heat capacity at or below it
    counts as none, as its reciprocal would be inf."""
    return _positive(cx, value, NODE_TINY)


def _inverse(cx, value, root=False, floor=0.):
    active = _positive(cx, value, floor)
    safe = cx.select(active, value, 1.)
    if root:
        inverse = emit_rsqrt(cx, safe, seed=lambda ctx, arg: ctx.binary("rsqrt_exact", arg), steps=0)
    else:
        inverse = emit_recip(cx, safe, seed=lambda ctx, arg: ctx.binary("recip_exact", arg), steps=0)
    cx.release(safe)
    result = cx.select(active, inverse, 0.)
    cx.release(inverse)
    cx.release(active)
    return result


def _exchange(cx, first, second, heat, inverse, occupied):
    fields = cx.fields
    mass, capacity, limit = (fields[name] for name in ("mass", "capacity", "impulse_limit"))
    momentum, grid = fields["impulse"], fields["grid_velocity"]
    total = cx.binary("add", capacity.cols(first), capacity.cols(second))
    active = _held(cx, total)
    enabled = _positive(cx, limit)
    cx.issue("mul", active, active, enabled)
    cx.release(enabled)
    for phase in (first, second):
        cx.issue("mul", active, active, occupied.cols(phase))
    left, right = mass.cols(first), mass.cols(second)
    larger = cx.binary("greater", left, right)
    small = cx.select(larger, right, left)
    inv_large = cx.select(larger, inverse.cols(first), inverse.cols(second))
    cx.release(larger)
    ratio = cx.binary("mul", small, inv_large)
    cx.release(inv_large)
    cx.issue("offset", ratio, ratio, 1.)
    reduced = _inverse(cx, ratio)
    cx.release(ratio)
    cx.issue("mul", reduced, reduced, small)
    cx.release(small)

    relative = cx.binary("sub", grid.cols(3 * first, 3), grid.cols(3 * second, 3))
    squares = cx.binary("mul", relative, relative)
    squared = cx.binary("add", squares.cols(0), squares.cols(1))
    cx.issue("add", squared, squared, squares.cols(2))
    cx.release(squares)
    bound = _inverse(cx, squared, root=True)
    cx.release(squared)
    cx.issue("mul", bound, bound, limit)
    capped = cx.binary("greater", reduced, bound)
    cx.issue("copy_if", reduced, bound, capped)
    cx.release(capped)
    cx.release(bound)
    scale = cx.select(active, reduced, 0.)
    cx.release(reduced)
    for axis in range(3):
        component = relative.cols(axis)
        cx.issue("mul", component, component, scale)
    cx.release(scale)

    cx.issue("fill", heat, heat, 0.)
    for phase, op in ((first, "sub"), (second, "add")):
        before = momentum.cols(3 * phase, 3)
        velocity = grid.cols(3 * phase, 3)
        after = cx.binary(op, before, relative)
        change = cx.binary("sub", before, after)
        for axis in range(3):
            cx.issue("copy_if", before.cols(axis), after.cols(axis), active)
            cx.issue("mul", after.cols(axis), after.cols(axis), inverse.cols(phase))
        cx.issue("add", velocity, velocity, after)
        cx.issue("mul", change, change, velocity)
        cx.issue("copy", velocity, after)
        cx.release(after)
        work = cx.binary("add", change.cols(0), change.cols(1))
        cx.issue("add", work, work, change.cols(2))
        cx.release(change)
        cx.issue("scale", work, work, .5)
        cx.issue("add", heat, heat, work)
        cx.release(work)
    cx.release(relative)
    cx.release(active)
    positive = _positive(cx, heat)
    cx.issue("mul", heat, heat, positive)
    cx.release(positive)
    inv_total = _inverse(cx, total, floor=NODE_TINY)
    cx.release(total)
    for phase in (first, second):
        share = cx.binary("mul", capacity.cols(phase), inv_total)
        cx.issue("mul", share, share, heat)
        dest = fields["phase_heat"].cols(phase)
        cx.issue("add", dest, dest, share)
        cx.release(share)
    cx.release(inv_total)


def _feedback(cx, inverse):
    fields = cx.fields
    nodes, phases = inverse.shape
    count, width = fields["weight"].shape
    weight = cx.select(fields["neighbor_valid"], fields["weight"], 0.)
    valid = _positive(cx, weight)
    offset = cx.temp(count, 1, nl.int32)
    cx.issue("scale", offset, fields["material"], nodes)
    keys = cx.temp(count, width, nl.int32)
    cx.issue("fill", keys, keys, nodes * phases)
    for slot in range(width):
        mask = valid.cols(slot)
        cx.issue("mul", mask, mask, fields["particle_valid"])
        index = cx.temp(count, 1, nl.int32)
        cx.issue("add", index, fields["node_index"].cols(slot), offset)
        cx.issue("copy_if", keys.cols(slot), index, mask)
        cx.release(index)
    cx.release(offset)
    effective = cx.select(valid, weight, 0.)
    cx.release(weight)
    cx.release(valid)
    table = cx.temp(nodes * phases + 1, 1)
    padding = table.rows(nodes * phases, 1)
    cx.issue("fill", padding, padding, 0.)
    values = cx.temp(count, width)
    for axis in range(4):
        for phase in range(phases):
            rows = table.rows(phase * nodes, nodes)
            if axis == 3:
                cx.issue("copy", rows, fields["temperature_delta"].cols(phase))
            else:
                cx.issue("mul", rows, fields["impulse"].cols(3 * phase + axis), inverse.cols(phase))
        cx.ops.append(("gather", values.ref(), table.ref(), keys.ref()))
        cx.instructions["GpSimd"] += cx.G
        cx.issue("mul", values, values, effective)
        gain = cx.binary("copy", values.cols(0))
        for slot in range(1, width):
            cx.issue("add", gain, gain, values.cols(slot))
        dest = fields["temperature"] if axis == 3 else fields["velocity"].cols(axis)
        changed = cx.binary("mask_bits", gain, 0x7fffffff)
        cx.issue("add", gain, gain, dest)
        cx.issue("copy_if", dest, gain, changed)
        cx.release(changed)
        cx.release(gain)
    for tile in (values, table, keys, effective):
        cx.release(tile)


def emit(cx):
    fields = cx.fields
    mass, momentum, grid = fields["mass"], fields["momentum"], fields["grid_velocity"]
    phases = mass.shape[1]
    occupied = _held(cx, mass)
    inverse = _inverse(cx, mass, floor=NODE_TINY)
    impulse = fields["impulse"]
    cx.issue("fill", impulse, impulse, 0.)
    for col in range(3 * phases):
        cx.issue("copy_if", impulse.cols(col), momentum.cols(col), occupied.cols(col // 3))
        cx.issue("mul", grid.cols(col), impulse.cols(col), inverse.cols(col // 3))
    phase_heat = fields["phase_heat"]
    cx.issue("fill", phase_heat, phase_heat, 0.)
    for pair, (first, second) in enumerate(combinations(range(phases), 2)):
        _exchange(cx, first, second, fields["pair_heat"].cols(pair), inverse, occupied)
    for col in range(3 * phases):
        present = occupied.cols(col // 3)
        previous = cx.select(present, momentum.cols(col), 0.)
        cx.issue("copy_if", momentum.cols(col), impulse.cols(col), present)
        cx.issue("sub", impulse.cols(col), impulse.cols(col), previous)
        cx.release(previous)
    cx.release(occupied)
    inv_capacity = _inverse(cx, fields["capacity"], floor=NODE_TINY)
    cx.issue("mul", fields["temperature_delta"], phase_heat, inv_capacity)
    cx.release(inv_capacity)
    _feedback(cx, inverse)
    cx.release(inverse)


def build(m=None, G=1, *, nnode, nphase, nparticle, nneighbor):
    """Specialize dimensions only. Broadcast impulse_limit to (env,node) before batching."""
    sizes = (nnode, nphase, nparticle, nneighbor)
    if any(type(size) is not int or size < 1 for size in sizes) or nphase < 2:
        raise ValueError("expected positive dimensions and at least two phases")
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(
            G=G, nnode=nnode, nphase=nphase, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    scalar, vector = (nnode, nphase), (nnode, 3 * nphase)
    particle, stencil = (nparticle, 1), (nparticle, nneighbor)
    tails = (scalar, vector, scalar, (nnode, 1), (nparticle, 3), particle, particle,
             stencil, stencil, particle, stencil)
    types = (nl.float32,) * 6 + (nl.int32, nl.int32, nl.float32, nl.int32, nl.int32)
    for name, tail, dtype in zip(BINDING.reads, tails, types, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=dtype)
    for name, tail in zip(BINDING.writes[1:6], (vector, vector, (nnode, nphase * (nphase - 1) // 2), scalar, scalar),
                          strict=True):
        cx.fields[name] = cx.temp(*tail)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] += len(tails) + len(results)

    @nki.jit
    def kernel(mass, momentum, capacity, impulse_limit, velocity, temperature, material,
               node_index, weight, particle_valid, neighbor_valid):
        sources = (mass, momentum, capacity, impulse_limit, velocity, temperature, material,
                   node_index, weight, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in results:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], tuple(np.dtype(dtype).type for dtype in types))
