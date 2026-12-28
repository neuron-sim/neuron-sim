"""Adaptive PIC/FLIP transfer over an environment-local, dynamic stencil."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.mpm.core.mpm_flip_transfer.kernel import _gather
from neuron_sim.mpm.core.mpm_grid_to_particle.kernel import execute_ops
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding(
    "mpm_adaptive_transfer",
    ("position", "mass", "velocity", "node_index", "weight", "particle_valid", "neighbor_valid", "fixed",
     "grid_mass", "grid_velocity_before", "grid_velocity_after", "dt", "flip_min", "flip_max"),
    ("flip_delta", "variance", "flip_ratio", "pic_velocity", "flip_velocity", "velocity", "position",
     "kinetic_delta", "updated"),
)


def _positive(cx, value):
    zero = cx.binary("fill", value, 0.)
    result = cx.binary("greater", value, zero)
    cx.release(zero)
    return result


def _indices(cx, nodes):
    fields = cx.fields
    positive = _positive(cx, fields["mass"])
    movable = cx.binary("fill", positive, 0.)
    cx.issue("copy_if", positive, movable, fields["fixed"])
    cx.issue("copy_if", movable, positive, fields["particle_valid"])
    cx.release(positive)
    weights = cx.select(fields["neighbor_valid"], fields["weight"], 0.)
    active = _positive(cx, weights)
    cx.release(weights)
    for slot in range(active.shape[1]):
        cx.issue("mul", active.cols(slot), active.cols(slot), movable)
    cx.release(movable)
    index = cx.temp(*active.shape, nl.int32)
    cx.issue("fill", index, index, nodes)
    cx.issue("copy_if", index, fields["node_index"], active)
    cx.release(active)
    return index


def _sum(cx, dest, values):
    cx.issue("copy", dest, values.cols(0))
    for slot in range(1, values.shape[1]):
        cx.issue("add", dest, dest, values.cols(slot))


def _sample(cx):
    fields = cx.fields
    nodes = fields["grid_mass"].shape[0]
    index = _indices(cx, nodes)
    table = cx.temp(nodes + 1, 1)
    cx.issue("fill", table, table, 0.)
    data = table.rows(0, nodes)
    occupied = _positive(cx, fields["grid_mass"])
    cx.issue("copy", data, occupied)
    samples = cx.temp(*index.shape)
    _gather(cx, samples, table, index)
    weights = cx.select(samples, fields["weight"], 0.)
    total = cx.temp(*fields["mass"].shape)
    _sum(cx, total, weights)
    # a weight total at or below the smallest normal float32 is no support (mpm_grid_update.static.held): its
    # reciprocal is inf
    supported = cx.binary("gt", total, NODE_TINY)
    updated = fields["updated"] = cx.temp(*total.shape, nl.int32)
    cx.issue("copy", updated, supported)
    cx.release(supported)
    inverse = emit_recip_or(cx, total, updated, 0.)
    cx.release(total)

    def average(dest, values):
        weighted = cx.binary("mul", weights, values)
        _sum(cx, dest, weighted)
        cx.issue("mul", dest, dest, inverse)
        cx.release(weighted)

    pic = fields["pic_velocity"] = cx.temp(*fields["velocity"].shape)
    delta = fields["flip_delta"] = cx.temp(*pic.shape)
    distance = cx.binary("fill", weights, 0.)
    for axis in range(3):
        cx.issue("fill", data, data, 0.)
        cx.issue("copy_if", data, fields["grid_velocity_after"].cols(axis), occupied)
        _gather(cx, samples, table, index)
        average(pic.cols(axis), samples)
        before = cx.select(occupied, fields["grid_velocity_before"].cols(axis), 0.)
        cx.issue("sub", data, data, before)
        cx.release(before)
        _gather(cx, samples, table, index)
        average(delta.cols(axis), samples)
        for slot in range(index.shape[1]):
            cx.issue("sub", samples.cols(slot), samples.cols(slot), delta.cols(axis))
        cx.issue("mul", samples, samples, samples)
        cx.issue("add", distance, distance, samples)
    for tile in (samples, occupied, index, table):
        cx.release(tile)
    fields["variance"] = cx.temp(*inverse.shape)
    average(fields["variance"], distance)
    for tile in (inverse, distance, weights):
        cx.release(tile)


def _norm2(cx, vector):
    squares = cx.binary("mul", vector, vector)
    result = cx.temp(vector.shape[0], 1)
    _sum(cx, result, squares)
    cx.release(squares)
    return result


def _ratio(cx):
    fields = cx.fields
    coherent = _norm2(cx, fields["flip_delta"])
    power = cx.binary("add", coherent, fields["variance"])
    # a power at or below the smallest normal float32 counts as zero (its reciprocal is inf)
    positive = cx.binary("gt", power, NODE_TINY)
    inverse = emit_recip_or(cx, power, positive, 0.)
    cx.issue("mul", coherent, coherent, inverse)
    ratio = cx.select(positive, coherent, 1.)
    for tile in (positive, power, coherent, inverse):
        cx.release(tile)
    lower, upper = fields["flip_min"], fields["flip_max"]
    for left, right, bound in ((lower, ratio, lower), (ratio, upper, upper)):
        outside = cx.binary("greater", left, right)
        cx.issue("copy_if", ratio, bound, outside)
        cx.release(outside)
    fields["flip_ratio"] = cx.select(fields["updated"], ratio, 0.)
    cx.release(ratio)


def emit(cx):
    """Leave diagnostics and fresh state tiles resident for subsequent stages."""
    _sample(cx)
    _ratio(cx)
    fields = cx.fields
    old, updated, ratio = fields["velocity"], fields["updated"], fields["flip_ratio"]
    complement = cx.binary("fill", ratio, 1.)
    cx.issue("sub", complement, complement, ratio)
    flip = fields["flip_velocity"] = cx.temp(*old.shape)
    speed = cx.binary("copy", old)
    for axis in range(3):
        initial = cx.select(updated, old.cols(axis), 0.)
        cx.issue("add", flip.cols(axis), initial, fields["flip_delta"].cols(axis))
        cx.issue("mul", initial, flip.cols(axis), ratio)
        mixed = cx.binary("mul", fields["pic_velocity"].cols(axis), complement)
        cx.issue("add", mixed, mixed, initial)
        cx.issue("copy_if", speed.cols(axis), mixed, updated)
        cx.release(initial)
        cx.release(mixed)
    cx.release(complement)
    new2, old2 = _norm2(cx, speed), _norm2(cx, old)
    cx.issue("sub", new2, new2, old2)
    cx.release(old2)
    half_mass = cx.binary("scale", fields["mass"], .5)
    cx.issue("mul", new2, new2, half_mass)
    fields["kinetic_delta"] = cx.select(updated, new2, 0.)
    cx.release(new2)
    cx.release(half_mass)
    position = cx.temp(*old.shape)
    cx.fields = dict(fields, velocity_new=speed, particle_valid=updated, position_next=position)
    mpm_particle_advection.emit(cx)
    cx.fields = fields
    fields.update(position=position, velocity=speed)


def build(m=None, G=1, *, nnode, nparticle, nneighbor):
    """Supply in-range active indices, per-particle bounds and per-environment dt."""
    sizes = (nnode, nparticle, nneighbor)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError("expected positive node, particle and neighbor counts")
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    vector, scalar, stencil = (nparticle, 3), (nparticle, 1), (nparticle, nneighbor)
    grid = (nnode, 3)
    tails = (vector, scalar, vector, stencil, stencil, scalar, stencil, scalar, (nnode, 1), grid, grid,
             (1, 1), scalar, scalar)
    integers = {"node_index", "particle_valid", "neighbor_valid", "fixed"}
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in integers else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] += len(tails) + len(results)

    @nki.jit
    def kernel(position, mass, velocity, node_index, weight, particle_valid, neighbor_valid, fixed,
               grid_mass, grid_velocity_before, grid_velocity_after, dt, flip_min, flip_max):
        inputs = (position, mass, velocity, node_index, weight, particle_valid, neighbor_valid, fixed,
                  grid_mass, grid_velocity_before, grid_velocity_after, dt, flip_min, flip_max)
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        outputs = []
        for num in results:
            output = nl.ndarray(shapes[num], dtype=types[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[num])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], dtypes)
