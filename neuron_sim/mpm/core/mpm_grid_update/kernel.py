"""Standalone MPM nodal velocity update, with runtime gravity and timestep."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding("mpm_grid_update", ("mass", "momentum", "force", "gravity", "dt"), ("velocity",))


def emit(cx, mass_floor=0.0):
    """The grid update on ``cx.fields``. A node whose mass is at most ``mass_floor`` (kg, a build constant rounded
    to float32 as the reference rounds it) takes no force: its velocity is ``momentum / mass + dt g`` (``static``
    explains the floor). With a floor above 0 this zeroes those rows of ``cx.fields["force"]`` in place, before any
    other temporary is live, so the SBUF slots and peak are those of the build without a floor. A node at or below
    ``static.NODE_TINY`` is empty (velocity 0), as in the reference."""
    mass, momentum, force, gravity, dt = (cx.fields[name] for name in BINDING.reads)
    velocity = cx.fields["velocity"]
    if mass_floor:
        floor = cx.binary("fill", mass, float(np.float32(mass_floor)))
        heavy = cx.binary("greater", mass, floor)
        cx.release(floor)
        for axis in range(3):
            cx.issue("mul", force.cols(axis), force.cols(axis), heavy)
        cx.release(heavy)
    # a node at or below the smallest normal float32 is empty (static.held): a subnormal mass's reciprocal is inf
    tiny = cx.binary("fill", mass, NODE_TINY)
    active = cx.binary("greater", mass, tiny)
    cx.release(tiny)
    safe = cx.select(active, mass, 1.)
    inverse = emit_recip(cx, safe, seed=lambda ctx, value: ctx.binary("recip_exact", value), steps=0)
    cx.release(safe)

    for axis in range(3):
        updated = cx.binary("mul_rows", force.cols(axis), dt)
        cx.issue("add", updated, momentum.cols(axis), updated)
        cx.issue("mul", updated, updated, inverse)
        gravity_step = cx.binary("mul", gravity.cols(axis), dt)
        offset = cx.binary("mul_rows", active, gravity_step)
        cx.release(gravity_step)
        cx.issue("add", updated, updated, offset)
        cx.release(offset)
        dest = velocity.cols(axis)
        cx.issue("fill", dest, dest, 0.)
        cx.issue("copy_if", dest, updated, active)
        cx.release(updated)
    cx.release(inverse)
    cx.release(active)


def build(m=None, G=1, *, nnode, mass_floor=0.0):
    """Build for a static node count and node mass floor (kg); replicate shared gravity and dt over environments."""
    if type(nnode) is not int or nnode < 1:
        raise ValueError("nnode must be a positive integer")
    if not np.isfinite(mass_floor) or mass_floor < 0:
        raise ValueError("mass_floor must be a finite number of at least 0")
    if m is not None:
        return m.cache((__name__, G, nnode, float(mass_floor)),
                       lambda: build(G=G, nnode=nnode, mass_floor=mass_floor))
    cx = Context(G)
    tails = ((nnode, 1), (nnode, 3), (nnode, 3), (1, 3), (1, 1))
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail)
    output = cx.fields["velocity"] = cx.temp(nnode, 3)
    emit(cx, mass_floor)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    index = output.slot
    cx.instructions["DMA"] += len(tails) + 1

    @nki.jit
    def kernel(mass, momentum, force, gravity, dt):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for slot, source in enumerate((mass, momentum, force, gravity, dt)):
            nisa.dma_copy(dst=slots[slot], src=source)
        execute_ops(slots, ops)
        velocity = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=velocity, src=slots[index])
        return velocity

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                  cx.peak, kernel, shapes[:len(tails)])
