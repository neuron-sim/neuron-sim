# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched pair query; signed distance for known hits only.
"""Legacy MPR distance after the segment or portal witness has been selected."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="sphere_ellipsoid_legacy_depth",
    summary="Legacy MPR signed distance from a selected Minkowski witness and the pair margin.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('sphere_ellipsoid_legacy_depth', ('witness', 'margin'), ('cand_dist',))


def emit(cx, witness, margin):
    """Borrow a nonzero Minkowski witness and pair margin; return an owned distance tile."""
    square = emit_dot3(cx, witness, witness)
    inverse = emit_rsqrt(cx, square)
    cx.issue('mul', square, square, inverse)
    cx.release(inverse)
    distance = cx.binary('sub', margin, square)
    cx.release(square)
    return distance


def build(m=None, G=1):
    cx = _conv.Context(G)
    witness, margin = cx.temp(1, 3), cx.temp(1, 1)
    output = emit(cx, witness, margin)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(witness_xyz, pair_margin):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[witness.slot], src=witness_xyz)
        nisa.dma_copy(dst=slots[margin.slot], src=pair_margin)
        _conv.execute_ops(slots, ops)
        distance = nl.ndarray(shapes[output.slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=distance, src=slots[output.slot])
        return distance

    cx.instructions['DMA'] += 3
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:2])
