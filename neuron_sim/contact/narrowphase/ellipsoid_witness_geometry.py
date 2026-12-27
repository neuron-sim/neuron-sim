# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched witness fields; inline SBUF tile operations.
"""Geometry of already selected zero-margin ellipsoid witnesses."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math.kernel import emit_dot3

OPERATOR = Operator(
    name="ellipsoid_witness_geometry",
    summary="Signed distance and midpoint tiles of selected zero-margin ellipsoid witnesses.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, x1, x2, normal):
    """Borrow matching xyz tiles and return caller-owned signed distance and midpoint tiles."""
    if x1.shape != x2.shape or x1.shape != normal.shape or x1.shape[1] != 3:
        raise ValueError('expected matching xyz tiles')
    delta = cx.binary('sub', x2, x1)
    dist = emit_dot3(cx, delta, normal)
    cx.release(delta)
    pos = cx.binary('add', x1, x2)
    cx.issue('scale', pos, pos, 0.5)
    return dist, pos
