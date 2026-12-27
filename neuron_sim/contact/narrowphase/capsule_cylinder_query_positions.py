# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched position read.
"""Ordered legacy CCD query results, just before distinct-contact selection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capsule_cylinder_query_positions",
    summary="Pass four ordered legacy query hits and positions to contact selection.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, valid, pos):
    """Forward borrowed [P,G,4,1] hit bits and [P,G,4,3] world positions.

    Row i is perturbation i even after a miss. Only marked positions are
    meaningful. Both results alias their inputs; do not release them twice.
    """
    if valid.shape != (4, 1) or pos.shape != (4, 3):
        raise ValueError('expected four ordered hit bits and four xyz positions')
    return valid, pos
