"""Directional velocity constraints on grid nodes as a grid velocity term.

``Options(velocity_terms=(ops.Use('mpm_velocity_constraints', direction=..., wall_velocity=...,
enabled=...),))``

It runs after the grid solve and the boundary, before the gather, and projects the grid velocity
jointly onto every enabled constraint of a node: n . (v - v_wall) = 0. ``enabled`` is
(nenv, nnode, nconstraint) or (nnode, nconstraint) bool; ``direction`` and ``wall_velocity`` are
(nenv, nnode, nconstraint, 3), (nenv, nconstraint, 3) or (nconstraint, 3). A node whose constraints
conflict keeps its velocity. The node impulse is added to ``impulse``; the reaction per constraint,
the rank and the conflict flags are not kept.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('direction', 'wall_velocity', 'enabled')
OPTIONAL = {}
READS = ()


def run(step, direction, wall_velocity, enabled):
    frame = step.frame
    dtype = frame.grid_mass.dtype
    result = ops.run(
        'mpm_velocity_constraints', frame.grid_mass, frame.grid_mass[..., None] * step.velocity,
        np.asarray(direction, dtype), np.asarray(wall_velocity, dtype),
        environment_table(enabled, len(frame.grid_mass), np.bool_, 3), frame.node_index, frame.weight, step.active,
        frame.neighbor_valid, device=step.device)
    step.velocity = result.velocity
    step.add(impulse=result.impulse)
