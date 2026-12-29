"""Shared inverse-dynamics binding and cached option checks."""

import numpy as np

from neuron_sim.types import Binding, DisableBit, EnableBit, IntegratorType

STAGES = ("mj_forward",)

# The forward pass's constraint rows: the reaction at the requested acceleration is evaluated from them.
CONSTRAINT_READS = ("efc_J", "efc_aref", "efc_D", "efc_active", "efc_frictionloss", "contact_friction",
                    "qacc_smooth", "qfrc_smooth")

BINDING = Binding(
    segment="inverse",
    reads=(
        "qacc", "qfrc_bias", "qfrc_passive", "qfrc_constraint", "M",
        "qvel", "qLD", "qLDiagInv", "ctrl", "act", "act_dot",
        "actuator_moment", "actuator_force", "qfrc_actuator", "ten_J",
        "crb", "subtree_com", "xpos", "xmat", *CONSTRAINT_READS,
    ),
    writes=("qfrc_inverse",),
    calls=("solve_m", "solver_common"),
)


def constrained(m):
    """True when the model has constraint rows, so the reaction is evaluated at the requested acceleration."""
    from neuron_sim.runtime.layout_constraint import make_constraint_layout

    return bool(m.nv and make_constraint_layout(m).nefc_max)


def euler_damping(m):
    """Check the supported damping law once and cache whether it is active."""
    def build():
        if m.opt.disableflags & (DisableBit.EULERDAMP | DisableBit.DAMPER):
            return False
        if np.any(m.dof_dampingpoly) or np.any(m.jnt_actuatorid >= 0):
            raise NotImplementedError("inverse: Euler polynomial or actuator-sourced damping")
        return bool(np.any(m.dof_damping > 0))

    return m.cache(("inverse", "euler_damping"), build)


def check_options(m):
    """Reject integrator features outside this segment's contract."""
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("inverse: SLEEP")
    if m.opt.integrator == IntegratorType.DISCRETE:
        raise NotImplementedError("inverse: DISCRETE effective metric")
