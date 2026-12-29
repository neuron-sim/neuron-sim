# Copyright 2025 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/inverse.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, batched environments.
"""Final inverse-force assembly, with C-compatible discrete acceleration."""

import numpy as np

from neuron_sim.rigid.integrators.integrate_implicit.static import implicit_tables
from neuron_sim.rigid.core.inverse.static import BINDING as BINDING
from neuron_sim.rigid.core.inverse.static import check_options, constrained, euler_damping
from neuron_sim.primitives.support import reference as _support
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.rigid.integrators.deriv import deriv_smooth_vel
from neuron_sim.rigid.integrators.integrate_implicit.reference import _free_bias
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import Data, EnableBit, IntegratorType, Model


def discrete_acc(m: Model, d: Data) -> Data:
    """Convert integrator acceleration to continuous acceleration without mutation."""
    check_options(m)
    timestep = d.dtype.type(m.opt.timestep)
    if m.opt.integrator == IntegratorType.RK4:
        raise RuntimeError("discrete inverse dynamics is not supported by RK4 integrator")
    if m.opt.integrator == IntegratorType.EULER:
        if not euler_damping(m):
            return d
        qfrc = _support.mul_m(m, d, d.qacc) + timestep * m.dof_damping * d.qacc
    elif m.opt.integrator == IntegratorType.IMPLICITFAST:
        _, _, _, blocks = implicit_tables(m)
        qDeriv = deriv_smooth_vel(m, d)
        inertia = d.M - timestep * qDeriv[:, m.mapD2M]
        qfrc = _support.mul_m(m, d.replace(M=inertia), d.qacc)
        for body, dofs, addresses, rows, cols, deriv_addresses, deriv_rows, deriv_cols in blocks:
            local = np.zeros((d.nenv, 6, 6), dtype=d.dtype)
            local[:, rows, cols] = d.M[:, addresses]
            local[:, cols, rows] = d.M[:, addresses]
            local[:, deriv_rows, deriv_cols] -= timestep * qDeriv[:, deriv_addresses]
            local += timestep * _free_bias(d, body, dofs)
            qfrc[:, dofs] = np.einsum("eij,ej->ei", local, d.qacc[:, dofs])
    else:
        raise NotImplementedError(f"inverse: integrator {m.opt.integrator}")
    return d.replace(qacc=solve_m.solve(m, d.qLD, d.qLDiagInv, qfrc))


def constraint_force(m: Model, d: Data, qacc) -> np.ndarray:
    """The constraint reaction at ``qacc``: the forward pass's rows (Jacobian, reference acceleration,
    impedance, friction loss, cones) evaluated at that acceleration, as the solver's objective does.

    A model without constraint rows keeps the prepared ``qfrc_constraint``.
    """
    if not constrained(m):
        return d.qfrc_constraint
    return init_context(m, d, qacc).qfrc_constraint


def run(m: Model, d: Data) -> Data:
    """Use prepared bias and passive forces; evaluate the constraint reaction at the (continuous) qacc.

    The supplied qacc is preserved.
    """
    check_options(m)
    converted = discrete_acc(m, d) if m.opt.enableflags & EnableBit.INVDISCRETE else d
    qfrc_inverse = (
        d.qfrc_bias + _support.mul_m(m, d, converted.qacc)
        - d.qfrc_passive - constraint_force(m, d, converted.qacc)
    )
    return d.replace(qfrc_inverse=qfrc_inverse)
