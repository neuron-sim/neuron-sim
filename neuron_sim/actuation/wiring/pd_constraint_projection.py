"""PD law ``pd_constraint_projection``: implicit joint PD restricted to motions the equality constraints allow.

Every joint is a hinge or a slide. Each step the law takes the active equality rows of the step's
constraint Jacobian ``efc_J`` (assembled before actuation) and the inverse inertia ``mass_response`` of
the implicit PD ports, solves implicit joint PD only in the velocity directions those rows leave free,
and adds its joint force to ``qfrc_actuator``. The constraint solver of the step then enforces the rows
as usual; the reaction the law predicts is kept as state, the step's ``qfrc_constraint`` is the
solver's. Inputs per degree of freedom (``ImplicitPD(initial=...)`` and ``Solver.write``):
``pd_constraint_projection_target_qpos``, ``_target_qvel``, ``_kp``, ``_kd``. State
``pd_constraint_projection_force`` (its joint force), ``_reaction`` (the predicted generalized
reaction), ``_delta_qvel`` and ``_residual`` (the equality rows times ``_delta_qvel``, per constraint row).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import pd_law
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType

READS = ('qpos', 'efc_J', 'efc_active')
WRITES = ('qfrc_actuator',)
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd')


def _rows(model):
    return make_constraint_layout(model).nefc_max


def state(constants):
    return (*((field, ('nv',), 'real') for field in (*INPUTS, 'force', 'reaction', 'delta_qvel')),
            ('residual', (_rows,), 'real'))


def check(model, constants):
    pd_law.joint_space(model, 'pd_constraint_projection')


def apply(m, d, state, *, device='reference'):
    # The row kinds come from the model's constraint layout, not the stored efc_type: no step stage writes
    # that field, a reset fills only its noncontact prefix (contact rows read 0, which is EQUALITY) and a
    # restore can leave it 0 on every row.
    kinds = make_constraint_layout(m).efc_type
    equality = (np.asarray(kinds) == ConstraintType.EQUALITY)[None, :] & d.efc_active
    jac = np.where(equality[..., None], d.efc_J, 0)
    delta_qvel, force, reaction, residual = ops.run('pd_constraint_projection',
        d.mass_response, jac, state['target_qpos'] - d.qpos, state['target_qvel'] - d.qvel, d.qvel, state['kp'],
        state['kd'], pd_law.timestep(m, d), device=device)
    return ({'qfrc_actuator': d.qfrc_actuator + force},
            {'force': force, 'reaction': reaction, 'delta_qvel': delta_qvel, 'residual': residual})
