"""PD law ``pd_payload``: implicit joint PD that accounts for a carried rigid tool.

Every joint is a hinge or a slide. A tool from the table is held rigidly at the origin of body ``body``.
The law adds the tool's inertia (through the body's world Jacobian) to the joint inertia ``M`` and the
tool's weight to the bias, optionally adds inverse-dynamics feedforward, solves the joint PD with the
held load (``qfrc_applied`` plus the joint loads of ordinary actuation), clips once and adds its force to
``qfrc_actuator``. The tool itself is not added to the simulated bodies. Constants ``body``,
``body_mass`` (per tool), ``body_ipos`` (tool centre of mass in body axes) and ``body_inertia`` (central
inertia in body axes); optional ``feedforward``, ``force_min``, ``force_max``, ``passive``. Inputs
(``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_payload_tool_id`` per environment (row of the
table, -1: no tool; zero selects the first tool), and per degree of freedom ``_target_qpos``,
``_target_qvel``, ``_target_qacc``, ``_kp``, ``_kd`` and ``_enabled``. State ``pd_payload_added_inertia``,
``_qfrc_gravity`` (the tool's weight as joint load), ``_feedforward_force``, ``_unlimited_force`` and
``_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied', 'qfrc_bias', 'xpos', 'xmat', 'cdof', 'subtree_com')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('body', 'body_mass', 'body_ipos', 'body_inertia')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('feedforward', 'force_min', 'force_max', 'passive')
INPUTS = ('target_qpos', 'target_qvel', 'target_qacc', 'kp', 'kd', 'enabled', 'tool_id')


def state(constants):
    return (*((field, ('nv',), 'real') for field in INPUTS[:5]), ('enabled', ('nv',), 'bool'),
            ('tool_id', (1,), 'int'), ('added_inertia', ('nv', 'nv'), 'real'), ('qfrc_gravity', ('nv',), 'real'),
            ('feedforward_force', ('nv',), 'real'), ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    pd_law.joint_space(model, 'pd_payload')
    pd_law.check_body(model, 'pd_payload', constants)
    # what the reference refuses at the step, refused here for every device (the kernel's bind also refuses them)
    name = 'pd_payload'
    if {'body_mass', 'body_ipos', 'body_inertia'} <= constants.keys():  # the solver refuses them missing
        mass = chain.values(name, 'body_mass', constants['body_mass'], nonnegative=True)
        ipos, inertia = (np.shape(constants[key]) for key in ('body_ipos', 'body_inertia'))
        if mass.ndim != 1 or ipos != (mass.size, 3) or inertia != (mass.size, 3, 3):
            chain.refuse(name, f'needs matching tool tables: body_mass (tools,), body_ipos (tools, 3) and '
                               f'body_inertia (tools, 3, 3), got shapes {mass.shape}, {ipos} and {inertia}')
    chain.ordered(name, 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, body, body_mass, body_ipos, body_inertia, device='reference', **optional):
    result = ops.run('pd_payload',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'],
        state['kd'], pd_law.timestep(m, d), jac=pd_law.jacobian(m, d, [body])[:, 0], xmat=d.xmat[:, body],
        gravity=np.asarray(m.opt.gravity), tool_id=state['tool_id'][:, 0], body_mass=body_mass,
        body_ipos=body_ipos, body_inertia=body_inertia, qfrc_bias=d.qfrc_bias, qfrc_applied=pd_law.held_load(d),
        target_qacc=state['target_qacc'], enabled=state['enabled'], device=device, **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'added_inertia': result.added_inertia, 'qfrc_gravity': result.qfrc_gravity,
             'feedforward_force': result.feedforward_force, 'unlimited_force': result.unlimited_force,
             'force': result.qfrc_actuator})
