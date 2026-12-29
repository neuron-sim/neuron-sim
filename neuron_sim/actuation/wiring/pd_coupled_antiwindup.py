"""PD law ``pd_coupled_antiwindup``: implicit joint PID allocated to actuators, integral in actuator space.

Every joint is a hinge or a slide. The law computes the coupled implicit joint command with the joint
inertia ``M``, the held load (``qfrc_applied`` plus the joint loads of the actuators it does not use) and
the joint bias of the actuator integrals, allocates it to the available actuators by weighted least
squares within their force bounds, and advances the integrals on the remaining position error. Those
actuators get the allocated force in place of their ordinary force; ``qfrc_actuator`` is recomputed
through the standard transmission with the model's tendon and joint force limits and gravity compensation
(``pd_law.replace_forces``). Constant ``backcalc``; optional ``weight`` (per actuator),
``force_min``, ``force_max`` (default: the model's force range where it is limited, else unbounded).
Inputs (``ImplicitPD(initial=...)`` and ``Solver.write``): per degree of freedom
``pd_coupled_antiwindup_target_qpos``, ``_target_qvel``, ``_kp``, ``_kd``; per actuator ``_ki`` and
``_available`` (false: the actuator keeps its ordinary force and its integral). An actuator in a group
turned off by ``opt.disableactuator`` is never available: it gives zero force, as in ordinary actuation,
and its integral holds. State
``pd_coupled_antiwindup_integral`` (per actuator, carried from step to step), ``_target``, ``_unmet`` and
``_delta_qvel``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law
from neuron_sim.actuation.wiring.implicit_pd_coupled import shaped

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('actuator_force', 'qfrc_actuator')
CONSTANTS = ('backcalc',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('weight', 'force_min', 'force_max')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'ki', 'available')


def state(constants):
    return (('target_qpos', ('nv',), 'real'), ('target_qvel', ('nv',), 'real'), ('kp', ('nv',), 'real'),
            ('kd', ('nv',), 'real'), ('ki', ('nu',), 'real'), ('available', ('nu',), 'bool'),
            ('integral', ('nu',), 'real'), ('target', ('nv',), 'real'), ('unmet', ('nv',), 'real'),
            ('delta_qvel', ('nv',), 'real'))


def check(model, constants, nenv=None):
    pd_law.joint_space(model, 'pd_coupled_antiwindup')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them;
    # pd_coupled_antiwindup/reference.py:50-70: backcalc broadcasts to (nenv, 1), a vector taken as one value per
    # environment; weight and the force bounds to (nenv, nu))
    name = 'pd_coupled_antiwindup'
    backcalc = np.asarray(constants['backcalc'])
    chain.constant(name, 'backcalc', backcalc[:, None] if backcalc.ndim == 1 else backcalc, (1,), nonnegative=True,
                   env=nenv)
    nu = (model.nu,)
    chain.constant(name, 'weight', constants.get('weight', 1), nu, positive=True, env=nenv)
    if 'force_min' in constants or 'force_max' in constants:
        limited = np.asarray(model.actuator_forcelimited, dtype=bool)
        ranges = np.asarray(model.actuator_forcerange, dtype=np.float64)
        lower, upper = (shaped(name, key, constants.get(key, np.where(limited, ranges[:, column], default)), nu, nenv)
                        for key, column, default in (('force_min', 0, -np.inf), ('force_max', 1, np.inf)))
        chain.bracket(name, 'force_min', lower, 'force_max', upper, feasible=True)


def apply(m, d, state, *, backcalc, weight=1, force_min=None, force_max=None, device='reference'):
    dtype = d.qvel.dtype
    slots = pd_law.outputs(m)
    # actuators of disabled groups give no force, so the allocation and the integrals do not count on them
    available = state['available'] & pd_law.switched_on(m)
    limited = np.asarray(m.actuator_forcelimited, dtype=bool)
    ranges = np.asarray(m.actuator_forcerange, dtype=dtype)
    lower = np.where(limited, ranges[:, 0], -np.inf).astype(dtype) if force_min is None else force_min
    upper = np.where(limited, ranges[:, 1], np.inf).astype(dtype) if force_max is None else force_max
    result = ops.run('pd_coupled_antiwindup',
        pd_law.inertia(m, d), d.actuator_moment[:, slots], d.qpos, d.qvel, state['target_qpos'],
        state['target_qvel'], state['kp'], state['kd'], pd_law.timestep(m, d), state['integral'], state['ki'],
        backcalc, force_min=lower, force_max=upper, available=available, weight=weight,
        qfrc_applied=pd_law.actuator_load(m, d, available, device), device=device)
    return (pd_law.replace_forces(m, d, available, result.actuator_force, device),
            {'integral': result.next_integral, 'target': result.target, 'unmet': result.unmet,
             'delta_qvel': result.delta_qvel})
