"""PD law ``pd_actuator_allocation``: implicit joint PD whose command is allocated to bounded actuators.

Every joint is a hinge or a slide. The law computes the coupled implicit joint PD command with the joint
inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of the actuators it does not
use, limited and gravity-compensated as the step would commit them: ``pd_law.actuator_load``), then
allocates it to the available actuators by weighted least squares within their force bounds. Those
actuators get the allocated force in place of their ordinary force; ``qfrc_actuator`` is recomputed
through the standard transmission with the model's tendon and joint force limits and gravity
compensation (``pd_law.replace_forces``). Optional constants ``weight`` (per actuator), ``force_min``,
``force_max`` (default: the model's force range where it is limited, else unbounded).
Inputs (``ImplicitPD(initial=...)`` and ``Solver.write``): per degree of freedom
``pd_actuator_allocation_target_qpos``, ``_target_qvel``, ``_kp``, ``_kd``; per actuator ``_available``
(false: the actuator keeps its ordinary force). An actuator in a group turned off by
``opt.disableactuator`` is never available: it gives zero force, as in ordinary actuation. State
``pd_actuator_allocation_target`` (the joint command), ``_unmet`` (the part no allocation reaches) and
``_delta_qvel``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import pd_law
from neuron_sim.actuation.wiring.implicit_pd_coupled import shaped

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('actuator_force', 'qfrc_actuator')
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('weight', 'force_min', 'force_max')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'available')


def state(constants):
    return (('target_qpos', ('nv',), 'real'), ('target_qvel', ('nv',), 'real'), ('kp', ('nv',), 'real'),
            ('kd', ('nv',), 'real'), ('available', ('nu',), 'bool'), ('target', ('nv',), 'real'),
            ('unmet', ('nv',), 'real'), ('delta_qvel', ('nv',), 'real'))


def check(model, constants, nenv=None):
    pd_law.joint_space(model, 'pd_actuator_allocation')
    # what the reference and the kernel's bind refuse at the step whatever ``available`` holds, refused here for
    # every device (one message): ``weight``, ``force_min`` and ``force_max`` not broadcasting per actuator. Their
    # ranges are checked at the step on the available actuators only (an input), so not here.
    for key in OPTIONAL:
        if constants.get(key) is not None:
            shaped('pd_actuator_allocation', key, constants[key], (model.nu,), nenv)


def apply(m, d, state, *, weight=1, force_min=None, force_max=None, device='reference'):
    dtype = d.qvel.dtype
    slots = np.asarray(m.actuator_outadr, dtype=np.intp)
    moment = d.actuator_moment[:, slots]
    # actuators of disabled groups give no force, so the allocation does not count on them
    available = state['available'] & pd_law.switched_on(m)
    limited = np.asarray(m.actuator_forcelimited, dtype=bool)
    ranges = np.asarray(m.actuator_forcerange, dtype=dtype)
    lower = np.where(limited, ranges[:, 0], -np.inf).astype(dtype) if force_min is None else force_min
    upper = np.where(limited, ranges[:, 1], np.inf).astype(dtype) if force_max is None else force_max
    load = pd_law.actuator_load(m, d, available, device)
    target, force, _, unmet, delta_qvel = ops.run('pd_actuator_allocation',
        pd_law.inertia(m, d), moment, d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'],
        state['kd'], pd_law.timestep(m, d), available=available, weight=weight, force_min=lower,
        force_max=upper, qfrc_applied=load, device=device)
    return (pd_law.replace_forces(m, d, available, force, device),
            {'target': target, 'unmet': unmet, 'delta_qvel': delta_qvel})
