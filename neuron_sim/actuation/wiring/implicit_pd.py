"""PD law ``implicit_pd``: unsaturated implicit PD on each degree of freedom alone.

Every joint is a hinge or a slide. Each degree of freedom is driven toward its targets with its own
diagonal entry of the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of
ordinary actuation). The law's force is added to ``qfrc_actuator``. On device ``"simulator"`` the step
launches the ``implicit_pd`` kernel, one lane per environment and degree of freedom; on device
``"reference"`` it calls ``implicit_pd_scalar``, the NumPy form of that kernel. Inputs per degree of
freedom (``ImplicitPD(initial=...)`` and ``Solver.write``): ``implicit_pd_target_qpos``,
``implicit_pd_target_qvel``, ``implicit_pd_kp``, ``implicit_pd_kd`` (zero gains: no force). State
``implicit_pd_force``, the law's joint force.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd')


def state(constants):
    return (*((field, ('nv',), 'real') for field in INPUTS), ('force', ('nv',), 'real'))


def check(model, constants):
    pd_law.joint_space(model, 'implicit_pd')


def _kernel(m, inputs, device):
    """Launch the ``implicit_pd`` kernel on ``device`` with one lane per (environment, degree of freedom)."""
    nenv, nv = inputs[0].shape
    ports = {name: np.ascontiguousarray(np.broadcast_to(value, (nenv, nv)), dtype=np.float32).reshape(-1, 1)
             for name, value in zip(('inertia', 'qpos', 'qvel', 'target_qpos', 'target_qvel', 'kp', 'kd',
                                     'qfrc_applied', 'timestep'), inputs, strict=True)}
    outputs = ops.launch(ops.build('implicit_pd', m), device=device, **ports)
    return outputs['actuator_force'].reshape(nenv, nv).astype(inputs[1].dtype)


def apply(m, d, state, *, device):
    mass = pd_law.inertia(m, d).diagonal(axis1=1, axis2=2)
    inputs = (mass, d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'], state['kd'],
              pd_law.held_load(d), pd_law.timestep(m, d))
    if device != 'reference':
        force = _kernel(m, inputs, device)
    else:
        _, _, force = ops.reference('implicit_pd_scalar')(*inputs)
    return {'qfrc_actuator': d.qfrc_actuator + force}, {'force': force}
