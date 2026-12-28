"""PD law ``implicit_pd_coupled``: coupled implicit joint PD with one clip and a full inertia solve.

Every joint is a hinge or a slide. The law solves with the joint inertia ``M`` and the held load
(``qfrc_applied`` plus the joint loads of ordinary actuation) and adds its clipped force to
``qfrc_actuator``. Inputs per degree of freedom (``ImplicitPD(initial=...)`` and ``Solver.write``):
``implicit_pd_coupled_target_qpos``, ``_target_qvel``, ``_kp``, ``_kd`` and ``_enabled`` (false: no force).
Optional constants ``force_min``, ``force_max`` (scalar or per degree of freedom). State
``implicit_pd_coupled_force`` (the submitted force) and ``implicit_pd_coupled_unlimited_force``.
"""

from neuron_sim import ops
from neuron_sim.actuation.wiring import pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'enabled')


def state(constants):
    return (('target_qpos', ('nv',), 'real'), ('target_qvel', ('nv',), 'real'), ('kp', ('nv',), 'real'),
            ('kd', ('nv',), 'real'), ('enabled', ('nv',), 'bool'), ('force', ('nv',), 'real'),
            ('unlimited_force', ('nv',), 'real'))


def check(model, constants):
    pd_law.joint_space(model, 'implicit_pd_coupled')


def apply(m, d, state, *, device='reference', **optional):
    unlimited, force, _ = ops.run('implicit_pd_coupled',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'],
        state['kd'], pd_law.held_load(d), pd_law.timestep(m, d), enabled=state['enabled'], device=device, **optional)
    return {'qfrc_actuator': d.qfrc_actuator + force}, {'force': force, 'unlimited_force': unlimited}
