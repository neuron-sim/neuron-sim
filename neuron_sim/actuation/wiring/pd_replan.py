"""PD law ``pd_replan``: a quintic joint reference replanned when its goal changes, tracked with feedforward PD.

Every joint is a hinge or a slide. Each step the law advances, per degree of freedom, a quintic reference
from its start toward the goal (position, velocity, acceleration) over the given duration; a change of
any goal value or of the duration restarts that degree of freedom from the committed reference. It then
tracks the reference with the joint inertia ``M``, inverse-dynamics feedforward (``M`` times the
reference acceleration plus ``qfrc_bias``) and the held load (``qfrc_applied`` plus the joint loads of
ordinary actuation), clips once and adds its force to ``qfrc_actuator``. Optional constants
``force_min``, ``force_max``. Inputs per degree of freedom (``ImplicitPD(initial=...)`` and
``Solver.write``): ``pd_replan_goal_qpos``, ``_goal_qvel``, ``_goal_qacc``, ``_duration``, ``_kp``, ``_kd``
and ``_enabled`` (false: no force; the reference clock still runs). State carried from step to step:
``pd_replan_start_qpos``, ``_start_qvel``, ``_start_qacc``, ``_planned_qpos``, ``_planned_qvel``,
``_planned_qacc``, ``_planned_duration``, ``_elapsed``, ``_target_qpos``, ``_target_qvel``, ``_target_qacc``
(the committed reference) and ``_started`` (false: the reference starts at the measured joint position
and velocity with zero acceleration, as after ``Solver.reset``); further ``_feedforward_force``,
``_unlimited_force`` and ``_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_replan.reference import History
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied', 'qfrc_bias')
WRITES = ('qfrc_actuator',)
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('goal_qpos', 'goal_qvel', 'goal_qacc', 'duration', 'kp', 'kd', 'enabled')
ORDERS = ('qpos', 'qvel', 'qacc')


def state(constants):
    history = tuple((f'{part}_{order}', ('nv',), 'real') for part in ('start', 'planned', 'target') for order in ORDERS)
    return (*((field, ('nv',), 'real') for field in INPUTS[:6]), ('enabled', ('nv',), 'bool'), *history,
            ('planned_duration', ('nv',), 'real'), ('elapsed', ('nv',), 'real'), ('started', (1,), 'bool'),
            ('feedforward_force', ('nv',), 'real'), ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    pd_law.joint_space(model, 'pd_replan')
    # what the reference refuses at the step, refused here for every device (the kernel's bind also refuses them)
    chain.ordered('pd_replan', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, device='reference', **optional):
    started = state['started']
    goal = tuple(state[f'goal_{order}'] for order in ORDERS)
    measured = (d.qpos, d.qvel, np.zeros_like(d.qvel))

    def carried(part, fresh):
        return tuple(np.where(started, state[f'{part}_{order}'], value)
                     for order, value in zip(ORDERS, fresh, strict=True))

    history = History(carried('start', measured), carried('planned', goal),
                      np.where(started, state['planned_duration'], state['duration']),
                      np.where(started, state['elapsed'], 0), carried('target', measured))
    result = ops.run('pd_replan',
        pd_law.inertia(m, d), d.qpos, d.qvel, history, *goal, state['duration'], state['kp'], state['kd'],
        pd_law.timestep(m, d), enabled=state['enabled'], qfrc_bias=d.qfrc_bias, qfrc_applied=pd_law.held_load(d),
        device=device, **optional)
    committed = result.history
    changed = {'planned_duration': committed.duration, 'elapsed': committed.elapsed,
               'started': np.ones_like(started), 'feedforward_force': result.feedforward_force,
               'unlimited_force': result.unlimited_force, 'force': result.actuator_force}
    for part, values in (('start', committed.start), ('planned', committed.goal), ('target', committed.current)):
        changed.update({f'{part}_{order}': value for order, value in zip(ORDERS, values, strict=True)})
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
