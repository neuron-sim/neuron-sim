"""PD law ``pd_voltage_envelope``: coupled implicit joint PD within the voltage and current limits of DC motors.

Every joint is a hinge or a slide, each driven directly by a DC motor winding. Each step the law bounds
each joint force by what the winding can reach from its last current within the terminal voltage rail
(back-EMF frozen at the current speed) and the current rating, then solves coupled implicit PD with the
joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of ordinary actuation),
refitting the free axes each round. Its force is added to ``qfrc_actuator``. Constants ``resistance``,
``inductance``, ``torque_constant``, ``voltage_limit``, ``current_limit`` (scalar or per degree of
freedom); optional ``rounds``. Inputs per degree of freedom (``ImplicitPD(initial=...)`` and
``Solver.write``): ``pd_voltage_envelope_target_qpos``, ``_target_qvel``, ``_kp``, ``_kd``. State carried
from step to step: ``pd_voltage_envelope_current`` (winding current; zero after ``Solver.reset``);
further ``_back_emf``, ``_voltage``, ``_force_min``, ``_force_max``, ``_electrical_power``,
``_electrical_work`` and ``_force``.
"""

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('resistance', 'inductance', 'torque_constant', 'voltage_limit', 'current_limit')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('rounds',)
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd')
OUTPUTS = ('back_emf', 'voltage', 'force_min', 'force_max', 'electrical_power', 'electrical_work')


def state(constants):
    return tuple((field, ('nv',), 'real') for field in (*INPUTS, 'current', *OUTPUTS, 'force'))


def check(model, constants, nenv=None):
    pd_law.joint_space(model, 'pd_voltage_envelope')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them;
    # pd_voltage_envelope/reference.py:61-73 also broadcasts each to (nenv, nv))
    name = 'pd_voltage_envelope'
    for key in ('resistance', 'torque_constant'):
        chain.constant(name, key, constants[key], (model.nv,), positive=True, env=nenv)
    for key in ('inductance', 'voltage_limit', 'current_limit'):
        chain.constant(name, key, constants[key], (model.nv,), nonnegative=True, env=nenv)
    chain.count(name, 'rounds', constants.get('rounds', 8))


def apply(m, d, state, *, resistance, inductance, torque_constant, voltage_limit, current_limit,
          device='reference', **optional):
    result = ops.run('pd_voltage_envelope',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'], state['kd'],
        pd_law.held_load(d), pd_law.timestep(m, d), state['current'], resistance, inductance, torque_constant,
        voltage_limit, current_limit, device=device, **optional)
    changed = {field: getattr(result, field) for field in OUTPUTS}
    changed.update(current=result.current, force=result.actuator_force)
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
