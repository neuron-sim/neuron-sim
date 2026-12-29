"""PD law ``implicit_pd_sample_hold``: multi-rate transmission PD on sampled targets and delayed measurements.

Each actuator's controller runs on an integer tick clock counted from the last reset: a simulation step
is ``substep_ticks`` ticks, a controller samples every ``period`` ticks from offset ``phase``. At each
sample it takes the latest target record and the latest measurement record at least ``delay`` ticks
old, and holds both until the next sample; until both exist the actuator exerts no force. The law
solves with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint loads of the
actuators it does not drive). The enabled actuators get the law's force in place of their ordinary
force; ``qfrc_actuator`` is recomputed through the standard transmission with the model's tendon and joint
force limits and gravity compensation (``pd_law.replace_forces``). Constants ``capacity``
(records per stream), ``period``, ``phase`` (below period), ``delay`` (ticks, scalar or per actuator)
and ``substep_ticks``; optional ``force_min``, ``force_max``. Inputs (``ImplicitPD(initial=...)`` and
``Solver.write``): records ``implicit_pd_sample_hold_target_time`` (capacity,) in ticks,
``_target_length`` and ``_target_velocity`` (capacity, nu), ``_measured_time``, ``_measured_length``
and ``_measured_velocity`` in actuator space likewise (record times strictly increasing in each
environment); per actuator ``_kp``, ``_kd`` and ``_enabled`` (false: the actuator keeps its ordinary
force). An actuator in a group turned off by ``opt.disableactuator`` is never enabled: it gives zero
force, as in ordinary actuation. State ``implicit_pd_sample_hold_clock`` (ticks since reset),
``_next_sample``, the held samples ``_held_target_time``, ``_held_target_length``,
``_held_target_velocity``, ``_held_measured_time``, ``_held_measured_length``, ``_held_measured_velocity``
(time -1: none yet), ``_sample_count``, ``_unlimited_force`` and ``_started`` (false: the clock and the
held samples start afresh on the next step, as after ``Solver.reset``). Tick times are stored as int32,
the type of the records the user writes, so a clock or next sample past ``2**31 - 1`` ticks since the last
reset is refused with a ValueError naming the field (reset the environment before then) instead of
wrapping.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.implicit_pd_sample_hold.reference import Samples, State
from neuron_sim.actuation.wiring import chain, pd_law
from neuron_sim.actuation.wiring.implicit_pd_coupled import check_bounds

READS = ('M', 'qfrc_applied')
WRITES = ('actuator_force', 'qfrc_actuator')
CONSTANTS = ('capacity', 'period', 'phase', 'delay', 'substep_ticks')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_time', 'target_length', 'target_velocity', 'measured_time', 'measured_length',
          'measured_velocity', 'kp', 'kd', 'enabled')
HELD = ('target_time', 'target_length', 'target_velocity', 'measured_time', 'measured_length',
        'measured_velocity')


def state(constants):
    capacity = int(constants['capacity'])
    records = tuple((f'{stream}_{field}', (capacity, 'nu') if field != 'time' else (capacity,),
                     'int' if field == 'time' else 'real')
                    for stream in ('target', 'measured') for field in ('time', 'length', 'velocity'))
    held = tuple((f'held_{name}', ('nu',), 'int' if name.endswith('time') else 'real') for name in HELD)
    return (*records, ('kp', ('nu',), 'real'), ('kd', ('nu',), 'real'), ('enabled', ('nu',), 'bool'),
            ('clock', (1,), 'int'), ('next_sample', ('nu',), 'int'), *held, ('sample_count', ('nu',), 'int'),
            ('unlimited_force', ('nu',), 'real'), ('started', (1,), 'bool'))


def check(model, constants, nenv=None):
    """Refuse constants the law cannot run with when the step is declared: every constant in nonnegative integer
    ticks, ``capacity`` and ``substep_ticks`` positive; ``period``, ``phase`` and ``delay`` scalar, per actuator or
    per environment with ``phase`` below ``period``; ``substep_ticks`` a scalar (the step divides the timestep by it
    and the operator takes one tick duration); ``force_min`` and ``force_max`` as
    ``implicit_pd_coupled.check_bounds``, per actuator."""
    from neuron_sim.errors import OptionsError

    for name in CONSTANTS:
        value = np.asarray(constants[name])
        if value.dtype.kind not in 'iu' or np.any(value < 0):
            raise OptionsError(f'actuation Options.pd_law: pd_law implicit_pd_sample_hold needs {name} in nonnegative '
                               'integer ticks')
    if int(constants['capacity']) < 1 or np.any(np.asarray(constants['substep_ticks']) < 1):
        raise OptionsError('actuation Options.pd_law: pd_law implicit_pd_sample_hold needs a positive capacity and '
                           'substep_ticks')
    # what the reference and the kernel's bind refuse at the step, refused here for every device (one message)
    name, shape = 'implicit_pd_sample_hold', (model.nu,)
    period, phase = (chain.integer(name, key, constants[key], shape, env=nenv) for key in ('period', 'phase'))
    chain.integer(name, 'delay', constants['delay'], shape, env=nenv)
    chain.integer(name, 'substep_ticks', constants['substep_ticks'], (), env=False)
    chain.ordered(name, 'phase', phase, 'period', period, strict=True)
    check_bounds(name, constants, shape, nenv)


def apply(m, d, state, *, capacity, period, phase, delay, substep_ticks, device='reference', **bounds):
    slots = pd_law.outputs(m)
    # actuators of disabled groups give no force, so the law does not count on them
    enabled = state['enabled'] & pd_law.switched_on(m)
    previous = State(state['clock'][:, 0], state['next_sample'],
                     Samples(*(state[f'held_target_{field}'] for field in ('time', 'length', 'velocity'))),
                     Samples(*(state[f'held_measured_{field}'] for field in ('time', 'length', 'velocity'))))
    result = ops.run('implicit_pd_sample_hold',
        pd_law.inertia(m, d), d.actuator_moment[:, slots], d.qvel,
        Samples(state['target_time'], state['target_length'], state['target_velocity']),
        Samples(state['measured_time'], state['measured_length'], state['measured_velocity']),
        state['kp'], state['kd'], period, phase, delay, substep_ticks, pd_law.timestep(m, d) / substep_ticks,
        state=previous, reset_ids=np.flatnonzero(~state['started'][:, 0]), enabled=enabled,
        qfrc_applied=pd_law.actuator_load(m, d, enabled, device), device=device, **bounds)
    held = result.state
    changed = {'clock': held.time, 'next_sample': held.next_sample, 'sample_count': result.sample_count,
               'unlimited_force': result.unlimited_force, 'started': np.ones_like(state['started'])}
    for stream, samples in (('target', held.target), ('measured', held.feedback)):
        for field in ('time', 'length', 'velocity'):
            changed[f'held_{stream}_{field}'] = getattr(samples, field)
    return pd_law.replace_forces(m, d, enabled, result.actuator_force, device), changed
