"""Force-stage member ``motor_switch_cycle``: DC windings switched by edge-aligned PWM within a step.

The law actuator force is the signed voltage applied during the on part of each switching period
(constants ``period`` in seconds and ``duty`` in [0, 1], scalar or per actuator). The force is the
step's mean torque. State ``motor_switch_cycle_current`` and ``_phase`` (time into the switching period,
fed back on the next step; zero at the start), the step's ``_electrical_work`` and ``_copper_loss``, and
``_over_budget`` (a motor that needed more switching intervals than the operator allows keeps its state
and gives zero force). On the simulator the step runs the operator's kernel (one build per actuator and
degree-of-freedom count).
"""

import functools

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import check_winding, parameters, timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('resistance', 'inductance', 'torque_constant', 'period', 'duty')


def state(constants):
    return (('current', ('nu',), 'real'), ('phase', ('nu',), 'real'), ('electrical_work', ('nu',), 'real'),
            ('copper_loss', ('nu',), 'real'), ('over_budget', ('nu',), 'bool'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant:
    ``resistance``, ``inductance``, ``torque_constant`` as ``motor_current.check_winding``; ``period`` positive
    (the phase starts at zero and must stay below it) and ``duty`` in [0, 1], scalar, per actuator or per
    environment."""
    name, shape = 'motor_switch_cycle', (model.nu,)
    check_winding(name, constants, model.nu, ('resistance', 'inductance', 'torque_constant'))
    chain.constant(name, 'period', constants['period'], shape, positive=True, env=nenv)
    duty = chain.constant(name, 'duty', constants['duty'], shape, nonnegative=True, env=nenv)
    if np.any(duty > 1):
        chain.refuse(name, f'constant duty must lie in [0, 1], got {duty[duty > 1].flat[0]!r}')


@functools.cache
def _spec(nu, nv):
    from neuron_sim.actuation.drives.motor_switch_cycle import kernel

    return kernel.MotorSpec(nu, nv)


def _launch(device, *inputs):
    """The operator's kernel on ``device``: ``{output port: array}``, each (nenv, ...) in the kernel's dtypes."""
    from neuron_sim.actuation.drives.motor_switch_cycle import kernel

    data = kernel.bind(*(np.asarray(value, np.float32) for value in inputs))
    spec = _spec(*data.actuator_moment.shape[1:])
    return ops.launch(kernel.build(spec), device=device,
                      **{name: getattr(data, name) for name in kernel.BINDING.reads})


def apply(m, d, ctrl, force, state, *, resistance, inductance, torque_constant, period, duty, device='reference'):
    voltage = force['actuator_force']
    dtype, shape = voltage.dtype, voltage.shape
    motor = parameters(dtype, shape[1:], resistance, inductance, torque_constant)
    period, duty = parameters(dtype, shape, period, duty)
    inputs = (d.actuator_moment, d.qvel, voltage, state['current'], timestep(m, dtype), *motor, period,
              state['phase'], duty)
    if device != 'reference':
        result = _launch(device, *inputs)
        reals = {name: result[name].reshape(shape).astype(dtype)
                 for name in ('actuator_force', 'current', 'phase', 'electrical_work', 'copper_loss')}
        return ({'actuator_force': reals.pop('actuator_force')},
                {**reals, 'over_budget': result['over_budget'].reshape(shape).astype(bool)})
    result = ops.reference('motor_switch_cycle')(*inputs)
    return ({'actuator_force': result.actuator_force},
            {'current': result.current, 'phase': result.phase, 'electrical_work': result.electrical_work,
             'copper_loss': result.copper_loss, 'over_budget': result.over_budget})
