"""Force-stage member ``drive_torsion_chain``: a serial torsional drivetrain between each motor and its load.

Every actuator drives a chain of nodes joined by torsion springs and dampers, advanced by backward Euler.
The law's actuator force is the motor torque on the first node; the last node is the load: its velocity is
the actuator velocity at entry and its angle the actuator length. The torque the last segment transmits to
the load replaces the actuator force. Constants ``inertia`` (nodes,) or (nu, nodes), the last entry being
the load inertia the chain assumes, ``stiffness`` and ``damping`` (nodes - 1,) or (nu, nodes - 1);
optional ``connected`` (same shape, bool) opens segments where false. State ``velocity`` (nu, nodes) and
``twist`` (nu, nodes - 1) (fed back on the next step; starting values with ``Options(initial=...)``),
``segment_torque``, ``dissipation`` (nu, nodes - 1), ``load_angle`` and ``load_velocity`` (the operator's own
load prediction; the step integrates the load itself).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('inertia', 'stiffness', 'damping')
OPTIONAL = ('connected',)


def _nodes(constants):
    return np.shape(constants['inertia'])[-1]


def check(model, constants):
    from neuron_sim.errors import OptionsError

    shape = np.shape(constants['inertia'])
    if len(shape) not in (1, 2) or shape[-1] < 2 or (len(shape) == 2 and shape[0] != model.nu):
        raise OptionsError('actuation Options.inserts: drive_torsion_chain needs inertia (nodes,) or (nu, nodes) with '
                           'at least '
                           'two nodes')
    # what the reference and the kernel's bind refuse at the step, refused here for every device (one message)
    name, nodes = 'drive_torsion_chain', (model.nu, shape[-1])
    segments = (model.nu, shape[-1] - 1)
    chain.constant(name, 'inertia', constants['inertia'], nodes, positive=True, env=False)
    for key in ('stiffness', 'damping'):
        chain.constant(name, key, constants[key], segments, nonnegative=True, env=False)
    connected = chain.boolean(name, 'connected', constants.get('connected', True))
    chain.constant(name, 'connected', connected, segments, env=False)


def state(constants):
    nodes = _nodes(constants)
    return (('velocity', ('nu', nodes), 'real'), ('twist', ('nu', nodes - 1), 'real'),
            ('segment_torque', ('nu', nodes - 1), 'real'), ('dissipation', ('nu', nodes - 1), 'real'),
            ('load_angle', ('nu',), 'real'), ('load_velocity', ('nu',), 'real'))


def apply(m, d, ctrl, force, state, *, inertia, stiffness, damping, connected=True, device='reference'):
    motor = force['actuator_force']
    dtype, (nenv, nu) = motor.dtype, motor.shape
    nodes = np.shape(inertia)[-1]
    inertia = np.array(np.broadcast_to(np.asarray(inertia, dtype=dtype), (nu, nodes)))
    stiffness, damping = (np.array(np.broadcast_to(np.asarray(value, dtype=dtype), (nu, nodes - 1)))
                          for value in (stiffness, damping))
    connected = np.broadcast_to(np.asarray(connected), (nu, nodes - 1))
    velocity = state['velocity'].copy()
    velocity[:, :, -1] = d.actuator_velocity
    length = d.actuator_length.astype(dtype, copy=False)
    dt = timestep(m, dtype)
    output = {name: [] for name in ('qvel', 'twist', 'load_angle', 'load_velocity', 'load_torque', 'segment_torque',
                                    'dissipation')}
    for slot in range(nu):
        end_torque = np.stack((motor[:, slot], np.zeros(nenv, dtype)), axis=1)
        result = ops.run('drive_torsion_chain', velocity[:, slot], state['twist'][:, slot].copy(),
                         length[:, slot].copy(), end_torque, dt, inertia[slot], stiffness[slot], damping[slot],
                         connected=connected[slot], device=device)
        for name, values in output.items():
            values.append(getattr(result, name))
    joined = {name: np.stack(values, axis=1) for name, values in output.items()}
    return ({'actuator_force': joined['load_torque']},
            {'velocity': joined['qvel'], 'twist': joined['twist'], 'segment_torque': joined['segment_torque'],
             'dissipation': joined['dissipation'], 'load_angle': joined['load_angle'],
             'load_velocity': joined['load_velocity']})
