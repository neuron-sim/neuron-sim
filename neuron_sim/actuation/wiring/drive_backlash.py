"""Force-stage member ``drive_backlash``: two-flank backlash between a motor side and the actuator.

The output side is ``actuator_length`` and ``actuator_velocity``; the motor side is the input
``drive_backlash_input_pos`` and ``drive_backlash_input_vel`` (``Options(initial=...)`` and
``Solver.write``). The transmitted spring-damper force replaces the actuator force. State
``drive_backlash_side`` (engaged flank, fed back on the next step) and ``drive_backlash_deflection``.
On the simulator the step runs the operator's kernel (built per actuator and degree-of-freedom count).
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ()
CONSTANTS = ('gap', 'stiffness', 'damping', 'forcerange')
INPUTS = ('input_pos', 'input_vel')


def state(constants):
    return (('input_pos', ('nu',), 'real'), ('input_vel', ('nu',), 'real'), ('side', ('nu',), 'int'),
            ('deflection', ('nu',), 'real'))


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant, with no
    environment axis: ``gap``, ``stiffness``, ``damping`` finite and nonnegative, scalar or per actuator;
    ``forcerange`` finite (nu, 2) containing zero."""
    name, nu = 'drive_backlash', model.nu
    for key in ('gap', 'stiffness', 'damping'):
        chain.constant(name, key, constants[key], (nu,), nonnegative=True, env=False)
    forcerange = np.broadcast_to(chain.constant(name, 'forcerange', constants['forcerange'], (nu, 2), env=False),
                                 (nu, 2))
    if np.any(forcerange[:, 0] > 0) or np.any(forcerange[:, 1] < 0):
        chain.refuse(name, f'constant forcerange must contain zero (lower <= 0 <= upper), got '
                           f'{constants["forcerange"]!r}')


@functools.cache
def _kernel(nu, nv):
    from neuron_sim.actuation.drives.drive_backlash import kernel

    return kernel.build(types.SimpleNamespace(nu=nu, nv=nv))


def _launch(device, input_pos, output_pos, input_vel, output_vel, side, gap, stiffness, damping, forcerange,
            moment):
    """The operator's kernel on ``device``: ``(actuator_force, side, deflection)``, each (nenv, nu)."""
    nenv, nu = input_pos.shape
    rows = (nenv, nu)
    result = ops.launch(_kernel(nu, moment.shape[2]), device=device, input_pos=input_pos, output_pos=output_pos,
                        input_vel=input_vel, output_vel=output_vel, side=side, gap=np.broadcast_to(gap, rows),
                        stiffness=np.broadcast_to(stiffness, rows), damping=np.broadcast_to(damping, rows),
                        forcerange=np.broadcast_to(forcerange, (nenv, nu, 2)), actuator_moment=moment,
                        reset=np.zeros((nenv, 1), np.int32))
    dtype = input_pos.dtype
    return (result['actuator_force'].reshape(rows).astype(dtype), result['side'].reshape(rows),
            result['deflection'].reshape(rows).astype(dtype))


def apply(m, d, ctrl, force, state, *, gap, stiffness, damping, forcerange, device='reference'):
    dtype, nu = d.actuator_length.dtype, d.actuator_length.shape[1]
    gap, stiffness, damping = (np.array(np.broadcast_to(np.asarray(value, dtype=dtype), (nu,)))
                               for value in (gap, stiffness, damping))
    limits = np.array(np.broadcast_to(np.asarray(forcerange, dtype=dtype), (nu, 2)))
    inputs = (state['input_pos'], d.actuator_length, state['input_vel'], d.actuator_velocity, state['side'],
              gap, stiffness, damping, limits, d.actuator_moment)
    if device != 'reference':
        actuator_force, side, deflection = _launch(device, *inputs)
        return {'actuator_force': actuator_force}, {'side': side, 'deflection': deflection}
    result = ops.reference('drive_backlash')(*inputs)
    return {'actuator_force': result.actuator_force}, {'side': result.side, 'deflection': result.deflection}
