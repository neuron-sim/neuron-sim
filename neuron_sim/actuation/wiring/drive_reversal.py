"""Force-stage member ``drive_reversal``: backlash and presliding friction on one transmission branch.

The input side moves at ``drive_reversal_input_vel`` (actuator coordinate; ``Options(initial=...)`` and
``Solver.write``), the output side is the actuator; their relative velocity advances the input-minus-output
``offset`` across the gap ``gap``. The law's actuator force is the command; the bristle friction of the
engaged flank is subtracted, tension at a unilateral flank is rejected, and the result replaces the
actuator force. Constants ``gap``, ``stiffness``, ``static_friction``, ``dynamic_friction``,
``stribeck_velocity``, ``viscous`` (per actuator). State ``offset``, ``side`` and ``displacement`` (fed back
on the next step; starting values with ``Options(initial=...)``), ``friction_force`` and ``dissipation``
(joules this step).

On the simulator the step runs the operator's kernel (built once per actuator and joint count, launched port by
port); on cpu its NumPy reference.
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.drive_presliding import check_friction
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('gap', 'stiffness', 'static_friction', 'dynamic_friction', 'stribeck_velocity', 'viscous')
INPUTS = ('input_vel',)


def state(constants):
    return (('input_vel', ('nu',), 'real'), ('offset', ('nu',), 'real'), ('side', ('nu',), 'int'),
            ('displacement', ('nu',), 'real'), ('friction_force', ('nu',), 'real'), ('dissipation', ('nu',), 'real'))


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared: the friction model as
    ``drive_presliding.check_friction``, and ``gap`` finite and nonnegative, scalar or per actuator."""
    check_friction('drive_reversal', constants, model.nu)
    chain.constant('drive_reversal', 'gap', constants['gap'], (model.nu,), nonnegative=True, env=False)


@functools.cache
def _kernel(nu, nv):
    return ops.build('drive_reversal', nu=nu, nv=nv)


def _launch(device, offset, velocity, command, side, displacement, dt, model, actuator_moment):
    """The kernel's outputs as (nenv, nu) arrays by output name (``side`` in ``side``'s dtype): every per-actuator
    constant broadcast over the environments, the timestep per environment and ``reset`` off."""
    nenv, nu, nv = actuator_moment.shape
    if not all(np.isfinite(value).all() for value in (offset, velocity, command, displacement, actuator_moment)):
        raise ValueError('drive_reversal: expected finite drive arrays')   # as the reference refuses
    constants = {name: np.broadcast_to(value, (nenv, nu)) for name, value in zip(CONSTANTS, model, strict=True)}
    outputs = ops.launch(_kernel(nu, nv), device=device, offset=offset, velocity=velocity, command=command,
                         side=side, displacement=displacement, timestep=np.broadcast_to(dt, (nenv,)),
                         actuator_moment=actuator_moment, reset=np.zeros(nenv, dtype=bool), **constants)
    return {name: value.reshape(nenv, -1).astype(side.dtype if name == 'side' else offset.dtype)
            for name, value in outputs.items()}


def apply(m, d, ctrl, force, state, *, device='reference', **constants):
    command = force['actuator_force']
    dtype, nu = command.dtype, command.shape[1]
    model = parameters(dtype, (nu,), *(constants[name] for name in CONSTANTS))
    velocity = state['input_vel'] - d.actuator_velocity.astype(dtype, copy=False)
    moment = d.actuator_moment.astype(dtype, copy=False)
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, state['offset'], velocity, command, state['side'],
                                                 state['displacement'], timestep(m, dtype), model, moment))
    else:
        result = ops.reference('drive_reversal')(
            state['offset'], velocity, command, state['side'], state['displacement'], timestep(m, dtype), *model,
            moment)
    return ({'actuator_force': result.actuator_force},
            {'offset': result.offset, 'side': result.side, 'displacement': result.displacement,
             'friction_force': result.friction_force, 'dissipation': result.dissipation})
