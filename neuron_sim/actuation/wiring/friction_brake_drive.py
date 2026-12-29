"""Force-stage member ``friction_brake_drive``: friction brakes sharing a stopping impulse per shaft.

Constant ``shaft_id`` (nu,) maps each brake actuator to a shaft (-1: not a brake; such actuators keep
their force). The shafts are ``0 .. max(shaft_id)``, each with at least one brake; a shaft's speed is the
actuator velocity of its first brake in the step. The brake request is the law force, clipped at zero (a
negative command releases the brake). Requests capped by ``max_torque``, faded from ``onset`` to
``cutoff`` by the brake temperature, share a stopping impulse no larger than stops ``inertia`` (per shaft)
within the timestep; the brake force becomes the average torque of that impulse, opposing the shaft
speed. The step itself integrates the joint velocities with it. State
``friction_brake_drive_temperature`` (brakes, raw degrees Celsius: give the starting temperature, normally
``ambient``, with ``Options(initial=...)``) and ``_dissipated_energy`` are fed back on the next step;
``_heat`` reports the step. Optional ``enabled`` is a scalar or one flag per brake.

On the simulator the step runs the operator's kernel (built once per brake-to-shaft routing and joint count,
its ports bound with the kernel's ``bind``, launched port by port; float32); on cpu its NumPy reference.
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('shaft_id', 'inertia', 'max_torque', 'ambient', 'capacity', 'conductance', 'onset', 'cutoff')
OPTIONAL = ('enabled',)


def _brakes(shaft_id):
    return np.flatnonzero(np.asarray(shaft_id) >= 0)


def state(constants):
    brakes = len(_brakes(constants['shaft_id']))
    return (('temperature', (brakes,), 'real'), ('dissipated_energy', (brakes,), 'real'),
            ('heat', (brakes,), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    shaft = np.asarray(constants['shaft_id'])
    brakes = shaft[shaft >= 0]
    if (shaft.shape != (model.nu,) or shaft.dtype.kind not in 'iu' or np.any(shaft < -1) or not brakes.size
            or not np.array_equal(np.unique(brakes), np.arange(brakes.max() + 1))):
        raise OptionsError('actuation Options.inserts: friction_brake_drive needs shaft_id as nu shaft indices or -1, '
                           'every shaft 0 .. max with a brake')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    name = 'friction_brake_drive'
    # inertia broadcasts to (nenv, shafts), the others to (nenv, brakes), as the reference and the kernel's bind
    # broadcast them
    shafts, per_brake = (int(brakes.max()) + 1,), brakes.shape
    chain.constant(name, 'inertia', constants['inertia'], shafts, positive=True, env=nenv)
    chain.constant(name, 'capacity', constants['capacity'], per_brake, positive=True, env=nenv)
    for key in ('max_torque', 'conductance'):
        chain.constant(name, key, constants[key], per_brake, nonnegative=True, env=nenv)
    chain.constant(name, 'ambient', constants['ambient'], per_brake, env=nenv)
    chain.ordered(name, 'onset', chain.constant(name, 'onset', constants['onset'], per_brake, env=nenv), 'cutoff',
                  chain.constant(name, 'cutoff', constants['cutoff'], per_brake, env=nenv), strict=True)


@functools.cache
def _kernel(shaft, nv):
    from neuron_sim.actuation.drives.friction_brake_drive.kernel import BrakeSpec

    return ops.build('friction_brake_drive', BrakeSpec(shaft, max(shaft) + 1, nv))


def _launch(device, actuator_moment, shaft, shaft_velocity, inertia, request, max_torque, temperature, dt, ambient,
            capacity, conductance, onset, cutoff, *, dissipated_energy, enabled):
    """The kernel's outputs as (nenv, -1) arrays by output name: the ports of the kernel's ``bind`` on the
    reference's arguments in float32, the shaft routing static in the build."""
    from neuron_sim.actuation.drives.friction_brake_drive import kernel as brake

    def real(value):
        return np.asarray(value, dtype=np.float32)

    on = np.broadcast_to(enabled, request.shape)
    if not all(np.isfinite(value).all() for value in (
            shaft_velocity, temperature[on], request[on], actuator_moment[on],
            np.broadcast_to(dissipated_energy, request.shape)[on])):
        raise ValueError('friction_brake_drive: expected finite shaft speeds and active state')   # as the reference
    kernel = _kernel(tuple(int(index) for index in shaft), actuator_moment.shape[2])
    data = brake.bind(real(actuator_moment), real(shaft_velocity), inertia, real(request), max_torque,
                      real(temperature), float(dt), ambient, capacity, conductance, onset, cutoff,
                      dissipated_energy=dissipated_energy, enabled=enabled)
    outputs = ops.launch(kernel, device=device, **{name: getattr(data, name) for name in brake.BINDING.reads})
    return {name: value.reshape(len(request), -1).astype(request.dtype) for name, value in outputs.items()}


def apply(m, d, ctrl, force, state, *, shaft_id, inertia, max_torque, ambient, capacity, conductance, onset,
          cutoff, enabled=True, device='reference'):
    candidate = force['actuator_force']
    shaft_id = np.asarray(shaft_id)
    brakes = _brakes(shaft_id)
    shaft = shaft_id[brakes]
    first = np.unique(shaft, return_index=True)[1]
    velocity = d.actuator_velocity[:, brakes][:, first]
    request = np.maximum(candidate[:, brakes], 0)
    arguments = (d.actuator_moment[:, brakes], shaft, velocity, inertia, request, max_torque, state['temperature'],
                 timestep(m, candidate.dtype), ambient, capacity, conductance, onset, cutoff)
    options = dict(dissipated_energy=state['dissipated_energy'], enabled=np.asarray(enabled, dtype=bool))
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, *arguments, **options))
    else:
        result = ops.reference('friction_brake_drive')(*arguments, **options)
    after = candidate.copy()
    after[:, brakes] = result.actuator_force
    return ({'actuator_force': after},
            {'temperature': result.temperature, 'dissipated_energy': result.dissipated_energy, 'heat': result.heat})
