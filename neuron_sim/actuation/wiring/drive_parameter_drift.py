"""Force-stage member ``drive_parameter_drift``: drifting motor parameters with a DC winding step.

The law actuator force is the commanded terminal voltage (as for ``motor_current``). Each actuator's
resistance, torque constant and viscous coefficient follow a bounded mean-reverting drift (``baseline``
and ``tau``, ``sigma`` (nu, 3), ``bounds`` (nu, 3, 2)); the winding (``inductance``, ``voltage_limit``,
``current_limit``) then gives the force ``torque_constant * current - viscous * actuator_velocity``.
Input ``drive_parameter_drift_innovation`` holds the centred unit-variance samples of the step, (nu, 3)
in actuator-major order, or (G,) mixed by the optional constant ``mixing`` (nu, 3, G) (``Solver.write``
before each step; zero: no innovation). State ``drive_parameter_drift_parameters`` (nu, 3) and ``_current``
are fed back on the next step; ``_primed`` is false until an environment's first step, which starts from
``baseline`` and zero current. ``_copper_loss`` and ``_viscous_loss`` report the step. The optional mask
``frozen`` holds both histories. On the simulator the step runs the operator's kernel (one build per actuator,
degree-of-freedom and innovation count).
"""

import functools

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_parameter_drift.reference import DriveHistory
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('baseline', 'bounds', 'tau', 'sigma', 'inductance', 'voltage_limit', 'current_limit')
OPTIONAL = ('mixing', 'frozen')
INPUTS = ('innovation',)


def state(constants):
    mixing = constants.get('mixing')
    width = ('nu', 3) if mixing is None else (np.shape(mixing)[-1],)
    return (('innovation', width, 'real'), ('parameters', ('nu', 3), 'real'), ('current', ('nu',), 'real'),
            ('primed', (1,), 'bool'), ('copper_loss', ('nu',), 'real'), ('viscous_loss', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, before its state is sized; each
    scalar or broadcasting to its shape, with no environment axis, and finite: ``baseline``, ``tau``, ``sigma``
    (nu, 3) with ``tau`` positive and ``sigma`` nonnegative; ``bounds`` (nu, 3, 2) with ``0 <= lower``, a positive
    resistance bound ``lower[:, 0]`` and ``lower <= baseline <= upper``; ``inductance``, ``voltage_limit``,
    ``current_limit`` (nu,) nonnegative; ``mixing`` None or (nu, 3, G) with G >= 1 innovation columns."""
    name, nu = 'drive_parameter_drift', model.nu
    baseline = np.broadcast_to(chain.constant(name, 'baseline', constants['baseline'], (nu, 3), env=False), (nu, 3))
    chain.constant(name, 'tau', constants['tau'], (nu, 3), positive=True, env=False)
    chain.constant(name, 'sigma', constants['sigma'], (nu, 3), nonnegative=True, env=False)
    bounds = np.broadcast_to(chain.constant(name, 'bounds', constants['bounds'], (nu, 3, 2), env=False), (nu, 3, 2))
    lower, upper = bounds[..., 0], bounds[..., 1]
    if np.any(lower < 0) or np.any(lower[:, 0] == 0):
        chain.refuse(name, 'constant bounds must have nonnegative lower bounds and a positive lower resistance '
                           'bound (bounds[:, 0, 0])')
    if np.any((baseline < lower) | (baseline > upper)):
        chain.refuse(name, 'constant baseline must lie within bounds')
    for key in ('inductance', 'voltage_limit', 'current_limit'):
        chain.constant(name, key, constants[key], (nu,), nonnegative=True, env=False)
    mixing = constants.get('mixing')
    if mixing is not None:
        width = np.shape(mixing)[-1:]
        if not width or not width[0]:
            chain.refuse(name, f'constant mixing must be None or a (nu, 3, G) factor with G >= 1, got shape '
                               f'{np.shape(mixing)}')
        chain.constant(name, 'mixing', mixing, (nu, 3, width[0]), env=False)
    # what the reference refuses at the step (reference.py:53), refused here for every device (the kernel's bind
    # too, with another message): frozen is a scalar or per-environment mask; apply casts it to boolean
    frozen = np.shape(constants.get('frozen', False))
    if frozen != () and not (len(frozen) == 1 and nenv in (None, frozen[0])):
        chain.refuse(name, f'constant frozen must be a scalar or ({"nenv" if nenv is None else nenv},) mask, got '
                           f'shape {frozen}')


@functools.cache
def _spec(nu, nv, ninnovation):
    from neuron_sim.actuation.drives.drive_parameter_drift import kernel

    return kernel.DriveSpec(nu, nv, ninnovation)


def _single(value):
    """``value`` in float32, the kernel's precision (None stays None)."""
    return None if value is None else np.asarray(value, np.float32)


def _launch(device, moment, qvel, voltage, dt, *constants, mixing, history, frozen, reset):
    """The operator's kernel on ``device``: ``{output port: array}``, each (nenv, ...) in float32."""
    from neuron_sim.actuation.drives.drive_parameter_drift import kernel

    *constants, innovation = (_single(value) for value in constants)
    data = kernel.bind(_single(moment), _single(qvel), _single(voltage), _single(dt), *constants, innovation,
                       mixing=_single(mixing), history=DriveHistory(*map(_single, history)), frozen=frozen,
                       reset=reset)
    spec = _spec(voltage.shape[1], qvel.shape[1], innovation.shape[1])
    return ops.launch(kernel.build(spec), device=device,
                      **{name: getattr(data, name) for name in kernel.BINDING.reads})


def apply(m, d, ctrl, force, state, *, baseline, bounds, tau, sigma, inductance, voltage_limit, current_limit,
          mixing=None, frozen=False, device='reference'):
    voltage = force['actuator_force']
    dtype, nu = voltage.dtype, voltage.shape[1]
    nenv = len(voltage)
    baseline, tau, sigma = parameters(dtype, (nu, 3), baseline, tau, sigma)
    (bounds,) = parameters(dtype, (nu, 3, 2), bounds)
    inductance, voltage_limit, current_limit = parameters(dtype, (nu,), inductance, voltage_limit, current_limit)
    innovation = state['innovation'].reshape(nenv, -1)
    if mixing is not None:
        (mixing,) = parameters(dtype, (nu, 3, innovation.shape[1]), mixing)
    inputs = (d.actuator_moment, d.qvel, voltage, timestep(m, dtype), baseline, bounds, tau, sigma, inductance,
              voltage_limit, current_limit, innovation)
    options = dict(mixing=mixing, history=DriveHistory(state['parameters'], state['current']),
                   frozen=np.asarray(frozen, dtype=bool), reset=~state['primed'][:, 0])
    if device != 'reference':
        result = _launch(device, *inputs, **options)
        force, drifted, current, copper, viscous = (
            result[name].astype(dtype) for name in ('actuator_force', 'parameters', 'current', 'copper_loss',
                                                    'viscous_loss'))
        return ({'actuator_force': force.reshape(nenv, nu)},
                {'parameters': drifted.reshape(nenv, nu, 3), 'current': current.reshape(nenv, nu),
                 'primed': np.ones((nenv, 1), dtype=bool), 'copper_loss': copper.reshape(nenv, nu),
                 'viscous_loss': viscous.reshape(nenv, nu)})
    result = ops.reference('drive_parameter_drift')(*inputs, **options)
    return ({'actuator_force': result.actuator_force},
            {'parameters': result.history.parameters, 'current': result.history.current,
             'primed': np.ones((nenv, 1), dtype=bool), 'copper_loss': result.copper_loss,
             'viscous_loss': result.viscous_loss})
