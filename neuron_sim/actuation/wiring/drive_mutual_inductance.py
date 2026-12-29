"""Force-stage member ``drive_mutual_inductance``: groups of magnetically coupled DC windings.

Constant ``windings`` (groups, width) names the actuator of each winding (distinct indices). The law
actuator force of a winding's actuator is its terminal voltage; ``inductance`` broadcasts to
(groups, width, width); the other parameters to (groups, width). The coupled currents advance by
backward Euler and the force of a winding's actuator becomes ``torque_constant * current``; actuators
outside ``windings`` keep their force. An environment with an invalid inductance block or a failed
solve gets zero winding force. State ``drive_mutual_inductance_current`` (groups, width; fed back on the
next step), ``_copper_loss`` and ``_bad``. On the simulator the step runs the operator's kernel (one build per
group count, width and degree-of-freedom count).
"""

import functools

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('windings', 'resistance', 'inductance', 'emf_constant', 'torque_constant')
OPTIONAL = ('current_limit', 'enabled')


def state(constants):
    shape = np.shape(constants['windings'])
    return (('current', shape, 'real'), ('copper_loss', shape, 'real'), ('bad', (1,), 'bool'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    windings = np.asarray(constants['windings'])
    if (windings.ndim != 2 or not windings.size or windings.dtype.kind not in 'iu'
            or np.unique(windings).size != windings.size or np.any((windings < 0) | (windings >= model.nu))):
        raise OptionsError('actuation Options.inserts: drive_mutual_inductance needs windings as a (groups, width) '
                           'array of '
                           'distinct actuator indices')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    name, width = 'drive_mutual_inductance', windings.shape[1]
    chain.values(name, 'resistance', constants['resistance'], nonnegative=True)
    chain.values(name, 'current_limit', constants.get('current_limit', np.inf), nonnegative=True, infinite=('+',))
    if np.shape(constants['inductance'])[-2:] != (width, width):
        chain.refuse(name, f'constant inductance must end in square ({width}, {width}) blocks, got shape '
                           f'{np.shape(constants["inductance"])}')
    # what the reference refuses at the step, refused here for every device (the kernel's launch too, with another
    # message): the parameters broadcast over the (nenv, groups, width) current, inductance over (nenv, groups,
    # width, width); apply casts enabled to boolean
    shape = windings.shape
    for key in ('resistance', 'emf_constant', 'torque_constant', 'current_limit', 'enabled', 'inductance'):
        if key in constants:
            _broadcasts(name, key, constants[key], shape + (width,) * (key == 'inductance'), nenv)


def _broadcasts(name, key, value, shape, nenv):
    """Refuse a constant ``key`` whose shape does not broadcast to ``(nenv, *shape)`` (any leading length when
    ``nenv`` is None), as ``np.broadcast_to`` in the reference refuses it."""
    given = np.shape(value)
    rows = nenv if nenv is not None else given[0] if len(given) > len(shape) else 1
    try:
        fits = np.broadcast_shapes(given, (rows, *shape)) == (rows, *shape)
    except ValueError:
        fits = False
    if not fits:
        chain.refuse(name, f'constant {key} must broadcast to ({"nenv" if nenv is None else nenv}, '
                           f'{", ".join(map(str, shape))}), got shape {given}')


@functools.cache
def _kernel(groups, width, nv):
    from neuron_sim.actuation.drives.drive_mutual_inductance import kernel

    return kernel.build(groups=groups, width=width, nv=nv)


def _launch(device, moment, qvel, current, voltage, resistance, inductance, dt, emf_constant, torque_constant,
            current_limit=np.inf, enabled=True):
    """The operator's kernel on ``device``: ``{output port: array}``, the windings of an environment in rows.

    Every parameter broadcasts as in the reference: ``inductance`` over (nenv, groups, width, width), the others
    over the (nenv, groups, width) current, so scalars, per-winding and per-environment values all reach the kernel.
    """
    nenv, groups, width = current.shape
    rows = (nenv, groups * width)

    def per_winding(value, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), current.shape).reshape(rows)

    ports = dict(actuator_moment=moment.reshape(*rows, -1), qvel=qvel, current=per_winding(current),
                 voltage=per_winding(voltage), resistance=per_winding(resistance),
                 inductance=np.broadcast_to(np.asarray(inductance, np.float32),
                                            (*current.shape, width)).reshape(*rows, width),
                 timestep=np.full((nenv, 1), dt, np.float32), emf_constant=per_winding(emf_constant),
                 torque_constant=per_winding(torque_constant), current_limit=per_winding(current_limit),
                 enabled=per_winding(enabled, bool))
    return ops.launch(_kernel(groups, width, qvel.shape[1]), device=device, **ports)


def apply(m, d, ctrl, force, state, *, windings, resistance, inductance, emf_constant, torque_constant,
          device='reference', **optional):
    candidate = force['actuator_force']
    windings = np.asarray(windings)
    inputs = (d.actuator_moment[:, windings], d.qvel, state['current'], candidate[:, windings], resistance,
              inductance, timestep(m, candidate.dtype), emf_constant, torque_constant)
    after = candidate.copy()
    if device != 'reference':
        result = _launch(device, *inputs, **optional)
        shape, dtype = state['current'].shape, candidate.dtype
        after[:, windings] = result['actuator_force'].reshape(shape)
        return ({'actuator_force': after},
                {'current': result['current'].reshape(shape).astype(dtype),
                 'copper_loss': result['copper_loss'].reshape(shape).astype(dtype),
                 'bad': result['bad_env'].reshape(-1, 1).astype(bool)})
    result = ops.reference('drive_mutual_inductance')(*inputs, **optional)
    after[:, windings] = result.actuator_force
    return ({'actuator_force': after},
            {'current': result.current, 'copper_loss': result.copper_loss, 'bad': result.bad_env})
