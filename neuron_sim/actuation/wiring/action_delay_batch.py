"""Drive law ``action_delay_batch``: per-environment command delay ring with calibration, then actuation.

Every step writes the working control into a ring of constant ``capacity`` frames and reads the frame
``delay`` steps back (constant, integer, scalar or per environment, below ``capacity``). Optional
``gain`` and ``bias`` (scalar, per actuator or per environment and actuator; default 1 and 0) calibrate it,
then it is clipped to the control range (the model's where limited, else the widest finite range) and
optional ``disabled`` actuators get zero; an environment with a bad value gets zero for all. The standard
``actuation`` operator then runs on that control. State ``queue``, ``cursor`` (next write) and ``bad``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.core.actuation.static import BINDING as ACTUATION
from neuron_sim.actuation.wiring import chain

STAGE = 'law'
READS = ()
WRITES = ACTUATION.writes
CONSTANTS = ('capacity', 'delay')
OPTIONAL = ('gain', 'bias', 'disabled')


def state(constants):
    capacity = int(constants['capacity'])
    return (('queue', (capacity, 'nu'), 'real'), ('cursor', (1,), 'int'), ('bad', (1,), 'bool'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    capacity = np.asarray(constants['capacity'])
    if capacity.ndim or capacity.dtype.kind not in 'iu' or capacity < 1:
        raise OptionsError('actuation Options.drive: action_delay_batch needs capacity, a positive integer')
    chain.standard_actuators(model, 'action_delay_batch')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too,
    # with another message): delay an integer ring index below capacity, scalar or per environment; gain and bias
    # broadcasting to (nenv, nu) (any value: a bad one zeros the environment); disabled a (nu,) or (nenv, nu)
    # boolean mask
    name = 'action_delay_batch'
    chain.integer(name, 'delay', constants['delay'], (), minimum=0, maximum=int(capacity) - 1, env=nenv)
    for key, default in (('gain', 1), ('bias', 0)):
        _broadcasts(name, key, constants.get(key, default), (model.nu,), nenv)
    disabled = constants.get('disabled')
    if disabled is not None:
        shape = np.shape(disabled)
        if shape != (model.nu,) and not (len(shape) == 2 and shape[1] == model.nu and nenv in (None, shape[0])):
            chain.refuse(name, f'constant disabled must be a ({model.nu},) or (nenv, {model.nu}) mask, got shape '
                               f'{np.shape(disabled)}')
        chain.boolean(name, 'disabled', disabled)


def _broadcasts(name, key, value, shape, nenv):
    """Refuse a constant ``key`` whose shape does not broadcast to ``shape`` with an optional leading environment
    axis (of length ``nenv`` or 1 when ``nenv`` is given); its values are not checked."""
    given = np.shape(value)
    core = given[1:] if len(given) == len(shape) + 1 else given
    try:
        fits = len(core) <= len(shape) and np.broadcast_shapes(core, shape) == tuple(shape)
    except ValueError:
        fits = False
    if len(given) == len(shape) + 1 and nenv is not None and given[0] not in (1, nenv):
        fits = False
    if not fits:
        chain.refuse(name, f'constant {key} must be a scalar or broadcast to (nenv, {shape[-1]}), got shape {given}')


def transmit(m, d, force, *, device='reference', **constants):
    """The standard transmission of a force the drive chain replaced (the law calls ``actuation``)."""
    return chain.actuation_transmit(m, d, force, device=device)


def apply(m, d, ctrl, force, state, *, capacity, delay, gain=1, bias=0, disabled=None, device='reference'):
    dtype = ctrl.dtype
    nenv = ctrl.shape[0]
    effective, queue, cursor, bad = ops.run(
        'action_delay_batch', ctrl, state['queue'], state['cursor'][:, 0],
        np.array(np.broadcast_to(np.asarray(delay), (nenv,))),
        np.array(np.broadcast_to(np.asarray(gain, dtype=dtype), ctrl.shape)),
        np.array(np.broadcast_to(np.asarray(bias, dtype=dtype), ctrl.shape)),
        chain.bounds(m.actuator_ctrllimited, m.actuator_ctrlrange, dtype), disabled=disabled, device=device)
    result = chain.actuation_segment(m, d.replace(ctrl=effective), device=device)
    return ({key: getattr(result, key) for key in ACTUATION.writes},
            {'queue': queue, 'cursor': cursor, 'bad': bad})
