"""Force-stage member ``drive_shared_cooling``: windings on shared heat sinks that derate the force limit.

The winding current of each actuator is its law force over ``torque_constant`` (zero where the constant is
zero). Constant ``group`` (nu,) assigns each winding to a heat sink; the sink count is ``max(group) + 1``.
The copper loss (``resistance``) heats the windings (``winding_capacity``, ``contact_resistance`` to their
sink) and the sinks (``sink_capacity``, ``conductance`` to ``ambient``), advanced by backward Euler. Each
node permits the full ``force_limit`` up to its onset and linearly less to zero at its cutoff
(``winding_onset``/``winding_cutoff``, ``sink_onset``/``sink_cutoff``); the force of each actuator is
clipped to the tighter of the two. State ``drive_shared_cooling_winding_temperature`` (nu) and
``_sink_temperature`` (sinks) are fed back on the next step (raw degrees Celsius: give the starting
temperatures, normally ``ambient``, with ``Options(initial=...)``); ``_loss_power``, ``_ambient_heat`` and
``_available_force`` report the step. On the simulator the step runs the operator's kernel (built per actuator
and heat sink count).
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('group', 'torque_constant', 'resistance', 'winding_capacity', 'contact_resistance', 'sink_capacity',
             'conductance', 'ambient', 'force_limit', 'winding_onset', 'winding_cutoff', 'sink_onset',
             'sink_cutoff')


def _sinks(constants):
    return int(np.max(constants['group'])) + 1


def state(constants):
    sinks = _sinks(constants)
    return (('winding_temperature', ('nu',), 'real'), ('sink_temperature', (sinks,), 'real'),
            ('loss_power', ('nu',), 'real'), ('ambient_heat', (sinks,), 'real'),
            ('available_force', ('nu',), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    group = np.asarray(constants['group'])
    if group.shape != (model.nu,) or group.dtype.kind not in 'iu' or np.any(group < 0):
        raise OptionsError('actuation Options.inserts: drive_shared_cooling needs group as nu nonnegative heat sink '
                           'indices')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    name = 'drive_shared_cooling'
    # torque_constant is (nu,) with no environment axis (``parameters``); the others broadcast to (nenv, nu) per
    # winding or (nenv, sinks) per sink, as the reference and the kernel's launch broadcast them
    nodes = {key: (_sinks(constants),) if key in _SINK else (model.nu,) for key in CONSTANTS[2:]}
    chain.constant(name, 'torque_constant', constants['torque_constant'], (model.nu,), infinite=('+', '-'), env=False)
    for key in ('winding_capacity', 'sink_capacity', 'contact_resistance'):
        chain.constant(name, key, constants[key], nodes[key], positive=True, env=nenv)
    for key in ('resistance', 'conductance', 'force_limit'):
        chain.constant(name, key, constants[key], nodes[key], nonnegative=True, env=nenv)
    chain.constant(name, 'ambient', constants['ambient'], nodes['ambient'], env=nenv)
    for low, high in (('winding_onset', 'winding_cutoff'), ('sink_onset', 'sink_cutoff')):
        chain.ordered(name, low, chain.constant(name, low, constants[low], nodes[low], env=nenv), high,
                      chain.constant(name, high, constants[high], nodes[high], env=nenv), strict=True)


@functools.cache
def _kernel(nu, sinks):
    from neuron_sim.actuation.drives.drive_shared_cooling import kernel

    return kernel.build(nu=nu, ngroup=sinks)


# the operator's per-sink parameters; the others are per winding
_SINK = ('sink_capacity', 'conductance', 'ambient', 'sink_onset', 'sink_cutoff')


def _launch(device, winding, sink, current, dt, group, **constants):
    """The operator's kernel on ``device``: ``{output: (nenv, nodes)}`` in the step's precision."""
    (nenv, nu), sinks = winding.shape, sink.shape[1]
    ports = {key: np.broadcast_to(np.asarray(value, dtype=winding.dtype), (nenv, sinks if key in _SINK else nu))
             for key, value in constants.items()}
    result = ops.launch(_kernel(nu, sinks), device=device, winding_temperature=winding, sink_temperature=sink,
                        current=current, dt=np.broadcast_to(dt, (nenv, 1)),
                        group=np.broadcast_to(group.astype(np.int32), (nenv, nu)), **ports)
    return {key: value.reshape(nenv, -1).astype(winding.dtype) for key, value in result.items()}


def apply(m, d, ctrl, force, state, *, group, torque_constant, device='reference', **constants):
    candidate = force['actuator_force']
    dtype, nu = candidate.dtype, candidate.shape[1]
    (constant,) = parameters(dtype, (nu,), torque_constant)
    current = np.divide(candidate, constant, out=np.zeros_like(candidate), where=constant != 0)
    inputs = (state['winding_temperature'], state['sink_temperature'], current, timestep(m, dtype), np.asarray(group))
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, *inputs, **constants))
    else:
        result = ops.reference('drive_shared_cooling')(*inputs, **constants)
    limit = result.available_force
    return ({'actuator_force': np.clip(candidate, -limit, limit)},
            {'winding_temperature': result.winding_temperature, 'sink_temperature': result.sink_temperature,
             'loss_power': result.loss_power, 'ambient_heat': result.ambient_heat, 'available_force': limit})
