"""``Options(sensor_availability=...)``: random sensor outages with recovery and failover by priority.

Parameters: ``groups`` (a scalar or one integer per sensordata channel: its outage group, G of them),
``probability`` (``[G]``, the chance per frame that an available group fails), ``bounds`` (integer ``[G, 2]``
or one pair: the inclusive range of failure frames), ``recovery`` (a scalar or ``[G]`` frames unavailable
after a failure), ``seed`` and ``channel`` (unsigned 32-bit words of the random stream) and optionally
``priority`` (integer ``[C, K]``: for each sensordata channel the channels that may deliver it, itself
first; default itself only, which means no failover). Every channel gets the first available finite
source of its row, or zero when none is.

The random draws come from the counter-based environment stream keyed by ``seed`` and ``channel`` with the
environment index and ``sensor_availability_episodes`` as address; they replay exactly. State:
``sensor_availability_phase``, ``sensor_availability_remaining`` (per group), ``sensor_availability_counts``
(draws used), ``sensor_availability_source`` (per channel, the delivering channel or -1) and
``sensor_availability_valid`` (per channel). The caller writes ``sensor_availability_episodes`` (zero at
first) to change an environment's stream, typically after a reset; the step only reads it.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.models.sensor_availability.reference import AvailabilityState
from neuron_sim.sensors.wiring import _frames

NAME = 'sensor_availability'
REQUIRED = ('groups', 'probability', 'bounds', 'recovery', 'seed', 'channel')
INPUTS = ('sensor_availability_episodes',)
_FRAMES = np.iinfo(np.int32).max


def _word(name, value):
    from neuron_sim.errors import OptionsError

    value = np.asarray(value)
    if value.shape or value.dtype.kind not in 'iu' or not 0 <= int(value) <= np.iinfo(np.uint32).max:
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: {name} is an unsigned 32-bit integer')
    return np.array(value, np.uint32)


def check(model, parameters):
    from neuron_sim.errors import OptionsError

    parameters = _frames.mapping(NAME, parameters, REQUIRED, ('priority',))
    count = model.nsensordata
    probability = np.asarray(parameters['probability'], np.float64)
    if probability.ndim != 1 or not len(probability):
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: probability is one value per group')
    size = len(probability)
    priority = np.asarray(parameters.get('priority', np.arange(count)[:, None]))
    if priority.ndim != 2 or len(priority) != count:
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: priority has shape {priority.shape}; expected one row of '
                           f'source channels per sensordata channel ({count}, K)')
    values = {'groups': _frames.per_channel(NAME, 'groups', parameters['groups'], count, dtype=np.int64),
              'probability': _frames.per_channel(NAME, 'probability', probability, size),
              'bounds': _frames.per_channel(NAME, 'bounds', parameters['bounds'], size, (2,), dtype=np.int64),
              'recovery': _frames.per_channel(NAME, 'recovery', parameters['recovery'], size, dtype=np.int64),
              'priority': _frames.per_channel(NAME, 'priority', priority, count, priority.shape[1:], dtype=np.int64),
              'seed': _word('seed', parameters['seed']), 'channel': _word('channel', parameters['channel'])}
    if np.any(values['bounds'] > _FRAMES) or np.any(values['recovery'] > _FRAMES):
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: failure and recovery frames are at most {_FRAMES}')
    _frames.checked(NAME, lambda: _call(np.zeros((1, count), model.dtype), None, np.zeros(1, np.uint32), values))
    return _frames.frozen(values)


def _call(raw, state, episodes, parameters):
    nenv = len(raw)
    return ops.run(NAME, raw, parameters['groups'], parameters['priority'], parameters['probability'],
                   parameters['bounds'], parameters['recovery'], seed=parameters['seed'],
                   env_ids=np.arange(nenv, dtype=np.uint32), episodes=episodes, channel=parameters['channel'],
                   state=state, reset=np.zeros(nenv, np.bool_), device='reference')


def fields(model, parameters):
    frame, groups = (model.nsensordata,), (len(parameters['probability']),)
    return {'sensor_availability_phase': (groups, 'int', 0), 'sensor_availability_remaining': (groups, 'int', 0),
            'sensor_availability_counts': ((), 'uint64', 0), 'sensor_availability_source': (frame, 'int', 0),
            'sensor_availability_valid': (frame, 'bool', 0), 'sensor_availability_episodes': ((), 'uint32', 0)}


def initial(model, nenv, dtype, parameters):
    primary = parameters['priority'][:, 0].astype(np.int32)
    return {'sensor_availability_source': np.repeat(primary[None], nenv, axis=0)}


def advance(model, data, raw, parameters, device):
    """On ``"reference"`` the operator's NumPy reference; on ``"sim"`` its kernel (no array-level entry: built
    once per parameter set with ``ops.build`` and launched on its ports with ``ops.launch``), fed the words of
    ``env_random_stream`` on the same device."""
    if device != 'reference':
        return _launch(data, raw, parameters, device)
    state = AvailabilityState(data.sensor_availability_phase.astype(np.int8),
                              data.sensor_availability_remaining.astype(np.int64),
                              data.sensor_availability_counts.astype(np.uint64),
                              data.sensor_availability_source.astype(np.intp))
    result = _call(raw, state, data.sensor_availability_episodes, parameters)
    return result.observation, {'sensor_availability_phase': result.state.phase,
                                'sensor_availability_remaining': result.state.remaining,
                                'sensor_availability_counts': result.state.counts,
                                'sensor_availability_source': result.source,
                                'sensor_availability_valid': result.valid}


def _spec(parameters):
    from types import SimpleNamespace

    return SimpleNamespace(**{name: parameters[name] for name in ('groups', 'priority', 'probability', 'bounds',
                                                                   'recovery')})


def _launch(data, raw, parameters, device):
    """One frame on the kernel: the reference's reading and changed state, from the kernel's ports.

    The kernel keeps the stream count as four 16-bit limbs and each remaining frame count as two (low, high).
    """
    nenv, size = len(raw), len(parameters['probability'])
    counts = data.sensor_availability_counts.astype(np.uint64)
    words, _, _ = ops.run('env_random_stream', parameters['seed'], np.arange(nenv, dtype=np.uint32),
                          data.sensor_availability_episodes, parameters['channel'], counts, size=2 * size,
                          dtype=raw.dtype.type, device=device)
    remaining = data.sensor_availability_remaining.astype(np.int64)
    ports = {'observation': raw, 'words': np.ascontiguousarray(words, '<u4').view('u1').reshape(nenv, 2 * size, 4),
             'reset': np.zeros(nenv, np.bool_), 'phase': data.sensor_availability_phase.astype(np.int8),
             'remaining': np.stack((remaining % 65536, remaining // 65536), axis=-1).astype(np.int32),
             'counts': np.ascontiguousarray(counts, '<u8').view('<u2').reshape(nenv, 4),
             'source': data.sensor_availability_source.astype(np.int64)}
    key = (NAME, *((name, value.tobytes(), value.shape) for name, value in sorted(parameters.items())))
    built = _frames.kernel(key, lambda: ops.build(NAME, _spec(parameters)))
    output = (nenv, len(parameters['priority']))
    result = _frames.launch(built, device, ports, {
        'reading': (output, raw.dtype), 'source': (output, np.int64), 'valid': (output, np.int32),
        'phase': ((nenv, size), np.int8), 'remaining': ((nenv, size, 2), np.int64),
        'counts': ((nenv, 4), np.uint16)})
    limbs = result['remaining']
    return result['reading'], {
        'sensor_availability_phase': result['phase'],
        'sensor_availability_remaining': limbs[..., 0] + 65536 * limbs[..., 1],
        'sensor_availability_counts': np.ascontiguousarray(result['counts'], '<u2').view('<u8').reshape(nenv),
        'sensor_availability_source': result['source'], 'sensor_availability_valid': result['valid'] != 0}
