"""``Options(observation_decimator=...)``: anti-aliased decimation of every sensordata channel.

It replaces the sample clock of the sensor schedule: the schedule takes every frame (so ``interval`` must
be left unset; ``delay`` still applies) and this term decides which frames deliver. Each frame every
channel goes through its second-order filter; one filtered value every ``period`` frames is delivered and
held until the next delivery.

Parameters, each a scalar or one value per sensordata channel: ``coeff`` (``[C, 5]`` or five values
``b0, b1, b2, a1, a2`` with ``a0 = 1``), ``period`` (integer frames, at least one) and optionally
``emit_phase`` (integer, ``0 <= emit_phase < period``; default 0, so the first frame delivers). The phase
is kept as int32 state on every device (the kernel counts in int32), so ``period`` is at most ``2**31 - 1``
frames; a larger period is refused when the options attach, on every device. State:
``sensor_decimator_history`` (``x[-1], x[-2], y[-1], y[-2]`` per channel), ``sensor_decimator_phase``,
``sensor_decimator_valid`` (true on the frames that deliver) and ``sensor_clock_held`` (the held values,
zero before the first delivery).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'observation_decimator'
REQUIRED = ('coeff', 'period')
INPUTS = ()


PERIOD_LIMIT = int(np.iinfo(np.int32).max)
"""The largest ``period``: the phase state (``sensor_decimator_phase``) and the kernel's counters are int32."""


def check(model, parameters):
    from neuron_sim.errors import OptionsError

    parameters = _frames.mapping(NAME, parameters, REQUIRED, ('emit_phase',))
    count = model.nsensordata
    values = {'coeff': _frames.per_channel(NAME, 'coeff', parameters['coeff'], count, (5,)),
              'period': _frames.per_channel(NAME, 'period', parameters['period'], count, dtype=np.int64),
              'emit_phase': _frames.per_channel(NAME, 'emit_phase', parameters.get('emit_phase', 0), count,
                                                dtype=np.int64)}
    if values['period'].size and values['period'].max() > PERIOD_LIMIT:
        raise OptionsError(f'sensors Options.{NAME}: {NAME}: period {int(values["period"].max())} exceeds '
                           f'{PERIOD_LIMIT} frames (2**31 - 1); the phase is int32 state on every device')
    zero = np.zeros((1, count), model.dtype)
    _frames.checked(NAME, lambda: ops.reference(NAME)(zero, values['coeff'], values['period'],
                                                      np.ones(zero.shape, np.bool_),
                                                      emit_phase=values['emit_phase']))
    return _frames.frozen(values)


def fields(model, parameters):
    frame = (model.nsensordata,)
    return {'sensor_decimator_history': ((*frame, 4), 'real', 0), 'sensor_decimator_phase': (frame, 'int', 0),
            'sensor_decimator_valid': (frame, 'bool', 0), 'sensor_clock_held': (frame, 'real', 0)}


def advance(model, data, raw, parameters, device):
    """On ``"reference"`` the operator's NumPy reference; on ``"sim"`` its kernel (no array-level entry: built
    once per channel count with ``ops.build`` and launched on its expanded per-environment ports with
    ``ops.launch``; its period and phase counters are int32, as the phase state; ``check`` refuses a period
    above ``PERIOD_LIMIT``)."""
    if device == 'reference':
        result = ops.run(NAME, raw, parameters['coeff'].astype(raw.dtype), parameters['period'],
                         np.ones(raw.shape, np.bool_), data.sensor_decimator_history, data.sensor_decimator_phase,
                         emit_phase=parameters['emit_phase'], device=device)
        history, phase, value, valid = result
    else:
        history, phase, value, valid = _launch(raw, data, parameters, device)
    held = np.where(valid, value, data.sensor_clock_held)
    return held, {'sensor_decimator_history': history, 'sensor_decimator_phase': phase,
                  'sensor_decimator_valid': valid, 'sensor_clock_held': held}


def _launch(raw, data, parameters, device):
    """The kernel's history, phase, value and valid (in the reference's logical dtypes) for one frame."""
    nenv, channels = raw.shape

    def expand(value, tail=()):
        return np.ascontiguousarray(np.broadcast_to(value, (nenv, channels, *tail)))

    ports = {'obs': raw, 'coeff': expand(parameters['coeff'].astype(np.float32), (5,)),
             'period': expand(parameters['period'].astype(np.int32)),
             'sample_valid': np.ones(raw.shape, np.bool_), 'history': data.sensor_decimator_history,
             'phase': data.sensor_decimator_phase.astype(np.int32),
             'emit_phase': expand(parameters['emit_phase'].astype(np.int32)),
             'active': np.ones(nenv, np.bool_), 'reset': np.zeros(nenv, np.bool_)}
    built = _frames.kernel((NAME, channels), lambda: ops.build(NAME, channels=channels))
    result = _frames.launch(built, device, ports, {
        'history': ((nenv, channels, 4), raw.dtype), 'phase': (raw.shape, np.int64),
        'value': (raw.shape, raw.dtype), 'valid': (raw.shape, np.int32)})
    return result['history'], result['phase'], result['value'], result['valid'] != 0
