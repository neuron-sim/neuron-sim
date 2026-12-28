"""``Options(sensor_digitizer=...)``: uniform digitization with hysteresis of the raw sensordata frame.

Parameters, each a scalar or one value per sensordata channel: ``bounds`` (one ``(lower, upper)`` pair or
``[C, 2]``), ``levels`` (integer, at least two) and ``hysteresis`` (in ``[0, 0.5)`` steps). sensordata gets
the digitized value, NaN for a nonfinite reading. State: ``sensor_digitizer_history`` (the last code, -1
at first), ``sensor_digitizer_code`` (-1 for a missing reading) and ``sensor_digitizer_saturated``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'sensor_digitizer'
REQUIRED = ('bounds', 'levels', 'hysteresis')
INPUTS = ()


def check(model, parameters):
    parameters = _frames.mapping(NAME, parameters, REQUIRED)
    count = model.nsensordata
    values = {'bounds': _frames.per_channel(NAME, 'bounds', parameters['bounds'], count, (2,)),
              'levels': _frames.per_channel(NAME, 'levels', parameters['levels'], count, dtype=np.int64),
              'hysteresis': _frames.per_channel(NAME, 'hysteresis', parameters['hysteresis'], count)}
    shape = (1, count)
    _frames.checked(NAME, lambda: ops.reference(NAME)(np.zeros(shape, model.dtype), np.full(shape, -1, np.int32),
                                                      values['bounds'], values['levels'], values['hysteresis'],
                                                      np.zeros(shape, np.bool_), np.zeros(1, np.bool_)))
    return _frames.frozen(values)


def fields(model, parameters):
    frame = (model.nsensordata,)
    return {'sensor_digitizer_history': (frame, 'int', -1), 'sensor_digitizer_code': (frame, 'int', -1),
            'sensor_digitizer_saturated': (frame, 'bool', 0)}


def advance(model, data, raw, parameters, device):
    result = ops.run(NAME, raw, data.sensor_digitizer_history, parameters['bounds'], parameters['levels'],
                     parameters['hysteresis'], np.zeros(raw.shape, np.bool_), np.zeros(data.nenv, np.bool_),
                     device=device)
    return result.value, {'sensor_digitizer_history': result.next_history, 'sensor_digitizer_code': result.code,
                          'sensor_digitizer_saturated': result.saturated}
