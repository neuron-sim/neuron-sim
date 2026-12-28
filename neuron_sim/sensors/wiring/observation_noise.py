"""``Options(observation_noise=...)``: drifting bias, scaled noise and clipping on the raw sensordata frame.

Parameters, each a scalar or one value per sensordata channel: ``noise_scale``, ``drift_scale``,
``retention``, ``bounds`` (one ``(lower, upper)`` pair or ``[C, 2]``) and optionally ``mask`` (boolean,
default every channel). State: ``sensor_noise_bias``. The caller writes the standard-normal samples
``sensor_noise_sample`` and ``sensor_noise_drift_sample`` before a step; the step only reads them.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames

NAME = 'observation_noise'
REQUIRED = ('noise_scale', 'drift_scale', 'retention', 'bounds')
INPUTS = ('sensor_noise_sample', 'sensor_noise_drift_sample')


def check(model, parameters):
    parameters = _frames.mapping(NAME, parameters, REQUIRED, ('mask',))
    count = model.nsensordata
    values = {name: _frames.per_channel(NAME, name, parameters[name], count) for name in REQUIRED[:3]}
    values['bounds'] = _frames.per_channel(NAME, 'bounds', parameters['bounds'], count, (2,))
    values['mask'] = _frames.per_channel(NAME, 'mask', parameters.get('mask', True), count, dtype=np.bool_)
    zero = np.zeros((1, count), model.dtype)
    _frames.checked(NAME, lambda: ops.reference(NAME)(zero, zero, zero, zero, values['noise_scale'],
                                                      values['drift_scale'], values['retention'], values['bounds'],
                                                      values['mask'], np.zeros(1, np.bool_)))
    return _frames.frozen(values)


def fields(model, parameters):
    frame = (model.nsensordata,)
    return {'sensor_noise_bias': (frame, 'real', 0), 'sensor_noise_sample': (frame, 'real', 0),
            'sensor_noise_drift_sample': (frame, 'real', 0)}


def advance(model, data, raw, parameters, device):
    reading, bias = ops.run(NAME, raw, data.sensor_noise_bias, data.sensor_noise_sample,
                            data.sensor_noise_drift_sample, parameters['noise_scale'], parameters['drift_scale'],
                            parameters['retention'], parameters['bounds'], parameters['mask'],
                            np.zeros(data.nenv, np.bool_), device=device)
    return reading, {'sensor_noise_bias': bias}
