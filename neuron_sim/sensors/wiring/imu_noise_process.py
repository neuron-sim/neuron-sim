"""``Options(imu_noise_process=...)``: white noise and a random-walk bias on one gyro and one accelerometer.

Parameters: ``gyro`` and ``accelerometer`` (sensor names or ids, three axes each; a scene short name such
as ``"gyro"`` for ``"drone/gyro"`` works as in ``sim.sensor``), ``density`` and
``walk_scale`` (a scalar or six values, gyro axes first) and ``mixing`` (``[6, 6]``). The six readings
are the two sensors' sensordata spans; every other channel passes through. The interval is the model's
timestep. State: ``sensor_imu_bias``. The caller writes the standard-normal ``sensor_imu_white_sample``
and ``sensor_imu_walk_sample`` before a step; the step only reads them. An environment whose six readings are
not all finite keeps them as they are (and takes no white sample), so one blown-up environment does not
stop the others.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames
from neuron_sim.types import SensorType

NAME = 'imu_noise_process'
REQUIRED = ('gyro', 'accelerometer', 'density', 'walk_scale', 'mixing')
INPUTS = ('sensor_imu_white_sample', 'sensor_imu_walk_sample')


def check(model, parameters):
    parameters = _frames.mapping(NAME, parameters, REQUIRED)
    channels = np.concatenate((_frames.sensor(NAME, model, parameters['gyro'], SensorType.GYRO),
                               _frames.sensor(NAME, model, parameters['accelerometer'], SensorType.ACCELEROMETER)))
    channels.setflags(write=False)
    values = {'channels': channels,
              'density': _frames.per_channel(NAME, 'density', parameters['density'], 6),
              'walk_scale': _frames.per_channel(NAME, 'walk_scale', parameters['walk_scale'], 6),
              'mixing': _frames.per_channel(NAME, 'mixing', parameters['mixing'], 6, (6,))}
    zero = np.zeros((1, 6), model.dtype)
    flags = np.zeros(1, np.bool_)
    _frames.checked(NAME, lambda: ops.reference(NAME)(
        zero, zero, zero, zero, np.ones(1, model.dtype), *(values[name].astype(model.dtype)
                                                           for name in ('density', 'walk_scale', 'mixing')),
        paused=flags, valid=~flags, reset=flags))
    return _frames.frozen(values)


def fields(model, parameters):
    return {'sensor_imu_bias': ((6,), 'real', 0), 'sensor_imu_white_sample': ((6,), 'real', 0),
            'sensor_imu_walk_sample': ((6,), 'real', 0)}


def advance(model, data, raw, parameters, device):
    """On ``"reference"`` the operator's NumPy reference; on ``"sim"`` its kernel (no array-level entry: built
    once with ``ops.build`` and launched on its ports with ``ops.launch``)."""
    dtype, channels = raw.dtype, parameters['channels']
    flags = np.zeros(data.nenv, np.bool_)
    ideal = raw[:, channels]
    # An environment whose six readings are not all finite (its state blew up) keeps them unchanged and
    # takes no white sample; its bias still walks. The other environments step as usual.
    valid = np.isfinite(ideal).all(axis=1)
    arguments = (ideal, data.sensor_imu_bias, data.sensor_imu_white_sample, data.sensor_imu_walk_sample,
                 np.full(data.nenv, model.opt.timestep, dtype),
                 *(parameters[name].astype(dtype) for name in ('density', 'walk_scale', 'mixing')))
    if device == 'reference':
        result = ops.run(NAME, *arguments, paused=flags, valid=valid, reset=flags, device=device)
        computed, bias = result.reading, result.bias
    else:
        ports = ops.locate(NAME, 'kernel').bind(*arguments, paused=flags, valid=valid, reset=flags)
        built = _frames.kernel((NAME,), lambda: ops.build(NAME))
        shape = (data.nenv, 6)
        result = _frames.launch(built, device, {name: getattr(ports, name) for name in built.reads},
                                {'reading': (shape, dtype), 'bias': (shape, dtype)})
        computed, bias = result['reading'], result['bias']
    reading = raw.copy()
    reading[:, channels] = np.where(valid[:, None], computed, ideal)
    return reading, {'sensor_imu_bias': bias}
