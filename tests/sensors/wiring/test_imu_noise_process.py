"""imu_noise_process switched on with Options: the gyro and accelerometer spans against the operator."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops, sensors
from tests.runtime.test_touch_plan import XML
from tests.sensors.wiring.test_observation_noise import NENV, STEPS, paired, raw

IMU = XML.replace('<touch site="pad"/>', '<gyro site="pad" name="gyro"/>'
                  '<accelerometer site="pad" name="accelerometer"/><jointvel joint="slide"/>')


def test_imu_noise_process_step():
    density, walk_scale, mixing = np.full(6, .01), np.full(6, .001), np.eye(6)
    options = sensors.Options(imu_noise_process=dict(gyro='gyro', accelerometer='accelerometer', density=density,
                                                     walk_scale=walk_scale, mixing=mixing))
    plain, noisy = paired(options, IMU)
    imu_noise_process = ops.reference('imu_noise_process')
    rng = np.random.default_rng(2)
    bias = np.zeros((NENV, 6), np.float32)
    dt = np.full(NENV, plain._model.opt.timestep, np.float32)
    flags = np.zeros(NENV, np.bool_)
    for _ in range(STEPS):
        white, walk = (rng.standard_normal((NENV, 6)).astype(np.float32) for _ in range(2))
        noisy.solver('sensors').write(sensor_imu_white_sample=white, sensor_imu_walk_sample=walk)
        plain.step()
        noisy.step()
        ideal = raw(plain)
        result = imu_noise_process(ideal[:, :6], bias, white, walk, dt, density.astype(np.float32),
                                   walk_scale.astype(np.float32), mixing.astype(np.float32),
                                   paused=flags, valid=~flags, reset=flags)
        bias = result.bias
        expected = ideal.copy()
        expected[:, :6] = result.reading
        state = noisy.solver('sensors').read('sensor_raw', 'sensor_imu_bias')
        assert_array_equal(state['sensor_imu_bias'], bias)
        assert_array_equal(state['sensor_raw'], expected)
        assert_array_equal(noisy.read('sensordata')['sensordata'], expected)


def test_imu_noise_process_keeps_a_nonfinite_reading_in_its_own_environment():
    from types import SimpleNamespace

    from neuron_sim.sensors.wiring import imu_noise_process as term
    from neuron_sim.sim import Sim

    density, walk_scale, mixing = np.full(6, .01), np.full(6, .001), np.eye(6)
    model = Sim(IMU, NENV, 'reference')._model
    parameters = dict(term.check(model, dict(gyro='gyro', accelerometer='accelerometer', density=density,
                                             walk_scale=walk_scale, mixing=mixing)))
    channels = parameters['channels']
    rng = np.random.default_rng(3)
    raw_readings = rng.standard_normal((NENV, int(model.nsensordata))).astype(np.float32)
    raw_readings[1, channels[0]] = np.nan
    white, walk = (rng.standard_normal((NENV, 6)).astype(np.float32) for _ in range(2))
    data = SimpleNamespace(nenv=NENV, sensor_imu_bias=np.zeros((NENV, 6), np.float32),
                           sensor_imu_white_sample=white, sensor_imu_walk_sample=walk)
    reading, changed = term.advance(model, data, raw_readings, parameters, 'reference')
    valid = np.array([True, False, True])
    result = ops.reference('imu_noise_process')(
        raw_readings[:, channels], data.sensor_imu_bias, white, walk,
        np.full(NENV, model.opt.timestep, np.float32), density.astype(np.float32),
        walk_scale.astype(np.float32), mixing.astype(np.float32),
        paused=np.zeros(NENV, np.bool_), valid=valid, reset=np.zeros(NENV, np.bool_))
    assert_array_equal(reading[valid][:, channels], result.reading[valid])
    assert_array_equal(reading[1], raw_readings[1])
    assert_array_equal(changed['sensor_imu_bias'], result.bias)
    assert np.isfinite(changed['sensor_imu_bias']).all()
