"""sensor_clock_randomization switched on with Options: per-sensor ticks and held readings against the operator."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops, sensors
from neuron_sim.sensors.wiring import sensor_terms
from tests.sensors.wiring.test_observation_noise import NENV, paired, raw

STEPS = 9
CLOCK = ('local_time', 'rate', 'phase', 'sequence', 'last_local', 'last_sim')


def test_sensor_clock_randomization_reads_time():
    plain, _ = paired(sensors.Options(schedule=True))
    model = plain._model
    options = sensors.Options(sensor_clock_randomization=dict(frequency=200., groups=0))
    binding = sensor_terms.extension(model, sensor_terms.configure(model, options), 'reference').binding
    assert 'time' in binding.reads
    assert 'time' not in binding.writes


def test_sensor_clock_randomization_step():
    frequency, bounds = np.array([200., 350.]), np.array([[0., .004], [-.1, .1]])
    plain, _ = paired(sensors.Options(schedule=True))
    model = plain._model
    groups = np.arange(model.nsensor) % 2
    options = sensors.Options(sensor_clock_randomization=dict(frequency=frequency, groups=groups, bounds=bounds))
    plain, clocked = paired(options)
    run = ops.reference('sensor_clock_randomization')
    dt = model.opt.timestep
    owner = np.repeat(np.arange(model.nsensor), model.sensor_dim)
    samples = np.random.default_rng(9).uniform(0, 1, (NENV, 2, 2)).astype(np.float32)
    clocked.solver('sensors').write(sensor_clock_samples=samples)
    state, held = None, np.zeros((NENV, model.nsensordata), np.float32)
    for _ in range(STEPS):
        plain.step()
        clocked.step()
        time = clocked.read('time')['time']
        result = run(time - dt, dt, frequency.astype(np.float32), groups, state=state, samples=samples,
                     bounds=bounds.astype(np.float32))
        state = result.state
        held = np.where(result.count[:, owner] > 0, raw(plain), held)
        read = clocked.solver('sensors').read()
        for name, value in zip(CLOCK, state, strict=True):
            assert_array_equal(read[f'sensor_clock_{name}'], value)
        assert_array_equal(read['sensor_clock_count'], result.count)
        assert not read['sensor_clock_redraw'].any()
        assert_array_equal(read['sensor_clock_held'], held)
        assert_array_equal(clocked.read('sensordata')['sensordata'], held)
