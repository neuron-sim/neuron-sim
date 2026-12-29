"""The in-step sensor terms on the simulator: each term launches its operator's kernel, never its NumPy reference.

Every case steps a small Sim with one term selected. A spy on the term's ``advance`` keeps the inputs and the
result of each call. On ``"sim"`` the operator's kernel builds (counted through the kernel module's ``build``, the
term's kernel cache emptied first) and its NumPy reference is never called; on ``"reference"`` the reverse. The
result of each simulator call is compared with the term's reference path (``advance(..., "reference")``) on the
same inputs, within the bound of the operator's own kernel tests: 16 float32 eps of 1 + |value| for real values
(tests/sensors/models/test_imu_noise_process.py ``compare``, test_sensor_calibration_batch.py, test_sensor_
crosstalk_randomization.py ``_check``, test_sensor_digitizer.py ``compare``, test_sensor_clock_randomization.py
``_check``, test_sensor_drift_process.py ``compare``, tests/sensors/observation/test_observation_decimator.py
``_frame``), exactly for integers, flags and the operators whose kernel tests compare exactly
(tests/sensors/observation/test_observation_noise.py ``check_sequence``, test_sensor_availability.py
``_kernel_check``). The Sim keeps the device result: its ``sensor_raw`` and term state equal it.
"""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from neuron_sim import ops, sensors
from neuron_sim.sensors.wiring import _frames, sensor_terms
from neuron_sim.sim import Sim
from tests.sensors.wiring.test_imu_noise_process import IMU
from tests.sensors.wiring.test_observation_noise import SCENE

NENV = 3
STEPS = 3
EXACT = ('observation_noise', 'sensor_availability')
BOUND = 16 * np.finfo(np.float32).eps


def _calibration(rng, offset=0.):
    original = dict(matrix=np.stack([np.eye(3)] * 2) + rng.uniform(-.4, .4, (2, 3, 3)),
                    reference=np.array([20., 26.]) + offset)
    for name, base in (('zero', 0.), ('offset_slope', 0.), ('gain', 1.), ('gain_slope', 0.)):
        original[name] = base + rng.uniform(-.05, .05, (2, 3))
    return original


def _calibration_inputs(rng, nchannel, step):
    inputs = {'sensor_calibration_temperature': rng.uniform(15, 35, (NENV, 2)).astype(np.float32)}
    if step == 1:
        recalibrate = np.zeros((NENV, 2), np.bool_)
        recalibrate[1] = True
        inputs['sensor_calibration_recalibrate'] = recalibrate
        swap = _calibration(np.random.default_rng(3), 3.)
        inputs.update({f'sensor_calibration_replacement_{name}': np.repeat(value.astype(np.float32)[None], NENV, 0)
                       for name, value in swap.items()})
    return inputs


def _normal(*names):
    def inputs(rng, nchannel, step):
        return {name: rng.standard_normal((NENV, size)).astype(np.float32) for name, size in names}
    return inputs


def _crosstalk(nchannel):
    groups = np.full((nchannel, nchannel), -1)
    groups[1, 0], groups[2, nchannel - 1], groups[0, 2] = 0, 1, 1
    return dict(groups=groups, limits=np.array([[0., .1], [-.2, .2]]), bounds=(-10, 10))


def _availability(nchannel):
    groups = np.minimum(np.arange(nchannel) // 3, 1)
    priority = np.stack([np.arange(nchannel), np.where(groups == 0, nchannel - 1, 0)], axis=1)
    return dict(groups=groups, probability=np.array([.3, .5]), bounds=np.array([[1, 3], [2, 2]]),
                recovery=np.array([1, 2]), seed=7, channel=3, priority=priority)


# name: (scene, parameters(nchannel), inputs(rng, nchannel, step) written before each step)
CASES = {
    'sensor_calibration_batch': (IMU, lambda n: dict(sensors=('gyro', 'accelerometer'), group=np.array([1, 0]),
                                                     original=_calibration(np.random.default_rng(670))),
                                 _calibration_inputs),
    'sensor_crosstalk_randomization': (SCENE, _crosstalk, lambda rng, n, step: {
        'sensor_crosstalk_samples': rng.uniform(0, 1, (NENV, 2)).astype(np.float32)}),
    'imu_noise_process': (IMU, lambda n: dict(gyro='gyro', accelerometer='accelerometer', density=np.full(6, .01),
                                              walk_scale=np.full(6, .001), mixing=np.eye(6)),
                          _normal(('sensor_imu_white_sample', 6), ('sensor_imu_walk_sample', 6))),
    'sensor_drift_process': (SCENE, lambda n: dict(correlation_time=.05, stationary_variance=.01),
                             lambda rng, n, step: {'sensor_drift_sample': rng.standard_normal((NENV, n)).astype(
                                 np.float32)}),
    'observation_noise': (SCENE, lambda n: dict(noise_scale=.01, drift_scale=.001, retention=.9, bounds=(-4, 4)),
                          lambda rng, n, step: {name: rng.standard_normal((NENV, n)).astype(np.float32)
                                                for name in ('sensor_noise_sample', 'sensor_noise_drift_sample')}),
    'sensor_digitizer': (SCENE, lambda n: dict(bounds=(-1, 1), levels=256, hysteresis=.25),
                         lambda rng, n, step: {}),
    'sensor_availability': (SCENE, _availability, lambda rng, n, step: {
        'sensor_availability_episodes': np.arange(NENV, dtype=np.uint32) + 4} if step == 0 else {}),
    'observation_decimator': (SCENE, lambda n: dict(coeff=(.2, .3, .1, -.5, .1), period=2, emit_phase=1),
                              lambda rng, n, step: {}),
    'sensor_clock_randomization': (SCENE, lambda n: dict(frequency=np.array([200., 350.]), groups=np.arange(2) % 2,
                                                         bounds=np.array([[0., .004], [-.1, .1]])),
                                   lambda rng, n, step: {'sensor_clock_samples': rng.uniform(
                                       0, 1, (NENV, 2, 2)).astype(np.float32)} if step == 0 else {}),
}


def _nchannel(scene):
    return int(Sim(scene, 1, 'reference', options=(sensors.Options(schedule=True),))._model.nsensordata)


def _compare(name, actual, expected, field):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (name, field, actual.shape, expected.shape)
    if name in EXACT or expected.dtype.kind in 'biu':
        np.testing.assert_array_equal(actual, expected, err_msg=f'{name} {field}')
        return
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~finite], expected[~finite], err_msg=f'{name} {field}')
    target = expected[finite].astype(np.float64)
    ratio = np.abs(actual[finite].astype(np.float64) - target) / (BOUND * (1 + np.abs(target)))
    assert ratio.max(initial=0) <= 1, (name, field, float(ratio.max(initial=0)))


def run_case(name, device):
    """Step a Sim on ``device`` with term ``name``; return the spied calls and the build and reference counts."""
    scene, parameters, inputs = CASES[name]
    nchannel = _nchannel(scene)
    option = parameters(nchannel)
    if name == 'sensor_clock_randomization':
        model = Sim(scene, 1, 'reference', options=(sensors.Options(schedule=True),))._model
        option['groups'] = np.arange(model.nsensor) % 2
    sim = Sim(scene, NENV, device, options=(sensors.Options(**{name: option}),))
    term = sensor_terms.TERMS[name]
    real = term.advance
    calls = []

    def spy(model, data, raw, values, on):
        fields = (*term.fields(model, values), *getattr(term, 'READS', ()))
        before = SimpleNamespace(nenv=data.nenv, **{field: np.array(getattr(data, field)) for field in fields})
        result = real(model, data, raw, values, on)
        calls.append((model, before, np.array(raw), values, on, result))
        return result

    reference, function = ops.locate(name, 'reference'), ops.get(name).default_reference
    rng = np.random.default_rng(11)
    solver = sim.solver('sensors')
    with ExitStack() as stack:
        stack.enter_context(mock.patch.dict(_frames._KERNELS, clear=True))
        build = None
        if device != 'reference':      # the kernel role needs the NKI toolchain
            kernel = ops.locate(name, 'kernel')
            build = stack.enter_context(mock.patch.object(kernel, 'build', wraps=kernel.build))
        numpy = stack.enter_context(mock.patch.object(reference, function, wraps=getattr(reference, function)))
        stack.enter_context(mock.patch.object(term, 'advance', side_effect=spy))
        for step in range(STEPS):
            written = inputs(rng, nchannel, step)
            if written:
                solver.write(**written)
            sim.step()
            stored = solver.read()
            _, _, _, _, _, (reading, changed) = calls[-1]
            np.testing.assert_array_equal(stored['sensor_raw'], np.asarray(reading).astype(np.float32))
            for field, value in changed.items():
                np.testing.assert_array_equal(stored[field], np.asarray(value).astype(stored[field].dtype),
                                              err_msg=field)
    # each term ran on the Sim's device ("trn" when tests.solver.wiring._trainium replays this on trainium)
    assert all(on == sim._device for _, _, _, _, on, _ in calls), (sim._device, [call[4] for call in calls])
    return calls, 0 if build is None else build.call_count, numpy.call_count


@pytest.mark.simulator
@pytest.mark.parametrize('name', sensor_terms.ORDER)
def test_sensor_term_runs_its_kernel_on_the_simulator(name):
    calls, builds, numpy = run_case(name, 'sim')
    assert len(calls) == STEPS and builds >= 1 and numpy == 0, (name, len(calls), builds, numpy)
    for model, before, raw, values, _, (reading, changed) in calls:
        expected, state = sensor_terms.TERMS[name].advance(model, before, raw, values, 'reference')
        _compare(name, reading, expected, 'reading')
        assert changed.keys() == state.keys()
        for field, value in state.items():
            _compare(name, changed[field], value, field)
    moved = [not np.array_equal(reading, raw) for _, _, raw, _, _, (reading, _) in calls]
    assert any(moved), name


@pytest.mark.parametrize('name', sensor_terms.ORDER)
def test_sensor_term_runs_its_reference_on_cpu(name):
    calls, builds, numpy = run_case(name, 'reference')
    assert len(calls) == STEPS and builds == 0 and numpy == STEPS, (name, builds, numpy)
