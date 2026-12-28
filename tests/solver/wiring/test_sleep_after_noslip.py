"""sleep_after_noslip with Sleep(source="noslip"): the stepped solve and sleep advance against the operator."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.primitives.support import reference as support
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.solver.sleep.sleep_after_noslip.static import BINDING, SOLVE_READS
from neuron_sim.solver.sleep.sleep_step.static import BINDING as PORTS
from neuron_sim.solver.sleep.sleep_step.static import FIELDS
from neuron_sim.solver.solver import Options, Sleep, SleepEnergyLimits
from neuron_sim.types import make_data_class
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS
from tests.solver.wiring.test_noslip_restart import XML
from tests.solver.wiring.test_noslip_sweep import ITERATIONS, QPOS, QVEL, solved

BODIES = np.array([1, 2])


def test_sleep_after_noslip_takes_model_velocities():
    sleep = Sleep(nbody=2, bodies=BODIES, source='noslip', **PARAMS)
    options = Options(method='newton', noslip_iterations=ITERATIONS, sleep=sleep)
    sim = Sim(XML, 1, 'reference', np.float64, options=(options,))
    sim.reset(qpos=QPOS, qvel=QVEL)
    entry = step_sleep.read(sim)
    sim.step()
    model, data, *_ = solved()
    linear, angular = support.jac(model, data, data.xipos[:, BODIES], BODIES)
    batch = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))(
        1, np.float64, **{spec.name: entry[spec.name] for spec in FIELDS},
        **{'solve_' + name: getattr(data, name) for name in SOLVE_READS}, mapped=np.ones((1, 2), bool),
        body_jacobian=np.concatenate((linear, angular), axis=-1).swapaxes(-1, -2))
    linked = SimpleNamespace(**vars(step_sleep._config(sim._model)), solve=model)
    expected = ops.reference('sleep_after_noslip')(linked, batch)
    assert np.abs(expected.qvel).max() > 0
    actual = step_sleep.read(sim)
    for name in PORTS.writes:
        assert_allclose(actual[name], getattr(expected, name), rtol=1e-6, atol=1e-8, err_msg=name)
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected.solve_qfrc_constraint,
                    rtol=1e-6, atol=1e-8)


def test_sleep_after_noslip_options_are_checked():
    with pytest.raises(ValueError, match='set bodies'):
        Sleep(nbody=2, source='noslip', **PARAMS)
    with pytest.raises(ValueError, match='leave decision'):
        Sleep(nbody=2, bodies=BODIES, source='noslip', decision='island_energy', energy=SleepEnergyLimits(1.),
              **PARAMS)
    with pytest.raises(ValueError, match='leave noslip unset'):
        Options(method='newton', noslip_iterations=1, noslip='sweep',
                sleep=Sleep(nbody=2, bodies=BODIES, source='noslip', **PARAMS))
    with pytest.raises(ValueError, match='bodies'):
        Sim(XML, 1, 'reference', options=(Options(method='newton', noslip_iterations=1,
                                             sleep=Sleep(nbody=2, bodies=[1, 5], source='noslip', **PARAMS)),))


@pytest.mark.simulator
def test_sleep_after_noslip_on_simulator():
    """On the simulator the pass launches the operator's kernel (built once per model and sleep configuration),
    never its NumPy reference; on cpu the reverse. The launch returns the reference's sleep fields as the kernel
    tests check them (tests/solver/sleep/test_sleep_after_noslip.py: integer and boolean fields equal, poses and
    velocities within 16 float32 eps of 1 + |value|) and the solve's NoSlip writes within 16 float32 eps of
    1 + |value|; the stepped sleep fields and constraint force of both devices agree."""
    from unittest import mock

    from neuron_sim.solver.wiring import sleep_after_noslip as glue
    from tests.solver.sleep.test_sleep_after_noslip import _check_solve
    from tests.solver.sleep.test_sleep_step import _compare

    kernel, reference = ops.locate('sleep_after_noslip', 'kernel'), ops.locate('sleep_after_noslip', 'reference')
    numpy_run, launch = reference.run, glue._launch
    sims = {}
    for device in ('sim', 'reference'):
        calls = []

        def record(model, config, linked, batch, device, calls=calls):
            result = launch(model, config, linked, batch, device)
            calls.append((linked, batch, result))
            return result

        sleep = Sleep(nbody=2, bodies=BODIES, source='noslip', **PARAMS)
        sim = Sim(XML, 1, device, np.float32,
                  options=(Options(method='newton', noslip_iterations=ITERATIONS, sleep=sleep),))
        sim.reset(qpos=QPOS.astype(np.float32), qvel=QVEL.astype(np.float32))
        with (mock.patch.object(kernel, 'build', wraps=kernel.build) as build,
              mock.patch.object(glue, '_launch', side_effect=record),
              mock.patch.object(reference, 'run', wraps=numpy_run) as numpy):
            sim.step()
        counts = len(calls), build.call_count, numpy.call_count
        assert counts == ((1, 1, 0) if device == 'sim' else (0, 0, 1)), (device, counts)
        for linked, batch, result in calls:
            expected = numpy_run(linked, batch)
            assert np.abs(expected.qvel).max() > 0
            _compare(result, expected)
            _check_solve(batch, result, expected)
        sims[device] = sim
    actual, expected = step_sleep.read(sims['sim']), step_sleep.read(sims['reference'])
    for name in PORTS.writes:
        assert_allclose(actual[name], expected[name], rtol=1e-4, atol=1e-5, err_msg=name)
    field = 'qfrc_constraint'
    assert_allclose(sims['sim'].read(field)[field], sims['reference'].read(field)[field], rtol=1e-4, atol=1e-5)
