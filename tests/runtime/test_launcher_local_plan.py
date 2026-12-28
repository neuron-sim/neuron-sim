"""A declared step implementation whose build is a ``conv.LocalPlan``, on device "simulator".

Before 2026-12-28 ``launcher._kernel`` accepted only a ``conv.Kernel``, so such a step stopped at its first
``sim.step()`` with "kernel binding mismatch". The producers (``plan.Implementation`` with a ``build`` that returns a
plan of leaves): the PBD ``advance=`` variants (``step_pbd.build``), the cloth-rigid link with
``variant='cloth_wet_anchor'`` and the cable-rigid link with ``slider`` (``tests/coupling/wiring/
test_wiring_on_device.py``). The launcher now runs the plan on the host arrays of the segment's ports and every leaf
it launches on the simulator (``conv.run_local_plan``, the same as a kernel role's plan in ``conv.run_segment``).
"""

from unittest import mock

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.runtime import conv
from neuron_sim.sim import Sim
from tests.pbd.wiring.test_pbd_axial_creep import ENABLED, NENV, rows
from tests.pbd.wiring.test_pbd_colored_step import INPUTS, RIGID, rigid
from tests.runtime.test_step_extension_behaviour import XML

pytestmark = pytest.mark.simulator

EPS = np.finfo(np.float32).eps


def _single(value):
    if isinstance(value, np.ndarray) and value.dtype == np.float64:
        return value.astype(np.float32)
    if isinstance(value, dict):
        return {key: _single(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_single(item) for item in value)
    return value


def _colored(device):
    sim = Sim(XML, NENV, device)
    sim.attach(ns.pbd.Options(RIGID, **_single(rigid()), carried=dict(color_solved=rows([0, 0, 0], bool)),
                              advance='pbd_colored_step', advance_inputs=INPUTS))
    sim.solver('pbd').write(enabled=ENABLED)
    return sim


def test_pbd_advance_variant_runs_its_plan_on_the_simulator():
    results = {}
    for device in ('reference', 'sim'):
        sim = _colored(device)
        with mock.patch.object(conv, 'run_local_plan', wraps=conv.run_local_plan) as planned:
            for _ in range(2):
                sim.step()
        assert planned.call_count == (2 if device == 'sim' else 0), planned.call_count
        steps = [step for step in sim.last_run()['steps'] if step['segment'] == 'step_pbd']
        assert [step['execution'] for step in steps] == ['simulator' if device == 'sim' else 'reference']
        results[device] = sim.solver('pbd').read('position', 'velocity', 'color_solved')
    for name, expected in results['reference'].items():
        actual = results['sim'][name]
        if expected.dtype == np.bool_:
            np.testing.assert_array_equal(actual, expected)
            continue
        expected = expected.astype(np.float64)
        error = np.abs(actual - expected) / (16 * EPS * (1 + np.abs(expected)))
        assert error.max() <= 1, (name, float(error.max()))


def test_local_plan_with_a_simulate_config_is_refused():
    """``Implementation.simulate_config`` passes options to ``conv.Kernel.simulate``; a plan takes none."""
    from neuron_sim.runtime import launcher, plan

    impl = mock.Mock(spec=plan.Implementation, host=False, simulate_config='options', binding=object())
    model = mock.Mock(stat={plan.EXTENSION_KEY: (object(),)})
    with (mock.patch.object(launcher, '_implementation', return_value=impl),
          mock.patch.object(launcher, '_kernel', return_value=conv.LocalPlan(lambda data, launch: data)),
          pytest.raises(ValueError, match='simulate_config applies to a conv.Kernel')):
        launcher._dispatch(model, mock.Mock(), 'segment', 'sim')
