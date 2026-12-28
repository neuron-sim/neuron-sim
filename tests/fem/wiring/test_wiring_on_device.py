"""The FEM wiring that launches its operators on the Sim's device (2026-12-28 wiring audit: these paths ran the NumPy
reference on every device).

- ``sim.query('fem_stress_recovery')``: ``fem_green_strain`` and ``fem_stvk_stress`` (and the recovery itself) on
  the Sim's device;
- ``Options(advance=ops.Use('fem_linear_implicit', ...))``: the operator's port-only kernel, built for the rest mesh
  and launched with ``ops.launch``.

On a simulator Sim each operator builds or launches its kernel, its NumPy reference is never called, every call is
on ``'sim'``, and the result is the kernel's (the same call made again gives it bit for bit) and agrees with the
NumPy reference on the same arguments within the bound of the operator's kernel test.
"""

import numpy as np
import pytest

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_stress_recovery import _points
from tests.support.wiring_device import EPS, agree, routed

pytestmark = pytest.mark.simulator


def _sim(device, **options):
    mesh, data = _case()
    sim = Sim(XML, data.nenv, device)
    sim.attach(fem.Options(mesh, data, **options))
    return sim


@pytest.mark.parametrize('name', ['fem_green_strain', 'fem_stvk_stress'])
def test_stress_recovery_on_simulator(name):
    sim = _sim('sim')
    sim.step()
    owner, weights, normal = _points(sim._data.nenv)
    with routed([name]) as record:
        result = sim.query('fem_stress_recovery', owner=owner, weights=weights, normal=normal)
    agree(name, record.last(name))
    expected = _sim('reference')
    expected.step()
    reference = expected.query('fem_stress_recovery', owner=owner, weights=weights, normal=normal)
    # the whole query against cpu: the step and the recovery kernels on the simulator against the references, the
    # bound of tests/fem/wiring/test_fem_stress_recovery.py's comparison with the stored first Piola stress
    for field, value in reference._asdict().items():
        if value.dtype.kind == 'f':
            np.testing.assert_allclose(getattr(result, field), value, rtol=1e-5, atol=1e-5, err_msg=field)
        else:
            np.testing.assert_array_equal(getattr(result, field), value, field)


def test_linear_implicit_on_simulator():
    """The advance option builds the fem_linear_implicit kernel for the rest mesh and launches it with ops.launch;
    no NumPy reference call. Position and velocity agree with the cpu advance within the bound of the kernel test
    (tests/fem/core/test_fem_linear_implicit.py ``_kernel_check``: 16 float32 eps of 1 + |value|)."""
    from unittest import mock

    from neuron_sim.fem.core.fem_linear_implicit import kernel as unit, reference as numpy_ref

    force = np.zeros((7, 6, 3), np.float32)
    force[:, 1, 1] = .5
    states = {}
    for device in ('sim', 'reference'):
        sim = _sim(device, advance=ops.Use('fem_linear_implicit', iterations=3))
        sim.solver('fem').write(external_force=force)
        before = sim.solver('fem').read('position')['position']
        launches = []

        def recorded(kernel, /, launches=launches, launch=ops.launch, **kwargs):
            launches.append(kwargs['device'])
            return launch(kernel, **kwargs)

        with (mock.patch.object(unit, 'build', wraps=unit.build) as build,
              mock.patch.object(numpy_ref, 'fem_linear_implicit', wraps=numpy_ref.fem_linear_implicit) as numpy,
              mock.patch.object(ops, 'launch', recorded)):
            sim.step()
        counts = build.call_count, numpy.call_count, launches
        assert counts == ((1, 0, ['sim']) if device == 'sim' else (0, 1, [])), (device, counts)
        states[device] = sim.solver('fem').read('position', 'velocity')
    assert np.any(states['sim']['position'] != before)
    bound = 16 * EPS
    for field in ('position', 'velocity'):
        actual, expected = states['sim'][field], states['reference'][field].astype(np.float64)
        error = np.abs(actual - expected) / (bound * (1 + np.abs(expected)))
        assert np.isfinite(actual).all() and error.max() <= 1, (field, float(error.max()))
