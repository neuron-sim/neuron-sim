"""``cable_axial_force`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_axial_force.py, with
every launch sent to the device by tests/support/chip_rerun.py."""

import numpy as np
import pytest

from tests.cable.core import test_cable_axial_force as simulator
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator, exclude={
    'test_masked_nonfinite_and_multiple_edge_axes': 'held to the closed form exactly there; restated below with the '
                                                    'kernel rules of the module',
}))


def test_masked_nonfinite_and_multiple_edge_axes():
    from neuron_sim.cable.core.cable_axial_force import kernel as cable

    end = np.array([[[[np.inf, np.nan, 0], [3, 4, 0]], [[0, 0, 0], [0, 0, -5]]]], np.float32)
    inputs = np.zeros_like(end), end, 3, 5, np.array([[False, True], [True, True]])
    force = np.array([[[[0, 0, 0], [6, 8, 0]], [[0, 0, 0], [0, 0, -10]]]], np.float32)
    with launched():
        result = cable.run(*inputs)
    numpy_ref = simulator.reference(*inputs)
    for actual, closed, ref, rule in zip(result[:3], (force, -force, np.array([[[0, 2], [-3, 2]]], np.float32)),
                                         numpy_ref[:3], (simulator.FORCE, simulator.FORCE, simulator.LENGTH), strict=True):
        simulator.kernel_check_scaled(actual, closed, rule)
        simulator.kernel_check_scaled(actual, ref, rule)
    np.testing.assert_array_equal(result.edge_valid, [[[False, True], [False, True]]], strict=True)
    np.testing.assert_array_equal(result.force_end, -result.force_start, strict=True)
