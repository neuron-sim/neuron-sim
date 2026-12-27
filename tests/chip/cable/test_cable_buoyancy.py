"""``cable_buoyancy`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_buoyancy.py, with every
launch sent to the device by tests/support/chip_rerun.py."""

import numpy as np
import pytest

from tests.cable.core import test_cable_buoyancy as simulator
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator, exclude={
    'test_nki_vertical_closed_form': 'held to the closed form exactly there; restated below with the kernel bound',
}))


def test_nki_vertical_closed_form():
    """The simulator case holds the submerged interval to 0.25 exactly; the chip gives 0.25 - 1.5e-8 (1 ulp,
    from its divide), so the device run is held to the kernel bound of the module's other kernel cases."""
    from neuron_sim.cable.core.cable_buoyancy import kernel as cable

    points = np.array([[[0, 0, -1], [0, 0, 3]]], np.float32)
    with launched():
        result = cable.run(points, np.array([[0, 1]]), 0, [0, 0, -2], 4, 2, [True, False])
    _close(result.submerged_interval, [[[0, .25]]])
    _close(result.displaced_volume, [[2]])
    _close(result.center_of_buoyancy, [[[0, 0, -.5]]])
    _close(result.node_force, [[[0, 0, 14], [0, 0, 2]]])
    _close(result.support_reaction, [[[0, 0, -14], [0, 0, 0]]])


def _close(actual, closed):
    """The kernel bound of the simulator module, 16 float32 eps times (1 + |value|)."""
    closed = np.asarray(closed, np.float64)
    assert actual.shape == closed.shape and np.isfinite(actual).all()
    assert (np.abs(actual - closed) <= 16 * np.finfo(np.float32).eps * (1 + np.abs(closed))).all(), (actual, closed)
