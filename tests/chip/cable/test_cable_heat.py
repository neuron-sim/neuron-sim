"""``cable_heat`` on a NeuronCore: the simulator cases of tests/cable/thermal/test_cable_heat.py, with every launch
sent to the device by tests/support/chip_rerun.py."""

import numpy as np
import pytest

from tests.cable.thermal import test_cable_heat as simulator
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator, exclude={
    'test_nki_public_exchange': 'held to the closed form exactly there; restated below with the kernel bound',
}))


def test_nki_public_exchange():
    """The simulator case holds the conduction to -12 and 12 exactly; the chip gives 12 - 9.5e-7 (1 ulp, from
    its divide), so the device run is held to the kernel bound of the module's other kernel cases."""
    from neuron_sim.cable.thermal.cable_heat import kernel as cable_heat

    position = np.array([[[0, 0, 0], [0, 2, 0]]], np.float32)
    with launched():
        result = cable_heat.run(position, np.array([[0, 1]]), [12, 4], 2, 2, 2, .5, 2)
    _close(result.temperature, [[10.25, 5.75]])
    _close(result.conduction, [[[-12, 12]]])
    _close(result.net_heat, [0])


def _close(actual, closed):
    """The kernel bound of the simulator module, 16 float32 eps times (1 + |value|)."""
    closed = np.asarray(closed, np.float64)
    assert actual.shape == closed.shape and np.isfinite(actual).all()
    assert (np.abs(actual - closed) <= 16 * np.finfo(np.float32).eps * (1 + np.abs(closed))).all(), (actual, closed)
