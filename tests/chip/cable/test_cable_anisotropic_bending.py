"""``cable_anisotropic_bending`` on a NeuronCore: the simulator cases of
tests/cable/core/test_cable_anisotropic_bending.py, with every launch sent to the device by
tests/support/chip_rerun.py."""

import numpy as np
import pytest

from tests.cable.core import test_cable_anisotropic_bending as simulator
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator, exclude={
    'test_level1_broadcast': 'held to the closed form exactly there; restated below with the kernel bound',
}))


def test_level1_broadcast():
    """The simulator case holds the node forces to the closed form exactly; the chip gives 2 - 1.2e-7 and
    0.5 - 3e-8 (1 ulp), so the device run is held to the bound of the module's kernel comparisons."""
    from neuron_sim.cable.core.cable_anisotropic_bending import kernel as bending

    position = simulator.CHAIN[None, :3]
    edges = np.array([[0, 1], [1, 2]])
    with launched():
        result = bending.run(position, edges, np.eye(3)[:2], [2, 4])
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]], strict=True)
    _close(result.curvature[0, 1], [-1, 1])
    _close(result.energy, [[0, 3, 0]])
    _close(result.node_force[0], [[0, -2, 0], [-.5, 2, 0], [.5, 0, 0]])


def _close(actual, closed):
    """The kernel bound of the simulator module, 16 float32 eps times (1 + |value|)."""
    closed = np.asarray(closed, np.float64)
    assert actual.shape == closed.shape and np.isfinite(actual).all()
    assert (np.abs(actual - closed) <= 16 * np.finfo(np.float32).eps * (1 + np.abs(closed))).all(), (actual, closed)
