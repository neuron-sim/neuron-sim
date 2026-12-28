"""tgs_history_timestep on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.wiring import test_tgs_history_timestep as wiring
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.tgs.test_tgs_history_timestep'))


def test_tgs_history_timestep_on_simulator_on_chip():
    """The simulator test of tgs_history_timestep (tgs_contact="history_timestep") in a TGS Sim, every launch on the
    NeuronCore: its kernels build and launch, no NumPy reference runs, and the steps match the cpu Sim within the
    bound of the kernel tests."""
    with launched() as block:
        wiring.test_tgs_history_timestep_on_simulator()
    assert block.launches >= 1, block.launches
