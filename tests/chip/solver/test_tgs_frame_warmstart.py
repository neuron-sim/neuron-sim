"""tgs_frame_warmstart on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.wiring import test_tgs_frame_warmstart as wiring
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.tgs.test_tgs_frame_warmstart'))


def test_tgs_frame_warmstart_on_simulator_on_chip():
    """The simulator test of tgs_frame_warmstart and save_frame_history (tgs_warmstart=True) in a TGS Sim, every
    launch on the NeuronCore: its kernels build and launch, no NumPy reference runs, and the steps match the cpu Sim
    within the bound of the kernel tests."""
    with launched() as block:
        wiring.test_tgs_frame_warmstart_on_simulator()
    assert block.launches >= 1, block.launches
