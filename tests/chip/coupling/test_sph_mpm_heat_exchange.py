"""sph_mpm_heat_exchange on a NeuronCore: the simulator cases of test_sph_mpm_heat_exchange.py launched there, the
coupled step of the joined mpm-sph link with the term, and the row's mpm_heat_transfer kernels.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator tests; see
tests/support/chip_rerun.py for how the launches reach the device.
"""

import pytest

from tests.coupling.wiring import test_sph_mpm_heat_exchange as coupled
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.deformable.test_sph_mpm_heat_exchange'))


def test_coupled_step():
    """The simulator test of the joined mpm-sph link (one call of the row, then the coupled steps, against the same
    scene on cpu) with every launch, the term's and the topics', on the NeuronCore."""
    with launched():
        coupled.test_sph_mpm_heat_exchange_on_simulator()


def test_grid_on_chip():
    """The row's node fields and gather (mpm_heat_transfer) and its exchange launched on the NeuronCore, none of them
    on the host: the simulator test of the row against the cpu row, its kernel and reference counts included."""
    with launched() as block:
        coupled.test_sph_mpm_heat_exchange_grid_on_simulator()
    # one grid group: the node fields, the exchange and the gather
    assert block.launches >= 3, block.launches
