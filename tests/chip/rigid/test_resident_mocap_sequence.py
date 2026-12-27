"""Trainium: mocap pose sequences selected per step, bitwise against incremental MjData writes as in the simulator
test."""

import pytest

from tests.rigid.core import test_resident_mocap_sequence as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulated, exclude={
    'test_block': 'restated below with the launch count',
    'test_address_order_and_padding': 'restated below with the launch count',
}))


@pytest.mark.parametrize('nenv', [1, 7, 128, 129])
@pytest.mark.parametrize('hold', [False, True])
@pytest.mark.parametrize('count,evaluations', [(1, 1), (2, 4)])
def test_block(nenv, hold, count, evaluations):
    with launched() as block:
        simulated.test_block(nenv, hold, count, evaluations)
    assert block.launches == (nenv + 127) // 128


def test_address_order_and_padding():
    with launched() as block:
        simulated.test_address_order_and_padding()
    assert block.launches == 1
