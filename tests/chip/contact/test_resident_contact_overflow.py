"""Trainium: per-environment contact overflow counts and flags over the frame sequences of the simulator test, checked
against the NumPy reference as there."""

import pytest

from tests.contact.core import test_resident_contact_overflow as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

RESTATED = 'restated below with one launch on the core per call'
globals().update(rerun(simulated, exclude={
    'test_counts': RESTATED, 'test_model_capacity': RESTATED, 'test_no_pairs': RESTATED,
    'test_heightfield_pair_filter': RESTATED, 'test_cross_block': RESTATED, 'test_two_frames_tail': RESTATED,
}))


@pytest.fixture
def one_launch():
    def run(leaf, number, args):
        with launched() as block:
            result = leaf.simulate_batch(*args)
        assert block.launches == 1
        return result

    return run


@pytest.mark.parametrize('case', simulated.CASES)
def test_counts(one_launch, case):
    simulated.test_counts(one_launch, case)


@pytest.mark.parametrize('cap', [None, 0, 1, 5])
def test_model_capacity(one_launch, cap):
    simulated.test_model_capacity(one_launch, cap)


def test_no_pairs(one_launch):
    simulated.test_no_pairs(one_launch)


@pytest.mark.parametrize('cap', [None, 37])
def test_heightfield_pair_filter(one_launch, cap):
    simulated.test_heightfield_pair_filter(one_launch, cap)


def test_cross_block(one_launch):
    simulated.test_cross_block(one_launch)


def test_two_frames_tail(one_launch):
    simulated.test_two_frames_tail(one_launch)
