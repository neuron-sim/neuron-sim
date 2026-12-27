"""Trainium: loads of moving spatial regions sampled over body points, checked against the NumPy reference as in the
simulator test."""

from unittest.mock import patch

import numpy as np
import pytest

from tests.rigid.loads import test_spatial_load_regions as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

RESTATED = 'restated below with one launch on the core per batch'
globals().update(rerun(simulated, exclude={
    'test_poses_and_repeated_targets': RESTATED, 'test_moving_frame_and_com': RESTATED,
    'test_box_boundaries': RESTATED, 'test_overlap_and_integer_windows': RESTATED,
    'test_inactive_and_rejected_batches': RESTATED,
}))


@pytest.fixture
def counted():
    from neuron_sim.rigid.loads.spatial_load_regions import kernel as device
    from neuron_sim.runtime import conv as _conv

    def run(case, kernel=None):
        expected = simulated.spatial_load_regions(**case)
        for array in case.values():
            array.flags.writeable = False
        with launched() as block:
            data = device.bind(**case)
            if kernel is None:
                kernel = device.build(data.start.shape[1], data.body_id.shape[1], data.xpos.shape[1])
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            simulate = kernel.simulate_batch

            def launch(*inputs):
                outputs = simulate(*inputs)
                if 'active' in kernel.output_names:
                    assert outputs[0].dtype == np.int32 and np.isin(outputs[0], [0, 1]).all()
                return outputs

            with patch.object(kernel, 'simulate_batch', side_effect=launch) as dispatch:
                actual = kernel.simulate(data)
                assert dispatch.call_count == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
        assert block.launches == dispatch.call_count
        simulated._compare(actual, expected, case)
        return actual

    return run


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_poses_and_repeated_targets(counted, nenv):
    simulated.test_poses_and_repeated_targets(counted, nenv)


def test_moving_frame_and_com(counted):
    simulated.test_moving_frame_and_com(counted)


def test_box_boundaries(counted):
    simulated.test_box_boundaries(counted)


def test_overlap_and_integer_windows(counted):
    simulated.test_overlap_and_integer_windows(counted)


def test_inactive_and_rejected_batches(counted):
    simulated.test_inactive_and_rejected_batches(counted)
