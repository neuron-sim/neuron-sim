"""Trainium: inertial loads of material points in an accelerating, rotating frame, against the NumPy reference with the
simulator test's checks."""

import pytest

from tests.rigid.loads import test_noninertial_frame_load as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulated, exclude={
    'test_nki_reuse': 'restated below with one launch on the core per run',
}))


def test_nki_reuse():
    """One kernel with two environments per partition, run twice with new selections and inputs."""
    from neuron_sim.rigid.loads.noninertial_frame_load import kernel as load

    kernel = load.build(3, G=2)
    args, options = simulated._inputs('mixed', 129)
    for _ in range(2):
        expected = simulated.numpy_ref(*args, **options)
        with launched() as block:
            actual = kernel.run(*args, **options)
        assert block.launches == 1
        simulated._check('reuse', actual, expected, options)
        options['selected'] = ~options['selected']
        args[3][:] *= .5
        args[5][:] *= -1
