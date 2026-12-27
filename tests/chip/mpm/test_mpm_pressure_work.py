"""The simulator kernel cases of mpm_pressure_work, launched on the NeuronCore."""

import numpy as np
import pytest

from tests.mpm.thermal import test_mpm_pressure_work as simulator
from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

# The simulator case compares this scene bit for bit. On the NeuronCore (measured 2026-12-27) one float32 of
# the 'constant' scene differs by one ulp from NumPy (15.816426 against 15.816425, relative 6.0e-8 < eps), the
# rounding of the device arithmetic; the chip case holds the scene to the kernel tolerance of test_pressure_work
# (compare: 16 eps of the scale) and keeps every exact check of the case.
globals().update(rerun(simulator, exclude={
    'test_nki_broadcast_and_index': 'bit for bit there; restated below with the kernel tolerance (one ulp measured)',
}))


def test_nki_broadcast_and_index():
    from neuron_sim.mpm.thermal.mpm_pressure_work import kernel as device
    from tests.support import kernel_contract_checks as _testing

    data = simulator.kernel_scene('constant', 1)
    data.update(reference_pressure=4, thermal_pressure_coefficient=0, bulk_modulus=0)
    data['node_index'][0, 0, 0] = -1
    data['weight_gradient'][0, 0, 0] = 0
    with _testing.simulator_only():
        result = device.run(**data)
    expected = simulator.mpm_pressure_work(**data)
    for got, ref in zip(result, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if ref.dtype.kind != 'f':
            np.testing.assert_array_equal(got, ref, strict=True)
    simulator.compare(result, expected, data, 1)
    data['weight_gradient'][0, 0, 0, 2] = 1
    with pytest.raises(IndexError, match='outside grid'):
        device.run(**data)
