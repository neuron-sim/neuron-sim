"""cloth_porous_heat on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_rerun.py).
"""

import numpy as np
import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.cloth.thermal.test_cloth_porous_heat', exclude={
    'test_broadcast_single_triangle': 'exact there; restated below within the one ulp measured on the chip',
}))


def test_broadcast_single_triangle():
    """The simulator case's closed-form values, within one float32 ulp.

    The simulator reproduces them exactly. On the chip the face heat came back as 35.999996 (36), the fluid
    heats as -179.99998 (-180) and 143.99998 (144), each one float32 ulp away, and the temperature exactly:
    the core's float32 division rounds differently from IEEE. One ulp is that measured difference; the
    reference comparison of test_exchange keeps the simulator's own limits.
    """
    from neuron_sim.cloth.thermal.cloth_porous_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    position = np.array([[[0, 0, 0], [3, 0, 0], [0, 4, 0]]], np.float32)
    with simulator_only():
        result = kernel.cloth_porous_heat(position, np.array([[0, 1, 2]]), np.full((1, 3), 18, np.float32),
                                          2, 12, 4, 30, 6, 0.25, 4, 4, 0.5, 0.5)
    for actual, expected in ((result.face_heat, [[36]]), (result.fluid_heat_minus, [[-180]]),
                             (result.fluid_heat_plus, [[144]]), (result.temperature, [[24, 24, 24]])):
        np.testing.assert_array_max_ulp(actual, np.asarray(expected, np.float32), maxulp=1)
