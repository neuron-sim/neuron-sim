"""cloth_strain_limit on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_rerun.py).
"""

import numpy as np
import pytest

from tests.cloth.core import test_cloth_strain_limit as kernel_cases
from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun(kernel_cases, exclude={
    'test_nki': 'its closed-form reaction is exact there; restated below within the one ulp measured on the chip',
}))


@pytest.mark.parametrize('case', kernel_cases.CASES)
def test_nki(case):
    """The simulator case against the reference with its limits; the closed-form reaction within one ulp.

    The simulator returns the 'both' reaction (-6, 8, 0) exactly. On the chip it came back as
    (-5.9999995, 7.9999995, 0), one float32 ulp (4.8e-7) from each value: the core's division rounds
    differently from IEEE. One ulp is that measured difference.
    """
    from neuron_sim.cloth.core.cloth_strain_limit import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args = kernel_cases._case(case)
    with simulator_only():
        state, hit = kernel.cloth_strain_limit(*args, return_hit=True)
    kernel_cases._check(args, state, hit)
    if case == 'both':
        np.testing.assert_array_max_ulp(state.reaction, np.float32([[[-6, 8, 0], [0, 0, 0], [0, 0, 0]]]), maxulp=1)
