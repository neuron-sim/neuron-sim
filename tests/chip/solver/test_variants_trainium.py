"""The in-step solver variants on a NeuronCore: the cases of tests/solver/wiring/test_variants_trainium.py with every
launch on the chip.

Each case replays the variant's own simulator test with the variant's Sims on ``"trainium"``
(``tests.solver.wiring._trainium.check_chip``): the variant's stage (the PGS, TGS or NoSlip solve, the sleep advance)
runs as a host stage of the resident step, its hooks launch their kernels on the core and never their NumPy
references, the test's own checks against cpu pass, and every record, over the test's steps and
``_trainium.STEPS`` more, matches the simulator's within ``tests.actuation.wiring.device_routing.bound``.

Written before a chip run: none of these cases has run on a NeuronCore yet; verified on the simulated trainium
runtime only.
"""

import pytest

from tests.solver.wiring import _trainium
from tests.solver.wiring.test_variants_trainium import CASES, NO_KERNEL

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', sorted({**CASES, **NO_KERNEL}))
def test_variant_runs_as_a_host_stage_on_trainium(name):
    _trainium.check_chip({**CASES, **NO_KERNEL}[name])
