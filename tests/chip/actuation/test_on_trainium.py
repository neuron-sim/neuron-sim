"""The drive chain and the PD laws on a NeuronCore: the cases of tests/actuation/wiring/test_on_trainium.py with every
launch on the chip.

Each case replays one operator's own wiring test with every Sim on ``"trainium"`` (``device_routing.check_chip``):
the chain or law runs as a host stage of the resident step, launches its operator's kernel on the core and never its
NumPy reference, and every record, over the test's own steps and ``device_routing.STEPS`` more, matches the
simulator's within the bound of the simulator tests. ``actuation``'s ``transmit`` kernel runs for a force-stage
insert and an allocating PD law.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from tests.actuation.wiring import device_routing
from tests.actuation.wiring.test_on_trainium import CASES, TRANSMIT

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', sorted(CASES))
def test_runs_its_kernel_on_trainium(name):
    test, segments = CASES[name] if isinstance(CASES[name], tuple) else (CASES[name], None)
    device_routing.check_chip(name, test, segments)


@pytest.mark.parametrize('case', sorted(TRANSMIT))
def test_transmit_runs_its_kernel_on_trainium(case):
    device_routing.check_chip('actuation', TRANSMIT[case], segments={'actuation_transmit'})
