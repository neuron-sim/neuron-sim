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
from tests.actuation.wiring.test_on_trainium import CASES, MULTIRATE, TRANSMIT

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', sorted(CASES))
def test_runs_its_kernel_on_trainium(name):
    test, segments = CASES[name] if isinstance(CASES[name], tuple) else (CASES[name], None)
    device_routing.check_chip(name, test, segments)


@pytest.mark.parametrize('case', sorted(TRANSMIT))
def test_transmit_runs_its_kernel_on_trainium(case):
    device_routing.check_chip('actuation', TRANSMIT[case], segments={'actuation_transmit'})


def test_multirate_steps_match_the_simulator(record_property):
    """``actuator_multirate_activation`` over its wiring test's two steps and six more: every record against the
    simulator's (integers, the tick clock, next sample, cursor and sample count, exactly), the operator's kernel
    launched once per step as on the simulator, and a replay whose own check ends it after one step on the chip
    makes the simulator's remaining steps. The junit properties keep how the chip's first step met the NumPy
    reference (``trn_ended``) and the largest error over the bound per field (``worst``)."""
    name = 'actuator_multirate_activation'
    _, sim, trn = device_routing.check_chip(name, CASES[name], steps=6)
    record_property('trn_ended', str(trn.ended)[:4000])
    record_property('sim_ended', str(sim.ended)[:4000])
    record_property('worst', repr(device_routing.worst(trn.records, sim.records)))
    early = device_routing.replay(name, MULTIRATE, 'sim', 2)
    followed = device_routing.replay(name, MULTIRATE, 'trn', 2, follow=early)
    assert followed.own == early.own == 3 and followed.stepped == early.stepped, (followed.own, followed.stepped)
    device_routing.close(followed.records, early.records, f'{name}: trainium following the simulator')
