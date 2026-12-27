"""Trainium: contact pair start, stay and end events over the frame sequences of the simulator test, against the
NumPy reference with the same error bounds."""

import pytest

from tests.contact.core import test_contact_pair_events as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulated, exclude={
    'test_nki_frames': 'restated below with the launch count of every frame',
    'test_nki_group_lanes': 'restated below with its launch count',
}))


def _on_chip(args, previous):
    from neuron_sim.contact.core.contact_pair_events import kernel as device

    spec, data = device.bind(*args, previous)
    kernel = device.build(spec)
    with launched() as block:
        result = kernel.simulate(data)
    assert block.launches == (data.nenv + 127) // 128
    return simulated._decode(args, result.events)


@pytest.mark.parametrize('case', simulated.CASES)
def test_nki_frames(case, record_property):
    simulated._kernel_check(case, _on_chip, record_property)


def test_nki_group_lanes():
    """Two environments per partition (G = 2) on the chip give the reference events."""
    from neuron_sim.contact.core.contact_pair_events import kernel as device

    args = simulated._inputs('tail', 0)
    spec, data = device.bind(*args)
    kernel = device.build(spec, G=2)
    with launched() as block:
        events = kernel.simulate(data).events
    assert block.launches == 1
    assert device.unpack(args[3], events) == simulated.reference(*args)
