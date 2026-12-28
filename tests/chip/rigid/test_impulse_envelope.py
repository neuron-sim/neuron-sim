"""Trainium: clipped impulse envelopes over unequal steps, cancellation and reset, against the NumPy reference with the
simulator test's checks."""

import pytest

from tests.rigid.loads import test_impulse_envelope as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulated, exclude={
    'test_impulse_envelope': 'restated below with the launch count of every frame',
}))


@pytest.fixture
def launches(monkeypatch):
    """Counts the launches of each call of the simulator test's ``_launch``; every call must reach the core."""
    counts = []
    launch = simulated._launch

    def counted(kernel, fields, level, folder):
        assert level == 'nki'
        with launched() as block:
            result = launch(kernel, fields, level, folder)
        counts.append(block.launches)
        return result

    monkeypatch.setattr(simulated, '_launch', counted)
    return counts


@pytest.mark.parametrize(('case', 'nenv', 'times'), [
    ('breakpoints', 1, [(0, .75)]),
    ('linear', 7, [(.25, .75)]),
    ('unequal', 7, [(0, .125), (.125, .625), (.625, 1.5)]),
    ('short', 1, [(0, 1)]),
    ('overlap', 7, [(0, .625)]),
    ('cancel', 7, [(0, .25), (.25, .75), (.75, 1.5)]),
    ('replay_gap', 1, [(0, .25), (0, .25), (.5, 1.5)]),
    ('reset', 7, [(0, .625), (.125, .875)]),
    ('invalid', 7, [(0, 1.25)]),
    ('tail', 129, [(0, .5)]),
])
def test_impulse_envelope(launches, case, nenv, times, tmp_path):
    simulated.test_impulse_envelope('nki', case, nenv, times, tmp_path)
    assert launches == [(nenv + 127) // 128] * len(times)


def test_term_on_chip():
    """The simulator test of the before term (one kernel build, no NumPy reference, four steps matching cpu, the
    history and load of the entry state within the kernel test's bounds of the reference) with every launch on the
    NeuronCore."""
    from tests.rigid.wiring import test_impulse_envelope as term

    with launched() as block:
        term.test_impulse_envelope_term_on_simulator()
    assert block.launches >= 5, block.launches
