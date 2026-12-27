"""Trainium: contact slip, power and work history from the contact sequences of the simulator test, one launch per
128 environments, against the NumPy reference with the simulator test's checks."""

import pytest

from tests.contact.core import test_contact_slip_view as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulated, exclude={
    'test_motion': 'restated below with the launch count of every frame',
    'test_motion_with_a_body_table': 'restated below with its launch count',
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


@pytest.mark.parametrize('case,nenv,frames', [
    ('rolling', 1, 1), ('offset', 7, 1), ('reverse', 3, 2), ('same_body', 1, 1),
    ('frame', 5, 2), ('history', 7, 5), ('reset', 129, 2), ('full', 129, 2), ('empty', 1, 1),
])
def test_motion(model, launches, case, nenv, frames, tmp_path):
    simulated.test_motion(model, 'nki', case, nenv, frames, tmp_path)
    assert launches == [(nenv + 127) // 128] * frames


def test_motion_with_a_body_table(model, launches):
    simulated.test_motion_with_a_body_table(model)
    assert launches == [1]
