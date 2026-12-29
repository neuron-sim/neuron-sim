"""A reset free cable environment steps with the controls of its Sim, on a NeuronCore.

The schedules of tests/cable/test_solver_reset_controls.py on device "trainium": every reset pattern (one environment,
all, reset then restore, restore then reset, reset then write, a row reset twice) gives the simulator's committed
snapshots within the cable bound carried over the steps (``check_followed``: every launch, the ones after a reset
included, has the inputs of the simulator's step followed from the chip's state, each step is that step within the
kernel bound, and the simulator's own records within the kernel bound plus the difference the steps propagate) and
the same times, and the first step after ``Sim.reset([1])`` gives row 1 of a fresh trainium Sim attached with the
controls written since. The lower-level route (``step_cable.enable``) hears the reset too.

Chip day r2: with the single-step bound alone four patterns failed at the sixth step of row 3, a row none of them
resets (1.44 of the bound on a position the step had moved from 0 to -0.38), the same number in each; the patterns
that reset row 3 passed.
"""

import pytest

from tests.cable.core.test_cable_resident_steps import check, check_followed, follow
from tests.cable.test_solver_reset_controls import PATTERNS, fresh, low_level, schedule

pytestmark = pytest.mark.chip


def _split(records):
    """``(snapshots, times)`` of the records of ``schedule``, as ``check`` takes them."""
    snapshots = [{name: value for name, value in record.items() if name != 'time'} for record in records]
    return snapshots, [record['time'] for record in records]


@pytest.mark.parametrize('pattern', PATTERNS)
def test_reset_on_trainium(pattern, tmp_path):
    run = lambda device, after: _split(schedule(device, pattern, tmp_path, after=after))  # noqa: E731
    check_followed(*follow(run), _split(schedule('sim', pattern, tmp_path)))


def test_reset_row_takes_the_current_controls_on_trainium(tmp_path):
    record = schedule('trainium', 'one', tmp_path)[4]
    want = fresh('trainium')
    check(([{name: value[1:2] for name, value in record.items() if name != 'time'}], [0]),
          ([{name: value[1:2] for name, value in want.items()}], [0]))


def test_enable_reset_on_trainium():
    run = lambda device, after: (low_level(device, [1], after), [0] * 4)  # noqa: E731
    check_followed(*follow(run), (low_level('sim', [1]), [0] * 4))
