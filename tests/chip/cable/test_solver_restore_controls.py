"""A restored free cable steps with the controls of the Sim it is restored into, on a NeuronCore.

The cases of tests/cable/test_solver_restore_controls.py on device "trainium": a state saved after a step, between a
write and the next step, or before the first step, put back into a Sim whose controls are ``OTHER`` (and a fork of
it), steps as the simulator does, within the cable bound (``check``). The lower-level route (``step_cable.enable``)
goes on from its last commit without ``prepare``, as on the simulator. A scene with a free cable warms up at build
(the trainium default) and ``Scene.step(n)`` gives a bind after each step, bit for bit
(tests/api/deformables/test_scene_deformables.py).

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from tests.api.deformables.test_scene_deformables import assert_same_cable, stepped_cable
from tests.cable.core.test_cable_resident_steps import check
from tests.cable.test_solver_restore_controls import POINTS, expected, low_level, scenario

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('point', POINTS)
def test_restored_rows_on_trainium(point, tmp_path):
    check(([scenario('trainium', point, 'set_state', tmp_path)], [0]), ([expected('sim', point)], [0]))


def test_fork_on_trainium(tmp_path):
    check(([scenario('trainium', 'stepped', 'fork', tmp_path)], [0]), ([expected('sim', 'stepped')], [0]))


def test_enable_steps_without_prepare_on_trainium():
    check((low_level('trainium', 5, bind=False), [0] * 5), (low_level('sim', 5, bind=False), [0] * 5))


def test_a_free_cable_steps_alike_with_the_warm_up_on_trainium():
    assert_same_cable(stepped_cable('trainium', None, False), stepped_cable('trainium', False, True))
