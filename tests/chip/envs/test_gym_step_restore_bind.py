"""GymStep after a restore on a NeuronCore: the trainium case of tests/envs/test_gym_step_restore_bind.py on device
"trainium". A free cable put back with ``set_state`` from a state saved after a step steps through ``GymStep.step``
as through ``sim.step``, bit for bit (the same program on the same core).

Written before a chip run: this case has not run on a NeuronCore yet.
"""

import pytest

from tests.envs.test_gym_step_restore_bind import restored_steps, same

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('point', ('stepped', 'written'))
def test_a_restored_cable_steps_as_with_sim_step_on_trainium(point):
    same(*restored_steps('trainium', point))
