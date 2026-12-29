"""GymBatch as a training loop on a NeuronCore: the device cases of tests/envs/test_gym_batch_training_loop.py on
device "trainium". A diverged row is reported through the flags read with the fields, terminated and restarted while
the other rows step bit for bit as in the run where nothing diverged; a NaN action is flagged and acts as zero
control; a reset policy is used on explicit and automatic resets as ``Sim.reset`` uses it; ``decimation=K`` gives the
state of K single steps under the same control, bit for bit (the same program on the same core).

Written before a chip run: these cases have not run on a NeuronCore yet; they passed on trainium code whose launches
run in the NKI simulator (tests/support/simulated_trainium.py).
"""

import pytest

from tests.envs.test_gym_batch_training_loop import (bad_action_run, check_bad_action, check_decimation,
                                                     check_diverged_autoreset, decimation_run, diverged_run,
                                                     policy_run, same)

pytestmark = pytest.mark.chip


def test_a_diverged_row_is_reported_restarted_and_the_others_keep_their_bits_on_trainium():
    check_diverged_autoreset(diverged_run('chip'))


def test_a_nan_action_is_flagged_and_acts_as_zero_on_trainium():
    check_bad_action(bad_action_run('chip', callable_action=False))


def test_a_reset_policy_is_used_on_explicit_and_automatic_resets_on_trainium():
    for actual, expected in policy_run('chip'):
        for name in ('qpos', 'qvel'):
            same(actual[name], expected[name])


@pytest.mark.parametrize('decimation', (1, 10))
def test_decimation_on_trainium(decimation):
    check_decimation(decimation_run('chip', decimation, 2), decimation)
