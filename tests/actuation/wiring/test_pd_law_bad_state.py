"""One environment with a non-finite state does not stop a PD law: the others step as without it."""

import numpy as np
from numpy.testing import assert_array_equal

from tests.actuation.wiring.test_drive_lag import NENV, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start

GOOD = [0, 2]
DIVERGED = 1
STATE = ('actuator_force', 'qfrc_actuator', 'qpos', 'qvel')


def other_rows_unchanged(build, options, name):
    """Environment 1's position is NaN: the step does not raise, that row keeps its NaN and its law state
    and the forces ordinary actuation gave it, and the other rows match a run without the NaN."""
    bad = build(options)
    qpos = bad.read('qpos')['qpos'].copy()
    qpos[DIVERGED] = np.nan
    bad.write(qpos=qpos)
    before = bad.solver('actuation').read()
    bad.step()
    clean = build(options)
    clean.step()
    got, expected = bad.read(*STATE), clean.read(*STATE)
    for field in STATE:
        assert_array_equal(got[field][GOOD], expected[field][GOOD], err_msg=field)
    assert np.isnan(got['qpos'][DIVERGED]).all()
    got, expected = bad.solver('actuation').read(), clean.solver('actuation').read()
    for field in expected:
        assert_array_equal(got[field][GOOD], expected[field][GOOD], err_msg=field)
        if field.startswith(f'{name}_'):
            assert_array_equal(got[field][DIVERGED], before[field][DIVERGED], err_msg=field)


def test_nan_state_under_pd_actuator_allocation_keeps_the_other_rows():
    name = 'pd_actuator_allocation'
    inputs = joint_inputs(name)
    inputs[f'{name}_available'] = np.array([[True, True, False], [True, False, True], [False, True, True]])[:NENV]
    constants = dict(weight=np.array([1, 2, .5], np.float32), force_min=np.float32(-2), force_max=np.float32(2))
    other_rows_unchanged(case, law(name, inputs, **constants), name)


def test_nan_state_under_pd_task_priority_keeps_the_other_rows():
    name = 'pd_task_priority'
    rng = np.random.default_rng(83)
    before = arm_start()
    ntask = 3 * HANDS.size
    xpos = before['xpos'][:, HANDS].reshape(NENV, ntask)
    inputs = {f'{name}_target_xpos': (xpos + rng.uniform(-.05, .05, (NENV, ntask))).astype(np.float32),
              f'{name}_target_vel': rng.uniform(-.2, .2, (NENV, ntask)).astype(np.float32),
              f'{name}_kp': rng.uniform(10, 80, (NENV, ntask)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, ntask)).astype(np.float32),
              f'{name}_enabled': np.ones((NENV, ntask), bool)}
    options = law(name, inputs, response=before['response'], bodies=HANDS, priority=np.array([0, 0, 0, 1, 1, 1]),
                  force_min=np.float32(-4), force_max=np.float32(4))
    other_rows_unchanged(arm_case, options, name)


def test_nan_state_under_implicit_pd_ball_keeps_the_other_rows_on_cpu():
    """A law with a device kernel still keeps a diverged environment in its own row on the host step (its NumPy
    reference would refuse a non-finite inertia block for the whole batch; the chain's rule refuses the environment
    before it runs)."""
    from tests.actuation.wiring.test_implicit_pd_ball import NAME, ball_case, law_inputs, law_options

    other_rows_unchanged(ball_case, law_options(law_inputs()), NAME)
