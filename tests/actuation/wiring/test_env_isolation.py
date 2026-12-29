"""A NaN in one environment's inputs of an actuation member leaves every other environment as it was, on cpu and on
the simulator (``tests/actuation/wiring/env_isolation.py``).

Every member with a wiring test replayed on the simulator (the ``test_on_simulator_*`` files: drive-chain inserts and
laws, PD laws, the chain's standard ``actuation``): environment ``BAD`` gets NaN in each float state field of the
chain or law (on cpu each field on its own, on the simulator all of them at once), in its joint velocity, and in the
``ctrl`` or candidate force its ``apply`` receives; each time the other environments' records equal those of the run
without it, bit for bit. (Each field on its own on the simulator, 1,439 cases, was run once on 2026-12-29 with the
same result.) A member may refuse the batch instead (its NumPy reference on cpu, a few kernels' input checks on the
simulator); the records before the refusal are compared.
"""

import pytest

from tests.actuation.wiring import env_isolation

CASES = env_isolation.cases()


def _check(name, device, together=False):
    test, arguments = CASES[name]
    outcomes = {kind: env_isolation.check(name, test, device, kind, **arguments)
                for kind in env_isolation.kinds(name, test, together, **arguments)}
    batch = [kind for kind in outcomes if kind == 'qvel' or kind.startswith('state:')]
    assert all(outcomes[kind] != 'not reached' for kind in batch), outcomes
    return outcomes


@pytest.mark.parametrize('name', sorted(CASES))
def test_other_environments_unchanged_on_cpu(name):
    _check(name, 'reference')


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_other_environments_unchanged_on_the_simulator(name):
    _check(name, 'sim', together=True)


def test_a_leak_is_found():
    """The helper's comparison sees a change outside environment ``BAD``."""
    import numpy as np

    clean = [{'actuator_force': np.zeros((3, 2), np.float32)}]
    poisoned = [{'actuator_force': np.array([[0, 0], [np.nan, 0], [0, 1]], np.float32)}]
    assert env_isolation.leaks(clean, poisoned) == [(0, 'actuator_force')]
    poisoned[0]['actuator_force'][2, 1] = 0
    assert env_isolation.leaks(clean, poisoned) == []
