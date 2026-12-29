"""A NaN in one environment's inputs of an actuation member leaves every other environment as it was, on cpu and on
the simulator, and that environment gets cpu's result on the simulator and on trainium
(``tests/actuation/wiring/env_isolation.py``).

Every member with a wiring test replayed on the simulator (the ``test_on_simulator_*`` files: drive-chain inserts and
laws, PD laws, the chain's standard ``actuation``): environment ``BAD`` gets NaN in each float state field of the
chain or law (on cpu each field on its own, on the simulator all of them at once), in its joint velocity, and in the
``ctrl`` or candidate force its ``apply`` receives; each time the other environments' records equal those of the run
without it, bit for bit. (Each field on its own on the simulator, 1,439 cases, was run once on 2026-12-29 with the
same result.) A member may refuse the batch instead (its NumPy reference on cpu, a few kernels' input checks on the
simulator); the records before the refusal are compared.

The diverged environment itself: with every float state field of the chain or law NaN, with its joint velocity NaN,
and with every output of the member NaN (``'output'``), the drive chain's rule (``chain.per_environment``) refuses it
on every device, so each of its records on the simulator and on simulated trainium (every launch in the NKI
simulator) is cpu's, within the bound of the actuation step (``device_routing.bound``), NaN where cpu has NaN; the
other environments of the trainium run are those of the trainium run without the NaN, bit for bit. Before the rule
35 members (36 cases with the chain's ``actuation`` case) gave it another result on the simulator.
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


BAD_KINDS = ('state:*', 'qvel', 'output')


def _bad_environment(name, device):
    test, arguments = CASES[name]
    kinds = [kind for kind in env_isolation.kinds(name, test, True, **arguments) if kind in BAD_KINDS]
    if env_isolation.is_member(name):
        kinds.append('output')
    clean, _ = env_isolation.replay(name, test, device, **arguments)
    for kind in kinds:
        cpu, cpu_outcome = env_isolation.replay(name, test, 'reference', kind, **arguments)
        other, outcome = env_isolation.replay(name, test, device, kind, **arguments)
        assert outcome == cpu_outcome != 'not reached', (kind, cpu_outcome, outcome)
        found = env_isolation.leaks(clean, other)
        assert not found, f'{name} on {device}: {kind} changed other environments at {found[:5]}'
        found = env_isolation.differences(cpu, other)
        assert not found, f'{name} on {device}: {kind}, environment {env_isolation.BAD} differs from cpu at {found[:5]}'


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_the_bad_environment_gets_cpus_result_on_the_simulator(name):
    _bad_environment(name, 'sim')


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_the_bad_environment_gets_cpus_result_on_trainium(name):
    _bad_environment(name, 'trn')


def test_a_difference_in_the_bad_environment_is_found():
    """The helper's comparison sees environment ``BAD`` off by more than the bound, and a NaN cpu does not have."""
    import numpy as np

    cpu = [{'actuator_force': np.array([[1, 2], [3, 4], [5, 6]], np.float32)}]
    other = [{'actuator_force': np.array([[0, 0], [3, 4.01], [0, 0]], np.float32)}]
    assert env_isolation.differences(cpu, other) == [(0, 'actuator_force')]
    other[0]['actuator_force'][1] = [3, 4.00001]
    assert env_isolation.differences(cpu, other) == []
    other[0]['actuator_force'][1, 0] = np.nan
    assert env_isolation.differences(cpu, other) == [(0, 'actuator_force')]


def test_a_leak_is_found():
    """The helper's comparison sees a change outside environment ``BAD``."""
    import numpy as np

    clean = [{'actuator_force': np.zeros((3, 2), np.float32)}]
    poisoned = [{'actuator_force': np.array([[0, 0], [np.nan, 0], [0, 1]], np.float32)}]
    assert env_isolation.leaks(clean, poisoned) == [(0, 'actuator_force')]
    poisoned[0]['actuator_force'][2, 1] = 0
    assert env_isolation.leaks(clean, poisoned) == []
