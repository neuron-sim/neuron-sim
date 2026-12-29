"""A diverged environment under the drive chain or a PD law on a NeuronCore: the cases of
tests/actuation/wiring/test_env_isolation.py (``test_the_bad_environment_gets_cpus_result_on_trainium``) and
tests/actuation/wiring/test_implicit_pd_ball_environments.py on device "trainium". The chain's rule for a diverged
environment (``chain.per_environment``) runs on the host stage of the resident step and ``implicit_pd_ball`` makes it
in its kernel, so the diverged environment gets cpu's result within the bound of the actuation step and the other
environments step bit for bit as in the chip run without it.

Written before a chip run: these cases have not run on a NeuronCore yet.
"""

import pytest

from tests.actuation.wiring.test_env_isolation import CASES, _bad_environment
from tests.actuation.wiring.test_implicit_pd_ball_environments import KINDS, bad_row_close, other_rows, records

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', sorted(CASES))
def test_the_bad_environment_gets_cpus_result_on_trainium(name):
    _bad_environment(name, 'chip')


@pytest.mark.parametrize('kind', KINDS)
def test_implicit_pd_ball_gives_cpus_result_in_every_environment_on_trainium(kind):
    cpu, _ = records('reference', kind)
    clean, _ = records('trainium')
    trn, _ = records('trainium', kind)
    other_rows(trn, clean)
    bad_row_close(trn, cpu)
