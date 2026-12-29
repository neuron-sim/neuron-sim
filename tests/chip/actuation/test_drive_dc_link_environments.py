"""``drive_dc_link`` with a bad environment on a NeuronCore: the cases of
tests/actuation/wiring/test_drive_dc_link_environments.py on device "trainium". The chain is a host stage of the
resident step and refuses as the NumPy reference does, so the bad environment keeps its state and gets the standard
actuation, the others step bit for bit as in a run without it, and every environment matches cpu within the bound of
the actuation step; a link voltage out of range refuses the step.

Written before a chip run: these cases have not run on a NeuronCore yet.
"""

import pytest

from tests.actuation.wiring.test_drive_dc_link_environments import GOOD, assert_close, assert_rows, stepped

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('kind', ['sag', 'supply', 'qvel'])
def test_trainium_gives_cpus_result_in_every_environment(kind):
    bad = stepped('trainium', kind)
    assert_rows(bad, stepped('trainium'), GOOD)
    assert_close(bad, stepped('reference', kind))


def test_a_link_voltage_out_of_range_refuses_the_step_on_trainium():
    with pytest.raises(ValueError, match='voltage outside finite link limits'):
        stepped('trainium', 'range')
