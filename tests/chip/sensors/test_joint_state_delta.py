"""joint_state_delta on a NeuronCore: the simulator cases, each kernel launch on the device.

The velocity divides by the duration with the correctly rounded reciprocal and one residual correction
(``emit_div_rounded``), so ``test_nki_single_hinge``'s -14 / 2 reads -7 exactly on trn2, as in the simulator.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation import test_joint_state_delta as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case,count', [('addresses', 1), ('mixed', 129), ('cover', 7), ('near', 4), ('half', 4),
                                        ('zero', 9), ('dynamic', 17), ('tail', 129), ('empty', 7)])
def test_delta(case, count, tmp_path):
    cases.test_delta('nki', case, count, tmp_path)


def test_nki_single_hinge():
    cases.test_nki_single_hinge()
