"""sph_cable_load on a NeuronCore: the simulator cases of test_sph_cable_load.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_rerun.py for how the launches reach the device. Each launch of the simulator level is checked
to send one launch per 128 environments to the core, with no host fallback.
"""

from unittest.mock import patch

import pytest

from tests.coupling.deformable import test_sph_cable_load as cases
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(cases))


def _execute(level, kernel, data, folder):
    """The simulator level of ``cases._execute``, with one device launch per 128 environments."""
    assert level == 'nki'
    with patch.object(cases.numpy_ref, 'run', side_effect=AssertionError('host fallback')), launched() as block:
        result = kernel.simulate(data)
    assert block.launches == (data.nenv + 127) // 128
    return result


@pytest.fixture(autouse=True, scope='module')
def counted_execute():
    with patch.object(cases, '_execute', _execute):
        yield
