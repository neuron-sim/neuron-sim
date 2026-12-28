"""A declared step whose build is a ``conv.LocalPlan`` (a PBD advance variant), with every leaf it launches on the
NeuronCore: the simulator cases of ``tests.runtime.test_launcher_local_plan``.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.runtime.test_launcher_local_plan'))
