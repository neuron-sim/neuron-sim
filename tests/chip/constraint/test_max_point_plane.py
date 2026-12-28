"""max_point_plane on a NeuronCore: the simulator cases of tests/constraint/maximal/test_max_point_plane.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.constraint.maximal.test_max_point_plane'))
