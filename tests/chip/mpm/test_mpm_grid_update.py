"""The subnormal-node-mass cases of mpm_grid_update, launched on the NeuronCore.

Nodes of subnormal mass and of the smallest normal float32 itself, empty (velocity 0) on every device, beside held
nodes of 2**-125 and 1 kg: a node at or below the smallest normal float32 is empty on every device
(``mpm_grid_update.static.held``), where the kernel used to multiply its momentum by a reciprocal that overflows.
Only the unit's subnormal cases are taken; its other simulator tests have no chip file yet.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update({name: value for name, value in rerun('tests.mpm.core.test_mpm_grid_update').items()
                  if not name.startswith('test') or 'subnormal' in name})
