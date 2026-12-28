"""The subnormal-node-mass cases of mpm_elastic_step, launched on the NeuronCore.

A light particle whose stencil gives a node a subnormal mass: a node at or below the smallest normal float32 is
empty on every device (``mpm_grid_update.static.held``), where the kernel used to multiply its momentum by a
reciprocal that overflows. Only the unit's subnormal cases are taken; its other simulator tests have no chip file
yet.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update({name: value for name, value in rerun('tests.mpm.material.test_mpm_elastic_step').items()
                  if not name.startswith('test') or 'subnormal' in name})
