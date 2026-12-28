"""The coupling wiring that launches its operators on the Sim's device (2026-12-28 wiring audit), with every launch
on the NeuronCore: the simulator cases of ``tests.coupling.wiring.test_wiring_on_device`` (the fluid-only
``sph_density`` of the sph-pbd, sph-cloth and joined SPH paths, the port-only ``mpm_grid_to_particle`` gather of the
joined mpm terms, and the rigid link variants whose steps already launch their kernels).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.wiring.test_wiring_on_device'))
