"""Trainium: the deformable bodies ``add_deformable`` refused on trainium until 2026-12-28, on a NeuronCore.

The cases of tests/api/deformables/test_trainium_materials.py against cpu: a cloth with weight (the
``cloth_mass_load`` kernel launched on the core, the resident cloth program taking its force) and the ``MpmLiquid``,
``MpmPlastic`` and ``MpmSand`` cubes (the host MPM advance between the resident segments, the stress model's kernel
launched on the core), within the bounds of the simulator tests.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from tests.api.deformables.test_trainium_materials import MATERIALS, cloth_weight, mpm_material

pytestmark = pytest.mark.chip


def test_cloth_with_weight_on_trainium():
    cloth_weight('trainium')


@pytest.mark.parametrize('name', sorted(MATERIALS))
def test_mpm_material_on_trainium(name):
    mpm_material(name, 'trainium', reference='cpu')
