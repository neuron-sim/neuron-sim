"""Trainium: the cloth-rigid link on flat sheets of 12 x 12, 32 x 32 and 64 x 64 vertices on a NeuronCore against cpu.

The link's trainium program keeps the node, face and exchange tables of a large sheet in HBM and reads them a
block at a time with DMA copies (``tests/coupling/cloth_rigid/test_cloth_rigid_sheet_sizes.py`` runs it in the
NKI simulator only). Each sheet takes two steps; every port is checked with the bound of
``test_cloth_rigid_step_behaviour`` against cpu, and the inputs of the resident step, which only trainium keeps,
against what the link was enabled with (``against_cpu``).

On a chip (2026-12-29) all three passed; the 64 x 64 sheet took about 33 minutes with its compiles.
"""

import pytest

from tests.coupling.cloth_rigid.test_cloth_rigid_sheet_sizes import against_cpu, run

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('vertices', [12, 32, 64])
def test_cloth_rigid_sheet_on_trainium(vertices):
    against_cpu(run('trainium', vertices, 2), run('cpu', vertices, 2), vertices)
