"""Trainium: weighted flat sheets of 11 x 11, 32 x 32 and 64 x 64 vertices on a NeuronCore against cpu; the larger
two keep their tables in HBM and read them a block at a time.

The resident cloth program reads faces, hinges and seams with GpSimd gathers (``nisa.nc_n_gather``) and Vector
searches (``nisa.nc_find_index8``), loads the material fans as kernel constants (``nl.shared_constant``) and moves
the blocks of a large sheet between HBM and SBUF with DMA copies; the simulator tests
(``tests/cloth/core/test_cloth_sheet_sizes.py``) run them in the NKI simulator only. Each sheet steps ten times
with the bound of ``tests/api/deformables/test_trainium_materials.py`` after every step.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from tests.cloth.core.test_cloth_sheet_sizes import LARGEST, against_cpu

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('vertices', [11, 32, LARGEST])
def test_weighted_sheet_on_trainium(vertices):
    against_cpu('trainium', vertices, 10)
