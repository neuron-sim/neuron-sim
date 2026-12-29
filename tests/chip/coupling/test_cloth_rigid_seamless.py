"""Trainium: a sheet without seams from ``add_deformable`` tied to a free box with ``attach=``, on a NeuronCore
against cpu.

Until 2026-12-29 the link's trainium program refused every sheet without a seam when the Sim was built. The
scene and bounds are those of ``tests/coupling/cloth_rigid/test_cloth_rigid_seamless.py``, which runs the trainium
code in the NKI simulator only (bit for bit with the simulator): 5 x 5 vertices for six steps, 21 x 21 (tables in
HBM) and 63 x 63 for two.

On a chip (2026-12-29) all three passed; the 63 x 63 sheet took about 29 minutes with its compiles.
"""

import pytest

from tests.coupling.cloth_rigid.test_cloth_rigid_seamless import against_cpu, frames

pytestmark = pytest.mark.chip


@pytest.mark.parametrize(('vertices', 'steps'), [(5, 6), (21, 2), (63, 2)])
def test_seamless_sheet_on_trainium(vertices, steps):
    against_cpu(frames('trainium', vertices, steps), frames('cpu', vertices, steps), vertices)
