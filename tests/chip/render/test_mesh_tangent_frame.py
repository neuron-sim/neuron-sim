"""Per-corner tangent frames with static connectivity and live mesh attributes on Trainium.

The simulator cases of tests/render/export/test_mesh_tangent_frame.py, launched on a NeuronCore.
"""

import numpy as np
import pytest

from tests.render.export import test_mesh_tangent_frame as cases
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(cases, exclude={
    'test_seam_and_regroup': 'exact there; restated below with the 16-eps bound (one ulp measured on the chip)',
}))


def test_seam_and_regroup():
    """The simulator case, with the split corner's tangent held to the 16-eps bound of ``check``.

    The simulator gives the split corner exactly (0, 1, 0). On the chip its y component is 1 - 2**-24 (measured:
    0.99999994, one float32 ulp below 1) from the Vector-engine normalization; ``check`` already bounds every
    tangent against the reference by 16 eps, and so does the first comparison of this case.
    """
    data = cases.fan(np.float32)
    with launched():
        initial = cases.simulate(data)
    expected = np.array([[2, 1, 0], [2, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert np.all(np.abs(initial.tangent[0, :, 0] - expected) <= 16 * np.finfo(np.float32).eps)
    np.testing.assert_array_equal(initial.handedness[0, :, 0], [1, 1, -1, 1])
    data['owner'][3, 0] = 0
    with launched():
        shared = cases.simulate(data)
    assert shared.tangent[0, 0, 0, 1] < 0
    data['owner'][1, 0] = 10**12
    with launched():
        split = cases.simulate(data)
    assert np.all(np.abs(split.tangent[0, 1, 0] - [0, 1, 0]) <= 16 * np.finfo(np.float32).eps)
