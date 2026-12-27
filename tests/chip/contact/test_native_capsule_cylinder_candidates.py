"""Trainium: native capsule-cylinder candidates written into their slot interval, against MuJoCo C and the NumPy
reference with the simulator test's checks."""

import numpy as np
import pytest

from tests.contact.narrowphase import test_native_capsule_cylinder_candidates as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulated, exclude={
    'test_candidates': 'it watches the NKI simulator run; restated below with the launch on the core',
}))


@pytest.mark.parametrize('indices,poses,nenv,start', [
    ((0,), ('public',), 1, 1),
    ((1, 2), ('public', 'separated'), 7, 3),
    ((3,), ('public', 'deep', 'side_tie', 'diameter', 'separated'), 129, 5),
    ((4, 5), ('public', 'separated'), 7, 2),
], ids=['first-missing', '6-13', 'mixed', '11-8'])
def test_candidates(indices, poses, nenv, start):
    from neuron_sim.contact.narrowphase import native_capsule_cylinder_candidates as device

    specs = [(simulated.WITNESSES[idx], pose) for idx in indices for pose in poses]
    scenes = [simulated._scene(witness, pose, np.float32) for witness, pose in specs]
    padding = simulated._scene(specs[0][0], 'separated', np.float32)
    group = (nenv + 127) // 128
    cases = [scenes[idx % len(scenes)] if idx < nenv else padding for idx in range(128 * group)]
    kernel = device.build(G=group, geom_size=scenes[0][2], capacity=start + 8, interval=(start, 5), **scenes[0][5])
    geom = [np.stack([case[idx] for case in cases]).reshape(shape) for idx, shape in enumerate(kernel.shapes[:2])]
    seeds = [(-1 - np.arange(np.prod(shape), dtype=np.float32)).reshape(shape) for shape in kernel.shapes[2:]]
    with launched() as block:
        outputs = kernel.simulate_batch(*geom, *seeds)
    assert block.launches == 1
    simulated._check(outputs, seeds, cases, start)
