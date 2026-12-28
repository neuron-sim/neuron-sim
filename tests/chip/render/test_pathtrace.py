"""The path tracer on a NeuronCore: the simulator cases of tests/render/pathtrace/test_pathtrace.py launched there
(see tests/support/chip_rerun.py), and the stage-by-stage render and the resident render against the reference.

Two environments of a 12 x 9 image fill two groups of 128 lanes, so the resident loop launches with ``G = 2``
and reads back buffers whose compiled programs report merged axes (``(256, 3)`` for a ``(128, 2, 1, 3)`` tile).
"""

import numpy as np
import pytest

import neuron_sim as ns
from tests.render.pathtrace import test_pathtrace as simulator
from tests.render.pathtrace.test_pathtrace import MIXED_MATERIALS, MIXED_XML, render, setup
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator))


@pytest.fixture(scope='module')
def scene():
    model, poses = setup(MIXED_XML, qpos=((0.,), (.3,)), dtype=np.float32)
    return model, poses


def _settings(resident):
    return ns.render.PathTrace(spp=2, bounces=2, background=(.2, .3, .4), materials=MIXED_MATERIALS,
                               resident=resident)


@pytest.mark.parametrize('resident', [False, True], ids=['stages', 'resident'])
def test_trainium_render_matches_reference(scene, resident):
    """The trainium image agrees with the reference image as the simulator one does (mean error under 2 %)."""
    model, poses = scene
    reference = render(model, poses, _settings(False))
    if resident:
        # the resident loop runs its compiled programs on the buffers it keeps on the core
        # (pathtrace_device.kernel.Residency), not through runtime.executor.launch, so the launch count of
        # tests/support/chip_rerun.py does not see them
        chip = render(model, poses, _settings(resident), device='trainium')
    else:
        with launched():
            chip = render(model, poses, _settings(resident), device='trainium')
    for name in ('linear', 'srgb'):
        assert chip[name].shape == reference[name].shape == (2, 1, 9, 12, 3)
        assert chip[name].dtype == reference[name].dtype
    assert np.isfinite(chip['linear']).all()
    scale = float(reference['linear'].mean())
    assert scale > 0
    assert float(np.abs(chip['linear'] - reference['linear']).mean()) < .02 * scale


def test_trainium_resident_equals_stages(scene):
    """Keeping the path state on the device gives the stage-by-stage image to float32 rounding."""
    model, poses = scene
    with launched():
        stages = render(model, poses, _settings(False), device='trainium')
        resident = render(model, poses, _settings(True), device='trainium')
    np.testing.assert_allclose(resident['linear'], stages['linear'], rtol=1e-4, atol=1e-4)
