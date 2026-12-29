"""The derived float32 bound of tests/support/raster_ambiguity.py, checked where both evaluations are at hand.

The quick start's hand with the arm's poses spread over 8 environments, drawn by the reference and by the
batch camera on the simulator: both show an allowed geom at every pixel, the ambiguous pixels are few, and
outside them the two show the same geom.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.render.core.batch_camera import host as batch_camera
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support import raster_ambiguity

pytestmark = pytest.mark.simulator


def spread_hand(resolution, nenv):
    scene = ns.Scene()
    scene.add_plane()
    arm = scene.add_robot(ns.asset("arm"), name="arm", pos=(0.0, 0.0, 0.15), world=False, kp=50.0, kv=5.0)
    scene.add_camera("front", pos=(2.0, 0.0, 1.0), lookat=(0.3, 0.0, 0.2), resolution=resolution)
    sim = scene.build(nenv=nenv, device="cpu")
    targets = np.linspace(-0.6, 0.6, nenv)[:, None].repeat(len(arm.actuators), 1)
    for _ in range(20):
        arm.control_dofs_position(targets)
        sim.step()
    sim.forward()
    poses = sim.read('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat', 'light_xdir', 'flags', 'overflow_count')
    data = loader.make_data(sim._model, nenv, np.float32).replace(
        **{name: value.astype(np.float32) if value.dtype.kind == 'f' else value for name, value in poses.items()})
    return sim._model, data


def test_the_bound_holds_on_the_simulator():
    model, data = spread_hand((96, 72), 8)
    expected, _ = batch_camera.run(model, data)
    mask, allowed, normal = raster_ambiguity.ambiguous(model, data, expected)
    actual, record = batch_camera.run(model, data, device='sim')
    assert record['executed'] == 'simulator'
    reference = np.asarray(expected.raster_geomid).reshape(mask.shape)
    shown = np.asarray(actual.raster_geomid).reshape(mask.shape)
    assert np.take_along_axis(allowed, np.where(shown >= 0, shown, model.ngeom)[..., None], -1).all()
    assert np.array_equal(shown[~mask], reference[~mask])
    images = ('raster_rgb', 'raster_depth', 'raster_geomid', 'raster_normal')
    assert raster_ambiguity.check_images(
        {name: getattr(actual, name) for name in images}, {name: getattr(expected, name) for name in images},
        model, data, expected, lambda got, want: testing.assert_fields(got, want, 'raster', dtype=np.float32)) == mask.sum()
    assert normal.max() < 1 and (normal > 0).sum() > 0
    hand = np.isin(model.geom_type[np.maximum(reference, 0)], (2, 3, 5)) & (reference >= 0)
    assert hand.sum() > 100 and mask.sum() <= 0.02 * hand.sum()
