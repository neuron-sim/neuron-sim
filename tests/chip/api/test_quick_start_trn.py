"""The quick start (docs/quickstart.md) on a NeuronCore, as the page types it.

The hand hangs 0.15 m above the ground plane (``pos=(0, 0, 0.15)``, ``world=False``). The arm file's
``max_contact_points`` numeric (15), taken over by the scene, caps the contact slots on every device: 497
candidates, 15 slots, 108 constraint rows. Each checked step, started where the ball has landed in the hand,
matches mj_step from the same state within the reference "step" tolerances; the page's 100 steps of 16
environments stay finite with no flag set; and the page's (320, 240) camera draws on the chip the images the
reference batch camera draws from the same poses. The same checks run on the simulator in
tests/api/test_scene_robot.py and, with thin images, tests/api/test_camera.py and
tests/render/core/test_batch_camera.py.
"""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.render.core.batch_camera import host as batch_camera
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.api.test_scene_robot import quick_start_hand, settle, step_against_mujoco
from tests.support import fixtures as testing
from tests.support import raster_ambiguity

pytestmark = pytest.mark.chip

IMAGES = ("raster_rgb", "raster_depth", "raster_geomid", "raster_normal")


def page_scene(device):
    scene = ns.Scene()
    scene.add_plane()
    arm = scene.add_robot(ns.asset("arm"), name="arm", pos=(0.0, 0.0, 0.15), world=False, kp=50.0, kv=5.0)
    camera = scene.add_camera("front", pos=(2.0, 0.0, 1.0), lookat=(0.3, 0.0, 0.2), resolution=(320, 240))
    return arm, camera, scene.build(nenv=16, device=device)


def test_the_quick_start_hand_matches_mujoco_on_trainium():
    arm, sim = quick_start_hand(device="trainium")
    assert sim.mjmodel.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    contacts = make_contact_layout(sim._model)
    assert (contacts.ncand, contacts.ncon_max) == (497, 15)
    assert make_constraint_layout(sim._model).nefc_max == 108
    targets = np.array([[0.3], [0.1]])
    assert min(settle(sim, arm, targets, 45)) > 0
    largest = step_against_mujoco(sim, arm, targets, 5)
    assert np.isfinite(sim.read("qpos")["qpos"]).all() and largest < 50.0
    assert not sim.flags()["flags"].any()


def test_the_quick_start_runs_on_trainium_with_its_camera():
    arm, camera, sim = page_scene("trainium")
    for _ in range(100):
        arm.control_dofs_position(0.3)
        sim.step()
    qpos = arm.get_qpos()
    assert qpos.shape == (16, arm.n_qpos) and np.isfinite(qpos).all()
    assert not sim.flags()["flags"].any()
    sim.forward()
    rgb = camera.render()["rgb"]
    assert rgb.shape == (16, 240, 320, 3) and rgb.dtype == np.uint8
    chip = sim.query("batch_camera")
    # The runtime stops one launch at 30 s (NRT_TIMEOUT): the frame was one 142 s launch before the batch camera
    # drew only the Sim's rows and looked normals up by one-hot products (5.4 s, r2 chip day 2026-12-29), and is
    # now split into launches of an estimated 10 s at most.
    _, record = batch_camera.run(sim._model, sim._data, device='trn')
    assert {launch['kernel'] for launch in record['launches']} == {'batch_camera'}
    assert max(launch['seconds'] for launch in record['launches']) < 15.0

    # The reference batch camera draws the same poses: the camera kernel has no side limit (it was 256 pixels).
    poses = sim.read("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "light_xdir", "flags", "overflow_count")
    data = loader.make_data(sim._model, sim.nenv, np.float32).replace(**poses)
    expected, _ = batch_camera.run(sim._model, data)
    testing.assert_fields(chip, {name: getattr(expected, name) for name in IMAGES}, "raster", dtype=np.float32)
    assert len(np.unique(expected.raster_geomid)) > 3


def test_a_full_batch_of_the_quick_start_camera_fits_the_runtime_limit():
    """128 environments (one full batch) of the page's camera: one launch of the whole batch took more than the
    runtime's 30 s (NRT_TIMEOUT). Every launch stays inside it and every pack draws the reference's image.

    With the arm's poses spread over the batch, two touching finger capsules came within float32 rounding of
    each other at 3 pixels, and the chip showed the other one (r2 camsplit1: rgb 1.03e-4 against the 3.39e-5
    bound; camsplitdiag2: the same with one launch per batch and with the old kernel). Those pixels are found
    by the derived bound of tests/support/raster_ambiguity.py: there the chip must show one of the geoms the
    bound allows; every other pixel is compared within the raster tolerance as before."""
    scene = ns.Scene()
    scene.add_plane()
    arm = scene.add_robot(ns.asset("arm"), name="arm", pos=(0.0, 0.0, 0.15), world=False, kp=50.0, kv=5.0)
    camera = scene.add_camera("front", pos=(2.0, 0.0, 1.0), lookat=(0.3, 0.0, 0.2), resolution=(320, 240))
    sim = scene.build(nenv=128, device="trainium")
    targets = np.linspace(-0.6, 0.6, sim.nenv, dtype=np.float32)[:, None].repeat(len(arm.actuators), 1)
    for _ in range(20):
        arm.control_dofs_position(targets)
        sim.step()
    sim.forward()
    rgb = camera.render()["rgb"]
    assert rgb.shape == (128, 240, 320, 3) and rgb.dtype == np.uint8
    chip = sim.query("batch_camera")
    _, record = batch_camera.run(sim._model, sim._data, device='trn')
    seconds = [launch['seconds'] for launch in record['launches'] if launch['kernel'] == 'batch_camera']
    assert len(seconds) > 1 and max(seconds) < 15.0

    # One environment of every pack of 8 (each launch draws whole packs), against the reference.
    rows = np.arange(0, 128, 8) + np.arange(16) % 8
    poses = sim.read("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "light_xdir", "flags", "overflow_count")
    data = loader.make_data(sim._model, len(rows), np.float32).replace(
        **{name: value[rows] for name, value in poses.items()})
    expected, _ = batch_camera.run(sim._model, data)
    ambiguous, allowed = raster_ambiguity.ambiguous(sim._model, data, expected)
    reference = {name: np.asarray(getattr(expected, name)) for name in IMAGES}
    drawn = {name: np.array(chip[name])[rows].reshape(reference[name].shape) for name in IMAGES}
    shown = drawn["raster_geomid"].reshape(ambiguous.shape)
    shown = np.where(shown >= 0, shown, sim._model.ngeom)
    assert np.take_along_axis(allowed, shown[..., None], -1)[..., 0].all()
    assert ambiguous.sum() < 1e-4 * ambiguous.size
    # An ambiguous pixel may show any allowed geom (checked above); the others keep the raster tolerance.
    for name in IMAGES:
        tail = (3,) if name in ("raster_rgb", "raster_normal") else ()
        drawn[name].reshape(*ambiguous.shape, *tail)[ambiguous] = \
            reference[name].reshape(*ambiguous.shape, *tail)[ambiguous]
    testing.assert_fields(drawn, reference, "raster", dtype=np.float32)
    assert len({rgb[row].tobytes() for row in rows}) > 8
