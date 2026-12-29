"""Camera handles: lookup, images, the published frame, 8-bit colours, poses through a mocap body, recording."""

import re
import sys

import mujoco
import numpy as np
import pytest

from neuron_sim import errors, render
from neuron_sim.camera import Camera, look_at, lookup, render_all, to_rgb8, write_png
from neuron_sim.sim import Sim

XML = """<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 .1" rgba=".3 .6 .3 1"/>
    <body name="crate" pos="0 0 .2">
      <freejoint/>
      <geom name="crate" type="box" size=".2 .2 .2" rgba=".9 .2 .1 1"/>
    </body>
    <body name="rig" mocap="true" pos="0 0 2">
      <camera name="eye" fovy="60" resolution="32 24"/>
    </body>
    <camera name="fixed" pos=".3 -.2 1.8" fovy="45" resolution="32 24"/>
  </worldbody>
</mujoco>"""

# The camera sits off the origin of its mocap body and is turned inside it.
OFFSET = """<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="rig" mocap="true" pos="0 0 2" euler="0 15 0">
      <camera name="eye" pos=".1 .2 -.05" euler="10 20 30" fovy="60" resolution="32 24"/>
    </body>
  </worldbody>
</mujoco>"""

NO_CAMERA = """<mujoco><worldbody><geom type="plane" size="1 1 .1"/></worldbody></mujoco>"""

DEVICES = ("cpu", pytest.param("simulator", marks=pytest.mark.simulator))
IMAGES = ("raster_rgb", "raster_depth", "raster_geomid", "raster_normal")
HEIGHT, WIDTH = 24, 32
CENTRE = (slice(None), slice(HEIGHT // 2 - 1, HEIGHT // 2 + 1), slice(WIDTH // 2 - 1, WIDTH // 2 + 1))
LIGHTING_HINT = re.escape("ns.render.Options(lighting=True)")


def _camera_id(xml, name):
    model = mujoco.MjModel.from_xml_string(xml)
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)


def _geom_id(xml, name):
    model = mujoco.MjModel.from_xml_string(xml)
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


def _quat_to_mat(quat):
    """Rotation matrices (..., 3, 3) of unit quaternions (..., 4) in (w, x, y, z) order."""
    w, x, y, z = np.moveaxis(np.asarray(quat, dtype=np.float64), -1, 0)
    return np.stack((
        np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), axis=-1),
        np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), axis=-1),
        np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1),
    ), axis=-2)


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


# ----------------------------------------------------------------------------------------------- lookup


def test_lookup_returns_cached_bound_handles():
    sim = Sim(XML, nenv=2)
    camera = sim.camera("eye")
    assert isinstance(camera, Camera)
    assert camera is sim.camera("eye")
    assert camera is lookup(sim, "eye")
    assert sim.camera("fixed") is not camera
    assert camera.bound and camera.sim is sim
    assert camera.name == "eye"
    assert camera.index == _camera_id(XML, "eye")
    assert sim.camera("fixed").index == _camera_id(XML, "fixed")
    assert camera.resolution == (WIDTH, HEIGHT)
    assert camera.fov == pytest.approx(60.0)
    assert sim.camera("fixed").fov == pytest.approx(45.0)
    assert camera.movable
    assert not sim.camera("fixed").movable
    assert not camera.recording
    assert set(sim.cameras()) == {"eye", "fixed"}
    assert repr(camera) == "Camera('eye', 32x24, fov=60)"


def test_unknown_camera_lists_names():
    sim = Sim(XML)
    with pytest.raises(errors.UnknownNameError) as info:
        sim.camera("eyes")
    message = str(info.value)
    assert message.startswith("unknown camera 'eyes'")
    assert "'eye'" in message and "fixed" in message
    assert isinstance(info.value, KeyError)
    assert ("camera", "eyes") not in sim._handles


def test_camera_name_must_be_a_string():
    sim = Sim(XML)
    with pytest.raises(errors.InvalidTypeError):
        lookup(sim, 0)


def test_model_without_cameras_gives_the_add_camera_hint():
    sim = Sim(NO_CAMERA)
    with pytest.raises(errors.UnknownNameError, match="Scene.add_camera"):
        sim.camera("eye")
    with pytest.raises(errors.CameraError, match="Scene.add_camera"):
        render_all(sim)


def test_unbound_camera():
    camera = Camera("eye", resolution=(64, 48), fov=50)
    assert not camera.bound
    assert camera.resolution == (64, 48)
    assert camera.fov == 50.0
    assert repr(camera) == "Camera('eye', not built)"
    for use in (lambda: camera.render(), lambda: camera.published(), lambda: camera.index, lambda: camera.sim,
                lambda: camera.set_pose((0, 0, 1)), lambda: camera.get_pose(), lambda: camera.start_recording(),
                lambda: camera.movable):
        with pytest.raises(errors.NotBuiltError, match="Scene.build"):
            use()
    with pytest.raises(errors.NotBuiltError):
        _ = Camera("bare").resolution
    with pytest.raises(errors.NotBuiltError):
        _ = Camera("bare").fov
    sim = Sim(XML)
    camera._bind(sim)
    assert camera.bound
    assert camera.resolution == (WIDTH, HEIGHT)
    assert camera.fov == pytest.approx(60.0)
    with pytest.raises(errors.UnknownNameError):
        Camera("missing")._bind(sim)


# ----------------------------------------------------------------------------------------------- render


@pytest.mark.parametrize("device", DEVICES)
def test_render_keys_shapes_and_dtypes(device):
    sim = Sim(XML, nenv=3, device=device)
    sim.forward()
    camera = sim.camera("eye")
    assert set(camera.render()) == {"rgb"}
    images = camera.render(rgb=True, depth=True, segmentation=True, normal=True)
    assert set(images) == {"rgb", "depth", "segmentation", "normal"}
    assert images["rgb"].shape == (3, HEIGHT, WIDTH, 3) and images["rgb"].dtype == np.uint8
    assert images["depth"].shape == (3, HEIGHT, WIDTH) and images["depth"].dtype == np.float32
    assert images["segmentation"].shape == (3, HEIGHT, WIDTH) and images["segmentation"].dtype == np.int32
    assert images["normal"].shape == (3, HEIGHT, WIDTH, 3) and images["normal"].dtype == np.float32
    some = camera.render(rgb=False, depth=True, env_ids=[2, 0])
    assert set(some) == {"depth"}
    assert some["depth"].shape == (2, HEIGHT, WIDTH)
    np.testing.assert_array_equal(some["depth"], images["depth"][[2, 0]])
    assert camera.render(rgb=False) == {}


@pytest.mark.parametrize("device", DEVICES)
def test_render_shows_the_crate_below_the_camera(device):
    sim = Sim(XML, nenv=2, device=device)
    sim.forward()
    images = sim.camera("eye").render(depth=True, segmentation=True, normal=True)
    assert np.all(images["segmentation"][CENTRE] == _geom_id(XML, "crate"))
    np.testing.assert_allclose(images["depth"][CENTRE], 2.0 - 0.4, atol=1e-4)
    np.testing.assert_allclose(images["normal"][CENTRE], np.broadcast_to([0, 0, 1], (2, 2, 2, 3)), atol=1e-5)


@pytest.mark.simulator
def test_render_above_256_pixels_matches_the_cpu_device_in_the_simulator():
    # No side limit on the simulator and trainium: 300 pixels wide (8 high keeps the simulator run short).
    from tests.support import fixtures as testing

    wide = XML.replace('resolution="32 24"', 'resolution="300 8"')
    frames = {}
    for device in ("cpu", "simulator"):
        sim = Sim(wide, nenv=2, device=device)
        sim.forward()
        frames[device] = sim.query("batch_camera")
        images = sim.camera("eye").render(depth=True, segmentation=True, normal=True)
        assert images["rgb"].shape == (2, 8, 300, 3) and images["segmentation"].shape == (2, 8, 300)
    testing.assert_fields(frames["simulator"], {name: frames["cpu"][name] for name in IMAGES}, "raster",
                          dtype=np.float32)
    assert {-1, _geom_id(XML, "floor"), _geom_id(XML, "crate")} <= set(np.unique(frames["cpu"]["raster_geomid"]))


def test_render_matches_the_batch_camera_query():
    sim = Sim(XML, nenv=3)
    sim.forward()
    raster = sim.query("batch_camera")
    for name in ("eye", "fixed"):
        camera = sim.camera(name)
        index = camera.index
        for env_ids in (None, [1, 2]):
            rows = slice(None) if env_ids is None else env_ids
            images = camera.render(rgb=True, depth=True, segmentation=True, normal=True, env_ids=env_ids)
            expected = np.clip(np.rint(raster["raster_rgb"][rows, index] * 255), 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(images["rgb"], expected)
            np.testing.assert_array_equal(images["depth"], raster["raster_depth"][rows, index])
            np.testing.assert_array_equal(images["segmentation"], raster["raster_geomid"][rows, index])
            np.testing.assert_array_equal(images["normal"], raster["raster_normal"][rows, index])


def test_render_all_has_every_camera():
    sim = Sim(XML, nenv=2)
    sim.forward()
    images = render_all(sim, depth=True, env_ids=[1])
    assert set(images) == {"eye", "fixed"}
    for name, rendered in images.items():
        assert set(rendered) == {"rgb", "depth"}
        expected = sim.camera(name).render(depth=True, env_ids=[1])
        np.testing.assert_array_equal(rendered["rgb"], expected["rgb"])
        np.testing.assert_array_equal(rendered["depth"], expected["depth"])


def test_render_checks_env_ids():
    sim = Sim(XML, nenv=2)
    camera = sim.camera("eye")
    with pytest.raises(errors.OutOfRangeError):
        camera.render(env_ids=[2])
    with pytest.raises(errors.InvalidTypeError):
        camera.render(env_ids=[0.5])


# ----------------------------------------------------------------------------------------------- to_rgb8


def test_to_rgb8_clips_scales_and_rounds():
    colours = to_rgb8([-0.5, 0.0, 0.2, 0.5, 1.0, 1.7])
    assert colours.dtype == np.uint8
    np.testing.assert_array_equal(colours, [0, 0, 51, 128, 255, 255])


def test_to_rgb8_rounds_to_the_nearest_level():
    levels = np.array([0.49, 0.51, 100.4, 100.6, 254.49, 254.51]) / 255
    np.testing.assert_array_equal(to_rgb8(levels), [0, 1, 100, 101, 254, 255])


def test_to_rgb8_keeps_the_shape():
    image = np.random.default_rng(0).uniform(-0.2, 1.3, (2, 3, 4, 5, 3)).astype(np.float32)
    colours = to_rgb8(image)
    assert colours.shape == image.shape and colours.dtype == np.uint8
    np.testing.assert_array_equal(colours, np.clip(np.rint(image * 255), 0, 255).astype(np.uint8))
    single = to_rgb8(0.5)
    assert single.shape == () and int(single) == 128


def test_to_rgb8_takes_integers_and_booleans_as_intensities():
    np.testing.assert_array_equal(to_rgb8(np.array([0, 1, 2], dtype=np.uint8)), [0, 255, 255])
    np.testing.assert_array_equal(to_rgb8(np.array([[0], [1]], dtype=np.int64)), [[0], [255]])
    np.testing.assert_array_equal(to_rgb8([False, True]), [0, 255])


def test_to_rgb8_maps_infinities_to_the_ends_and_nan_to_zero():
    np.testing.assert_array_equal(to_rgb8(np.array([np.inf, -np.inf, np.nan], dtype=np.float32)), [255, 0, 0])


def test_to_rgb8_rejects_values_that_are_not_real_numbers():
    with pytest.raises(errors.InvalidTypeError, match="real numbers"):
        to_rgb8(np.array([1 + 2j]))
    with pytest.raises(errors.InvalidTypeError):
        to_rgb8(["red"])


def test_render_rgb_is_to_rgb8_of_the_raster():
    sim = Sim(XML, nenv=2)
    sim.forward()
    camera = sim.camera("fixed")
    raster = sim.query("batch_camera")["raster_rgb"][:, camera.index]
    np.testing.assert_array_equal(camera.render()["rgb"], to_rgb8(raster))


# ----------------------------------------------------------------------------------------------- published


def _lit(nenv=3, device="cpu"):
    """A Sim of XML that publishes a lit frame of every camera at every step."""
    return Sim(XML, nenv=nenv, device=device, options=[render.Options(lighting=True)])


@pytest.mark.parametrize("device", DEVICES)
def test_published_keys_shapes_and_dtypes(device):
    sim = _lit(device=device)
    sim.step()
    camera = sim.camera("eye")
    assert set(camera.published()) == {"rgb"}
    images = camera.published(rgb=True, depth=True, segmentation=True, normal=True)
    assert set(images) == {"rgb", "depth", "segmentation", "normal"}
    assert images["rgb"].shape == (3, HEIGHT, WIDTH, 3) and images["rgb"].dtype == np.uint8
    assert images["depth"].shape == (3, HEIGHT, WIDTH) and images["depth"].dtype == np.float32
    assert images["segmentation"].shape == (3, HEIGHT, WIDTH) and images["segmentation"].dtype == np.int32
    assert images["normal"].shape == (3, HEIGHT, WIDTH, 3) and images["normal"].dtype == np.float32
    assert camera.published(rgb=False) == {}


@pytest.mark.parametrize("name", ["eye", "fixed"])
def test_published_is_the_cameras_part_of_the_published_fields(name):
    sim = _lit()
    sim.step()
    camera = sim.camera(name)
    index = camera.index
    images = camera.published(rgb=True, depth=True, segmentation=True, normal=True)
    raster = sim.read(*IMAGES)
    np.testing.assert_array_equal(images["rgb"], to_rgb8(raster["raster_rgb"][:, index]))
    np.testing.assert_array_equal(images["depth"], raster["raster_depth"][:, index])
    np.testing.assert_array_equal(images["segmentation"], raster["raster_geomid"][:, index])
    np.testing.assert_array_equal(images["normal"], raster["raster_normal"][:, index])
    np.testing.assert_array_equal(sim.read(*IMAGES)["raster_rgb"], raster["raster_rgb"])   # nothing written


def test_published_selects_environments():
    sim = _lit(nenv=3)
    sim.step()
    camera = sim.camera("fixed")
    every = camera.published(depth=True, segmentation=True)
    some = camera.published(depth=True, segmentation=True, env_ids=[2, 0])
    assert set(some) == {"rgb", "depth", "segmentation"}
    assert some["rgb"].shape == (2, HEIGHT, WIDTH, 3)
    for key, value in every.items():
        np.testing.assert_array_equal(some[key], value[[2, 0]])
    rows = sim.read("raster_rgb", env_ids=[1])["raster_rgb"][:, camera.index]
    np.testing.assert_array_equal(camera.published(env_ids=[1])["rgb"], to_rgb8(rows))


def test_published_checks_env_ids():
    sim = _lit(nenv=2)
    sim.step()
    camera = sim.camera("eye")
    with pytest.raises(errors.OutOfRangeError):
        camera.published(env_ids=[2])
    with pytest.raises(errors.InvalidTypeError):
        camera.published(env_ids=[0.5])
    with pytest.raises(errors.OutOfRangeError):
        camera.published(rgb=False, env_ids=[2])


def test_published_shows_the_poses_at_the_start_of_the_last_step():
    sim = _lit(nenv=2)
    sim.step()
    camera = sim.camera("eye")
    images = camera.published(depth=True, segmentation=True)
    assert np.all(images["segmentation"][CENTRE] == _geom_id(XML, "crate"))
    np.testing.assert_allclose(images["depth"][CENTRE], 2.0 - 0.4, atol=1e-4)
    camera.set_pose((0, 0, 5), (0, 0, 0))
    sim.forward()
    np.testing.assert_array_equal(camera.published(depth=True)["depth"], images["depth"])   # only a step publishes
    sim.step()
    moved = camera.published(depth=True, segmentation=True)
    np.testing.assert_allclose(moved["depth"][CENTRE], 5.0 - 0.4, atol=1e-4)
    assert np.all(moved["segmentation"][CENTRE] == _geom_id(XML, "crate"))


def test_published_adds_no_frame_to_a_recording(tmp_path):
    sim = _lit(nenv=1)
    sim.step()
    camera = sim.camera("eye")
    camera.start_recording()
    camera.published()
    with pytest.raises(errors.CameraError, match="no frames"):
        camera.stop_recording(tmp_path / "frames")


@pytest.mark.parametrize("options", [(), (render.Options(poses=True),)], ids=["no-render", "poses-only"])
def test_published_needs_a_render_option_that_publishes_a_frame(options):
    sim = Sim(XML, nenv=2, options=options)
    sim.step()
    camera = sim.camera("eye")
    for use in (lambda: camera.published(), lambda: camera.published(rgb=False, depth=True),
                lambda: camera.published(rgb=False)):
        with pytest.raises(errors.CameraError, match=LIGHTING_HINT):
            use()


def test_published_on_an_unbound_camera():
    with pytest.raises(errors.NotBuiltError, match="Scene.build"):
        Camera("eye", resolution=(WIDTH, HEIGHT)).published(depth=True)


# ----------------------------------------------------------------------------------------------- look_at


def test_look_at_identity():
    np.testing.assert_allclose(look_at((0, 0, 1), (0, 0, 0), (0, 1, 0)), [1, 0, 0, 0], atol=1e-12)


def test_look_at_points_the_minus_z_axis_at_the_target():
    rng = np.random.default_rng(0)
    pos = rng.uniform(-2, 2, (5, 3))
    lookat = rng.uniform(-2, 2, (5, 3))
    quat = look_at(pos, lookat)
    assert quat.shape == (5, 4)
    np.testing.assert_allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-12)
    assert np.all(quat[:, 0] >= 0)
    mat = _quat_to_mat(quat)
    np.testing.assert_allclose(-mat[..., 2], _unit(lookat - pos), atol=1e-9)
    np.testing.assert_allclose(mat[..., 2, 0], 0, atol=1e-9)        # image x axis stays horizontal
    assert np.all(mat[..., 2, 1] >= -1e-9)                           # image up points up
    for row in range(5):
        np.testing.assert_allclose(look_at(pos[row], lookat[row]), quat[row], atol=1e-12)


def test_look_at_broadcasts_leading_axes():
    pos = np.random.default_rng(1).uniform(1, 2, (2, 4, 3))
    quat = look_at(pos, (0, 0, 0), (0, 0, 1))
    assert quat.shape == (2, 4, 4)
    np.testing.assert_allclose(quat[1, 2], look_at(pos[1, 2], (0, 0, 0)), atol=1e-12)


@pytest.mark.parametrize("up", [(0, 0, 1), (0, 0, -3), (0, 0, 0)])
def test_look_at_degenerate_up_still_gives_a_rotation(up):
    quat = look_at((0, 0, 2), (0, 0, 0), up)
    np.testing.assert_allclose(np.linalg.norm(quat), 1, atol=1e-12)
    mat = _quat_to_mat(quat)
    np.testing.assert_allclose(mat @ mat.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(-mat[:, 2], (0, 0, -1), atol=1e-12)


def test_look_at_rejects_bad_input():
    with pytest.raises(errors.CameraError):
        look_at((1, 2, 3), (1, 2, 3))
    with pytest.raises(ValueError):
        look_at([(0, 0, 1), (1, 1, 1)], [(0, 0, 0), (1, 1, 1)])
    with pytest.raises(errors.ShapeError):
        look_at((0, 0, 1), (0, 0))
    with pytest.raises(errors.ShapeError):
        look_at(np.ones((2, 3)), np.zeros((3, 3)))


# ----------------------------------------------------------------------------------------------- set_pose


@pytest.mark.parametrize("xml", [XML, OFFSET], ids=["origin", "offset"])
def test_set_pose_places_the_camera(xml):
    sim = Sim(xml, nenv=2)
    camera = sim.camera("eye")
    pos, lookat = np.array([1.0, -1.0, 1.5]), np.array([0.0, 0.0, 0.2])
    camera.set_pose(pos, lookat)
    sim.forward()
    state = sim.read("cam_xpos", "cam_xmat")
    np.testing.assert_allclose(state["cam_xpos"][:, camera.index], np.broadcast_to(pos, (2, 3)), atol=1e-5)
    direction = -state["cam_xmat"][:, camera.index][:, :, 2]
    assert np.all(direction @ _unit(lookat - pos) > 0.9999)
    got_pos, got_quat = camera.get_pose()
    np.testing.assert_allclose(got_pos, state["cam_xpos"][:, camera.index], atol=1e-6)
    np.testing.assert_allclose(np.abs(got_quat @ look_at(pos, lookat)), 1, atol=1e-5)


def test_set_pose_per_environment_and_with_quat():
    sim = Sim(OFFSET, nenv=3)
    camera = sim.camera("eye")
    sim.forward()
    before, _ = camera.get_pose()
    pos = np.array([[0.5, 0.5, 1.0], [-0.5, 0.2, 1.2]])
    quat = look_at(pos, (0, 0, 0))
    camera.set_pose(pos, quat=quat, env_ids=[2, 0])
    sim.forward()
    got_pos, got_quat = camera.get_pose(env_ids=[2, 0])
    np.testing.assert_allclose(got_pos, pos, atol=1e-5)
    np.testing.assert_allclose(np.abs(np.sum(got_quat * quat, axis=-1)), 1, atol=1e-5)
    np.testing.assert_allclose(camera.get_pose(env_ids=[1])[0], before[[1]], atol=1e-6)


def test_set_pose_keeps_what_is_not_given():
    sim = Sim(OFFSET, nenv=1)
    camera = sim.camera("eye")
    camera.set_pose((0.3, 0.1, 1.4), (0, 0, 0))
    sim.forward()
    _, quat = camera.get_pose()
    camera.set_pose(pos=(0.6, -0.2, 1.1))                          # orientation kept
    sim.forward()
    pos2, quat2 = camera.get_pose()
    np.testing.assert_allclose(pos2[0], (0.6, -0.2, 1.1), atol=1e-5)
    np.testing.assert_allclose(np.abs(quat2 @ quat[0]), 1, atol=1e-5)
    camera.set_pose(lookat=(1, 1, 0))                               # position kept
    sim.forward()
    pos3, quat3 = camera.get_pose()
    np.testing.assert_allclose(pos3[0], (0.6, -0.2, 1.1), atol=1e-5)
    np.testing.assert_allclose(np.abs(quat3[0] @ look_at((0.6, -0.2, 1.1), (1, 1, 0))), 1, atol=1e-5)


def test_set_pose_errors():
    sim = Sim(XML, nenv=2)
    with pytest.raises(errors.CameraError, match="mocap"):
        sim.camera("fixed").set_pose((0, 0, 1), (0, 0, 0))
    camera = sim.camera("eye")
    with pytest.raises(errors.CameraError):
        camera.set_pose((0, 0, 1), (0, 0, 0), quat=(1, 0, 0, 0))
    with pytest.raises(errors.CameraError):
        camera.set_pose()
    with pytest.raises(errors.CameraError):
        camera.set_pose((0, 0, 1), quat=(0, 0, 0, 0))
    with pytest.raises(errors.CameraError):
        camera.set_pose((0, 0, 0.2), (0, 0, 0.2))
    with pytest.raises(errors.ShapeError):
        camera.set_pose(np.zeros((3, 3)), (0, 0, 0))


@pytest.mark.parametrize("device", DEVICES)
def test_render_refresh_shows_a_new_pose(device):
    sim = Sim(XML, nenv=2, device=device)
    camera = sim.camera("eye")
    camera.set_pose((0, 0, 5), (0, 0, 0))
    images = camera.render(depth=True, segmentation=True, refresh=True)
    np.testing.assert_allclose(sim.read("cam_xpos")["cam_xpos"][:, camera.index],
                               np.broadcast_to([0, 0, 5], (2, 3)), atol=1e-5)
    np.testing.assert_allclose(images["depth"][CENTRE], 5.0 - 0.4, atol=1e-4)
    assert np.all(images["segmentation"][CENTRE] == _geom_id(XML, "crate"))


# ----------------------------------------------------------------------------------------------- recording


def test_recording_falls_back_to_png_frames(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "imageio", None)
    sim = Sim(XML, nenv=2)
    sim.forward()
    camera = sim.camera("eye")
    camera.start_recording(env=1)
    assert camera.recording
    for _ in range(3):
        camera.render(rgb=False, depth=True, env_ids=[0])
    with pytest.warns(UserWarning, match="imageio"):
        written = camera.stop_recording(tmp_path / "clip.mp4")
    assert not camera.recording
    assert written == tmp_path / "clip_frames"
    assert sorted(path.name for path in written.iterdir()) == [f"frame_{k:05d}.png" for k in range(3)]
    write_png(tmp_path / "expected.png", camera.render()["rgb"][1])
    assert (written / "frame_00000.png").read_bytes() == (tmp_path / "expected.png").read_bytes()


def test_render_all_records_too(tmp_path):
    sim = Sim(XML, nenv=1)
    sim.forward()
    camera = sim.camera("eye")
    camera.start_recording()
    render_all(sim)
    camera.render()
    written = camera.stop_recording(tmp_path / "frames")
    assert written == tmp_path / "frames"
    assert len(list(written.glob("*.png"))) == 2


def test_recording_errors(tmp_path):
    sim = Sim(XML, nenv=2)
    camera = sim.camera("eye")
    with pytest.raises(errors.CameraError, match="start_recording"):
        camera.stop_recording(tmp_path / "frames")
    with pytest.raises(errors.OutOfRangeError):
        camera.start_recording(env=2)
    assert not camera.recording
    camera.start_recording()
    with pytest.raises(errors.CameraError, match="already recording"):
        camera.start_recording()
    with pytest.raises(errors.CameraError, match="no frames"):
        camera.stop_recording(tmp_path / "frames")
    assert not camera.recording


def test_failed_export_keeps_the_recording(tmp_path):
    """A wrong ``fps`` used to drop the captured frames, so the corrected retry raised "not recording". Now the
    camera keeps them and stays recording until a writer has written all of them."""
    sim = Sim(XML, nenv=1)
    sim.forward()
    camera = sim.camera("eye")
    camera.start_recording()
    captured = camera.render()["rgb"][0]
    with pytest.raises(errors.InvalidArgumentError, match="fps"):
        camera.stop_recording(tmp_path / "frames", fps=0)
    assert camera.recording
    assert not (tmp_path / "frames").exists()
    written = camera.stop_recording(tmp_path / "frames", fps=30)
    assert not camera.recording
    assert [path.name for path in written.iterdir()] == ["frame_00000.png"]
    write_png(tmp_path / "expected.png", captured)
    assert (written / "frame_00000.png").read_bytes() == (tmp_path / "expected.png").read_bytes()


def test_export_into_a_used_folder_keeps_the_recording_and_the_old_frames(tmp_path):
    """A second, shorter recording into the folder of the first is refused with the folder in the message; the
    first recording's files are untouched and the second can still go to a new folder."""
    sim = Sim(XML, nenv=1)
    sim.forward()
    camera = sim.camera("eye")
    camera.start_recording()
    for _ in range(3):
        camera.render()
    first = camera.stop_recording(tmp_path / "frames")
    before = {path.name: path.read_bytes() for path in first.iterdir()}
    camera.set_pose((.3, 0., 2.))
    camera.start_recording()
    camera.render(refresh=True)
    with pytest.raises(errors.CameraError, match=re.escape(str(tmp_path / "frames"))):
        camera.stop_recording(tmp_path / "frames")
    assert {path.name: path.read_bytes() for path in first.iterdir()} == before
    assert camera.recording
    second = camera.stop_recording(tmp_path / "second")
    assert [path.name for path in second.iterdir()] == ["frame_00000.png"]
    assert (second / "frame_00000.png").read_bytes() != before["frame_00000.png"]
