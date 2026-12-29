"""Calibrated cameras (MJCF ``sensorsize`` with ``focal``/``focalpixel`` and ``principalpixel``) in the raster camera.

The raster used to draw every camera with one pixel pitch from the vertical field of view, so with two focal
lengths a ``camprojection`` keypoint (which, like MuJoCo, uses both) landed on background: at
``focalpixel="120 60"`` the sensor and MuJoCo put a sphere's centre at column 94 and the raster drew the sphere at
columns 76-81. Now every device draws each camera with its two focal lengths and, as MuJoCo's renderer, its
principal point. Checked here: the reviewer's scene through ``sim.camera(...).render`` on cpu, the simulator and
trainium (launches in the NKI simulator, tests/support/simulated_trainium.py); every pixel of a scene with three
kinds of camera against the independent frustum rays of ``test_raster.exhaustive``; the kernel's tile table; the
queries that read the raster's cameras; MuJoCo's own renderer when an EGL context can be made; the path tracer and
screen_occlusion, which take the same calibration (they used to draw by ``fovy`` alone and refused these cameras).
"""

import json
import subprocess
import sys

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops, render
from neuron_sim.render.core.batch_camera import host as batch_camera
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.core.raster_setup import static as calibration
from neuron_sim.render.wiring.shadow_maps import enclosing_fovy
from tests.render.core.test_raster import OUTPUTS, exhaustive, frustum, loaded
from tests.support import fixtures as testing

DEVICES = ['cpu', pytest.param('simulator', marks=pytest.mark.simulator)]


def reviewed(fx, resolution='128 96', principal='0 0', x=.5):
    """The reviewer's scene: a sphere and a site at the same centre before a camera with ``focalpixel="fx 60"``.

    ``resolution="32 24"`` with ``x=.1`` is the same camera on a quarter of the pixels (the sensor keeps its size),
    the sphere moved in so that it stays in the image; trainium draws that one, to keep its simulator run short.
    """
    return f"""<mujoco><worldbody>
      <camera name="eye" resolution="{resolution}" sensorsize=".032 .024" focalpixel="{fx} 60"
              principalpixel="{principal}"/>
      <geom type="sphere" pos="{x} 0 -2" size=".1"/>
      <site name="point" pos="{x} 0 -2"/>
    </worldbody><sensor><camprojection name="pixel" camera="eye" site="point"/></sensor></mujoco>"""


def mujoco_projection(xml):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data.sensordata.copy()


def sphere_centre(mask):
    """(column, row) of the middle of the sphere's pixels (geom 0), edge-based."""
    rows, cols = np.nonzero(mask == 0)
    return (cols.min() + cols.max() + 1) / 2, (rows.min() + rows.max() + 1) / 2


def projected_and_drawn(device, fx, **scene):
    xml = reviewed(fx, **scene)
    sim = ns.Sim(xml, device=device)
    sim.forward()
    pixel = np.asarray(sim.sensor('pixel')[0], np.float64)
    mask = sim.camera('eye').render(rgb=False, segmentation=True)['segmentation'][0]
    np.testing.assert_allclose(pixel, mujoco_projection(xml), atol=1e-4)
    return pixel, mask


def check_keypoints_on_the_sphere(device, **scene):
    centres, masks = {}, {}
    for fx in (60, 120):
        (u, v), mask = projected_and_drawn(device, fx, **scene)
        masks[fx] = mask
        assert mask[int(v), int(u)] == 0, (fx, u, v)      # before: background at fx=120
        centres[fx] = sphere_centre(mask)
        np.testing.assert_allclose(centres[fx], (u, v), atol=.5)
    # Only fx changed: the sphere moves right by x / 2 * (120 - 60) columns (15 for the reviewer's x = .5) and
    # stays on its row.
    shift = scene.get('x', .5) / 2 * (120 - 60)
    np.testing.assert_allclose(np.subtract(centres[120], centres[60]), (shift, 0), atol=.5)
    return masks


@pytest.mark.parametrize('device', DEVICES)
def test_projected_centre_lands_on_the_sphere(device):
    """The reviewer's case: the camprojection pixel of the sphere's centre is the middle of the drawn sphere for
    ``fx`` 60 and 120, and changing only ``fx`` moves the drawn sphere by the projected amount."""
    check_keypoints_on_the_sphere(device)


@pytest.mark.simulator
def test_projected_centre_lands_on_the_sphere_on_trainium():
    """The same on trainium, whose launches run in the NKI simulator (tests/support/simulated_trainium.py), on
    32 x 24 pixels; the simulator draws the same small scene too, and the two devices give the same images."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        masks = check_keypoints_on_the_sphere('trainium', resolution='32 24', x=.1)
    expected = check_keypoints_on_the_sphere('simulator', resolution='32 24', x=.1)
    for fx in (60, 120):
        np.testing.assert_array_equal(masks[fx], expected[fx])


@pytest.mark.parametrize('device', DEVICES)
def test_principal_point_shifts_the_image_as_mujocos_renderer(device):
    """MuJoCo's renderer moves the image by minus the principal point; its camprojection sensor (and this
    package's) leaves the principal point out, so with an offset the keypoint and the drawing part by it."""
    principal = np.array([10, 5])
    (u, v), mask = projected_and_drawn(device, 120, principal='10 5')
    np.testing.assert_allclose((u, v), (94, 48), atol=1e-4)
    np.testing.assert_allclose(sphere_centre(mask), (u, v) - principal, atol=.5)


def cameras_scene(dtype, nenv=2, resolution='19 9'):
    """A square fovy camera, a calibrated camera with two focal lengths and one with a principal point too."""
    cameras = (f'<camera pos="-.3 .1 2.4" fovy="50" resolution="{resolution}"/>'
               f'<camera pos=".2 -.1 2.6" euler="4 -3 0" resolution="{resolution}" sensorsize=".019 .009" '
               f'focalpixel="7 11"/>'
               f'<camera pos=".1 .2 2.2" euler="-2 5 10" resolution="{resolution}" sensorsize=".019 .009" '
               f'focalpixel="13 8" principalpixel="2.5 -1.75"/>')
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>{cameras}
        <geom type="plane" size="0 0 .2" rgba=".25 .67 .3 1"/>
        <geom type="box" size=".28 .32 .12" pos=".13 .16 1" euler="0 0 20" rgba=".9 .2 .1 1"/>
        <geom type="sphere" size=".25" pos="-.35 -.3 .6" rgba=".2 .3 .9 1"/>
        <geom type="capsule" size=".1 .3" pos=".5 -.4 .4" euler="40 0 0"/>
        </worldbody></mujoco>''')
    _, _, model, data = loaded(source, dtype, nenv)
    return model, data


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_every_pixel_against_the_frustum(dtype):
    """Every image of every camera kind against world rays through MuJoCo's frustum (``test_raster.frustum``)."""
    model, data = cameras_scene(dtype)
    result, _ = batch_camera.run(model, data)
    testing.assert_fields({name: getattr(result, name) for name in OUTPUTS}, exhaustive(model, data), 'raster',
                          dtype=dtype)
    for cam in (1, 2):
        assert np.ptp(result.raster_geomid[:, cam]) > 0


@pytest.mark.simulator
def test_every_pixel_on_the_simulator():
    """The kernel (tile bounds and pixel rays of each calibrated camera) gives the reference images."""
    model, data = cameras_scene(np.float32)
    result, _ = batch_camera.run(model, data, device='sim')
    expected = exhaustive(model, data)
    testing.assert_fields({name: getattr(result, name) for name in OUTPUTS}, expected, 'raster', dtype=np.float32)
    reference = raster.run(model, data)
    testing.assert_fields({name: getattr(result, name) for name in OUTPUTS},
                          {name: getattr(reference, name) for name in OUTPUTS}, 'raster', dtype=np.float32)


@pytest.mark.simulator
def test_tile_table_has_a_pitch_per_axis():
    """The kernel's static tile table carries 1/fx for columns and -1/fy for rows, and its corners are the
    frustum's at the image edges; a fovy camera keeps one pitch for both."""
    from neuron_sim.render.core.raster_setup import kernel as setup

    model, _ = cameras_scene(np.float64)
    table = setup.frame_coordinates(model)
    height, width = model.cam_resolution[0][::-1]
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy[0]) / 2) / height
    np.testing.assert_allclose(table[0, :, 6:], np.broadcast_to((pitch, -pitch), table.shape[1:2] + (2,)), rtol=1e-12)
    tiles = calibration.make_raster_tiles(model)
    for cam in (1, 2):
        left, right, bottom, top = frustum(model, cam)
        np.testing.assert_allclose(table[cam, :, 6:], np.broadcast_to(((right - left) / width, (bottom - top) / height),
                                                                      table.shape[1:2] + (2,)), rtol=1e-6)
        np.testing.assert_allclose(tiles.corners[cam, 0, 0, :2], (left, top), rtol=1e-6)
        np.testing.assert_allclose(tiles.corners[cam, -1, 2, :2], (right, bottom), rtol=1e-6)


def test_pinhole_of_mujoco_cameras():
    """``pinhole`` gives MuJoCo's focal lengths in pixels and the optical centre the renderer uses."""
    model, _ = cameras_scene(np.float64)
    lens = calibration.pinhole(model.cam_fovy, model.cam_resolution, model.cam_intrinsic, model.cam_sensorsize)
    square = 9 / (2 * np.tan(np.deg2rad(50) / 2))
    np.testing.assert_allclose(lens, [[square, square, 9.5, 4.5], [7, 11, 9.5, 4.5], [13, 8, 7, 6.25]], rtol=1e-6)


def depth_scene(fx):
    return f"""<mujoco><worldbody><light pos="0 0 3" dir="0 0 -1"/>
      <camera name="eye" resolution="32 24" sensorsize=".032 .024" focalpixel="{fx} 15" principalpixel="2 -1"/>
      <geom name="ball" type="sphere" pos=".35 .1 -2" size=".25"/>
      <body name="target" pos=".35 .1 -2"><geom type="sphere" size=".01" rgba="0 0 0 0"/></body>
    </worldbody></mujoco>"""


@pytest.mark.parametrize('fx', [15, 30])
def test_queries_read_the_raster_camera(fx):
    """depth_point_view puts every pixel of the published depth on the sphere's surface, and marker_camera_view
    projects the sphere's centre where MuJoCo's renderer draws it (focal lengths fx and 15 pixels, the principal
    point (2, -1) pixels), a pixel the raster drew it in."""
    sim = ns.Sim(depth_scene(fx), options=[render.Options(lighting=True)])
    sim.step()
    points = sim.query('depth_point_view')
    count = int(points.count[0, 0])
    assert count > 10
    distance = np.linalg.norm(points.points[0, 0, :count] - (.35, .1, -2), axis=-1)
    np.testing.assert_allclose(distance, .25, atol=2e-3)
    marker = sim.query('marker_camera_view', bodyid=[1], camid=[0], local_points=np.zeros((1, 3)), near=.1)
    assert marker.valid.all()
    u, v = np.asarray(marker.xy, np.float64).reshape(-1, 2)[0]
    np.testing.assert_allclose((u, v), (16 + fx * .35 / 2 - 2, 12 - 15 * .1 / 2 + 1), atol=1e-4)
    geomid = sim.read('raster_geomid')['raster_geomid'][0, 0]
    assert geomid[int(v), int(u)] == 0
    np.testing.assert_allclose(sphere_centre(geomid), (u, v), atol=.5)


def test_shadow_cascades_enclose_a_calibrated_camera():
    """The cascades of a calibrated camera are fit to the smallest centred frustum that holds its image."""
    model, _ = cameras_scene(np.float64)
    height, width = 9, 19
    fovy = enclosing_fovy(model, width, height)
    assert fovy[0] == model.cam_fovy[0]
    for cam in (1, 2):
        half = np.tan(np.deg2rad(fovy[cam]) / 2)
        left, right, bottom, top = frustum(model, cam)
        assert half >= max(top, -bottom) * (1 - 1e-12)
        assert half * width / height >= max(right, -left) * (1 - 1e-12)
        assert np.isclose(half, max(top, -bottom)) or np.isclose(half * width / height, max(right, -left))


def outline(mask):
    """True at pixels of ``mask`` with a 4-neighbour on the other side of the sphere's edge (geom 0)."""
    sphere = np.pad(mask == 0, 1, mode='edge')
    centre = sphere[1:-1, 1:-1]
    return ((sphere[:-2, 1:-1] != centre) | (sphere[2:, 1:-1] != centre) | (sphere[1:-1, :-2] != centre)
            | (sphere[1:-1, 2:] != centre))


def check_path_tracer_on_the_sphere(device, principal='0 0', **scene):
    """Path trace the reviewer's scene for ``fx`` 60 and 120: the sphere's centre, where MuJoCo's renderer draws it
    (the camprojection pixel moved by minus the principal point), is inside the path-traced sphere and is its
    middle, the path-traced and raster spheres have the same middle, and the two images differ only on the
    raster sphere's outline (the path tracer's first sample is jittered inside the pixel). Returns the
    path-traced segmentation per ``fx``."""
    shift = np.array(principal.split(), float)
    masks = {}
    for fx in (60, 120):
        sim = ns.Sim(reviewed(fx, principal=principal, **scene), device=device)
        sim.forward()
        u, v = np.asarray(sim.sensor('pixel')[0], np.float64) - shift
        raster = sim.camera('eye').render(rgb=False, segmentation=True)['segmentation'][0]
        traced = sim.camera('eye').render(mode='pathtrace', rgb=False, segmentation=True)['segmentation'][0]
        assert traced[int(v), int(u)] == 0, (fx, u, v)      # before: refused (UnsupportedModelError)
        np.testing.assert_allclose(sphere_centre(traced), (u, v), atol=.5)
        np.testing.assert_allclose(sphere_centre(traced), sphere_centre(raster), atol=.5)
        differ = traced != raster
        assert np.count_nonzero(differ) <= np.count_nonzero(outline(raster)) // 2
        assert not np.any(differ & ~outline(raster)), (fx, np.argwhere(differ & ~outline(raster)))
        masks[fx] = traced
    return masks


@pytest.mark.parametrize('principal', ['0 0', '10 5'])
def test_path_tracer_draws_the_calibrated_camera(principal):
    """The path tracer (``mode="pathtrace"``, its rays from ``camera_lens``) draws a calibrated camera where the
    raster does, on the full 128 x 96 image, with and without a principal point."""
    check_path_tracer_on_the_sphere('cpu', principal)


@pytest.mark.simulator
@pytest.mark.parametrize('principal', ['0 0', '3 2'])
def test_path_tracer_draws_the_calibrated_camera_on_the_simulator(principal):
    """The same with the path tracer's kernels, on 32 x 24 pixels."""
    check_path_tracer_on_the_sphere('simulator', principal, resolution='32 24', x=.1)


OCCLUSION = render.Options(lighting=True, terms=[ops.Use('screen_occlusion', radius=.5, bias=.02)])


def occlusion_scene(focal='30 15', principal='4 -3'):
    """A tilted plane with a sphere resting on it before a calibrated camera (fx, fy 30, 15; principal (4, -3))."""
    return f"""<mujoco><worldbody><light pos="0 0 3" dir="0 0 -1"/>
      <camera name="eye" resolution="32 24" sensorsize=".032 .024" focalpixel="{focal}"
              principalpixel="{principal}"/>
      <geom type="plane" pos="0 0 -3" size="0 0 .1" euler="0 40 20"/>
      <geom type="sphere" pos=".3 .2 -2.9" size=".3"/>
    </worldbody></mujoco>"""


def occluded(device, xml=None):
    sim = ns.Sim(occlusion_scene() if xml is None else xml, device=device, options=[OCCLUSION])
    sim.step()
    images = sim.read('raster_depth', 'raster_normal', 'raster_geomid', 'cam_xmat')
    return images, sim.solver('render').read('render_occlusion')['render_occlusion'], sim._model


@pytest.mark.parametrize('device', DEVICES)
def test_screen_occlusion_rebuilds_the_calibrated_view(device):
    """screen_occlusion rebuilds each pixel's view position with the camera's two focal lengths and principal
    point: the tilted plane occludes nothing of itself away from the sphere, the sphere occludes the plane next to
    it. Rebuilt from ``fovy`` alone (what it did before it refused such a camera) the flat plane occluded itself
    far from the sphere. The image is the reference's with the camera's (fx, fy, cx, cy) (exactly on cpu, within
    the kernel's tolerance on the simulator)."""
    from scipy.ndimage import binary_dilation

    images, actual, model = occluded(device)
    geomid = images['raster_geomid'][0, 0]
    plane, near = geomid == 0, binary_dilation(geomid == 1, np.ones((17, 17)))
    assert 0 < np.count_nonzero(geomid == 1) and np.count_nonzero(plane & ~near) > 300
    lens = tuple(calibration.pinhole(model.cam_fovy, model.cam_resolution, model.cam_intrinsic,
                                     model.cam_sensorsize)[0])
    np.testing.assert_allclose(lens, (30, 15, 12, 15), rtol=1e-6)
    arguments = images['raster_depth'], images['raster_normal'], model.cam_fovy, images['cam_xmat']
    expected = ops.reference('screen_occlusion')(*arguments, radius=.5, bias=.02, lens=[lens])
    if device == 'cpu':
        np.testing.assert_array_equal(actual, expected.filtered)
    else:
        np.testing.assert_array_equal(actual == 0, expected.filtered == 0)
        ratio = abs(actual - expected.filtered) / ((1 + abs(expected.filtered)) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1
    raw = expected.raw[0, 0]
    assert not raw[plane & ~near].any() and raw[plane & near].any()
    assert not actual[0, 0][plane & ~near].any() and actual[0, 0][plane & near].any()
    fovy = ops.reference('screen_occlusion')(*arguments, radius=.5, bias=.02).raw[0, 0]
    assert np.count_nonzero(fovy[plane & ~near]) > 100


@pytest.mark.simulator
def test_path_tracer_and_occlusion_on_trainium():
    """On trainium (launches in the NKI simulator, tests/support/simulated_trainium.py) the path tracer and
    screen_occlusion draw the calibrated cameras bit for bit as the simulator."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        traced = check_path_tracer_on_the_sphere('trainium', '3 2', resolution='32 24', x=.1)
        images, occlusion, _ = occluded('trainium')
    expected = check_path_tracer_on_the_sphere('simulator', '3 2', resolution='32 24', x=.1)
    for fx in (60, 120):
        np.testing.assert_array_equal(traced[fx], expected[fx])
    expected_images, expected_occlusion, _ = occluded('simulator')
    for name, values in images.items():
        np.testing.assert_array_equal(values, expected_images[name])
    np.testing.assert_array_equal(occlusion, expected_occlusion)


MUJOCO_RENDER = r"""
import json, os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco, numpy as np
model = mujoco.MjModel.from_xml_string(sys.argv[1])
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, int(model.cam_resolution[0, 1]), int(model.cam_resolution[0, 0]))
renderer.enable_segmentation_rendering()
renderer.update_scene(data, 0)
print(json.dumps(renderer.render()[..., 0].tolist()))
"""


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('focal,principal', [('120 60', '0 0'), ('60 90', '-7 4'), ('90 70', '3.5 -6.25')])
def test_segmentation_as_mujocos_renderer(device, focal, principal):
    """MuJoCo's OpenGL renderer (in a child process, skipped without an EGL context) draws the same geoms in the
    same pixels, up to its tessellated sphere's outline: at most 4 of 3072 pixels differ."""
    xml = f"""<mujoco><worldbody>
      <camera resolution="64 48" sensorsize=".032 .024" focalpixel="{focal}" principalpixel="{principal}"/>
      <geom type="sphere" pos=".3 .2 -2" size=".15"/>
      <geom type="box" pos="-.4 -.25 -2.5" size=".2 .1 .15" euler="10 20 30"/>
    </worldbody></mujoco>"""
    child = subprocess.run([sys.executable, '-c', MUJOCO_RENDER, xml], capture_output=True, text=True, timeout=120)
    if child.returncode:
        pytest.skip(f'no OpenGL context for MuJoCo\'s renderer: {child.stderr.strip().splitlines()[-1:]}')
    expected = np.array(json.loads(child.stdout), np.int32)
    sim = ns.Sim(xml, device=device)
    sim.forward()
    actual = ns.camera.render_all(sim, rgb=False, segmentation=True)[0]['segmentation'][0]
    assert {0, 1} <= set(np.unique(expected)) and {0, 1} <= set(np.unique(actual))
    assert np.count_nonzero(actual != expected) <= 4
