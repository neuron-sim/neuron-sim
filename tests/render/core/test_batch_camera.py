"""Independent per-camera world-ray checks on asymmetric frames.

Then loaded height samples checked independently of the render table, and a count of the actual NKI calls,
including the last partially occupied frame pack.
"""

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.render.core.batch_camera import host as batch_camera
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.runtime import loader
from neuron_sim.runtime.flags import counter_index
from neuron_sim.runtime.layout_render import pixel_dir
from tests.render.core.test_raster import OUTPUTS, c_pixel, exhaustive, loaded
from tests.render.core.test_raster import scene as host_scene
from tests.support import fixtures as testing


def scene(dtype, nenv, terrain=True, swap=False, resolution='11 6'):
    cameras = [f'<camera pos="{pos}" fovy="{fov}" resolution="{resolution}"/>'
               for pos, fov in [('-.49 .07 2.4', 43), ('.56 -.13 2.75', 58)]]
    asset = '<hfield name="hill" nrow="2" ncol="3" size="1.7 1.3 .6 .2"/>' if terrain else ''
    ground = 'type="hfield" hfield="hill"' if terrain else 'type="plane" size="0 0 .2"'
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>{asset}</asset><worldbody>
        {''.join(reversed(cameras) if swap else cameras)}
        <geom {ground} rgba=".25 .67 .3 1" pos=".04 -.06 .08" euler="0 0 7"/>
        <geom type="box" size=".28 .32 .12" pos=".13 .16 1" rgba=".9 .2 .1 1"/>
        </worldbody></mujoco>''')
    if terrain:
        source.hfield_data[:] = [.1, .35, 1, 0, .2, .82]
    _, _, model, data = loaded(source, dtype, nenv)
    eyes = data.cam_xpos.copy()
    eyes[:, :, 2] += np.arange(nenv)[:, None] * .003
    positions = data.geom_xpos.copy()
    positions[:, 1, 0] += .08 * (np.arange(nenv) % 5)
    return model, data.replace(cam_xpos=eyes, geom_xpos=positions)


def check(result, reference):
    testing.assert_fields({name: getattr(result, name) for name in OUTPUTS}, reference,
                          'raster', dtype=result.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('terrain', [True, False])
@pytest.mark.parametrize('nenv', [1, 3])
def test_frames(dtype, terrain, nenv):
    model, data = scene(dtype, nenv, terrain, resolution='19 9')
    result, _ = batch_camera.run(model, data)
    check(result, exhaustive(model, data))
    assert set(np.unique(result.raster_geomid)) == ({-1, 0, 1} if terrain else {0, 1})
    assert np.all(data.raster_depth == -1)


def test_camera_order():
    first, second = [batch_camera.run(*scene(np.float64, 3, swap=swap))[0] for swap in (False, True)]
    for name in OUTPUTS:
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name)[:, ::-1])
    assert not np.array_equal(first.raster_depth, second.raster_depth)


@pytest.mark.parametrize('axis', [0, 1])
def test_misrouting_detected(axis):
    model, data = scene(np.float64, 3)
    result, _ = batch_camera.run(model, data)
    with pytest.raises(AssertionError):
        check(result.replace(raster_depth=np.flip(result.raster_depth, axis)), exhaustive(model, data))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('scale', [.4, .8])
def test_transformed_adjacent_slopes(dtype, scale):
    source = loader.compile_source(f'''<mujoco><asset>
        <hfield name="unused" nrow="2" ncol="2" size="1 1 1 .1"/>
        <hfield name="terrain" nrow="2" ncol="3" size="2 1.5 {scale} .3"/>
        </asset><worldbody><camera pos=".15 .03 2.5" resolution="9 5"/>
        <geom type="hfield" hfield="terrain" pos=".12 -.12 .2" euler="3 0 11" rgba=".7 .3 .5 1"/>
        </worldbody></mujoco>''')
    source.hfield_data[4:] = [.1, .25, .9, .05, .12, 1.]
    _, states, model, data = loaded(source, dtype, 1)
    result, _ = batch_camera.run(model, data)
    exported = loader.get_data(model, result)
    for name in OUTPUTS:
        np.testing.assert_array_equal(exported[name], getattr(result, name))
    assert np.ptp(result.raster_depth[0, 0, 2]) > .15
    for row, col in np.ndindex(5, 9):
        geom, depth, normal = c_pixel(source, states[0], row, col)
        assert geom == result.raster_geomid[0, 0, row, col]
        rgb = source.geom_rgba[0, :3].astype(float) * (.3 + .7 * max(0, normal[2])) if geom >= 0 else np.zeros(3)
        expected = dict(raster_depth=depth, raster_normal=normal, raster_rgb=rgb)
        testing.assert_fields({name: getattr(result, name)[0, 0, row, col] for name in expected},
                              expected, 'raster', dtype=dtype)


def test_invisible_terrain():
    source = mujoco.MjModel.from_xml_string('''<mujoco><asset>
        <hfield name="hill" nrow="2" ncol="2" size="1 1 1 .1"/></asset><worldbody>
        <camera pos="0 0 3"/><geom type="hfield" hfield="hill" rgba="1 1 1 0"/>
        </worldbody></mujoco>''')
    _, _, model, data = loaded(source, np.float64, 1)
    assert make_render_mesh(model).ntri == 0
    assert batch_camera.run(model, data)[0].raster_geomid.item() == -1


@pytest.mark.simulator
def test_no_camera():
    _, _, model, data = host_scene('<geom size="1"/>', np.float32)
    result, info = batch_camera.run(model, data, device='sim')
    assert result is data and not info['steps']


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_empty_batch(device):
    _, _, model, _ = host_scene('<camera/><camera/><geom type="box" size="1 1 1"/>', np.float32)
    data = loader.make_data(model, 0, np.float32)
    result, info = batch_camera.run(model, data, device=device)
    assert result is data and result.raster_depth.shape == (0, 2, 1, 1)
    if device == 'sim':
        assert not info['steps']


def test_quadruped_disjoint_views():
    source = testing.model('quadruped')
    source.cam_resolution[:] = [7, 5]
    source.cam_fovy[:] = [32, 45]
    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    state.cam_xmat[:] = np.eye(3).reshape(9)
    state.cam_xpos[:] = [[-8.1, 3.2, .8], [9.2, -4.3, 1.1]]
    model = loader.put_model(source)
    data = loader.put_data(source, [state], model)
    result, _ = batch_camera.run(model, data)
    assert np.all(np.ptp(result.raster_depth, axis=(-2, -1)) > .01)
    for cam in range(model.ncam):
        rays = pixel_dir(model, cam)
        for row, col in np.ndindex(5, 7):
            geom = np.full(1, -1, dtype=np.int32)
            normal = np.zeros(3)
            ray = rays[row, col]
            distance = mujoco.mj_ray(source, state, state.cam_xpos[cam], ray, None, True, -1, geom, normal)
            assert geom[0] == result.raster_geomid[0, cam, row, col] == 0
            expected = dict(raster_depth=-distance * ray[2], raster_normal=normal)
            testing.assert_fields({name: getattr(result, name)[0, cam, row, col] for name in expected},
                                  expected, 'raster')


@pytest.mark.simulator
@pytest.mark.parametrize('resolution,terrain', [('300 8', False), ('8 300', True)])
def test_sides_above_256_in_the_simulator(resolution, terrain):
    # The kernel has no side limit: it draws 8 x 16 pixel tiles in windows of a device loop, so a side above
    # 256 only adds tiles. Thin images keep the simulator run short; the chip run draws (320, 240).
    from neuron_sim.render.core.raster import kernel

    model, data = scene(np.float32, 1, terrain, resolution=resolution)
    leaf = kernel.build(model)
    assert len(leaf.tiles.indices) > leaf.window_tiles
    result, _ = batch_camera.run(model, data, device='sim')
    check(result, exhaustive(model, data))
    reference = raster.run(model, data)
    check(result, {name: getattr(reference, name) for name in OUTPUTS})
    assert max(np.ptp(result.raster_depth[0, camera]) for camera in range(model.ncam)) > .5


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,terrain', [(1, False), (3, True), (129, False)])
def test_launch(level, nenv, terrain, tmp_path):
    from neuron_sim.render.core.batch_camera import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.render.core.test_raster_setup import execute

    model, data = scene(np.float32, nenv, terrain, swap=terrain, resolution='17 9' if nenv == 1 else '11 6')
    counts = data.overflow_count.copy()
    counts[:, counter_index('raster_overflow')] = np.arange(nenv) + 23
    data = data.replace(flags=np.arange(nenv, dtype=np.int32), overflow_count=counts)
    expected = exhaustive(model, data)
    reference = raster.run(model, data)
    launches = []

    def launch(leaf, *args):
        launches.append(leaf.segment)
        if level == 'trn2':
            with leaf.compilation(tmp_path):
                outputs = execute(leaf, args, True, tmp_path)
            return outputs
        return execute(leaf, args, False, tmp_path)

    with patch.object(raster, 'run', side_effect=AssertionError), \
            patch.object(raster, '_render', side_effect=AssertionError), \
            patch.object(_conv.Kernel, 'simulate_batch', launch):
        result, info = batch_camera.run(model, data, device='sim')
    assert launches == [kernel.BINDING.segment]
    assert info['segment'] == kernel.BINDING.segment and info['kernel_module'] == ops.label('batch_camera', 'kernel')
    assert len(info['steps']) == 1
    check(result, expected)
    check(result, {name: getattr(reference, name) for name in expected})
    np.testing.assert_array_equal(result.flags, reference.flags)
    np.testing.assert_array_equal(result.overflow_count, reference.overflow_count)
