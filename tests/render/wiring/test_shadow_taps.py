"""Shadow maps of any size on the device (2026-12-28: the map kernels kept a whole map per partition, and a map of the
default shadow_size, 262,144 bytes, does not fit one partition of 212,984 bytes).

``render.wiring.shadow_taps`` renders the maps with shadow_depth_pass's band form (rows of one light's map per
partition) and reads them with the lookups' taps form (no map on chip: the texels a pixel samples are fetched by
address between launches). Checked here, on the simulator:

- the taps form of every lookup kernel gives the map form's outputs bit for bit, on the same inputs, at a map size
  the map form holds; the band form gives the map form's depth maps bit for bit, with uneven bands, with the
  triangles split into chunks and with each band given only the triangles that can cover it;
- at the default shadow_size the band maps match shadow_depth_pass's reference as its kernel test asks (coverage
  equal, depth within 16 float32 eps relative to 1 + |reference|);
- the bytes per partition of the taps form do not depend on shadow_size, up to 2048.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import shadow_maps, shadow_taps
from neuron_sim.sim import Sim
from tests.render.wiring.test_shadow_depth_pass import LAMP, SCENE, SPOT, SUN, frame

pytestmark = pytest.mark.simulator

BIAS = .002
SMALL = 24
LOOKUPS = ('shadow_filter', 'shadow_receiver', 'soft_shadow', 'point_shadow', 'cascade_shadow', 'spotlight_shading',
           'projector_light')


def _scene(size=SMALL):
    """A cpu Sim of the depth-pass scene after one step, its ray frame, model, triangles and map points."""
    sim = Sim(SCENE, nenv=2)
    sim.write(qvel=np.linspace(.2, .6, 2, dtype=np.float32)[:, None])
    sim.attach(Options(shadows=True, shadow_size=size, shadow_map='filter'))
    sim.step()
    ray = frame(sim)
    model = sim._model.cast(np.float32)
    tri = shadow_maps.triangles(model, ray.data, np.float32)
    return SimpleNamespace(model=model, ray=ray, tri=tri, points=shadow_maps.map_points(tri, ray), size=size)


def _maps(scene, view, projection, near, far):
    return shadow_maps.depth_maps(scene.model, scene.tri, view, projection, near, far, scene.size)


# the pixels the lookups read: camera 0, rows 4 to 7 (64 pixels, across the blocker's shadow)
PIXELS = (slice(None), slice(0, 1), slice(4, 8))


def _bound(scene, name):
    """``(arguments, keywords)`` of lookup ``name`` on the scene's frame (``PIXELS``), the reference's arguments."""
    ray, model = scene.ray, scene.model
    data = ray.data
    position, valid = ray.position[PIXELS], ray.valid[PIXELS]
    normal = data.raster_normal[PIXELS].astype(np.float32)
    if name == 'point_shadow':
        view, projection, near, far = shadow_maps.cube_views(data.light_xpos[:, [LAMP]], scene.points)
        maps = _maps(scene, view, projection, near, far).reshape(2, 1, 6, scene.size, scene.size)
        rotation = np.eye(3, dtype=np.float32)[None]
        args = (position, data.light_xpos[:, [LAMP]].astype(np.float32), rotation, maps,
                near[:, ::6].astype(np.float32), far[:, ::6].astype(np.float32), .01, valid)
        return args, {}
    if name == 'cascade_shadow':
        cam_xpos = np.asarray(data.cam_xpos, np.float32)[:, :1]
        cam_xmat = np.asarray(data.cam_xmat, np.float32).reshape(2, -1, 3, 3)[:, :1]
        light_xdir = np.asarray(data.light_xdir, np.float32)[:, SUN]
        fovy, aspect, splits = np.asarray(model.cam_fovy, np.float32)[:1], np.float32(16 / 12), (.5, 3., 8.)
        fitted = shadow_maps.fitted_projection(cam_xpos, cam_xmat, fovy, aspect, light_xdir,
                                               np.asarray(splits, np.float32))
        view, projection, near, far = shadow_maps.split(fitted.light_matrix.reshape(2, 2, 4, 4))
        maps = _maps(scene, view, projection, near, far).reshape(2, 1, 2, scene.size, scene.size)
        return (position, valid, cam_xpos, cam_xmat, fovy, aspect, light_xdir, splits, maps, 0., BIAS), {}
    lights = np.array([SUN, SPOT])
    view, projection, near, far = shadow_maps.light_views(model, data, lights, scene.points)
    maps = _maps(scene, view, projection, near, far)
    matrix = (projection @ view).astype(np.float32)
    if name == 'shadow_filter':
        return (position, matrix, maps, BIAS, valid), {}
    if name == 'shadow_receiver':
        return (position, normal, matrix, maps, valid), dict(normal_offset=.01, bias=BIAS, slope_scale=.5)
    if name == 'soft_shadow':
        return (position, matrix, maps, BIAS, valid, 2.), {}
    surface = (position, normal, (data.cam_xpos[:, :1, None, None] - position).astype(np.float32), valid,
               np.full(position.shape, .6, np.float32), np.full(valid.shape, .5, np.float32),
               np.full(valid.shape, .3, np.float32))
    colours = dict(light_diffuse=np.array([[.5, .4, .3]], np.float32),
                   light_specular=np.array([[.2, .2, .2]], np.float32))
    if name == 'spotlight_shading':
        view, projection, near, far = shadow_maps.light_views(model, data, np.array([SPOT]), scene.points)
        cutoff = np.asarray(model.light_cutoff, np.float32)[[SPOT]]
        return surface, dict(light_xpos=data.light_xpos[:, [SPOT]].astype(np.float32),
                             light_xdir=data.light_xdir[:, [SPOT]].astype(np.float32), **colours,
                             inner_angle=cutoff, outer_angle=cutoff,
                             light_matrix=(projection @ view).astype(np.float32),
                             depth=_maps(scene, view, projection, near, far), bias=np.float32(BIAS))
    xpos = np.broadcast_to(np.array([[.1, .1, 3.]], np.float32), (2, 1, 3))
    xmat = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 1, 3, 3))
    view = shadow_maps._look(xmat.swapaxes(-1, -2), xpos).astype(np.float32)
    projection = shadow_maps.perspective(np.tan(np.deg2rad(35.)), np.array([.5]), np.array([6.])).astype(np.float32)
    near, far = np.full((2, 1), .5, np.float32), np.full((2, 1), 6., np.float32)
    maps = _maps(scene, view, np.broadcast_to(projection, view.shape), near, far)
    pattern = np.array([[[[1, .2, .2], [.2, 1, .2]], [[.2, .2, 1], [1, 1, 1]]]], np.float32)
    return surface, dict(light_xpos=xpos, light_xmat=xmat, light_projection=projection, **colours, texture=pattern,
                         depth=maps, bias=np.float32(BIAS))


@pytest.mark.parametrize('name', LOOKUPS)
def test_taps_form_is_the_map_form(name):
    """The same inputs, one environment (or camera) per partition with all of its pixels: the map form holds the
    maps, the taps form fetches the texels it addresses; every output is the same, bit for bit."""
    module = ops.locate(name, 'kernel')
    args, kwargs = _bound(_scene(), name)
    spec, data = module.bind(*args, **kwargs)
    expected = module.build(spec).simulate(data)
    visibility = np.asarray(expected.visibility)
    assert (visibility == 0).any() and (visibility > 0).any(), 'the pixels hold light and shadow'
    kernel = module.build(spec, taps=True)
    assert 'taps' in kernel.reads and kernel.writes[-1] == 'tap_index'
    texels = np.asarray(data.depth, np.float32).reshape(data.nenv, -1)
    launches = []

    def route(built):
        launches.append(built)
        return built

    actual = shadow_taps._fetching(kernel, data, texels, np.arange(data.nenv), route)
    # two launches; soft_shadow's filter width depends on its blockers: three
    assert len(launches) == (3 if name == 'soft_shadow' else 2)
    for port in module.BINDING.writes:
        equal(getattr(actual, port), getattr(expected, port), err_msg=f'{name} {port}')


def _depth_pass(scene, size, lights=(SUN, SPOT)):
    view, projection, near, far = shadow_maps.light_views(scene.model, scene.ray.data, np.array(lights), scene.points)
    view, projection, near, far = (np.asarray(value, np.float32) for value in (view, projection, near, far))
    return view, projection, near, far


def _sim_route():
    from neuron_sim.runtime import executor

    return executor.using('sim')


@pytest.mark.parametrize('size, rows, group', [(40, 1, 1), (48, 7, 1), (40, 6, 2)])
def test_band_form_is_the_map_form(size, rows, group):
    """Bands of rows over the partitions give the map form's maps bit for bit, the same texel centres and the same
    operations per texel: bands of one row (160 partitions, two launches), uneven bands of 7 rows (the last
    padded) and two partition groups."""
    from neuron_sim.render.lighting.shadow_depth_pass import kernel as depth_pass

    scene = _scene(size)
    view, projection, near, far = _depth_pass(scene, size)
    ntri = scene.tri.shape[1]
    whole = depth_pass.build(ntri, 2, size, size).simulate(
        scene.tri, view, projection, near, far, np.ones(scene.tri.shape[:2], bool)).depth
    band = depth_pass.build(ntri, 1, size, size, group, rows=rows)
    model = _Model(scene.model, (band, ntri))
    with _sim_route():
        maps = shadow_taps.depth_maps(model, scene.tri, view, projection, near, far, size, lambda kernel: kernel)
    assert (whole < 1).any() and (whole == 1).any()
    equal(maps, whole)


def _awkward(tri, seed=7):
    """``tri`` with triangles the band culling must not drop wrongly: random ones about the scene, slivers (two
    corners 1e-6 apart, or all three on a line), tiny ones, huge ones, ones through and behind the spot light."""
    rng = np.random.default_rng(seed)
    nenv = tri.shape[0]
    points = tri.reshape(nenv, -1, 3)
    centre, span = points.mean(1, keepdims=True), np.ptp(points, axis=1).max()
    extra = [centre + span * rng.uniform(-.6, .6, (nenv, 3, 3)) for _ in range(6)]
    base = centre + span * rng.uniform(-.4, .4, (nenv, 1, 3))
    step = rng.normal(size=(nenv, 1, 3))
    extra += [np.concatenate((base, base + 1e-6 * step, base + .5 * span * rng.normal(size=(nenv, 1, 3))), 1),
              np.concatenate((base, base + .3 * step, base + .7 * step), 1),
              base + 1e-5 * rng.normal(size=(nenv, 3, 3)),
              centre + 1e4 * rng.normal(size=(nenv, 3, 3)),
              np.concatenate((base, np.broadcast_to([[.3, -.2, 3.]], (nenv, 1, 3)),
                              np.broadcast_to([[.3, -.2, 6.]], (nenv, 1, 3))), 1),
              np.concatenate((base, base + [[0, 0, 5.]], base + [[1., 0, 5.]]), 1)]
    return np.concatenate((tri, np.stack(extra, 1).reshape(nenv, -1, 3, 3)), 1).astype(np.float32)


@pytest.mark.parametrize('lights, rows', [('sun spot', 1), ('sun spot', 5), ('point', 3)])
def test_culled_bands_are_the_map_form(lights, rows):
    """A band takes only the triangles that can cover it: with awkward triangles (slivers, tiny, huge, through and
    behind the spot light) and with the six cube faces of a point light, whose frusta most triangles cross, the
    maps are the map form's bit for bit; triangles are left out of bands and the collinear one is in every band."""
    from neuron_sim.render.lighting.shadow_depth_pass import kernel as depth_pass
    from neuron_sim.render.lighting.shadow_depth_pass.kernel import centers

    scene = _scene()
    if lights == 'point':
        view, projection, near, far = (np.asarray(value, np.float32) for value in shadow_maps.cube_views(
            scene.ray.data.light_xpos[:, [LAMP]], scene.points))
    else:
        view, projection, near, far = _depth_pass(scene, SMALL)
    tri = _awkward(scene.tri)
    ntri, nlight = tri.shape[1], view.shape[1]
    whole = depth_pass.build(ntri, nlight, SMALL, SMALL).simulate(tri, view, projection, near, far,
                                                                  np.ones(tri.shape[:2], bool)).depth
    lines = centers(SMALL, SMALL)[1]
    bands = lines[np.minimum(np.arange(-(-SMALL // rows))[:, None] * rows + np.arange(rows), SMALL - 1)]
    cover = shadow_taps._covers(tri, view, projection, near, bands[:, 0], bands[:, -1], SMALL)
    assert not cover[..., :scene.tri.shape[1]].all() and cover[..., -5].all()
    band = depth_pass.build(-(-ntri // shadow_taps._SPLIT), 1, SMALL, SMALL, 1, rows=rows)
    model = _Model(scene.model, (band, -(-ntri // shadow_taps._SPLIT)))
    with _sim_route():
        maps = shadow_taps.depth_maps(model, tri, view, projection, near, far, SMALL, lambda kernel: kernel)
    assert (whole < 1).any() and (whole == 1).any()
    equal(maps, whole)


class _Model:
    """The scene's model with a given band kernel and chunk."""

    def __init__(self, model, band):
        self.model, self.band = model, band

    def cache(self, key, make):
        return self.band if key[1] == 'band' else self.model.cache(key, make)


def test_triangle_chunks_join_by_nearest_depth(monkeypatch):
    """With one partition too small for the scene's triangles, the band kernel takes them in chunks, and the chunks'
    maps joined by their nearest depth are the map of all the triangles."""
    from neuron_sim.runtime import conv

    scene = _scene()
    view, projection, near, far = _depth_pass(scene, SMALL)
    with _sim_route():
        whole = shadow_taps.depth_maps(scene.model, scene.tri, view, projection, near, far, SMALL,
                                       lambda kernel: kernel)
    small = _scene()
    first = shadow_taps._band_kernel(small.model, 12, SMALL, 4)[0].sbuf_estimate
    monkeypatch.setattr(conv, 'CAPACITY', first + 100)
    kernel, chunk = shadow_taps._band_kernel(small.model, small.tri.shape[1], SMALL, 4)
    assert chunk < small.tri.shape[1]
    with _sim_route():
        chunked = shadow_taps.depth_maps(small.model, small.tri, view, projection, near, far, SMALL,
                                         lambda kernel: kernel)
    equal(chunked, whole)


def test_default_size_maps_match_the_reference():
    """At the default shadow_size (256) the band maps meet shadow_depth_pass's kernel test against its reference."""
    scene = _scene(256)
    view, projection, near, far = _depth_pass(scene, 256)
    expected = ops.reference('shadow_depth_pass')(scene.tri, view, projection, near, far,
                                                  np.ones(scene.tri.shape[:2], bool), 256, 256)
    with _sim_route():
        depth = shadow_taps.depth_maps(scene.model, scene.tri, view, projection, near, far, 256,
                                       lambda kernel: kernel)
    assert expected.valid.any() and not expected.valid.all()
    equal(depth < 1, expected.depth < 1)
    equal(depth[~expected.valid], 1)
    ratio = np.abs(depth.astype(np.float64) - expected.depth) / (1 + np.abs(expected.depth.astype(np.float64)))
    assert ratio.max() <= 16 * np.finfo(np.float32).eps


@pytest.mark.parametrize('size', [64, 256, 1024, 2048])
def test_taps_form_bytes_do_not_depend_on_the_map_size(size):
    """Every lookup's taps form at 64 samples and one light builds within one partition at any shadow_size, with the
    bytes it has at 64; shadow_depth_pass's band form of one row fits too."""
    from neuron_sim.render.lighting.cascade_shadow import kernel as cascade_shadow
    from neuron_sim.render.lighting.point_shadow import kernel as point_shadow
    from neuron_sim.render.lighting.projector_light import kernel as projector_light
    from neuron_sim.render.lighting.shadow_depth_pass import kernel as depth_pass
    from neuron_sim.render.lighting.shadow_filter import kernel as shadow_filter
    from neuron_sim.runtime import conv

    def specs(side):
        square = shadow_filter.FilterSpec(64, 1, side, side)
        return {'shadow_filter': square, 'shadow_receiver': square, 'soft_shadow': square,
                'spotlight_shading': square, 'point_shadow': point_shadow.ShadowSpec(64, 1, side),
                'cascade_shadow': cascade_shadow.CascadeSpec(64, 2, side, side),
                'projector_light': projector_light.ProjectorSpec(64, 1, (2, 2), (side, side), False)}

    for name, spec in specs(size).items():
        module = ops.locate(name, 'kernel')
        kernel = module.build(spec, taps=True)
        assert kernel.sbuf_peak <= conv.CAPACITY
        assert kernel.sbuf_peak == module.build(specs(64)[name], taps=True).sbuf_peak, name
    assert depth_pass.build(12, 1, size, size, rows=1).sbuf_peak <= conv.CAPACITY
