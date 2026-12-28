"""The path tracer end to end: white furnace energy conservation for diffuse, metal, smooth and rough glass and
the default dielectric surface (under a constant background and inside a constant environment), a diffuse plane
under a model point light, a world point light, a sun and a uniform background against closed forms, determinism
over calls, environment subsets, batch sizes, the first sample counter and the resident lane layout, light
sampling against surface sampling on an emissive sphere, an environment image and a sun, the sRGB image and the
'none' tone curve, the selection and order of the outputs (passes against the analytic depth, normal and geom
ids of a plane and a sphere, denoised images of a converged render, tone mapping, the temporal history), alpha
cutouts (to a glowing floor and through to the background), and the kernel render against the reference render
and the closed forms in the NKI simulator.

Scenes are tiny inline models with small cameras so that the reference stays fast. Renders go through the public
query ``sim.query('pathtrace')`` on the reference device, through the reference ``render`` of the driver, or
through ``ops.run`` for the device comparisons. The reference renders use the float64 model unless a test says
otherwise; the kernel tests use the float32 model.
"""

import dataclasses
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.render.core.camera_lens import reference as camera_lens
from neuron_sim.render.pathtrace.pathtrace import reference as pathtrace_reference
from neuron_sim.render.pathtrace.pathtrace_film import reference as film
from neuron_sim.render.pathtrace.pathtrace_scene import host as scene_host
from neuron_sim.render.pathtrace.pathtrace_scene.static import (
    DIRECTIONAL, ENVIRONMENT, POINT, SUN, Denoise, PathEnvironment, PathImage, PathLight,
)
from neuron_sim.runtime import loader

PathTrace = ns.render.PathTrace
PathMaterial = ns.render.PathMaterial

WHITE = (1., 1., 1.)
RHO = .6
BACKGROUND = (.25, .5, 1.)


def setup(xml, qpos=(None,), dtype=np.float64):
    """Engine model and per-environment poses of ``xml``, one environment per entry of ``qpos``.

    An entry of ``qpos`` is None (the model's initial pose) or the joint positions of that environment. The
    poses are ``(geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir)`` with a leading environment
    axis and 3x3 rotation matrices, in ``dtype``; the model is cast to ``dtype``.
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    states = []
    for value in qpos:
        mjd = mujoco.MjData(mjm)
        if value is not None:
            mjd.qpos[:] = value
        mujoco.mj_forward(mjm, mjd)
        states.append(mjd)

    def stack(name, shape):
        return np.stack([np.asarray(getattr(state, name), np.float64).reshape(shape) for state in states]).astype(dtype)

    poses = (stack('geom_xpos', (mjm.ngeom, 3)), stack('geom_xmat', (mjm.ngeom, 3, 3)),
             stack('cam_xpos', (mjm.ncam, 3)), stack('cam_xmat', (mjm.ncam, 3, 3)),
             stack('light_xpos', (mjm.nlight, 3)), stack('light_xdir', (mjm.nlight, 3)))
    return loader.put_model(mjm).cast(dtype), poses


def render(model, poses, settings, device='reference', env=None, **options):
    """The outputs of the ``pathtrace`` operator on ``device`` for one batch of poses (by default ``{'linear',
    'srgb'}``); ``options`` are ``first_sample`` and ``history``."""
    return ops.run('pathtrace', model, *poses, settings, env, device=device, **options)


def centre_rays(model, poses):
    """Origins, unit directions ``(nenv, ncam, H, W, 3)`` and validity of the camera rays through pixel centres."""
    cam_xpos, cam_xmat = poses[2], poses[3]
    nenv, ncam = cam_xpos.shape[:2]
    width, height = (int(value) for value in np.asarray(model.cam_resolution)[0])
    rows, columns = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    grid = np.stack((columns, rows), axis=-1).reshape(1, 1, height * width, 2)
    pixels = np.broadcast_to(grid, (nenv, ncam, height * width, 2)).astype(cam_xpos.dtype)
    batch = SimpleNamespace(nenv=nenv, dtype=cam_xpos.dtype, cam_xpos=cam_xpos, cam_xmat=cam_xmat)
    query = camera_lens.rays(model, batch, pixels)
    shape = (nenv, ncam, height, width, 3)
    return query.ray_pnt.reshape(shape), query.ray_vec.reshape(shape), query.valid.reshape(shape[:-1])


def sphere_pixels(model, poses, centre, radius, margin=.9):
    """Pixels whose centre ray passes within ``margin * radius`` of the sphere centre, in front of the camera."""
    origin, direction, valid = centre_rays(model, poses)
    offset = np.asarray(centre, np.float64) - origin
    along = np.sum(offset * direction, axis=-1)
    distance2 = np.sum(offset * offset, axis=-1) - along**2
    return valid & (along > 0) & (distance2 < (margin * radius)**2)


# --------------------------------------------------------------------------------------------------------------
# White furnace: a closed world of constant radiance 1 around one sphere. A surface that scatters without loss
# returns exactly 1, a lossy one less, and nothing may return more.
# --------------------------------------------------------------------------------------------------------------


def furnace_xml(width, height):
    return f'''<mujoco><worldbody>
      <camera name="top" pos="0 0 3" fovy="60" resolution="{width} {height}"/>
      <geom name="ball" type="sphere" size="1"/>
    </worldbody></mujoco>'''


def furnace(material, width=8, height=6, **fields):
    """Model, poses and settings of the furnace with ``material`` on the sphere, a white world and no lights."""
    model, poses = setup(furnace_xml(width, height))
    settings = PathTrace(**{'spp': 4, 'background': WHITE, 'materials': {('geom', 'ball'): material}, **fields})
    return model, poses, settings


@pytest.mark.parametrize('bounces', [1, 3])
def test_white_furnace_diffuse(bounces):
    """A white Lambert sphere in a white world renders exactly 1 at every pixel."""
    material = PathMaterial(base_color=WHITE, metallic=0., specular=0., transmission=0.)
    model, poses, settings = furnace(material, bounces=bounces)
    assert sphere_pixels(model, poses, (0., 0., 0.), 1.).any()
    images = render(model, poses, settings)
    assert images['linear'].shape == (1, 1, 6, 8, 3) and images['linear'].dtype == np.float32
    np.testing.assert_allclose(images['linear'], 1., rtol=0, atol=1e-5)
    np.testing.assert_array_equal(images['srgb'], 255)


def test_white_furnace_metal():
    """A white rough metal sphere loses some energy to masking but never returns more than it receives."""
    model, poses, settings = furnace(PathMaterial.metal(WHITE, roughness=.5), width=16, height=12, spp=16,
                                     bounces=2, jitter=False)
    inside = sphere_pixels(model, poses, (0., 0., 0.), 1.)
    assert inside.sum() >= 16
    linear = render(model, poses, settings)['linear']
    assert np.isfinite(linear).all() and (linear >= 0).all()
    assert linear.max() <= 1 + 1e-5
    assert linear[inside].mean() > .8


def test_white_furnace_default_dielectric():
    """A white sphere with the default surface (specular .5, roughness .5) returns at most what it receives.

    The diffuse base takes only what the specular layer lets through at the viewing angle, so pixels near the rim,
    where the layer reflects most, stay at or below 1 too. Each pixel averages 64 samples of weights near 1.
    """
    model, poses, settings = furnace(PathMaterial(base_color=WHITE), width=16, height=12, spp=64, bounces=2,
                                     jitter=False)
    row = scene_host.scene(model, settings).material[0]
    np.testing.assert_allclose(row[3:6], [0., .5, .5])
    inside = sphere_pixels(model, poses, (0., 0., 0.), 1.)
    rim = sphere_pixels(model, poses, (0., 0., 0.), 1., margin=1.) & ~sphere_pixels(model, poses, (0., 0., 0.), 1.,
                                                                                     margin=.8)
    assert inside.sum() >= 16 and rim.any()
    linear = render(model, poses, settings)['linear']
    assert np.isfinite(linear).all() and (linear >= 0).all()
    assert linear.max() <= 1.05
    assert linear[inside].mean() <= 1.01 and linear[rim].mean() <= 1.01
    assert linear[inside].mean() > .9


def test_white_furnace_glass():
    """A clear glass sphere in a white world passes almost all of the light: no pixel above 1, mean near 1."""
    model, poses, settings = furnace(PathMaterial.glass(1.5), width=16, height=12, spp=16, bounces=16,
                                     jitter=False)
    inside = sphere_pixels(model, poses, (0., 0., 0.), 1.)
    assert inside.sum() >= 16
    linear = render(model, poses, settings)['linear']
    assert np.isfinite(linear).all() and (linear >= 0).all()
    assert linear.max() <= 1 + 1e-5
    assert linear[inside].mean() > .95
    assert linear.mean() > .95


# --------------------------------------------------------------------------------------------------------------
# Closed forms on an infinite Lambert plane seen from above.
# --------------------------------------------------------------------------------------------------------------

PLANE_XML = '''<mujoco><worldbody>
  {light}
  <camera name="down" pos="0 0 2" fovy="60" resolution="8 6"/>
  <geom name="floor" type="plane" size="0 0 1"/>
</worldbody></mujoco>'''
LAMP = '<light name="lamp" type="point" pos=".3 -.2 1.5" diffuse=".9 .8 .7"/>'


def plane_hits(model, poses):
    """World points ``(nenv, ncam, H, W, 3)`` where the pixel-centre rays meet the plane z = 0."""
    origin, direction, valid = centre_rays(model, poses)
    assert valid.all() and (direction[..., 2] < 0).all()
    t = -origin[..., 2] / direction[..., 2]
    return origin + t[..., None] * direction


def test_plane_under_point_light():
    """Direct light on a Lambert plane equals rho / pi * I * cos(theta) / r^2 at every pixel centre."""
    model, poses = setup(PLANE_XML.format(light=LAMP))
    settings = PathTrace(spp=1, bounces=1, jitter=False, background=(0., 0., 0.),
                         materials={('geom', 'floor'): PathMaterial.diffuse((RHO, RHO, RHO))})
    lights = scene_host.scene(model, settings).lights
    assert lights.kind.tolist() == [POINT]
    intensity = np.asarray(lights.color[0], np.float64)
    position = plane_hits(model, poses)
    toward = poses[4][:, None, None, None, 0] - position
    distance2 = np.sum(toward * toward, axis=-1)
    cos_theta = toward[..., 2] / np.sqrt(distance2)
    expected = RHO / np.pi * intensity * (cos_theta / distance2)[..., None]
    linear = render(model, poses, settings)['linear']
    assert (expected > 0).all()
    np.testing.assert_allclose(linear, expected, rtol=1e-5, atol=0)


def test_plane_under_uniform_background():
    """With no lights, one bounce off a Lambert plane under a uniform sky gives exactly rho times the sky."""
    model, poses = setup(PLANE_XML.format(light=''))
    settings = PathTrace(spp=4, bounces=1, background=BACKGROUND,
                         materials={('geom', 'floor'): PathMaterial.diffuse((RHO, RHO, RHO))})
    linear = render(model, poses, settings)['linear']
    expected = np.broadcast_to(RHO * np.asarray(BACKGROUND), linear.shape)
    np.testing.assert_allclose(linear, expected, rtol=1e-6, atol=0)


# --------------------------------------------------------------------------------------------------------------
# Determinism through the public query: the image depends only on the seed, the environment index, the pixel,
# the sample and the bounce.
# --------------------------------------------------------------------------------------------------------------

SLIDE_XML = '''<mujoco><option gravity="0 0 0"/>
  <worldbody>
    <light name="lamp" type="point" pos="1 -1 3" diffuse=".8 .8 .8"/>
    <camera name="eye" pos="0 0 3" fovy="60" resolution="8 6"/>
    <geom name="floor" type="plane" size="0 0 1"/>
    <body pos="0 0 .5"><joint name="slide" type="slide" axis="1 0 0"/>
      <geom name="ball" type="sphere" size=".4" rgba=".8 .3 .2 1"/></body>
  </worldbody></mujoco>'''
SHIFT = (0., .4, -.3)
SETTINGS = dict(spp=2, bounces=2, seed=3, background=(.1, .2, .3))


def slide_sim(nenv=3, options=()):
    """The slide scene on the reference device, each environment's ball shifted along x, forwarded."""
    sim = ns.Sim(SLIDE_XML, nenv=nenv, device='reference')
    if options:
        sim.attach(*options)
    sim.write(qpos=np.asarray(SHIFT[:nenv], np.float32)[:, None])
    sim.forward()
    return sim


def test_repeated_queries_are_identical():
    """Two queries of the same state and settings return identical images."""
    sim = slide_sim()
    first = sim.query('pathtrace', settings=PathTrace(**SETTINGS))
    second = sim.query('pathtrace', settings=PathTrace(**SETTINGS))
    assert np.isfinite(first['linear']).all() and first['linear'].max() > 0
    for name in ('linear', 'srgb'):
        np.testing.assert_array_equal(first[name], second[name])


def test_environment_subset_matches_full_render():
    """Rendering a subset of the environments returns the matching slices of the full render."""
    sim = slide_sim()
    full = sim.query('pathtrace', settings=PathTrace(**SETTINGS))
    one = sim.query('pathtrace', settings=PathTrace(**SETTINGS), env_ids=[2])
    pair = sim.query('pathtrace', settings=PathTrace(**SETTINGS), env_ids=[2, 0])
    for name in ('linear', 'srgb'):
        np.testing.assert_array_equal(one[name], full[name][2:3])
        np.testing.assert_array_equal(pair[name], full[name][[2, 0]])
    assert not np.array_equal(full['linear'][0], full['linear'][1])


def test_batch_size_does_not_change_environment_zero():
    """Environment 0 renders the same alone and in a batch of three."""
    single = slide_sim(nenv=1).query('pathtrace', settings=PathTrace(**SETTINGS))
    batch = slide_sim(nenv=3).query('pathtrace', settings=PathTrace(**SETTINGS))
    for name in ('linear', 'srgb'):
        np.testing.assert_array_equal(single[name][0], batch[name][0])


def test_seeds_give_different_images():
    """Different seeds draw different random numbers and so different images."""
    sim = slide_sim(nenv=1)
    first = sim.query('pathtrace', settings=PathTrace(**{**SETTINGS, 'seed': 0}))
    second = sim.query('pathtrace', settings=PathTrace(**{**SETTINGS, 'seed': 1}))
    assert not np.array_equal(first['linear'], second['linear'])


# --------------------------------------------------------------------------------------------------------------
# Light sampling with multiple importance sampling against surface sampling alone. Both estimate the same image;
# the camera sits below an emissive sphere and sees only the lit plane.
# --------------------------------------------------------------------------------------------------------------

MIS_XML = '''<mujoco><worldbody>
  <camera name="down" pos="0 0 .8" fovy="60" resolution="8 6"/>
  <geom name="floor" type="plane" size="0 0 1"/>
  <geom name="bulb" type="sphere" size="2" pos="0 0 3"/>
</worldbody></mujoco>'''
MIS_MATERIALS = {('geom', 'floor'): PathMaterial.diffuse((.8, .8, .8)),
                 ('geom', 'bulb'): PathMaterial.emitter((1., 1., 1.))}
MIS_ENVS = 4


def test_light_sampling_matches_surface_sampling():
    """Light sampling with multiple importance weights and surface sampling alone agree in mean within 3%."""
    model, poses = setup(MIS_XML, qpos=(None,) * MIS_ENVS)
    means = {}
    for light_sampling in (True, False):
        settings = PathTrace(spp=128, bounces=1, background=(0., 0., 0.), light_sampling=light_sampling,
                             materials=MIS_MATERIALS)
        linear = render(model, poses, settings)['linear']
        assert linear.shape == (MIS_ENVS, 1, 6, 8, 3)
        assert np.isfinite(linear).all() and (linear >= 0).all()
        means[light_sampling] = float(linear.mean())
    assert means[True] > .1
    assert abs(means[True] - means[False]) <= .03 * means[True]


# --------------------------------------------------------------------------------------------------------------
# sRGB
# --------------------------------------------------------------------------------------------------------------


def test_srgb_is_the_encoded_linear_image():
    """The sRGB image is the film encoding of the linear image, with the settings attached as render options.

    The exposure clips the brightest pixels and leaves the others: the floor (rgba .5 decodes to .21 linear) under
    the dim lamp and the blue background reaches at most about .09 linear before exposure.
    """
    settings = PathTrace(**{**SETTINGS, 'exposure': 16.})
    sim = slide_sim(options=(ns.render.Options(pathtrace=settings),))
    images = sim.query('pathtrace')
    assert images['srgb'].dtype == np.uint8
    np.testing.assert_array_equal(images['srgb'], film.encode_srgb(images['linear']))
    assert images['srgb'].min() < 255 and images['srgb'].max() == 255


# --------------------------------------------------------------------------------------------------------------
# Kernel render against the reference render (NKI simulator). The float32 model on both sides; the random numbers
# are equal on every device, so paths only part where a float32 difference crosses a threshold.
# --------------------------------------------------------------------------------------------------------------

OCTAHEDRON = ('vertex="1 0 0  -1 0 0  0 1 0  0 -1 0  0 0 1  0 0 -1" '
              'face="0 2 4  2 1 4  1 3 4  3 0 4  2 0 5  1 2 5  3 1 5  0 3 5"')
MIXED_XML = f'''<mujoco><option gravity="0 0 0"/>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".9 .9 .9" rgb2=".2 .2 .2" width="32" height="32"/>
    <material name="tiles" texture="grid" texrepeat="2 2"/>
    <material name="glow" emission="3" rgba="1 .9 .7 1"/>
    <mesh name="gem" {OCTAHEDRON} scale=".35 .35 .5"/>
  </asset>
  <worldbody>
    <light name="lamp" type="point" pos="1 -1 3" diffuse=".9 .9 .9"/>
    <camera name="eye" pos="0 -4 2.3" xyaxes="1 0 0 0 .5 .866" fovy="45" resolution="12 9"/>
    <geom name="floor" type="plane" size="1.5 1.5 .1" material="tiles"/>
    <body pos="-.6 0 .4"><joint name="slide" type="slide" axis="1 0 0"/>
      <geom name="ball" type="sphere" size=".4" rgba=".7 .7 .7 1"/></body>
    <geom name="block" type="box" size=".3 .3 .3" pos=".6 .2 .3" rgba=".2 .5 .8 1"/>
    <geom name="crystal" type="mesh" mesh="gem" pos=".2 1 .5" rgba=".8 .6 .2 1"/>
    <geom name="bulb" type="sphere" size=".55" pos="-.8 1 .9" material="glow"/>
  </worldbody></mujoco>'''
MIXED_MATERIALS = {('geom', 'ball'): PathMaterial.metal((.9, .8, .6), roughness=.3),
                   ('geom', 'block'): PathMaterial.glass(1.5)}


@pytest.mark.simulator
def test_kernel_render_matches_reference():
    """The kernel render of a scene with every surface and light kind agrees with the reference render."""
    model, poses = setup(MIXED_XML, qpos=((0.,), (.3,)), dtype=np.float32)
    settings = PathTrace(spp=2, bounces=2, background=(.2, .3, .4), materials=MIXED_MATERIALS)
    reference = render(model, poses, settings)
    kernel = render(model, poses, settings, device='simulator')
    for name in ('linear', 'srgb'):
        assert kernel[name].shape == reference[name].shape == (2, 1, 9, 12, 3)
        assert kernel[name].dtype == reference[name].dtype
    assert np.isfinite(kernel['linear']).all()
    scale = float(reference['linear'].mean())
    assert scale > 0
    assert float(np.abs(kernel['linear'] - reference['linear']).mean()) < .02 * scale


@pytest.mark.simulator
def test_kernel_first_hits_match_reference():
    """Without scattering or jitter the kernel image equals the reference image to 1e-4."""
    model, poses = setup(MIXED_XML, qpos=((0.,), (.3,)), dtype=np.float32)
    settings = PathTrace(spp=1, bounces=0, jitter=False, background=(.2, .3, .4), materials=MIXED_MATERIALS)
    reference = render(model, poses, settings)
    kernel = render(model, poses, settings, device='simulator')
    linear = reference['linear']
    assert (linear == 0).any() and np.isclose(linear, (.2, .3, .4)).all(-1).any() and linear.max() > .5
    np.testing.assert_allclose(kernel['linear'], linear, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(kernel['srgb'], film.encode_srgb(kernel['linear']))


@pytest.mark.simulator
def test_kernel_first_hits_match_reference_above_256_pixels():
    """A camera 300 pixels wide renders on the kernel as on the reference (no side limit)."""
    model, poses = setup(MIXED_XML.replace('resolution="12 9"', 'resolution="300 8"'), dtype=np.float32)
    settings = PathTrace(spp=1, bounces=0, jitter=False, background=(.2, .3, .4), materials=MIXED_MATERIALS)
    reference = render(model, poses, settings)
    kernel = render(model, poses, settings, device='simulator')
    assert kernel['linear'].shape == (1, 1, 8, 300, 3)
    assert np.isclose(reference['linear'], (.2, .3, .4)).all(-1).any() and reference['linear'].max() > .5
    np.testing.assert_allclose(kernel['linear'], reference['linear'], rtol=1e-4, atol=1e-4)


# --------------------------------------------------------------------------------------------------------------
# The sample counter and the lane layout: frames that continue the counter draw new numbers, and keeping every
# lane in place with masks (resident) gives the image of the compacted batch.
# --------------------------------------------------------------------------------------------------------------


def test_first_sample_zero_is_the_default():
    """An explicit first sample of 0 gives the image of a call without it."""
    model, poses = setup(SLIDE_XML, qpos=((0.,), (.4,)))
    settings = PathTrace(**SETTINGS)
    default = render(model, poses, settings)
    explicit = render(model, poses, settings, first_sample=0)
    for name in ('linear', 'srgb'):
        np.testing.assert_array_equal(explicit[name], default[name])


def test_first_sample_continues_the_sample_sequence():
    """Two frames of 2 samples, the second starting at sample 2, average to the frame of 4 samples.

    The frames differ (new random numbers, so only the noise changes), and their mean is the 4-sample image up to
    the float32 rounding of the outputs.
    """
    model, poses = setup(SLIDE_XML, qpos=((0.,), (.4,)))
    four = render(model, poses, PathTrace(**{**SETTINGS, 'spp': 4}))['linear']
    pair = PathTrace(**{**SETTINGS, 'spp': 2})
    head = render(model, poses, pair)['linear']
    tail = render(model, poses, pair, first_sample=2)['linear']
    assert not np.array_equal(head, tail)
    mean = (head.astype(np.float64) + tail.astype(np.float64)) / 2
    np.testing.assert_allclose(mean, four, rtol=1e-5, atol=1e-6)


def test_first_sample_checks():
    """The first sample counter is an integer >= 0."""
    model, poses = setup(PLANE_XML.format(light=LAMP))
    settings = PathTrace(spp=1, bounces=0)
    with pytest.raises(ValueError, match='first_sample'):
        render(model, poses, settings, first_sample=-1)
    for value in (True, 1.5):
        with pytest.raises(TypeError, match='first_sample'):
            render(model, poses, settings, first_sample=value)


def test_resident_lanes_match_compaction_on_reference():
    """On the reference device fixed lanes with masks give the image of the compacted batch."""
    model, poses = setup(MIXED_XML, qpos=((0.,), (.3,)))
    settings = PathTrace(spp=2, bounces=3, background=(.2, .3, .4), materials=MIXED_MATERIALS)
    compacted = render(model, poses, settings)
    resident = render(model, poses, dataclasses.replace(settings, resident=True))
    assert compacted['linear'].max() > 0
    np.testing.assert_allclose(resident['linear'], compacted['linear'], rtol=1e-6, atol=1e-7)


# --------------------------------------------------------------------------------------------------------------
# Output selection: a render returns exactly the outputs the settings name, in their order; the passes never
# change the beauty image.
# --------------------------------------------------------------------------------------------------------------

FLOOR = {('geom', 'floor'): PathMaterial.diffuse((RHO, RHO, RHO))}
PASS_SETTINGS = dict(spp=2, bounces=1, materials=FLOOR)


def test_default_outputs():
    """Without ``outputs`` a render returns ``linear`` float32 and ``srgb`` uint8, in that order."""
    model, poses = setup(PLANE_XML.format(light=LAMP))
    images = render(model, poses, PathTrace(**PASS_SETTINGS))
    assert list(images) == ['linear', 'srgb']
    assert images['linear'].dtype == np.float32 and images['srgb'].dtype == np.uint8
    assert images['linear'].shape == images['srgb'].shape == (1, 1, 6, 8, 3)


def test_outputs_selection_and_passes():
    """The named passes come back in the given order with their shapes, dtypes and the plane's values."""
    model, poses = setup(PLANE_XML.format(light=LAMP))
    default = render(model, poses, PathTrace(**PASS_SETTINGS))
    names = ('depth', 'linear', 'segmentation', 'albedo', 'normal')
    images = render(model, poses, PathTrace(**PASS_SETTINGS, outputs=names))
    assert tuple(images) == names
    np.testing.assert_array_equal(images['linear'], default['linear'])
    for name in ('albedo', 'normal'):
        assert images[name].shape == (1, 1, 6, 8, 3) and images[name].dtype == np.float32
    for name, dtype in (('depth', np.float32), ('segmentation', np.int32)):
        assert images[name].shape == (1, 1, 6, 8) and images[name].dtype == dtype
    # The camera looks straight down from 2 above the plane: every axial depth is 2.
    np.testing.assert_allclose(images['depth'], 2., rtol=1e-6)
    np.testing.assert_allclose(images['normal'], np.broadcast_to((0., 0., 1.), images['normal'].shape), atol=1e-6)
    np.testing.assert_allclose(images['albedo'], RHO, rtol=1e-6)
    floor = mujoco.mj_name2id(mujoco.MjModel.from_xml_string(PLANE_XML.format(light=LAMP)),
                              mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    np.testing.assert_array_equal(images['segmentation'], floor)


def test_misses_in_passes():
    """Pixels that see only the background have depth -1, normal and albedo 0 and segmentation -1."""
    model, poses = setup(MIS_XML.replace('pos="0 0 .8"', 'pos="0 0 .8" xyaxes="1 0 0 0 0 1"'))
    images = render(model, poses, PathTrace(spp=1, bounces=0, jitter=False,
                                            outputs=('depth', 'segmentation', 'normal', 'albedo')))
    miss = images['segmentation'] < 0
    assert miss.any() and (~miss).any()
    np.testing.assert_array_equal(images['depth'][miss], -1.)
    assert (images['depth'][~miss] > 0).all()
    np.testing.assert_array_equal(images['normal'][miss], 0.)
    np.testing.assert_array_equal(images['albedo'][miss], 0.)


def test_filmic_tone_mapping_of_the_display_image():
    """``tonemap='filmic'`` maps only the sRGB image; the linear image stays the same."""
    model, poses = setup(PLANE_XML.format(light=LAMP))
    plain = render(model, poses, PathTrace(**PASS_SETTINGS, exposure=8.))
    filmic = render(model, poses, PathTrace(**PASS_SETTINGS, exposure=8., tonemap='filmic'))
    np.testing.assert_array_equal(filmic['linear'], plain['linear'])
    np.testing.assert_array_equal(plain['srgb'], film.encode_srgb(plain['linear']))
    np.testing.assert_array_equal(filmic['srgb'], film.encode_srgb(film.tonemap(filmic['linear'], 'filmic')))
    assert not np.array_equal(filmic['srgb'], plain['srgb'])


def test_denoised_outputs():
    """With ``denoise`` the default outputs add the denoised images; the raw image is unchanged."""
    model, poses = setup(PLANE_XML.format(light=LAMP))
    raw = render(model, poses, PathTrace(**PASS_SETTINGS))
    images = render(model, poses, PathTrace(**PASS_SETTINGS, denoise=Denoise()))
    assert list(images) == ['linear', 'srgb', 'denoised', 'denoised_srgb']
    np.testing.assert_array_equal(images['linear'], raw['linear'])
    denoised = images['denoised']
    assert denoised.shape == raw['linear'].shape and denoised.dtype == np.float32
    assert np.isfinite(denoised).all() and (denoised >= 0).all()
    np.testing.assert_array_equal(images['denoised_srgb'], film.encode_srgb(denoised))


def test_temporal_history_blends_frames():
    """Temporal denoising returns a history; the next frame of a still camera blends into it with count 2."""
    model, poses = setup(PLANE_XML.format(light=LAMP))
    settings = PathTrace(**PASS_SETTINGS, denoise=Denoise(temporal=True), outputs=('linear', 'denoised'))
    first = render(model, poses, settings)
    assert list(first) == ['linear', 'denoised', 'history']
    history = first['history']
    assert set(history) == {'linear', 'count', 'depth', 'segmentation', 'cam_xpos', 'cam_xmat'}
    np.testing.assert_array_equal(history['count'], 1)
    np.testing.assert_array_equal(history['linear'], first['linear'])
    second = render(model, poses, settings, first_sample=settings.spp, history=history)
    assert not np.array_equal(second['linear'], first['linear'])
    np.testing.assert_array_equal(second['history']['count'], 2)
    expected = (first['linear'].astype(np.float64) + second['linear']) / 2
    np.testing.assert_allclose(second['history']['linear'], expected, rtol=1e-5, atol=1e-6)


def test_outputs_without_denoise_are_refused():
    """Naming a denoised output without ``denoise`` raises ValueError."""
    with pytest.raises(ValueError):
        PathTrace(outputs=('linear', 'denoised'))


# --------------------------------------------------------------------------------------------------------------
# Alpha cutouts: a screen whose alpha is below its cutoff lets camera rays through to the floor behind it, up
# to ``cutout_layers`` times.
# --------------------------------------------------------------------------------------------------------------

CUTOUT_XML = '''<mujoco><worldbody>
  <camera name="down" pos="0 0 3" fovy="60" resolution="8 6"/>
  <geom name="screen" type="plane" size="5 5 .1" pos="0 0 1"/>
  <geom name="floor" type="plane" size="0 0 1"/>
</worldbody></mujoco>'''
GLOW = (.5, .5, .5)


def cutout_settings(**fields):
    return PathTrace(**{'spp': 1, 'bounces': 0, 'jitter': False, 'outputs': ('linear', 'depth', 'segmentation'),
                        'materials': {('geom', 'screen'): PathMaterial(alpha=.2, alpha_cutoff=.5),
                                      ('geom', 'floor'): PathMaterial.emitter(GLOW)}, **fields})


def test_cutout_lets_rays_through():
    """Rays pass the cut screen and find the glowing floor: its id, its depth and its light."""
    model, poses = setup(CUTOUT_XML)
    mjm = mujoco.MjModel.from_xml_string(CUTOUT_XML)
    floor = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    images = render(model, poses, cutout_settings())
    np.testing.assert_array_equal(images['segmentation'], floor)
    np.testing.assert_allclose(images['depth'], 3., rtol=1e-6)
    np.testing.assert_allclose(images['linear'], np.broadcast_to(GLOW, images['linear'].shape), rtol=1e-6)


def test_cutout_layers_zero_keeps_the_surface():
    """With no cutout layer the screen is opaque: its id, its depth and no light."""
    model, poses = setup(CUTOUT_XML)
    mjm = mujoco.MjModel.from_xml_string(CUTOUT_XML)
    screen = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'screen')
    images = render(model, poses, cutout_settings(cutout_layers=0))
    np.testing.assert_array_equal(images['segmentation'], screen)
    np.testing.assert_allclose(images['depth'], 2., rtol=1e-6)
    np.testing.assert_array_equal(images['linear'], 0.)


# --------------------------------------------------------------------------------------------------------------
# End to end with suns, world lights, the environment, rough glass, cutouts and passes. Helpers: the public query
# on a reference simulation and the reference render of the driver.
# --------------------------------------------------------------------------------------------------------------


def query(xml, settings, nenv=1):
    """``sim.query('pathtrace')`` of ``xml`` with ``settings`` on a reference simulation of ``nenv`` environments,
    after a forward pass (the poses of the model's initial state)."""
    sim = ns.Sim(xml, nenv=nenv, device='reference')
    sim.forward()
    return sim.query('pathtrace', settings=settings)


def reference(model, poses, settings, **options):
    """The reference render of the driver (``pathtrace.reference.render``) for one batch of poses; ``options``
    are ``env``, ``first_sample`` and ``history``."""
    return pathtrace_reference.render(model, *poses, settings, **options)


def white_ball(**fields):
    """Settings of the furnace sphere as a white Lambert surface inside a constant environment of radiance 1."""
    return PathTrace(**{'environment': PathEnvironment(color=WHITE),
                        'materials': {('geom', 'ball'): PathMaterial.diffuse(WHITE)}, **fields})


def test_white_furnace_in_constant_environment():
    """A white Lambert sphere inside a constant environment of radiance 1 renders 1 at every pixel.

    Surface sampling alone (no light sampling), eight bounces and no Russian roulette (``rr_depth`` past the last
    bounce): every path that leaves the sphere sees the environment with weight 1, and camera rays that miss the
    sphere see it directly.
    """
    model, poses = setup(furnace_xml(8, 6))
    assert sphere_pixels(model, poses, (0., 0., 0.), 1.).any()
    settings = white_ball(spp=4, bounces=8, rr_depth=64, light_sampling=False)
    assert scene_host.scene(model, settings).lights.kind.tolist() == [ENVIRONMENT]
    linear = query(furnace_xml(8, 6), settings, nenv=2)['linear']
    assert linear.shape == (2, 1, 6, 8, 3)
    np.testing.assert_allclose(linear, 1., rtol=0, atol=1e-5)


def test_white_furnace_in_constant_environment_with_light_sampling():
    """With the environment also sampled as a light, the weighted estimates still average to 1.

    Camera rays that miss the sphere see the environment with weight 1 (exactly 1); on the sphere every sample
    adds a light sample and a surface sample weighted by the power heuristic, which is 1 on average.
    """
    model, poses = setup(furnace_xml(16, 12))
    settings = white_ball(spp=64, bounces=8, rr_depth=64, jitter=False)
    hits = sphere_pixels(model, poses, (0., 0., 0.), 1., margin=1.)
    assert hits.sum() >= 16 and (~hits).any()
    linear = reference(model, poses, settings)['linear']
    assert np.isfinite(linear).all() and (linear >= 0).all()
    np.testing.assert_allclose(linear[~hits], 1., rtol=0, atol=1e-5)
    assert abs(float(linear[hits].mean()) - 1.) <= .02


def test_white_furnace_rough_glass():
    """A rough glass sphere in a white world passes most of the light and never returns more than it receives.

    The rough dielectric lobe loses some energy to microfacet masking, so the sphere stays a little below 1; the
    pixels whose centre ray misses the sphere see the white world exactly.
    """
    model, poses, settings = furnace(PathMaterial.glass(1.5, roughness=.3), width=16, height=12, spp=16,
                                     bounces=16, rr_depth=64, jitter=False)
    np.testing.assert_allclose(scene_host.scene(model, settings).material[0][8], .3)
    inside = sphere_pixels(model, poses, (0., 0., 0.), 1.)
    hits = sphere_pixels(model, poses, (0., 0., 0.), 1., margin=1.)
    assert inside.sum() >= 16
    linear = reference(model, poses, settings)['linear']
    assert np.isfinite(linear).all() and (linear >= 0).all()
    np.testing.assert_allclose(linear[~hits], 1., rtol=0, atol=1e-6)
    assert linear.max() <= 1.05
    assert float(linear[inside].mean()) <= 1 + 1e-3
    assert float(linear[inside].mean()) > .8


# Suns and world lights over the Lambert plane of PLANE_XML (no model light).

SUN_TILT = np.radians(30.)
SUN_DIRECTION = (-float(np.sin(SUN_TILT)), 0., -float(np.cos(SUN_TILT)))
IRRADIANCE = (1.5, 1.2, .9)


def sun_on_plane(angle):
    """Radiance of the Lambert plane (albedo ``RHO``) under a sun of angular diameter ``angle`` degrees.

    The sun shines along ``SUN_DIRECTION``, tilted ``SUN_TILT`` from the plane normal. A disc of half angle ``h``
    of uniform radiance gives the irradiance ``E cos(tilt) (1 + cos h) / 2`` (the mean cosine over its cone); the
    plane reflects ``RHO / pi`` of it.
    """
    half = np.radians(angle) / 2
    return RHO / np.pi * np.asarray(IRRADIANCE) * np.cos(SUN_TILT) * (1 + np.cos(half)) / 2


@pytest.mark.parametrize('angle', [0., .53, 5.])
def test_sun_on_a_diffuse_plane(angle):
    """A sun (or, at angle 0, a delta directional light) on a Lambert plane gives albedo / pi * E * cos.

    One bounce, pixel centres: the plane is lit the same everywhere, so every pixel has the closed form value
    within 2 percent.
    """
    xml = PLANE_XML.format(light='')
    settings = PathTrace(spp=4, bounces=1, jitter=False, materials=FLOOR,
                         lights=(PathLight.sun(SUN_DIRECTION, IRRADIANCE, angle),))
    model, _ = setup(xml)
    lights = scene_host.scene(model, settings).lights
    assert lights.kind.tolist() == [SUN if angle > 0 else DIRECTIONAL]
    assert lights.fixed.tolist() == [True]
    linear = query(xml, settings)['linear']
    assert linear.shape == (1, 1, 6, 8, 3)
    np.testing.assert_allclose(linear, np.broadcast_to(sun_on_plane(angle), linear.shape), rtol=.02, atol=0)


def test_world_point_light_inverse_square():
    """A point light fixed in the world lights the plane by rho / pi * I * cos(theta) / r^2 at every pixel."""
    model, poses = setup(PLANE_XML.format(light=''))
    position, intensity = np.array([.3, -.2, 1.5]), np.array([.9, .8, .7])
    settings = PathTrace(spp=1, bounces=1, jitter=False, materials=FLOOR,
                         lights=(PathLight.point(tuple(position), tuple(intensity)),))
    lights = scene_host.scene(model, settings).lights
    assert lights.kind.tolist() == [POINT] and lights.fixed.tolist() == [True]
    np.testing.assert_allclose(lights.color[0], intensity)
    toward = position - plane_hits(model, poses)
    distance2 = np.sum(toward * toward, axis=-1)
    cos_theta = toward[..., 2] / np.sqrt(distance2)
    expected = RHO / np.pi * intensity * (cos_theta / distance2)[..., None]
    linear = reference(model, poses, settings)['linear']
    assert (expected > 0).all()
    np.testing.assert_allclose(linear, expected, rtol=1e-5, atol=0)


# Light sampling with multiple importance sampling against surface sampling alone, for an environment image and
# for a large sun, over the Lambert plane seen from above in four environments.


def sky():
    """A float equirectangular sky (8 x 16): a bright zenith fading to the horizon, a dim floor, a hot patch."""
    rows, columns = 8, 16
    theta = np.pi * (np.arange(rows) + .5) / rows
    level = .2 + 1.5 * np.maximum(np.cos(theta), 0.)
    image = level[:, None, None] * np.array([.8, .9, 1.])[None, None, :] * np.ones((1, columns, 1))
    image[1:3, 4:6] = (6., 5., 4.)
    return PathImage(image.astype(np.float32), srgb=False)


BIG_SUN = 40.
MIS_CASES = {
    'environment': (dict(environment=PathEnvironment(image=sky())), .03),
    'sun': (dict(lights=(PathLight.sun(SUN_DIRECTION, IRRADIANCE, BIG_SUN),)), .05),
}


@pytest.mark.parametrize('case', sorted(MIS_CASES))
def test_light_sampling_matches_surface_sampling_for_distant_lights(case):
    """Light sampling with the power heuristic and surface sampling alone agree in mean for an environment image
    and for a sun (loose tolerance: surface sampling finds the light only by chance).

    The sun is large (40 degrees) so that surface sampling finds it often; with light sampling its image also
    matches the closed form of a uniform disc within 2 percent.
    """
    fields, tolerance = MIS_CASES[case]
    model, poses = setup(PLANE_XML.format(light=''), qpos=(None,) * MIS_ENVS)
    means = {}
    for light_sampling in (True, False):
        settings = PathTrace(spp=256, bounces=1, light_sampling=light_sampling, materials=FLOOR, **fields)
        linear = reference(model, poses, settings)['linear']
        assert linear.shape == (MIS_ENVS, 1, 6, 8, 3)
        assert np.isfinite(linear).all() and (linear >= 0).all()
        means[light_sampling] = linear.astype(np.float64).mean(axis=(0, 1, 2, 3))
    assert (means[True] > .05).all()
    np.testing.assert_allclose(means[False], means[True], rtol=tolerance, atol=0)
    if case == 'sun':
        np.testing.assert_allclose(means[True], sun_on_plane(BIG_SUN), rtol=.02, atol=0)


# Cutouts through to the background, and the analytic passes of a plane and a sphere.

SCREEN_XML = '''<mujoco><worldbody>
  <camera name="down" pos="0 0 3" fovy="60" resolution="8 6"/>
  <geom name="screen" type="plane" size="5 5 .1" pos="0 0 1"/>
</worldbody></mujoco>'''
HALF_CUT = PathImage(np.array([[0, 255]], dtype=np.uint8))     # red (alpha) 0 for local x < 0, 1 for x > 0


def test_cutout_plane_lets_the_background_through():
    """Where the alpha texture of a screen is below the cutoff, camera rays pass and see the background.

    The screen stretches its one-row alpha texture over its width: the half at local x < 0 has alpha 0 (cut), the
    half at x > 0 alpha 1 (opaque, black without light). Cut pixels show the background with no hit (depth -1,
    segmentation -1); the others show the screen 2 below the camera.
    """
    model, poses = setup(SCREEN_XML)
    screen = mujoco.mj_name2id(mujoco.MjModel.from_xml_string(SCREEN_XML), mujoco.mjtObj.mjOBJ_GEOM, 'screen')
    settings = PathTrace(spp=1, bounces=0, jitter=False, background=BACKGROUND,
                         outputs=('linear', 'depth', 'segmentation'),
                         materials={('geom', 'screen'): PathMaterial(base_color=(.5, .5, .5), alpha_texture=HALF_CUT,
                                                                     alpha_cutoff=.5)})
    assert scene_host.scene(model, settings).cutout[screen]
    origin, direction, valid = centre_rays(model, poses)
    assert valid.all() and (direction[..., 2] < 0).all()
    x = origin[..., 0] + (1. - origin[..., 2]) / direction[..., 2] * direction[..., 0]
    cut = x < 0
    assert cut.any() and (~cut).any() and (np.abs(x) > 1e-3).all()
    images = reference(model, poses, settings)
    linear = images['linear']
    np.testing.assert_allclose(linear[cut], np.broadcast_to(BACKGROUND, linear[cut].shape), rtol=1e-6)
    np.testing.assert_array_equal(images['segmentation'][cut], -1)
    np.testing.assert_array_equal(images['depth'][cut], -1.)
    np.testing.assert_array_equal(linear[~cut], 0.)
    np.testing.assert_array_equal(images['segmentation'][~cut], screen)
    np.testing.assert_allclose(images['depth'][~cut], 2., rtol=1e-6)


AOV_XML = '''<mujoco><worldbody>
  <camera name="eye" pos="0 -3 2" xyaxes="1 0 0 0 .6 .8" fovy="45" resolution="12 9"/>
  <geom name="floor" type="plane" size="0 0 1"/>
  <geom name="ball" type="sphere" size=".5" pos="0 0 .5"/>
</worldbody></mujoco>'''
BALL_CENTRE, BALL_RADIUS = np.array([0., 0., .5]), .5
BALL_ALBEDO = (.2, .4, .6)


def test_passes_match_the_analytic_plane_and_sphere():
    """The depth, normal, albedo and segmentation passes of a tilted camera equal their closed forms.

    Pixel centres (no jitter). Depth is the axial distance ``t dot(direction, forward)`` of the nearest hit; the
    plane's normal is +z and the sphere's ``(p - c) / r``; the geom ids name the plane and the sphere. Pixels whose
    centre ray grazes the sphere silhouette are left out.
    """
    model, poses = setup(AOV_XML)
    mjm = mujoco.MjModel.from_xml_string(AOV_XML)
    floor, ball = (mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name) for name in ('floor', 'ball'))
    settings = PathTrace(spp=1, bounces=0, jitter=False, outputs=('depth', 'normal', 'albedo', 'segmentation'),
                         materials={('geom', 'floor'): PathMaterial.diffuse((RHO, RHO, RHO)),
                                    ('geom', 'ball'): PathMaterial.diffuse(BALL_ALBEDO)})
    origin, direction, valid = centre_rays(model, poses)
    assert valid.all() and (direction[..., 2] < 0).all()
    on_ball = sphere_pixels(model, poses, BALL_CENTRE, BALL_RADIUS, margin=.98)
    on_floor = ~sphere_pixels(model, poses, BALL_CENTRE, BALL_RADIUS, margin=1.02)
    assert on_ball.sum() >= 4 and on_floor.sum() >= 4

    t_floor = -origin[..., 2] / direction[..., 2]
    offset = origin - BALL_CENTRE
    along = np.sum(offset * direction, axis=-1)
    reach = np.sqrt(np.maximum(along**2 - np.sum(offset * offset, axis=-1) + BALL_RADIUS**2, 0.))
    t_ball = -along - reach
    t = np.where(on_ball, t_ball, t_floor)
    point = origin + t[..., None] * direction
    forward = -poses[3][:, :, None, None, :, 2]
    depth = t * np.sum(direction * forward, axis=-1)
    normal = np.where(on_ball[..., None], (point - BALL_CENTRE) / BALL_RADIUS, (0., 0., 1.))

    images = reference(model, poses, settings)
    assert tuple(images) == settings.outputs
    for mask, geom, albedo in ((on_ball, ball, BALL_ALBEDO), (on_floor, floor, (RHO, RHO, RHO))):
        np.testing.assert_array_equal(images['segmentation'][mask], geom)
        np.testing.assert_allclose(images['depth'][mask], depth[mask], rtol=1e-5)
        np.testing.assert_allclose(images['normal'][mask], normal[mask], rtol=0, atol=1e-5)
        np.testing.assert_allclose(images['albedo'][mask], np.broadcast_to(albedo, images['albedo'][mask].shape),
                                   rtol=1e-6)


# Denoising, tone mapping and the sample counter.

HORIZON_XML = '''<mujoco><worldbody>
  <camera name="ahead" pos="0 0 1" xyaxes="1 0 0 0 0 1" fovy="60" resolution="8 6"/>
  <geom name="floor" type="plane" size="0 0 1"/>
</worldbody></mujoco>'''


def test_denoised_converged_image_stays_within_one_percent():
    """Denoising a converged image keeps it within 1 percent of the raw image.

    The camera looks at the horizon: the lower rows see the Lambert plane under a uniform sky, which is exactly
    ``rho`` times the sky at every sample, the upper rows the sky itself. Both regions are flat and the filter
    never mixes hits with misses, so the denoised image equals the raw one up to rounding.
    """
    model, poses = setup(HORIZON_XML)
    _, direction, valid = centre_rays(model, poses)
    ground = direction[..., 2] < 0
    assert valid.all() and ground.any() and (~ground).any()
    settings = PathTrace(spp=2, bounces=1, jitter=False, background=BACKGROUND, materials=FLOOR, denoise=Denoise(),
                         outputs=('linear', 'denoised'))
    images = reference(model, poses, settings)
    linear, denoised = images['linear'], images['denoised']
    expected = np.where(ground[..., None], RHO * np.asarray(BACKGROUND), np.asarray(BACKGROUND))
    np.testing.assert_allclose(linear, expected, rtol=1e-6, atol=0)
    assert denoised.shape == linear.shape and np.isfinite(denoised).all()
    np.testing.assert_allclose(denoised, linear, rtol=.01, atol=0)


def test_tonemap_none_is_the_plain_srgb_encoding():
    """``tonemap='none'`` leaves the display images the sRGB encoding of the linear images, as without the field."""
    model, poses = setup(PLANE_XML.format(light=LAMP))
    plain = reference(model, poses, PathTrace(**PASS_SETTINGS, exposure=8.))
    none = reference(model, poses, PathTrace(**PASS_SETTINGS, exposure=8., tonemap='none', denoise=Denoise()))
    np.testing.assert_array_equal(film.tonemap(plain['linear'], 'none'), plain['linear'])
    np.testing.assert_array_equal(none['linear'], plain['linear'])
    np.testing.assert_array_equal(none['srgb'], plain['srgb'])
    np.testing.assert_array_equal(none['srgb'], film.encode_srgb(none['linear']))
    np.testing.assert_array_equal(none['denoised_srgb'], film.encode_srgb(none['denoised']))


def test_first_sample_leaves_a_noise_free_image_unchanged():
    """A render without noise (a Lambert plane under a uniform sky) is the same for any first sample counter,
    though every random number (jitter, scattering) changes."""
    model, poses = setup(PLANE_XML.format(light=''))
    settings = PathTrace(spp=2, bounces=1, background=BACKGROUND, materials=FLOOR)
    head = reference(model, poses, settings)['linear']
    later = reference(model, poses, settings, first_sample=1000)['linear']
    np.testing.assert_allclose(head, np.broadcast_to(RHO * np.asarray(BACKGROUND), head.shape), rtol=1e-6)
    np.testing.assert_allclose(later, head, rtol=1e-6, atol=0)


def test_first_sample_changes_only_the_noise():
    """Frames that start at another sample counter differ pixel by pixel but have the same mean within 3%."""
    model, poses = setup(MIS_XML, qpos=(None,) * MIS_ENVS)
    settings = PathTrace(spp=32, bounces=1, background=(0., 0., 0.), materials=MIS_MATERIALS)
    head = reference(model, poses, settings)['linear']
    tail = reference(model, poses, settings, first_sample=settings.spp)['linear']
    assert not np.array_equal(head, tail)
    assert np.isfinite(tail).all() and (tail >= 0).all()
    mean = float(head.mean())
    assert mean > .1
    assert abs(float(tail.mean()) - mean) <= .03 * mean


# Simulator variants: tiny renders of the kernel path against the closed forms.


@pytest.mark.simulator
def test_kernel_white_furnace_in_constant_environment():
    """The kernel render of the constant-environment furnace (surface sampling, no roulette) is 1 everywhere."""
    model, poses = setup(furnace_xml(4, 3), dtype=np.float32)
    assert sphere_pixels(model, poses, (0., 0., 0.), 1.).any()
    settings = white_ball(spp=1, bounces=2, rr_depth=64, light_sampling=False)
    linear = render(model, poses, settings, device='simulator')['linear']
    assert linear.shape == (1, 1, 3, 4, 3)
    np.testing.assert_allclose(linear, 1., rtol=0, atol=1e-4)


@pytest.mark.simulator
def test_kernel_sun_on_a_diffuse_plane():
    """The kernel render of a small sun on the Lambert plane gives albedo / pi * E * cos within 2 percent."""
    model, poses = setup(PLANE_XML.format(light=''), dtype=np.float32)
    settings = PathTrace(spp=1, bounces=1, jitter=False, materials=FLOOR,
                         lights=(PathLight.sun(SUN_DIRECTION, IRRADIANCE, .53),))
    linear = render(model, poses, settings, device='simulator')['linear']
    assert linear.shape == (1, 1, 6, 8, 3) and np.isfinite(linear).all()
    np.testing.assert_allclose(linear, np.broadcast_to(sun_on_plane(.53), linear.shape), rtol=.02, atol=0)
