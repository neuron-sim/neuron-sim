"""Pattern projectors switched on as a render term: projector_light's light is added to the frame after every step."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose as close
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.wiring import shadow_maps
from neuron_sim.runtime import executor
from tests.render.wiring.test_light_profile import attached, published
from tests.render.wiring.test_raster_clip import simulated
from tests.render.wiring.test_shadow_depth_pass import SIZE

BIAS = .002
PROJECTOR = dict(
    light_xpos=np.array([[.1, .1, 3.]], np.float32), light_xmat=np.eye(3, dtype=np.float32)[None],
    light_projection=shadow_maps.perspective(np.tan(np.deg2rad(35.)), np.array([.5]), np.array([6.]))
    .astype(np.float32),
    near=np.array([.5], np.float32), far=np.array([6.], np.float32),
    light_diffuse=np.array([[1.2, 1., .8]], np.float32), light_specular=np.array([[.2, .2, .2]], np.float32),
    texture=np.array([[[[1, .2, .2], [.2, 1, .2]], [[.2, .2, 1], [1, 1, 1]]]], np.float32),
)


def projected(sim, images, hit, size=SIZE):
    """projector_light of ``PROJECTOR`` on the published surface, shadows on a ``size`` shadow_depth_pass map."""
    model = sim._model.cast(np.float32)
    nenv = hit.valid.shape[0]
    tri = shadow_maps.triangles(model, SimpleNamespace(**images), np.float32)
    xpos = np.broadcast_to(PROJECTOR['light_xpos'], (nenv, 1, 3))
    xmat = np.broadcast_to(PROJECTOR['light_xmat'], (nenv, 1, 3, 3))
    view = shadow_maps._look(xmat.swapaxes(-1, -2), xpos).astype(np.float32)
    near, far = (np.broadcast_to(PROJECTOR[name], (nenv, 1)) for name in ('near', 'far'))
    maps = ops.reference('shadow_depth_pass')(
        tri, view, np.broadcast_to(PROJECTOR['light_projection'], view.shape), near, far,
        np.ones(tri.shape[:2], bool), size, size).depth
    return ops.reference('projector_light')(
        hit.position, images['raster_normal'], hit.view, hit.valid, hit.base_rgb, hit.specular, hit.shininess,
        light_xpos=xpos, light_xmat=xmat, light_projection=PROJECTOR['light_projection'],
        light_diffuse=PROJECTOR['light_diffuse'], light_specular=PROJECTOR['light_specular'],
        texture=PROJECTOR['texture'], depth=maps, bias=np.float32(BIAS))


def test_projector_light_term():
    sim = attached(terms=(ops.Use('projector_light', **PROJECTOR),), shadow_size=SIZE, shadow_bias=(BIAS, 0., 0.))
    for _ in range(2):
        sim.step()
        images, hit = published(sim)
        added = projected(sim, images, hit)
        assert np.any(added.projected) and np.any(added.shadow.visibility[added.projected] == 0)
        actual = sim.solver('render').read('render_rgb', 'render_depth', 'render_geomid')
        close(actual['render_rgb'], images['raster_rgb'] + added.rgb, rtol=1e-5, atol=1e-6)
        equal(actual['render_depth'], images['raster_depth'])
        equal(actual['render_geomid'], images['raster_geomid'])


@pytest.mark.simulator
def test_projector_light_term_on_the_simulator(monkeypatch):
    """On the simulator the maps (shadow_depth_pass's band form) and the shading (projector_light's taps form, on
    tiles of pixels) are kernels at the default shadow_size (256 texels a side), launched on the simulator; the
    NumPy references are not called, and the added light matches the reference on the published surface (2026-12-28:
    both were NumPy references on the host, the whole-map kernels did not fit on-chip memory)."""
    launched = []
    launch = executor.launch

    def recorded(kernel, *args):
        launched.append((kernel.segment, executor.current()))
        return launch(kernel, *args)

    monkeypatch.setattr(executor, 'launch', recorded)
    references = {name: ops.reference(name) for name in ('shadow_depth_pass', 'projector_light')}
    for name, function in references.items():
        module = ops.locate(name, 'reference')
        monkeypatch.setattr(module, function.__name__, lambda *args, _name=name, **kwargs: pytest.fail(_name))
    sim = simulated(terms=(ops.Use('projector_light', **PROJECTOR),), shadow_bias=(BIAS, 0., 0.))
    sim.step()
    monkeypatch.undo()
    images, hit = published(sim)
    actual = sim.solver('render').read('render_rgb')['render_rgb']
    assert {('shadow_depth_pass', 'sim'), ('projector_light', 'sim')} <= set(launched)
    size = sim._model.stat['render_wiring']['shadow_size']
    assert size == 256
    added = projected(sim, images, hit, size)
    assert np.any(added.projected) and np.any(added.shadow.visibility[added.projected] == 0)
    close(actual, images['raster_rgb'] + added.rgb, rtol=1e-5, atol=1e-6)
