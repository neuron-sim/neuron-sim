"""Render passes and the shadow step on the host on the simulator, for selections only their references compute."""

from dataclasses import replace

import pytest

from neuron_sim.render.lighting import step_lighting
from neuron_sim.render.solver import Options
from neuron_sim.runtime import plan
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.sim import Sim
from tests.render.wiring.test_material_atlas import TABLES, coordinates
from tests.render.wiring.test_raster_clip import CLIP
from tests.render.wiring.test_shadow_depth_pass import SCENE


def declared(device, **options):
    """The render chain and the shadow step a Sim on ``device`` declares for ``options``."""
    sim = Sim(SCENE, nenv=2, device=device)
    sim.attach(Options(**options))
    items = plan.declarations(sim._model)
    chain = next((item for item in items if isinstance(item, RenderChain)), None)
    shadow = next((item for item in items if isinstance(item, plan.StepExtension)
                   and item.binding.segment == 'step_shadow'), None)
    return chain, shadow


@pytest.mark.parametrize('options, passes', [
    (dict(lighting=True), ()),
    (dict(lighting=True, clip=CLIP), ('raster',)),
    (dict(lighting=True, samples=2), ('render_light_step',)),
    (dict(lighting=True, spotlight='shadow_map'), ('render_light_step',)),
    (dict(lighting=True, clip=CLIP, samples=2), ('raster', 'render_light_step')),
    # attach on the simulator builds the texture kernel for one tile to check the table fits (capacity.check)
    pytest.param(dict(texture=coordinates(), texture_lookup='atlas', texture_tables=TABLES), ('render_texture_step',),
                 marks=pytest.mark.simulator),
])
def test_host_passes_on_the_simulator(options, passes):
    chain, _ = declared('sim', **options)
    assert chain.host == passes
    numpy_ref, _ = declared('reference', **options)
    assert numpy_ref.host == ()


def test_shadow_step_host_form_on_the_simulator():
    _, shadow = declared('sim', shadows=True)
    assert shadow.implementation is None
    _, shadow = declared('sim', shadows=True, shadow_map='cascade', cascade={'splits': (.5, 3., 8.), 'fit': 'stable'})
    assert shadow.implementation.host
    _, shadow = declared('sim', texture=coordinates(), shadows=True, clip=CLIP)
    assert shadow.implementation.host
    _, shadow = declared('reference', texture=coordinates(), shadows=True, clip=CLIP)
    assert shadow.implementation is None


def test_host_passes_belong_to_the_chain():
    with pytest.raises(ValueError, match='host passes outside'):
        replace(step_lighting.LIGHTING, host=('render_texture_step',)).validate(Sim(SCENE)._model)
