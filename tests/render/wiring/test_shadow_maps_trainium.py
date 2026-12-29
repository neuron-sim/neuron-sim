"""Shadow maps on device "trainium" (2026-12-28: attach refused them there, with spotlight='shadow_map', the
projector_light term, the cascade fits and clip next to shadows: the map kernels did not fit a partition at the
default shadow_size, so the maps ran as NumPy references on the host on cpu and the simulator only).

The maps now run as kernels at any shadow_size (``render.wiring.shadow_taps``). On trainium a step with a shadow map
runs the shadow step on the host between the resident segments (``step_shadow.declare(..., device='trn')``,
``Implementation.host_trainium``): the simulator's local plan, its pose, ray, map and shading kernels launched on the
NeuronCore; with clip planes or a fitted cascade its host form, as on the simulator. spotlight='shadow_map' and the
projector_light term launch their map kernels from the lighting pass on the host and the term.

Each case steps a trainium Sim (``tests.support.simulated_trainium``) next to a simulator Sim at the default
shadow_size of 256 on 16 x 8 images: after every step the published shadow fields (or images) are the simulator's bit
for bit, the kernels launched as standalone launches on the device, and the shadow step ran on the host. Without a
shadow map the resident shadow program still ray-traces (no host step). ``tests/chip/render/
test_shadow_maps_resident.py`` runs the cases on a NeuronCore at larger sizes.
"""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.runtime import plan
from neuron_sim.sim import Sim
from tests.render.wiring.test_projector_light import PROJECTOR

SCENE = """<mujoco>
  <option gravity="0 0 0" timestep="0.01"><flag contact="disable"/></option>
  <worldbody>
    <light name="sun" type="directional" dir=".1 .05 -1" diffuse=".6 .6 .6" specular="0 0 0"/>
    <light name="spot" type="spot" pos=".3 -.2 3" dir="0 0 -1" cutoff="50" diffuse=".5 .4 .3" specular="0 0 0"/>
    <light name="lamp" type="point" pos="-.4 .3 2.5" diffuse=".3 .4 .5" specular="0 0 0"/>
    <camera name="high" pos="0 -2.5 2.5" xyaxes="1 0 0 0 .7 .7" resolution="16 8" fovy="60"/>
    <geom name="ground" type="plane" size="2 2 .1" rgba=".7 .7 .7 1"/>
    <body pos="0 0 1">
      <joint type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <geom name="blocker" type="box" size=".3 .3 .05" rgba=".8 .3 .2 1"/>
    </body>
  </worldbody>
</mujoco>"""
CLIP = np.array([[.5, 6.]])
SHADOW = ('shadow_visibility', 'shadow_ray_geomid', 'shadow_geomid', 'shadow_position', 'shadow_rgb')


def _shadows(shadow_map, **options):
    return dict(shadows=True, shadow_map=shadow_map, **options)


def uv(height=8, width=16, nenv=2):
    """Texture coordinates of the scene's one camera, ``height`` x ``width`` pixels."""
    return np.random.default_rng(5).uniform(-.1, 1.1, (nenv, 1, height, width, 2)).astype(np.float32)


def _textured(**options):
    return dict(texture=uv(), shadows=True, clip=CLIP, **options)


SPLITS = (.5, 3., 8.)
# case: Options fields, at the default shadow_size of 256
CASES = {
    'filter': _shadows('filter', shadow_bias=(.002, 0., 0.)),
    'receiver': _shadows('filter', shadow_bias=(.002, .01, .5)),
    'soft': _shadows('soft', shadow_bias=(.002, 0., 0.), light_size=2.),
    'point': _shadows('point', shadow_bias=(.01, 0., 0.)),
    'cascade': _shadows('cascade', shadow_bias=(.002, 0., 0.), cascade={'splits': SPLITS}),
    'stable': _shadows('cascade', shadow_bias=(.002, 0., 0.), cascade={'splits': SPLITS, 'fit': 'stable'}),
    'union': _shadows('cascade', shadow_bias=(.002, 0., 0.), cascade={'splits': SPLITS, 'fit': 'union'}),
    'clip': _textured(),
    'clip_filter': _textured(shadow_map='filter', shadow_bias=(.002, 0., 0.)),
    'spotlight': dict(lighting=True, spotlight='shadow_map', shadow_bias=(.002, 0., 0.)),
    'projector': dict(lighting=True, terms=(ops.Use('projector_light', **PROJECTOR),), shadow_bias=(.002, 0., 0.)),
}
STEPS = 2


def simulated(case, device, scene=SCENE, nenv=2, **changes):
    sim = Sim(scene, nenv=nenv, device=device)
    sim.write(qvel=np.linspace(.2, .6, nenv, dtype=np.float32)[:, None])
    sim.attach(Options(**{**CASES[case], **changes}))
    return sim


def published(sim, case):
    """The fields the case publishes: the shadow fields, the lit frame, or the term's frame."""
    if case == 'spotlight':
        return sim.read('raster_rgb')
    if case == 'projector':
        return sim.solver('render').read('render_rgb')
    return sim.solver('render').read(*SHADOW)


def compare(case, exact=True, steps=STEPS, scene=SCENE, **changes):
    """``steps`` steps of ``case`` on trainium next to the simulator: the published fields after every step bit for
    bit equal (``exact``, the simulated trainium), else within 16 float32 eps relative to 1 + |simulator| for real
    fields and equal integer fields (a chip, whose compiled kernels round apart from the NKI simulator); boolean
    visibility may differ where the map fraction is within that bound of zero."""
    device, simulator = simulated(case, 'trn', scene, **changes), simulated(case, 'sim', scene, **changes)
    for step in range(steps):
        device.step()
        simulator.step()
        if case not in ('spotlight', 'projector'):
            records = {record['segment']: record['execution'] for record in device.last_run()['steps']}
            assert records.get('step_shadow') == 'host', records
        got, want = published(device, case), published(simulator, case)
        for name, value in want.items():
            message = f'{case} step {step} {name}'
            if exact:
                np.testing.assert_array_equal(got[name], value, err_msg=message)
            elif value.dtype.kind == 'f':
                ratio = np.abs(got[name].astype(np.float64) - value) / (1 + np.abs(value.astype(np.float64)))
                assert ratio.max() <= 16 * np.finfo(np.float32).eps, message
            elif value.dtype == bool:
                assert np.mean(got[name] == value) >= .98, message
            else:
                np.testing.assert_array_equal(got[name], value, err_msg=message)
        if 'shadow_visibility' in want:
            lit = want['shadow_visibility']
            assert lit.any() and not lit.all()
    return device


def against_cpu(case, scene, steps=STEPS, agree=.98, **changes):
    """``steps`` steps of ``case`` on trainium next to cpu (the NumPy references) at sizes the simulator is too slow
    for, with the criterion of tests/render/lighting/test_step_shadow_maps.py: at least ``agree`` of the shadow
    fields (visibility, geom ids) equal, or of the lit pixels within 1e-3 for the lit frames."""
    device, reference = simulated(case, 'trn', scene, **changes), simulated(case, 'cpu', scene, **changes)
    for step in range(steps):
        device.step()
        reference.step()
        got, want = published(device, case), published(reference, case)
        for name in want.keys() & {'shadow_visibility', 'shadow_ray_geomid', 'shadow_geomid'}:
            assert np.mean(got[name] == want[name]) >= agree, f'{case} step {step} {name}'
        for name in want.keys() & {'raster_rgb', 'render_rgb'}:
            near = np.abs(got[name].astype(np.float64) - want[name]) <= 1e-3
            assert np.mean(near) >= agree, f'{case} step {step} {name}'


def test_chip_full_size_cases_are_valid_options():
    """Every case of the chip test at full size is an Options the render solver accepts (2026-12-29: the chip run
    passed shadow_size=1024 to 'clip', which renders no map, and Options refused it before anything ran)."""
    from tests.chip.render.test_shadow_maps_resident import FULL_SIZE, full_size

    for param in FULL_SIZE:
        case, size = param.values
        Options(**{**CASES[case], **full_size(case, size)})


@pytest.mark.simulator
@pytest.mark.parametrize('case', sorted(CASES))
def test_shadow_maps_on_simulated_trainium(case):
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        compare(case)
    assert runtime.operators


@pytest.mark.simulator
def test_ray_traced_shadows_stay_resident():
    """Without a shadow map, clip or a fitted cascade the shadow step is the resident program, as before."""
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        sim = Sim(SCENE, nenv=2, device='trn')
        sim.attach(Options(shadows=True))
        shadow = next(item for item in plan.declarations(sim._model)
                      if isinstance(item, plan.StepExtension) and item.binding.segment == 'step_shadow')
        assert shadow.implementation is None
        sim.step()
    assert not runtime.operators
    assert all(record['execution'] != 'host' for record in sim.last_run()['steps']
               if record['segment'] == 'step_shadow')
