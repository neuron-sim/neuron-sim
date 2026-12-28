"""The render selections that a host pass composes, on device "trainium".

Until 2026-12-28 attach refused on trainium every lighting insert, texture lookup, clip, multisampling and the
environment_light term ("the lighting step runs as its kernel there"). The passes that compose them run their
references on the host on the simulator (``RenderChain.host``); on trainium the launcher now runs such a pass between
the resident passes (``launcher._run_host_pass``): it reads a host copy of the resident batch, with the images of the
current frame, and puts its images back into the frame as stored batches the next pass reads, or publishes them.
The operators the pass composes launch their kernels on the NeuronCore (``statics.device`` holds 'trn').

``compare`` runs each case of ``test_host_passes_on_device`` on trainium with the checks of its ``check``: the
operator's kernel builds, its NumPy reference is never called, every routed call and every launch is on 'trn', and
on the inputs the pass gave it the kernel's result matches the reference within the operator's kernel-test bound
(16 float32 eps relative to 1 + |reference|). Next to it the same case steps on the simulator: after every step the
published images (for the term, its frame) are the simulator's bit for bit; the same kernels run on the same inputs,
the trainium images going through the resident batch.

Still refused on trainium, each with its reason (``Options._trainium_refusals``, ``Options._shadow_device``): shadow
maps (with them the cascade fits of ``test_host_passes_on_device``), spotlight='shadow_map', clip next to shadows,
and the projector_light term (``test_projector_light``).

The simulator tests run ``compare`` on ``tests.support.simulated_trainium``; ``tests/chip/render/
test_host_passes_resident.py`` runs it on a NeuronCore.
"""

import numpy as np
import pytest

from neuron_sim.render.solver import Options
from neuron_sim.runtime.render_chain import IMAGES
from neuron_sim.sim import Sim
from tests.render.wiring import test_host_passes_on_device as cases
from tests.render.wiring.test_material_atlas import coordinates

# the cases that need shadow maps, which trainium refuses
MAPS = ('shadow_camera_union', 'shadow_stable_cascades')
CASES = tuple(case for case in sorted(cases.CASES) if case not in MAPS)
STEPS = 2


def compare(case, device, exact=True):
    """``STEPS`` steps of ``case`` on ``device`` (``'trn'``) with ``cases.check``, next to the same case on the
    simulator: the published images (or the term's frame) after every step bit for bit equal (``exact``, on the
    simulated trainium), or within the bound of ``cases._agree`` (on a chip, whose compiled kernels round apart
    from the NKI simulator)."""
    _, frames = cases.check(case, device, steps=STEPS)
    (source, options), _, _ = cases.CASES[case]
    other = cases._simulated(source, options, 'sim')
    for step, frame in enumerate(frames):
        other.step()
        for name, value in cases._published(other, case).items():
            if exact:
                np.testing.assert_array_equal(frame[name], value, err_msg=f'{case} step {step} {name}')
            else:
                cases._agree(f'{case} {name}', {name: frame[name]}, {name: value})


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_host_pass_on_simulated_trainium(case):
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        compare(case, 'trn')
    assert runtime.operators


@pytest.mark.simulator
def test_host_pass_record_and_resident_neighbours():
    """The pass with the selection runs on the host, the other passes of the chain as resident kernels."""
    from tests.support.simulated_trainium import trainium

    (source, options), _, _ = cases.CASES['light_profile']
    with trainium() as runtime:
        sim = cases._simulated(source, options, 'trn')
        sim.step()
        records = {record['segment']: record['execution'] for record in sim.last_run()['steps']}
    assert records['render_light_step'] == 'host'
    assert records['raster'] == 'chip'
    assert 'render_light_step' not in runtime.executed


@pytest.mark.simulator
@pytest.mark.parametrize('case', MAPS)
def test_shadow_maps_stay_refused_on_trainium(case):
    from tests.support.simulated_trainium import trainium

    (source, options), _, _ = cases.CASES[case]
    with trainium(), pytest.raises(NotImplementedError, match='not available on device trainium'):
        Sim(source, 2, 'trainium').attach(options)


@pytest.mark.simulator
@pytest.mark.parametrize('options, match', [
    (dict(lighting=True, spotlight='shadow_map'), "spotlight='shadow_map'"),
    (dict(texture=coordinates(), outputs=IMAGES, shadows=True, clip=cases.CLIP), 'clipping next to shadows'),
])
def test_refusals_keep_their_reasons(options, match):
    from tests.support.simulated_trainium import trainium

    with trainium(), pytest.raises(NotImplementedError, match=match):
        Sim(cases.SCENE, 2, 'trainium').attach(Options(**options))


def test_every_case_is_compared_or_refused():
    assert set(CASES) | set(MAPS) == set(cases.CASES)
