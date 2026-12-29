"""The inserts, variants and terms the host render passes compute launch their kernels on the Sim's device
(2026-12-28: they ran the NumPy references on every device).

On the simulator the raster, lighting and texture passes with a selection only their references compose run on the
host (``RenderChain.host``), as does the shadow step's host form; the operators they call inside now run on the
Sim's device (``statics.device``): the per-pixel ones through ``tiles.run`` on tiles of pixels, raster_clip and
render_instances as their built kernels, the cascade fits and the environment_light term through ``ops.run``.

Each case attaches the selection to a simulator Sim (the scenes and tables of the operators' own wiring tests) and
steps twice. The operator's kernel builds and launches, all launches are on the simulator, its NumPy reference is
never called, and on the inputs the pass gave it the kernel's result matches the reference within the bound of the
operator's kernel tests: 16 float32 eps relative to 1 + |reference| for real outputs, integer and boolean outputs
equal.
"""

import contextlib
import dataclasses
from unittest import mock

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import render_instances as wiring_render_instances
from neuron_sim.runtime import executor
from neuron_sim.runtime.render_chain import IMAGES
from neuron_sim.sim import Sim
from tests.render.wiring.test_camera_distortion import SOURCE
from tests.render.wiring.test_cascade_shadow import BIAS, SPLITS
from tests.render.wiring.test_environment_light import MAP
from tests.render.wiring.test_light_profile import PROFILE
from tests.render.wiring.test_material_atlas import TABLES as ATLAS_TABLES
from tests.render.wiring.test_material_atlas import coordinates
from tests.render.wiring.test_material_layer_blend import LAYERS
from tests.render.wiring.test_raster_clip import CLIP, posed
from tests.render.wiring.test_shadow_depth_pass import LAMP, SCENE, SIZE
from tests.render.wiring.test_surface_decal import DECALS
from tests.render.wiring.test_texture_anisotropic import TABLES as ANISOTROPIC_TABLES
from tests.render.wiring.test_texture_sequence import TABLES as SEQUENCE_TABLES
from tests.render.wiring.test_texture_tile_set import TABLES as TILE_TABLES
from tests.render.wiring.test_texture_triplanar import TABLES as TRIPLANAR_TABLES
from tests.render.wiring.test_two_sided_material import TWO_SIDED

LIMIT = 16 * np.finfo(np.float32).eps


def _lit(**options):
    return SCENE, Options(lighting=True, **options)


def _textured(lookup, tables):
    return SCENE, Options(texture=coordinates(), outputs=IMAGES, texture_lookup=lookup, texture_tables=tables)


def _cascade(fit):
    return SCENE, Options(shadows=True, shadow_size=SIZE, shadow_map='cascade', shadow_bias=(BIAS, 0., 0.),
                          cascade={'splits': SPLITS, 'fit': fit})


# case: (scene and Options, operators launched through ops.run, operators launched as built kernels)
CASES = {
    'light_profile': (_lit(light_profiles={LAMP: PROFILE}), ('light_profile',), ()),
    'material_layer_blend': (_lit(layers=LAYERS), ('material_layer_blend',), ()),
    'surface_decal': (_lit(decals=DECALS), ('surface_decal',), ('render_instances',)),
    'two_sided_material': (_lit(two_sided=TWO_SIDED), ('two_sided_material',), ()),
    'render_msaa_resolve': (_lit(samples=2), ('render_msaa_resolve',), ()),
    'raster_clip': (_lit(clip=CLIP), (), ('raster_clip',)),
    'material_atlas': (_textured('atlas', ATLAS_TABLES), ('material_atlas',), ()),
    'texture_tile_set': (_textured('tile_set', TILE_TABLES), ('texture_tile_set',), ()),
    'texture_triplanar': (_textured('triplanar', TRIPLANAR_TABLES), ('texture_triplanar',), ()),
    'texture_sequence': (_textured('sequence', SEQUENCE_TABLES), ('texture_sequence',), ()),
    'texture_anisotropic': (_textured('anisotropic', ANISOTROPIC_TABLES), ('texture_anisotropic',), ()),
    'shadow_stable_cascades': (_cascade('stable'), ('shadow_stable_cascades',), ()),
    'shadow_camera_union': (_cascade('union'), ('shadow_camera_union',), ()),
    'environment_lighting': ((SOURCE, Options(lighting=True, terms=(ops.Use('environment_light', **MAP),))),
                             ('environment_lighting',), ()),
}
# the NumPy reference each routed operator replaces (environment_lighting is the kernel form of environment_light)
REFERENCES = {'environment_lighting': 'environment_light'}


def _simulated(source, options, device='sim'):
    sim = Sim(source, nenv=2, device=device)
    sim.write(qvel=np.tile(np.linspace(.2, .6, sim._model.nv, dtype=np.float32), (2, 1)))
    sim.attach(options)
    return sim


def _fields(value):
    """``{name: array}`` of an operator result: a record, a dict or a plain tuple of arrays."""
    if isinstance(value, dict):
        return value
    if dataclasses.is_dataclass(value):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    if hasattr(value, '_fields'):
        fields = {}
        for name, item in zip(value._fields, value, strict=True):
            fields.update({f'{name}.{key}': array for key, array in _fields(item).items()}
                          if isinstance(item, tuple) else {name: item})
        return fields
    if isinstance(value, tuple):
        return {str(index): item for index, item in enumerate(value)}
    return {'0': value}


def _agree(name, actual, expected):
    """The kernel's ``actual`` result against the reference's ``expected``, field by field, within the bound."""
    actual, expected = _fields(actual), _fields(expected)
    if name == 'environment_lighting':
        expected = dict(zip(('diffuse', 'specular', 'rgb', 'hit'), expected.values(), strict=True))
    assert expected.keys() <= actual.keys(), (name, actual.keys(), expected.keys())
    for field, target in expected.items():
        value, target = np.asarray(actual[field]), np.asarray(target)
        assert value.shape == target.shape, (name, field, value.shape, target.shape)
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value.astype(target.dtype), target, err_msg=f'{name} {field}')
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(value), finite, err_msg=f'{name} {field}')
        error = np.abs(value[finite].astype(np.float64) - target[finite])
        ratio = error / ((1 + np.abs(target[finite].astype(np.float64))) * LIMIT)
        assert ratio.max(initial=0) <= 1, (name, field, ratio.max())


@pytest.mark.simulator
@pytest.mark.parametrize('case', sorted(CASES))
def test_host_pass_operator_on_simulator(case):
    check(case, 'sim')


@pytest.mark.simulator
def test_host_pass_operator_on_simulator_inside_a_trainium_block():
    """The simulator case inside ``using('trn')``, as the chip rerun runs it (2026-12-29 chip run: the step's physics
    launches recorded the block's 'trn' next to the pass's 'sim'); its launches run on the simulated trainium."""
    from tests.support.simulated_trainium import trainium

    with trainium(), executor.using('trn'):
        check('raster_clip', 'sim')


def check(case, device, steps=2):
    """Step the case ``steps`` times on ``device`` (``'sim'`` or ``'trn'``) with the checks of the module docstring;
    returns the Sim and the published images (or the term's frame) after every step."""
    (source, options), entries, built = CASES[case]
    sim = _simulated(source, options, device)
    frames = []
    run, build, launch, place = ops.run, ops.build, executor.launch, wiring_render_instances.place
    calls, kernels, launches, placed = [], [], [], []

    def run_recorded(name, *args, device='reference', **kwargs):
        result = run(name, *args, device=device, **kwargs)
        if name in entries:
            calls.append((name, args, kwargs, device, result))
        return result

    def build_recorded(name, *args, **kwargs):
        if name in built:
            kernels.append(name)
        return build(name, *args, **kwargs)

    def launch_recorded(kernel, *args):
        launches.append((getattr(kernel, 'segment', None), executor.current()))
        return launch(kernel, *args)

    def place_recorded(*args, **kwargs):
        result = place(*args, **kwargs)
        placed.append((args, kwargs, result))
        return result

    # the posed state is read from the host batch; on trainium the batch is resident, and its images are compared
    # with the simulator's, which this check covers
    clip = case == 'raster_clip' and device == 'sim'
    for _ in range(steps):
        before = posed(sim) if clip else None
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(ops, 'run', run_recorded))
            stack.enter_context(mock.patch.object(ops, 'build', build_recorded))
            stack.enter_context(mock.patch.object(executor, 'launch', launch_recorded))
            stack.enter_context(mock.patch.object(wiring_render_instances, 'place', place_recorded))
            if device == 'sim':
                # A simulator Sim's step launches its physics kernels with no device of its own, on the enclosing
                # one: the simulator, except in the chip rerun (tests/chip/render/test_host_passes_on_device.py),
                # whose module runs in using('trn') and sends every launch to the core whatever the block selects.
                # The step runs in using('sim') so the launches record the device the Sim and its passes select.
                stack.enter_context(executor.using('sim'))
            references = []
            for name in (*entries, *built):
                module = ops.locate(REFERENCES.get(name, name), 'reference')
                function = ops.reference(REFERENCES.get(name, name)).__name__
                references.append(stack.enter_context(
                    mock.patch.object(module, function, wraps=getattr(module, function))))
            sim.step()
        assert all(counter.call_count == 0 for counter in references), [c.call_count for c in references]
        if clip:
            expected = ops.reference('raster_clip')(sim._model, before, CLIP)
            images = sim.read('raster_depth', 'raster_geomid')
            np.testing.assert_array_equal(images['raster_geomid'], expected.raster_geomid)
            _agree(case, {'depth': images['raster_depth']}, {'depth': expected.raster_depth})
        frames.append(_published(sim, case))
    assert {name for name, *_ in calls} == set(entries), calls
    assert all(called == device for *_, called, _ in calls)
    assert set(kernels) == set(built), kernels
    segments = {segment for segment, _ in launches}
    assert set(entries) | set(built) <= segments | {'environment_lighting'}, segments
    assert launches and {launched for _, launched in launches} == {device}, launches
    for name, args, kwargs, _, result in calls:
        expected = ops.reference(REFERENCES.get(name, name))(*args, **kwargs)
        _agree(name, result, expected)
    for args, kwargs, result in placed:
        _, called, xpos, xmat, table, visible = (*args, *kwargs.values())
        assert called == device
        expected = ops.reference('render_instances')(xpos, xmat, visible=visible, **table)
        _agree('render_instances', result, expected)
    rgb = 'render_rgb' if case == 'environment_lighting' else 'raster_rgb'
    assert all(np.isfinite(state[rgb]).all() for state in frames)
    return sim, frames


def _published(sim, case):
    """The published images, and for the environment_light term the frame it wrote."""
    if case == 'environment_lighting':
        return sim.solver('render').read('render_rgb')
    return sim.read(*IMAGES)
