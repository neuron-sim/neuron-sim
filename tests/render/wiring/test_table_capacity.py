"""The tables of the render selections are checked against on-chip memory at attach (2026-12-28: a table larger than
one partition raised ``CapacityError`` at the first step on the simulator, from the kernel build of the first tile).

``wiring.capacity.check`` binds each operator's kernel to one tile of placeholder pixels and the table, and builds it.
On the simulator the tables of the operators' own wiring tests attach (they fit); a table grown past a partition
raises ``CapacityError`` at attach naming the option, with the bytes per partition the step's build gives: with the
check switched off the same Sim raises at its first step with the same number. cpu takes the large tables (the
NumPy references have no such limit). Without the NKI toolchain (faked missing, so on any machine) a simulator Sim
attaches the tables, as it attaches everything else, and its first step raises ``ops.ToolchainMissing`` (2026-12-28:
the attach raised a bare ModuleNotFoundError from the kernel runtime's import of nki).
"""

import re
from unittest import mock

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.render.wiring import capacity
from neuron_sim.sim import Sim
from tests.api.test_first_errors import _without
from tests.render.wiring import test_host_passes_on_device as cases
from tests.render.wiring.test_light_profile import PROFILE
from tests.render.wiring.test_material_atlas import TABLES as ATLAS_TABLES
from tests.render.wiring.test_surface_decal import DECALS
from tests.render.wiring.test_texture_anisotropic import TABLES as ANISOTROPIC_TABLES
from tests.render.wiring.test_texture_sequence import TABLES as SEQUENCE_TABLES

# the operators whose tables the check builds, by their case in test_host_passes_on_device
CHECKED = ('light_profile', 'surface_decal', 'material_atlas', 'texture_tile_set', 'texture_triplanar',
           'texture_sequence', 'texture_anisotropic')


def _grown(atlas):
    """``atlas`` with its first level padded to 160 x 160 texels (307,200 bytes as float32); the rectangles stay."""
    first = np.asarray(atlas[0], np.float32)
    return (np.pad(first, ((0, 160 - first.shape[0]), (0, 160 - first.shape[1]), (0, 0))), *atlas[1:])


def _large(name):
    """``(scene, Options, option named in the message)`` of the case ``name`` with its table grown past a
    partition."""
    (scene, options), _, _ = cases.CASES[name]
    if name == 'light_profile':
        lamp, = options.light_profiles
        profile = np.tile(PROFILE, (29, 22))                   # 261 x 264: the kernel needs about 280 kB
        return scene, _replace(options, light_profiles={lamp: profile}), 'light_profiles'
    if name == 'surface_decal':
        return scene, _replace(options, decals={**DECALS, 'atlas': list(_grown(DECALS['atlas']))}), 'decals'
    tables = {'material_atlas': ATLAS_TABLES, 'texture_anisotropic': ANISOTROPIC_TABLES}.get(name)
    if tables is not None:
        return scene, _replace(options, texture_tables={**tables, 'atlas': _grown(tables['atlas'])}), \
            'texture_tables'
    rgb = np.zeros((3, 64, 64, 3), np.uint8)                    # 3 frames x 64 x 64 x 7 channels as float32
    return scene, _replace(options, texture_tables={**SEQUENCE_TABLES, 'rgb': rgb}), 'texture_tables'


def _replace(options, **fields):
    import dataclasses

    return dataclasses.replace(options, **fields)


LARGE = ('light_profile', 'surface_decal', 'material_atlas', 'texture_anisotropic', 'texture_sequence')


def _bytes(error):
    found = re.search(r'(\d+) bytes/partition exceeds 212984', str(error))
    assert found, str(error)
    return int(found.group(1))


@pytest.mark.simulator
@pytest.mark.parametrize('name', CHECKED)
def test_tables_that_fit_attach(name):
    (scene, options), _, _ = cases.CASES[name]
    calls = []
    fits = capacity._fits

    def spy(operator, *args, **kwargs):
        calls.append(operator)
        return fits(operator, *args, **kwargs)

    with mock.patch.object(capacity, '_fits', spy):
        Sim(scene, 2, 'simulator').attach(options)
    assert name in calls


@pytest.mark.simulator
@pytest.mark.parametrize('name', LARGE)
def test_a_large_table_is_refused_at_attach(name):
    from neuron_sim.runtime.conv import CapacityError

    scene, options, field = _large(name)
    sim = Sim(scene, 2, 'simulator')
    with pytest.raises(CapacityError, match=f'render Options.{field}') as caught:
        sim.attach(options)
    assert _bytes(caught.value) > 212984


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['light_profile', 'material_atlas'])
def test_the_attach_check_gives_the_step_build_numbers(name):
    """Without the check the same Sim attaches and its first step raises from the kernel build, with the number of
    bytes the check gave."""
    from neuron_sim.runtime.conv import CapacityError

    scene, options, _ = _large(name)
    with pytest.raises(CapacityError) as at_attach:
        Sim(scene, 2, 'simulator').attach(options)
    sim = Sim(scene, 2, 'simulator')
    with mock.patch.object(capacity, 'check', lambda chosen, device: None):
        sim.attach(options)
    with pytest.raises(CapacityError) as at_step:
        sim.step()
    assert _bytes(at_step.value) == _bytes(at_attach.value)


@pytest.mark.parametrize('name', LARGE)
def test_cpu_takes_large_tables(name):
    scene, options, _ = _large(name)
    Sim(scene, 2, 'cpu').attach(options)


@pytest.mark.parametrize('name', ['material_atlas', 'light_profile'])
def test_without_the_toolchain_attach_defers_to_the_step(monkeypatch, name):
    """No nki: the check builds nothing and attach passes, for a table that fits and for one that does not; the
    first step raises ToolchainMissing with the install command, as a simulator Sim without the toolchain does."""
    _without(monkeypatch, 'nki')
    for scene, options in (cases.CASES[name][0], _large(name)[:2]):
        sim = Sim(scene, 2, 'simulator')
        sim.attach(options)
        with pytest.raises(ops.ToolchainMissing, match=r'pip install "\.\[simulator\]"'):
            sim.step()


def test_a_missing_module_outside_the_toolchain_still_raises(monkeypatch):
    """Only a missing toolchain package skips the check: a broken kernel runtime still raises at attach."""
    monkeypatch.setitem(__import__('sys').modules, 'neuron_sim.runtime.conv', None)
    (scene, options), _, _ = cases.CASES['material_atlas']
    with pytest.raises(ModuleNotFoundError) as caught:
        Sim(scene, 2, 'simulator').attach(options)
    assert not isinstance(caught.value, ops.ToolchainMissing)
