"""Replay the same resident program with NKI or compiled trn2 leaf launches.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import step_extension
from neuron_sim.pbd.core import step_pbd
from neuron_sim.sim import Sim
from neuron_sim.pbd.core import pbd_step_state as ports
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.runtime.test_step_extension_behaviour import ADVANCE, XML
from tests.pbd.core.test_step_pbd_behaviour import _trajectory
from tests.pbd.core.test_pbd_step_entry import _check
from tests.pbd.core.test_pbd_step_state import FRAME, MIXED, edges, scene


@pytest.mark.simulator
def test_model_local_declaration():
    from neuron_sim.pbd.core import pbd_resident

    sim = Sim(XML, 1, 'sim')
    unrelated = step_extension.with_extensions(sim._model, ADVANCE)
    step_pbd.enable(sim, MIXED, **scene(1, np.float32))
    with pytest.raises(ValueError, match='PBD is not enabled'):
        pbd_resident.build(unrelated)
    model = step_extension.with_extensions(unrelated, *step_extension.declarations(sim._model))
    program = pbd_resident.build(model)
    assert 'memory' not in program.specs
    assert program.specs['pbd_groups'].shape == sim._data.pbd_groups.shape[1:]


@pytest.mark.simulator
@pytest.mark.parametrize('local_reset', [False, True])
def test_build_from_device_declarations(local_reset):
    """A Trainium model declares the program's leaves, not the advance; a call by name builds the same program."""
    from neuron_sim.pbd.core import pbd_resident

    sim = Sim(XML, 3, 'sim')
    extensions, _ = step_pbd.resident_config(sim._model, MIXED, local_reset=local_reset, **scene(3, np.float32))
    assert extensions and not any(item.binding == step_pbd.BINDING for item in extensions)
    assert all(isinstance(item.source, step_pbd._Advance) for item in extensions)
    model = step_extension.with_extensions(sim._model, *extensions)
    program = pbd_resident.build(model)
    expected = pbd_resident.build(step_extension.with_extensions(sim._model, extensions[0].source))
    assert [step.path for step in program.steps] == [step.path for step in expected.steps]
    assert program.commits == expected.commits
    assert program.slots == expected.slots
    assert program.specs == expected.specs
    with pytest.raises(ValueError, match='PBD is not enabled'):
        pbd_resident.build(sim._model)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    def run(kernel, args):
        assert kernel.G == 1 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)
        from nki import _config

        folder = tmp_path_factory.mktemp('resident_pbd')
        compile_trn2 = compiled.namespace()['compile_trn2']
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return result

    return run


def _execute(program, data, launch):
    chunks = {key: [] for key in program.commits}
    for start in range(0, data.nenv, 128):
        rows = np.arange(start, start + 128)
        rows[rows >= data.nenv] = 0
        storage = {key: getattr(data, key)[rows].astype(spec.dtype) for key, spec in program.specs.items()
                   if key not in program.slots}
        for step in program.steps:
            kernel = step.kernel
            args = [storage[step.inputs[name]].reshape(shape) for name, shape in
                    zip(kernel.input_names or kernel.reads, kernel.shapes, strict=True)]
            outputs = launch(kernel, args)
            for name, array in zip(kernel.output_names or kernel.writes, outputs, strict=True):
                key = step.outputs[name]
                spec = program.specs[key]
                assert array.dtype == spec.dtype and array.nbytes == spec.size
                storage[key] = array.reshape(128, *spec.shape)
        for key, version in program.commits.items():
            chunks[key].append(storage[version])
    return data.replace(**{key: np.concatenate(parts)[:data.nenv].astype(getattr(data, key).dtype)
                           for key, parts in chunks.items()})


def _advance(sim, program, plan, launch, independent):
    before = sim._data
    active = before.pbd_enabled
    reference = step_pbd._advance(plan, before, step_pbd._reference)
    independent = independent.replace(**{name: getattr(before, name) for name in program.specs
                                         if name.startswith('pbd_') and name not in program.commits})
    independent = step_pbd._advance(plan, independent, step_pbd._reference)
    sim._data = _execute(program, before, launch)
    actual = step_pbd.read_state(sim)
    expected = step_pbd._unpack(reference, slice(None))
    for name in actual:
        assert_array_equal(actual[name][~active], expected[name][~active])
    _check(ports.StepState(plan, actual, True), ports.StepState(plan, expected, True))
    trajectory = ports.StepState(plan, step_pbd._unpack(independent, slice(None)), True)
    _trajectory(actual, trajectory, active)
    return independent


@pytest.mark.simulator
@pytest.mark.parametrize('count,schedule', [
    (1, MIXED.schedule), (7, ()), (5, ((),)), (9, ((('area',), ('angle', 'distance')),)),
    (3, ((('distance',), (), ('angle',)),)), (129, ((ports.FAMILIES,),)),
])
def test_mixed(launch, count, schedule):
    from neuron_sim.pbd.core import pbd_resident

    plan = replace(MIXED, schedule=schedule)
    inputs = scene(count, np.float32)
    inputs['velocity'][:, 0] = 3
    inputs['velocity'][:, 1, 2] = .25
    inputs['acceleration'][-1, 3, 2] = 1.5
    inputs['valid'][2:-1:4, 2] = False
    inputs['families']['distance'][0][:] += 2**40
    enabled = np.ones(count, bool)
    enabled[1:2] = False
    sim = Sim(XML, count, 'sim')
    step_pbd.enable(sim, plan, enabled=enabled.copy(), **inputs)
    program = pbd_resident.build(sim._model)
    assert [step.path for step in program.steps] == ['pbd_prepare', 'pbd_step_entry', 'pbd_commit']
    independent = _advance(sim, program, plan, launch, sim._data)
    state = step_pbd.read_state(sim)
    assert_array_equal(state['velocity'][enabled, 0], 0)
    assert_array_equal(state['position'][:, 0], inputs['position'][:, 0])
    assert state['predicted_position'][-1, 3, 2] == .375
    if count in (9, 129):
        assert state['area_multiplier'][-1, 0] != 0
        for groups in (((),), ((('area', 'distance'),),)):
            mask = inputs['families']['distance'][3].copy()
            mask[::3, 1] = bool(groups[0])
            enabled[0] = not enabled[0]
            step_pbd.set_activity(sim, schedule=groups, distance=mask, enabled=enabled.copy())
            independent = _advance(sim, program, plan, launch, independent)
            current = step_pbd.read_state(sim)
            assert_array_equal(current['angle_multiplier'][enabled], 0)
            assert bool(current['area_multiplier'][-1, 0]) == bool(groups[0])


@pytest.mark.simulator
@pytest.mark.parametrize('mode,count', [('frame', 1), ('frame', 130), ('batch', 7), ('frame', 5),
                                       ('distance', 3), ('compliant', 7)])
def test_edges(launch, mode, count):
    from neuron_sim.pbd.core import pbd_resident

    warm = mode == 'frame' and count != 5
    plan = replace(FRAME, mode=mode, warm_start=warm)
    inputs = edges(count, np.float32)
    # The rigid row starts at its length. At rest 1.5 its first step snapped 1.5 in one 0.5 s step and the
    # following swing left the half seed collapsing it at the third step to 1.4e-5 of its length, where its
    # direction (so kernel against reference) is set by the last ulp: 3e-3 apart, 1537 bounds.
    inputs['families']['distance'][1][:, 1] = 3
    if mode == 'batch':
        inputs['position'][:] = inputs['position'][0]
    inputs['acceleration'][:, 1, 2] = .5
    sim = Sim(XML, count, 'sim')
    step_pbd.enable(sim, plan, **inputs)
    program = pbd_resident.build(sim._model)
    independent = sim._data
    for index in range(3 if mode in ports.HISTORY_MODES else 1):
        mask = inputs['families']['distance'][3].copy()
        mask[1::2, 0] = index != 1
        enabled = np.ones(count, bool)
        if count > 128 and index == 1:
            enabled[128] = False
        step_pbd.set_activity(sim, distance=mask, enabled=enabled)
        independent = _advance(sim, program, plan, launch, independent)
        actual = step_pbd.read_state(sim)
        if index:
            assert bool(actual['initial_multiplier'][0, 0]) == (warm or mode == 'batch')
            assert_array_equal(actual['claimed_slot'][1::2, 0], -1)
            assert_array_equal(actual['history_multiplier'], actual['distance_multiplier'])
