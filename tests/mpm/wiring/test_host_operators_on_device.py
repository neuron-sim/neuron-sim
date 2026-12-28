"""The MPM tools, queries and after terms that ran their NumPy reference on every device launch their operator's
kernel on the Sim's device (2026-12-28).

Each case makes the scene of the operator's own wiring test (``tests/mpm/wiring/test_<name>.py``, which checks the
cpu result against the reference) twice, on cpu and on the simulator. Everything before the operator (the attach,
the steps a query reads, the advance of the step an after term follows) runs on the NumPy reference on both Sims,
so the operator sees the same frame on both; the operator itself then runs on each Sim's device. On the simulator
it builds its kernel, never calls its reference and launches only on the simulator; on cpu it calls the reference
(which shows the witness sees it). The frame and the returned result agree: integers and flags exactly, floats
within 16 float32 epsilons of the cpu value plus one, the bound of the operators' own kernel tests.
"""

import contextlib
import copy
import dataclasses
from unittest import mock

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.runtime import attach, executor
from tests.mpm.wiring import test_mpm_volume_projection as scenes
from tests.mpm.wiring.test_mpm_affine_resample import REQUEST as AFFINE
from tests.mpm.wiring.test_mpm_angular_ledger import REFERENCE
from tests.mpm.wiring.test_mpm_cell_resample import REQUEST as CELL
from tests.mpm.wiring.test_mpm_fiber_remesh import _split
from tests.mpm.wiring.test_mpm_frame_remesh import REQUEST as FRAME
from tests.mpm.wiring.test_mpm_joint_resample import REQUEST as JOINT
from tests.mpm.wiring.test_mpm_material_coarsen import REQUEST as COARSEN
from tests.mpm.wiring.test_mpm_particle_refine import REQUEST as REFINE
from tests.mpm.wiring.test_mpm_thermal_remesh import CURVE_KEYWORDS, HEAT, TEMPERATURE
from tests.mpm.wiring.test_step_stages_on_device import _scene

EPS = 16 * float(np.finfo(np.float32).eps)


def _history_weight(sim):
    valid = sim.solver('mpm').read('particle_valid')['particle_valid']
    return np.eye(valid.shape[1], dtype=np.float32) * valid[:, None, :]


def _two_planes(sim):
    normal, point = (value.copy() for value in sim.solver('mpm').read('normal', 'point').values())
    normal[:, 1] = (0, -1, 0)
    point[:, 1] = (0, .5, 0)
    sim.solver('mpm').write(normal=normal, point=point)


# case: (scene_sim keywords, steps before, prepare(sim) or None, act(sim, start), operators launched)
TOOLS = {
    'mpm_affine_resample': ({}, 0, None, lambda sim, _: sim.tool('mpm_affine_resample', **AFFINE),
                            ('mpm_affine_resample',)),
    'mpm_cell_resample': ({}, 0, None, lambda sim, _: sim.tool('mpm_cell_resample', **CELL), ('mpm_cell_resample',)),
    'mpm_material_coarsen': ({}, 0, None, lambda sim, _: sim.tool('mpm_material_coarsen', **COARSEN),
                             ('mpm_material_coarsen',)),
    'mpm_joint_resample': ({}, 0, None, lambda sim, _: sim.tool('mpm_joint_resample', **JOINT),
                           ('mpm_joint_resample',)),
    'mpm_particle_refine': ({}, 0, None, lambda sim, _: sim.tool('mpm_particle_refine', **REFINE),
                            ('mpm_particle_refine',)),
    'mpm_frame_remesh': ({}, 0, None, lambda sim, _: sim.tool('mpm_frame_remesh', **FRAME),
                         ('mpm_frame_remesh', 'mpm_moving_grid')),
    'mpm_fiber_remesh': (dict(fiber=True), 1, None, lambda sim, _: sim.tool('mpm_fiber_remesh', split=_split(2)),
                         ('mpm_fiber_remesh',)),
    'mpm_history_remap': ({}, 0, None,
                          lambda sim, _: sim.tool('mpm_history_remap', target_weight=_history_weight(sim)),
                          ('mpm_history_remap',)),
    'mpm_thermal_remesh': (dict(terms=(HEAT,), added={'temperature': TEMPERATURE}), 0, None,
                           lambda sim, _: sim.tool('mpm_particle_refine', **REFINE, **CURVE_KEYWORDS),
                           ('mpm_particle_refine', 'mpm_thermal_remesh')),
    'mpm_grid_transfer[fine]': ({}, 1, None, lambda sim, _: sim.query('mpm_grid_transfer', to_fine=True),
                                ('mpm_grid_transfer',)),
    'mpm_grid_transfer[coarse]': ({}, 1, None, lambda sim, _: sim.query('mpm_grid_transfer', to_fine=False),
                                  ('mpm_grid_transfer',)),
    'mpm_grid_transfer[deposit]': ({}, 1, None,
                                   lambda sim, _: sim.query('mpm_grid_transfer', to_fine=True, final=False),
                                   ('mpm_grid_transfer',)),
    'mpm_angular_ledger': ({}, 1, None,
                           lambda sim, start: sim.query('mpm_angular_ledger', reference=REFERENCE, start=start),
                           ('mpm_angular_ledger',)),
    'mpm_boundary_reactions': (dict(nplane=2), 1, _two_planes, lambda sim, _: sim.query('mpm_boundary_reactions'),
                               ('mpm_grid_boundary', 'mpm_boundary_reactions')),
}

# after term: the operators it launches
TERMS = {
    'mpm_inlet_spawn': ('mpm_inlet_spawn',),
    'mpm_moving_heat': ('mpm_moving_heat',),
    'mpm_open_port': ('mpm_open_port',),
    'mpm_phase_enthalpy': ('mpm_phase_enthalpy',),
    'mpm_recirculation': ('mpm_recirculation',),
    'mpm_thermal_inlet': ('mpm_thermal_inlet',),
    'mpm_volume_projection': ('mpm_volume_projection',),
}


@contextlib.contextmanager
def _reference_except(sim, names=()):
    """Run ``sim`` on the NumPy reference in the block, except the term, tool and query rows ``names``."""
    device, call = sim._device, attach.call

    def routed(target, topic, name, stage, constants):
        if target is not sim or name not in names:
            return call(target, topic, name, stage, constants)
        target._device = device
        try:
            return call(target, topic, name, stage, constants)
        finally:
            target._device = 'reference'

    sim._device = 'reference'
    try:
        with mock.patch.object(attach, 'call', routed):
            yield
    finally:
        sim._device = device


@contextlib.contextmanager
def _witness(operators):
    """Count the builds of each operator's kernel and the calls of its reference in the block; yields
    ``(launches, builds, calls)``, ``launches`` the ``(segment, device)`` of every standalone launch."""
    launches, launch = [], executor.launch

    def record(kernel, *args):
        scope = executor._SCOPE.get()
        launches.append((getattr(kernel, 'segment', None), None if scope is None else scope.device))
        return launch(kernel, *args)

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(executor, 'launch', record))
        builds, calls = {}, {}
        for operator in operators:
            kernel, reference = ops.locate(operator, 'kernel'), ops.locate(operator, 'reference')
            function = ops.reference(operator).__name__
            builds[operator] = stack.enter_context(mock.patch.object(kernel, 'build', wraps=kernel.build))
            calls[operator] = stack.enter_context(
                mock.patch.object(reference, function, wraps=getattr(reference, function)))
        yield launches, builds, calls


def _leaves(value, path='result'):
    if value is None:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f'{path}.{key}')
    elif isinstance(value, tuple) and hasattr(value, '_fields'):
        for key, item in zip(value._fields, value, strict=True):
            yield from _leaves(item, f'{path}.{key}')
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            yield from _leaves(getattr(value, field.name), f'{path}.{field.name}')
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _leaves(item, f'{path}[{index}]')
    else:
        yield path, np.asarray(value)


def _agree(device, cpu, what):
    device, cpu = dict(_leaves(device, what)), dict(_leaves(cpu, what))
    assert device.keys() == cpu.keys(), sorted(device.keys() ^ cpu.keys())
    for path, expected in cpu.items():
        actual = device[path]
        assert actual.shape == expected.shape, (path, actual.shape, expected.shape)
        if expected.dtype.kind == 'f':
            assert actual.dtype == expected.dtype, (path, actual.dtype, expected.dtype)
            error = np.abs(actual.astype(np.float64) - expected)
            bound = EPS * (np.abs(expected.astype(np.float64)) + 1)
            assert (error <= bound).all(), (path, float(error.max()))
        else:
            np.testing.assert_array_equal(actual.astype(expected.dtype) if expected.dtype == np.bool_ else actual,
                                          expected, err_msg=path)


def _check(results, operators):
    """``results`` per device: (frame, returned, launches, builds, calls)."""
    frame, returned, launches, builds, calls = results['simulator']
    assert all(builds[operator].call_count >= 1 for operator in operators), {
        operator: counter.call_count for operator, counter in builds.items()}
    assert all(calls[operator].call_count == 0 for operator in operators), {
        operator: counter.call_count for operator, counter in calls.items()}
    assert launches and {device for _, device in launches} == {'sim'}, launches
    assert {segment for segment, _ in launches} >= set(operators), launches
    _, _, launched, _, cpu_calls = results['reference']
    assert not launched and all(counter.call_count >= 1 for counter in cpu_calls.values()), {
        operator: counter.call_count for operator, counter in cpu_calls.items()}
    _agree(frame, results['reference'][0], 'frame')
    _agree(returned, results['reference'][1], 'returned')


def _scene_sim(device, **options):
    make = scenes.Sim
    with mock.patch.object(scenes, 'Sim', lambda *args, **kwargs: make(*args, **{**kwargs, 'device': device})):
        return scenes.scene_sim(**copy.deepcopy(options))[0]


@pytest.mark.simulator
@pytest.mark.parametrize('case', sorted(TOOLS))
def test_tool_or_query_on_simulator(case):
    options, steps, prepare, act, operators = TOOLS[case]
    results = {}
    for device in ('reference', 'simulator'):
        sim = _scene_sim(device, **options)
        with _reference_except(sim):
            if prepare is not None:
                prepare(sim)
            start = sim.solver('mpm').read('particle_position', 'particle_velocity', 'affine')
            for _ in range(steps):
                sim.step()
        with _witness(operators) as (launches, builds, calls):
            returned = act(sim, start)
        results[device] = sim.solver('mpm').read(), returned, launches, builds, calls
    _check(results, operators)


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(TERMS))
def test_after_term_on_simulator(name):
    (args, kwargs), options = _scene(name)
    results = {}
    for device in ('reference', 'simulator'):
        sim = ns.Sim(*args, **{**kwargs, 'device': device})
        with _reference_except(sim, (name,)):
            sim.attach(copy.deepcopy(options))
            with _witness(TERMS[name]) as (launches, builds, calls):
                sim.step()
        results[device] = sim.solver('mpm').read(), None, launches, builds, calls
    _check(results, TERMS[name])
