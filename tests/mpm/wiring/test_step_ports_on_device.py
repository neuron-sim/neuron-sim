"""Host-advance stages whose operators have no array-level entry (``ports`` kernels) launch them on the Sim's device
(2026-12-28: they ran the NumPy reference on every device). ``neuron_sim.mpm.wiring._ports`` builds each kernel for
the step's sizes and launches it with ``ops.launch``.

Each case replays the first scene of the stage's own wiring test (``tests/mpm/wiring/test_<name>.py``, which checks
the cpu result against the reference) that attaches the stage, as ``test_step_stages_on_device`` does. On the
simulator one step builds every kernel the stage launches and never calls their references, and every launch is on
the simulator. The state after the step matches the same scene stepped on cpu: each float field within 64 float32
ulps of its largest magnitude on cpu, integer and boolean fields exactly. Kernel and reference agree within 16 to
64 ulps of their scale in the operators' kernel tests; these scenes differ by at most 10 ulps of the field's
largest magnitude, while a 0.1% change of any kernel output fails every case.
"""

import contextlib
import copy
from unittest import mock

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim
from tests.mpm.wiring.test_step_stages_on_device import _scene

# stage: the operators whose kernels it launches through neuron_sim.mpm.wiring._ports
STAGES = {
    'mpm_active_grid': ('mpm_particle_advection',),
    'mpm_adaptive_transfer': ('mpm_grid_update', 'mpm_adaptive_transfer'),
    'mpm_deviatoric_plasticity': ('mpm_deviatoric_plasticity',),
    'mpm_flip_transfer': ('mpm_grid_update', 'mpm_flip_transfer'),
    'mpm_fluid_stress': ('mpm_grid_update', 'mpm_fluid_stress'),
    'mpm_frictional_yield': ('mpm_stress_scatter', 'mpm_frictional_yield'),
    'mpm_gradient_fit': ('mpm_gradient_fit', 'mpm_deformation_update'),
    'mpm_grid_recenter': ('mpm_particle_advection',),
    'mpm_interface_dissipation': ('mpm_interface_dissipation',),
    'mpm_moving_domain': ('mpm_moving_domain',),
    'mpm_moving_grid': ('mpm_moving_grid',),
    'mpm_multimaterial': ('mpm_multimaterial', 'mpm_grid_update'),
    'mpm_phase_exchange': ('mpm_grid_update', 'mpm_phase_exchange'),
    'mpm_phase_stress': ('mpm_grid_update', 'mpm_deformation_update', 'mpm_phase_stress'),
    'mpm_porous_region': ('mpm_porous_region',),
    'mpm_spatial_load': ('mpm_spatial_load',),
    'mpm_surface_traction': ('mpm_surface_traction',),
    'mpm_viscous_stress': ('mpm_viscous_stress', 'mpm_grid_update', 'mpm_grid_boundary'),
    'mpm_volume_plastic': ('mpm_volume_plastic',),
    'mpm_yield_fluid': ('mpm_grid_update', 'mpm_yield_fluid'),
}

# stage: a scene of its own where the first scene of its wiring test does not reach every launch (the viscous term's
# boundary needs a plane)
SCENES = {'mpm_viscous_stress': lambda: scene_sim(nplane=1, velocity_terms=('mpm_viscous_stress',))}

LIMIT = 64 * float(np.finfo(np.float32).eps)


def _replayed(name):
    """``(Sim arguments, Options)`` of the stage's scene, recorded on cpu."""
    if name not in SCENES:
        return _scene(name)
    made, recorded = {}, []
    init, attach = ns.Sim.__init__, ns.Sim.attach

    def construct(sim, *args, **kwargs):
        made[id(sim)] = (args, dict(kwargs))
        init(sim, *args, **kwargs)

    def record(sim, options, *args, **kwargs):
        recorded.append((made[id(sim)], copy.deepcopy(options)))
        return attach(sim, options, *args, **kwargs)

    with mock.patch.object(ns.Sim, '__init__', construct), mock.patch.object(ns.Sim, 'attach', record):
        SCENES[name]()
    return recorded[0]


def _launched(name, sim):
    """Step ``sim`` once; ``(kernel builds, reference calls, launch devices)``, per operator of the stage."""
    launch, run, devices = ops.launch, ops.run, []

    def launching(kernel, **kwargs):
        devices.append(kwargs.get('device'))
        return launch(kernel, **kwargs)

    def running(operator, *args, **kwargs):
        devices.append(kwargs.get('device'))
        return run(operator, *args, **kwargs)

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(ops, 'launch', launching))
        stack.enter_context(mock.patch.object(ops, 'run', running))
        built, called = {}, {}
        for operator in STAGES[name]:
            kernel, reference = ops.locate(operator, 'kernel'), ops.locate(operator, 'reference')
            function = ops.reference(operator).__name__
            built[operator] = stack.enter_context(mock.patch.object(kernel, 'build', wraps=kernel.build))
            called[operator] = stack.enter_context(
                mock.patch.object(reference, function, wraps=getattr(reference, function)))
        sim.step()
    return ({operator: counter.call_count for operator, counter in built.items()},
            {operator: counter.call_count for operator, counter in called.items()}, devices)


def _compare(actual, expected):
    for field, value in expected.items():
        value, observed = np.asarray(value), np.asarray(actual[field])
        assert observed.shape == value.shape, field
        if value.dtype.kind != 'f':
            np.testing.assert_array_equal(observed, value, err_msg=field)
            continue
        finite = np.isfinite(value)
        np.testing.assert_array_equal(observed[~finite], value[~finite], err_msg=field)
        scale = float(np.abs(value[finite]).max(initial=0.))
        error = np.abs(observed[finite].astype(np.float64) - value[finite])
        assert error.max(initial=0.) <= LIMIT * scale, (field, float(error.max()), scale)


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(STAGES))
def test_step_ports_on_simulator(name):
    (args, kwargs), options = _replayed(name)
    cpu = ns.Sim(*args, **{**kwargs, 'device': 'cpu'})
    cpu.attach(options)
    cpu.step()
    sim = ns.Sim(*args, **{**kwargs, 'device': 'simulator'})
    sim.attach(options)
    built, called, devices = _launched(name, sim)
    assert all(built.values()), built
    assert not any(called.values()), called
    assert devices and set(devices) == {'sim'}, devices
    _compare(sim.solver('mpm').read(), cpu.solver('mpm').read())


@pytest.mark.simulator
def test_porous_region_diverged_environment_on_simulator():
    """The kernel runs on every environment; one whose grid state is not finite keeps its velocity, as on cpu,
    where the reference is not called for it."""
    from tests.mpm.wiring.test_mpm_porous_region import test_a_diverged_environment_takes_no_drag

    test_a_diverged_environment_takes_no_drag('sim')


def _phases_with_plane():
    return scene_sim(nplane=1, added={'material_id': np.array([[0, 1, 0]] * 2, np.int32)},
                     grid_solve=ops.Use('mpm_multimaterial', normal=np.zeros((12, 3), np.float32), friction=0))


# the default sub-stages of the host advance, by the reference functions neuron_sim.mpm.wiring.advance imports
DEFAULTS = ('mpm_stress_scatter', 'mpm_grid_update', 'mpm_grid_boundary', 'mpm_grid_to_particle',
            'mpm_particle_advection', 'mpm_deformation_update')


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['mpm_viscous_stress', 'mpm_multimaterial'])
def test_default_sub_stages_on_simulator(name):
    """The sub-stages the selection keeps (here with a boundary plane, and per phase field after a two-field grid
    solve) launch their kernels on the simulator and never call the references the advance imports."""
    from neuron_sim.mpm.wiring import advance

    with mock.patch.dict(SCENES, {'mpm_multimaterial': _phases_with_plane}):
        (args, kwargs), options = _replayed(name)
    cpu = ns.Sim(*args, **{**kwargs, 'device': 'cpu'})
    cpu.attach(options)
    cpu.step()
    sim = ns.Sim(*args, **{**kwargs, 'device': 'simulator'})
    sim.attach(options)
    with contextlib.ExitStack() as stack:
        called = {operator: stack.enter_context(mock.patch.object(
            advance, operator, wraps=getattr(advance, operator))) for operator in DEFAULTS}
        built = {operator: stack.enter_context(mock.patch.object(
            ops.locate(operator, 'kernel'), 'build', wraps=ops.locate(operator, 'kernel').build))
            for operator in DEFAULTS}
        sim.step()
    assert not any(counter.call_count for counter in called.values()), called
    assert all(counter.call_count for counter in built.values()), {key: value.call_count for key, value in built.items()}
    _compare(sim.solver('mpm').read(), cpu.solver('mpm').read())
