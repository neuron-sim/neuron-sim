"""The host-advance stages whose operator has an array-level device entry launch it on the Sim's device (2026-12-28:
they ran the NumPy reference on every device; ``advance.Step.device`` carries the Sim's).

Each case replays the first scene of the stage's own wiring test (``tests/mpm/wiring/test_<name>.py``, which checks
the cpu result against the reference) that attaches the stage: the Sim and its ``Options`` are recorded on cpu and
made again on the simulator. There one step builds the operator's kernel and never calls its reference, every launch
is on the simulator, and the frame the step writes is finite. Kernel and reference agree within the bounds of each
operator's kernel tests.
"""

import contextlib
import copy
import importlib
import inspect
from unittest import mock

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops

# stage: the operators it launches through ops.run
STAGES = {
    'mpm_active_grid': ('mpm_active_grid',),
    'mpm_aniso_expansion': ('mpm_aniso_expansion',),
    'mpm_convected_domain': ('mpm_convected_domain',),
    'mpm_cyclic_material': ('mpm_cyclic_material',),
    'mpm_damage': ('mpm_damage',),
    'mpm_domain_transfer': ('mpm_domain_transfer',),
    'mpm_gas_energy': ('mpm_gas_energy',),
    'mpm_grid_recenter': ('mpm_grid_recenter',),
    'mpm_mixed_boundary': ('mpm_mixed_boundary',),
    'mpm_particle_domain': ('mpm_particle_domain',),
    'mpm_periodic_transfer': ('mpm_periodic_transfer',),
    'mpm_plastic_heat': ('mpm_plastic_heat',),
    'mpm_porosity_evolution': ('mpm_porosity_evolution',),
    'mpm_pressure_work': ('mpm_pressure_work',),
    'mpm_return_energy_limit': ('mpm_return_energy_limit',),
    'mpm_solutal_strain': ('mpm_solutal_strain',),
    'mpm_thermo_relaxation': ('mpm_thermo_relaxation',),
    'mpm_thermo_visco': ('mpm_thermo_visco',),
    'mpm_thermoelastic': ('mpm_thermoelastic',),
    'mpm_velocity_constraints': ('mpm_velocity_constraints',),
    'mpm_viscoelastic_history': ('mpm_viscoelastic_history',),
}


def _scene(name):
    """``(Sim arguments, Options)`` of the first attach of the stage ``name`` in its wiring test, on cpu."""
    recorded = []
    made = {}
    init, attach = ns.Sim.__init__, ns.Sim.attach

    def construct(sim, *args, **kwargs):
        made[id(sim)] = (args, dict(kwargs))
        init(sim, *args, **kwargs)

    def record(sim, options, *args, **kwargs):
        if name in repr(options) and id(sim) in made:
            recorded.append((made[id(sim)], copy.deepcopy(options)))
        return attach(sim, options, *args, **kwargs)

    module = importlib.import_module(f'tests.mpm.wiring.test_{name}')
    with mock.patch.object(ns.Sim, '__init__', construct), mock.patch.object(ns.Sim, 'attach', record):
        for test, function in vars(module).items():
            if test.startswith('test_') and inspect.isfunction(function) and not inspect.signature(
                    function).parameters:
                function()
                if recorded:
                    break
    assert recorded, name
    return recorded[0]


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(STAGES))
def test_step_stage_on_simulator(name):
    (args, kwargs), options = _scene(name)
    sim = ns.Sim(*args, **{**kwargs, 'device': 'simulator'})
    sim.attach(options)
    run, devices = ops.run, []

    def launch(*args, **kwargs):
        if args[0] in STAGES[name]:
            devices.append(kwargs.get('device'))
        return run(*args, **kwargs)

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(ops, 'run', launch))
        built, called = [], []
        for operator in STAGES[name]:
            kernel, reference = ops.locate(operator, 'kernel'), ops.locate(operator, 'reference')
            function = ops.reference(operator).__name__
            built.append(stack.enter_context(mock.patch.object(kernel, 'build', wraps=kernel.build)))
            called.append(stack.enter_context(
                mock.patch.object(reference, function, wraps=getattr(reference, function))))
        sim.step()
    assert all(counter.call_count >= 1 for counter in built), [counter.call_count for counter in built]
    assert all(counter.call_count == 0 for counter in called), [counter.call_count for counter in called]
    assert devices and set(devices) == {'sim'}, devices
    state = sim.solver('mpm').read()
    for field in ('particle_position', 'particle_velocity', 'deformation_gradient'):
        assert np.isfinite(state[field]).all(), field
