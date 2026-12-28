"""The cloth terms and step variants run their operators on the Sim's device (2026-12-28 wiring audit: the wiring
called the NumPy reference at run time on every device).

Each case replays the scene of the operator's own wiring test (``tests/cloth/wiring/test_<name>.py``, which checks
the cpu result against the reference): the first ``cloth.Options`` that test attaches with the operator selected is
recorded on cpu and attached again to a Sim on the simulator, which takes one step. There the operator runs through
``ops.run(..., device='sim')``, its kernel is built and its NumPy reference never runs
(``tests.support.wiring_device.routed``); the result of the last call is the kernel's on the same arguments, and
the reference agrees with it within 16 float32 eps of 1 + |value| unless a case says otherwise
(``tests.support.wiring_device.agree``).

``membrane='tension_field'`` (``cloth_tension_field``) runs ``cloth_orthotropic`` with ``tension_field=True``: its
kernel relaxes the stress with the ``cloth_tension_field`` emitter, so the NumPy tension field never runs either.

``cloth_seam_vent`` has no array-level kernel entry: the term builds the kernel per slot topology and launches it
with ``ops.launch``; its case compares the launch with the reference within the bounds of the operator's kernel
test (``tests/cloth/seams/test_cloth_seam_vent.py``, ``compare``).
"""

import importlib
import inspect
from contextlib import contextmanager
from unittest import mock

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import cloth, ops
from neuron_sim.cloth.solver import OPERATORS
from neuron_sim.sim import Sim
from tests.cloth.wiring import case
from tests.support.wiring_device import agree, routed

# operator -> the operators its selection runs through ops.run
TERMS = {
    'cloth_bend_damping': (), 'cloth_chamber_energy': (), 'cloth_chamber_exchange': (),
    'cloth_dissipation_heat': (), 'cloth_edge_band': (), 'cloth_evaporation': (), 'cloth_forced_convection': (),
    'cloth_heat_diffusion': (), 'cloth_hydrostatic': (), 'cloth_mass_load': (), 'cloth_membrane_damping': (),
    'cloth_moisture_enthalpy': (), 'cloth_moisture_mass': (), 'cloth_moisture_transport': (),
    'cloth_permeability': (), 'cloth_plastic_heat': (), 'cloth_porous_heat': (), 'cloth_pressure': (),
    'cloth_radiative_heat': (), 'cloth_seam_heat': (), 'cloth_seam_rotation': (), 'cloth_seam_water': (),
    'cloth_strain_limit': (), 'cloth_zip_seam': (),
    'cloth_cyclic_damage': (), 'cloth_directional_bend': (), 'cloth_hygro_seam': (), 'cloth_hygrostrain': (),
    'cloth_laminate': (), 'cloth_membrane_implicit': ('cloth_node_step',), 'cloth_mixed_seam_damage': (),
    'cloth_orthotropic': (), 'cloth_plastic_metric': (), 'cloth_prestress': (),
    'cloth_seam_friction_heat': ('cloth_sliding_seam',), 'cloth_sliding_seam': (), 'cloth_thermal_bend': (),
    'cloth_thermal_metric': (), 'cloth_thermal_relaxation': (),
}

# operator -> keyword arguments of agree (each with the reason)
BOUNDS = {}


def _selects(options, name):
    """True when ``options`` switch on the term or step variant ``name``."""
    stage = OPERATORS[name]
    if stage.mode == 'step':
        return getattr(options, stage.option, None) == stage.value
    return any((item.name if isinstance(item, ops.Use) else item) == name for item in options.terms)


def recorded(name):
    """The first ``cloth.Options`` that the wiring test of ``name`` attaches with ``name`` selected (on cpu)."""
    found = []
    attach = Sim.attach

    def record(sim, options, *args, **kwargs):
        if isinstance(options, cloth.Options) and _selects(options, name) and not found:
            found.append(options)
        return attach(sim, options, *args, **kwargs)

    module = importlib.import_module(f'tests.cloth.wiring.test_{name}')
    tests = [function for key, function in vars(module).items()
             if key.startswith('test_') and callable(function) and not inspect.signature(function).parameters
             and function.__module__ == module.__name__]
    with mock.patch.object(Sim, 'attach', record):
        for test in tests:
            test()
            if found:
                return found[0]
    raise AssertionError(f'{name}: no wiring test attaches it')


def _copied(value):
    """``value`` with every array copied (through tuples, named tuples, lists and dicts)."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, tuple) and hasattr(value, '_fields'):
        return type(value)(*(_copied(item) for item in value))
    if isinstance(value, (tuple, list)):
        return type(value)(_copied(item) for item in value)
    if isinstance(value, dict):
        return {key: _copied(item) for key, item in value.items()}
    return value


@contextmanager
def recording(names):
    """``routed(names)`` with the arguments of each call copied first: the glue passes views of the arrays it
    then overwrites with the result (``updated[row:row + 1]``), so the record keeps the values the call saw."""
    with routed(names) as record:
        run = ops.run

        def call(name, /, *args, **kwargs):
            return run(name, *_copied(args), **_copied(kwargs))

        with mock.patch.object(ops, 'run', call):
            yield record


def simulator(options):
    """A Sim on the simulator with ``options`` attached (zero gravity, as ``case.attached``)."""
    sim = ns.Sim(case.XML, options.state.nenv, 'sim')
    sim.attach(options)
    return sim


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(TERMS))
def test_on_simulator(name):
    options = recorded(name)
    sim = simulator(options)
    names = (name, *TERMS[name])
    with recording(names) as record:
        sim.step(1)
    for operator in names:
        agree(operator, record.last(operator), **BOUNDS.get(operator, {}))
    state = sim.solver('cloth').read()
    for field in ('position', 'velocity'):
        assert np.isfinite(state[field]).all(), field


@pytest.mark.simulator
def test_tension_field_on_simulator():
    """Before 2026-12-28 this variant ran the NumPy reference on every device: the orthotropic kernel had no
    tension-field mode."""
    from neuron_sim.cloth.core.cloth_orthotropic import reference as orthotropic

    options = recorded('cloth_tension_field')
    sim = simulator(options)
    with (recording(('cloth_orthotropic',)) as record,
          mock.patch.object(orthotropic, 'cloth_tension_field', wraps=orthotropic.cloth_tension_field) as relaxed):
        sim.step(1)
    assert relaxed.call_count == 0, relaxed.call_count
    args, kwargs, _ = record.last('cloth_orthotropic')
    assert kwargs.get('tension_field') is True, kwargs
    agree('cloth_orthotropic', record.last('cloth_orthotropic'))
    state = sim.solver('cloth').read()
    for field in ('position', 'velocity'):
        assert np.isfinite(state[field]).all(), field


@pytest.mark.simulator
def test_seam_vent_on_simulator():
    """The vent term builds the kernel per slot topology, launches it with ``ops.launch`` on the simulator and
    never calls the reference; the gas it writes is the launch's, and the launch agrees with the reference within
    the kernel test's bounds."""
    from neuron_sim.cloth.seams.cloth_seam_vent.reference import ClothSeamVent
    from tests.cloth.seams.test_cloth_seam_vent import compare

    name = 'cloth_seam_vent'
    options = recorded(name)
    sim = simulator(options)
    start = sim.solver('cloth').read()
    calls = []
    launch, build = ops.launch, ops.build
    reference = ops.locate(name, 'reference')

    def launched(kernel, /, **kwargs):
        result = launch(kernel, **kwargs)
        calls.append((kernel, kwargs, result))
        return result

    builds = []

    def built(unit, *args, **kwargs):
        if unit == name:
            builds.append(args)
        return build(unit, *args, **kwargs)

    with (mock.patch.object(ops, 'launch', launched), mock.patch.object(ops, 'build', built),
          mock.patch.object(reference, name, wraps=reference.cloth_seam_vent) as numpy):
        sim.step(1)
    assert numpy.call_count == 0 and builds and calls
    assert all(kwargs['device'] == 'sim' for _, kwargs, _ in calls)
    after = sim.solver('cloth').read()
    (kernel, kwargs, outputs), = calls  # the rows of the chamber case share one slot topology
    ports = {key: value for key, value in kwargs.items() if key != 'device'}
    model = builds[0][0]
    for row in range(len(after['count'])):
        np.testing.assert_array_equal(after['cloth_gas'][row], outputs['gas'][row].reshape(-1))
        topology = {key: getattr(model, key) for key in ('faces', 'sides', 'edges', 'openings', 'coordinate',
                                                          'width')}
        expected = ops.reference(name)(
            ports['position'][row:row + 1], ports['gas'][row], ports['damage'][row:row + 1],
            ports['permeability'][row], ports['dt'][row, 0], ports['external_pressure'][row, 0], **topology)
        result = ClothSeamVent(*(np.asarray(outputs[key][row:row + 1]).reshape(getattr(expected, key).shape)
                                 .astype(getattr(expected, key).dtype) for key in ClothSeamVent._fields))
        data = type('Data', (), {'gas': ports['gas'][row:row + 1]})
        compare(result, expected, data, topology)
    assert not np.array_equal(after['cloth_gas'], start['cloth_gas'])
