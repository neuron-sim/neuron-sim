"""The host MPM advance (a stage selected in ``ns.mpm.Options``) on device "trainium".

Until 2026-12-28 attach refused every stage on trainium ("the trainium advance is the fused elastic PIC program").
The stages need no program of their own: the advance is the host composition of ``neuron_sim.mpm.wiring.advance``
(``Implementation.host_trainium``). On trainium the launcher runs it between the resident segments: it reads the
advance's ports from the resident batch, runs the composition on the host, whose stages launch their kernels on the
NeuronCore as standalone operator launches (``Step.device`` 'trn'), and writes the outputs back into the resident
batch (``launcher._run_host_stage``).

``compare`` replays the first scene of each stage's wiring test (the scenes of ``test_step_ports_on_device`` and
``test_step_stages_on_device``) on trainium, on the simulator and on cpu, and steps them ``STEPS`` times:

- after every step the MPM frame on trainium is the simulator's bit for bit (the same kernels and host code; on
  trainium the frame goes through the resident batch between the steps);
- after the first step it matches cpu as the simulator tests check it: the ``ports`` stages within 64 float32 ulps
  of each field's largest magnitude (``test_step_ports_on_device._compare``), the other stages finite (their
  kernels agree with the references within the bounds of their own kernel tests);
- from the state of cpu (written into the trainium Sim with ``solver.write``) every further step is again the
  simulator's from the same state, bit for bit;
- the kernels launch on the device (``Runtime.operators``), the advance's record says ``execution="host"`` and
  the default sub-stages never call the references ``advance`` imports.

The simulator tests run ``compare`` on ``tests.support.simulated_trainium`` (the trainium code with its launches in
the NKI simulator); ``tests/chip/mpm/test_host_advance_resident.py`` runs it on a NeuronCore.
"""

import contextlib
from unittest import mock

import numpy as np
import pytest

import neuron_sim as ns
from tests.mpm.wiring import test_step_ports_on_device as ports
from tests.mpm.wiring import test_step_stages_on_device as entries

STAGES = sorted({*ports.STAGES, *entries.STAGES})
STEPS = 3


def scene(name):
    """``(Sim arguments, Options)`` of the stage's scene."""
    return ports._replayed(name) if name in ports.STAGES else entries._scene(name)


def _same(actual, expected, message):
    for field, value in expected.items():
        np.testing.assert_array_equal(actual[field], value, err_msg=f'{message} {field}')


def _first_step(name, actual, expected):
    if name in ports.STAGES:
        ports._compare(actual, expected)
        return
    for field in ('particle_position', 'particle_velocity', 'deformation_gradient'):
        assert np.isfinite(actual[field]).all(), field


def compare(name, device, reference='simulator'):
    """``STEPS`` steps of the stage ``name`` on ``device`` next to ``reference`` and cpu (see the module docstring);
    returns the Sim on ``device``. On a chip the frames are compared with the simulator's within the bound of the
    first step (``reference='cpu'`` compares only with cpu)."""
    (args, kwargs), options = scene(name)
    sims = {}
    for key in dict.fromkeys((device, reference, 'cpu')):
        sims[key] = ns.Sim(*args, **{**kwargs, 'device': key})
        sims[key].attach(options)
    on_device, on_host = sims[device], sims['cpu']
    from neuron_sim.mpm.wiring import advance

    for step in range(STEPS):
        if step:
            state = on_host.solver('mpm').read()
            for key in sims:
                if key != 'cpu':
                    sims[key].solver('mpm').write(**state)
        for key, sim in sims.items():
            if key != device:
                sim.step()
                continue
            with contextlib.ExitStack() as stack:
                called = [stack.enter_context(mock.patch.object(advance, operator, wraps=getattr(advance, operator)))
                          for operator in ports.DEFAULTS]
                sim.step()
            assert not any(counter.call_count for counter in called), [counter.call_count for counter in called]
        frames = {key: sim.solver('mpm').read() for key, sim in sims.items()}
        if step == 0:
            _first_step(name, frames[device], frames['cpu'])
        if reference != 'cpu':
            _same(frames[device], frames[reference], f'step {step}')
        records = on_device.last_run()['steps']
        assert any(record['segment'] == 'mpm_step_entry' and record['execution'] == 'host'
                   for record in records), records
    return on_device


def free_run(name, device):
    """``STEPS`` steps of the stage ``name`` on ``device`` and on the simulator from the same start, the frames
    bit for bit equal after every step."""
    (args, kwargs), options = scene(name)
    sims = [ns.Sim(*args, **{**kwargs, 'device': key}) for key in (device, 'simulator')]
    for sim in sims:
        sim.attach(options)
    for step in range(STEPS):
        for sim in sims:
            sim.step()
        _same(*(sim.solver('mpm').read() for sim in sims), f'step {step}')


@pytest.mark.simulator
@pytest.mark.parametrize('name', STAGES)
def test_host_advance_on_simulated_trainium(name):
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        compare(name, 'trainium')
        launched = runtime.operators
        assert launched, name
        free_run(name, 'trainium')
    # the rigid segments run as resident programs; the MPM advance has none (it runs on the host)
    assert 'mpm_step_entry' not in runtime.executed


@pytest.mark.simulator
def test_host_advance_writes_back_only_its_ports():
    """The advance writes back the fields of its binding and nothing else of the resident batch."""
    from neuron_sim.runtime import device, launcher, plan
    from tests.support.simulated_trainium import trainium

    (args, kwargs), options = scene('mpm_viscous_stress')
    with trainium():
        sim = ns.Sim(*args, **{**kwargs, 'device': 'trainium'})
        sim.attach(options)
        item, = (item for item in plan.declarations(sim._model)
                 if getattr(item, 'binding', None) is not None and item.binding.segment == 'mpm_step_entry')
        written = []
        rows = device.write_field

        def recording(data, name, values):
            written.append(name)
            return rows(data, name, values)

        with mock.patch.object(device, 'write_field', recording):
            sim.step()
    stored = launcher._stored(sim._model, item.binding)
    assert set(written) <= {stored.get(name, name) for name in item.binding.writes}
    assert written


def test_host_trainium_marks_only_the_host_advance():
    """The opt-in is the MPM host advance's alone; the default elastic advance keeps its resident program."""
    from neuron_sim.runtime import plan

    (args, kwargs), options = scene('mpm_fluid_stress')
    sim = ns.Sim(*args, **{**kwargs, 'device': 'cpu'})
    sim.attach(options)
    item, = (item for item in plan.declarations(sim._model)
             if getattr(item, 'binding', None) is not None and item.binding.segment == 'mpm_step_entry')
    assert item.implementation.host and item.implementation.host_trainium
    with pytest.raises(NotImplementedError, match='no kernel of its own'):
        item.implementation.build(sim._model)
