"""``Options(transport='material')`` on trainium: the resident cable program takes the transported mass and momentum.

The host binds a frame before every step that follows a step, as on the simulator (``Cable.binds_every_step``), so
cable_material_transport remaps the commit onto the bound grid there too and writes ``cable_transported``, which the
resident program's grid restore reads in place of its own transfer (not in a reset environment). ``schedule`` steps
one cable on a device through grid changes (new arcs and a dropped node, a payout at the start of some cables), steps
with and without a bind, a reset environment, and a save and restore, and records after every step the committed
snapshot, the added fields and the time. Trainium (trainium code, every launch in the NKI simulator,
tests/support/simulated_trainium.py) gives the simulator's record bit for bit. tests/chip/cable/
test_cable_material_transport_trainium.py runs the same schedule on a NeuronCore.
"""

import numpy as np
import pytest

import neuron_sim as ns
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.core.test_step_cable_behaviour import XML

COUNT = 7
FEED = dict(density=0.5, velocity=(0.25, 0, 0), marker=(0, 1), scalar=2.0)
ADDED = ('cable_transported', 'cable_marker', 'cable_scalar')


def attached(device, transport='material', feed=FEED):
    """A Sim on ``device`` with the first frame of the step entry cases and ``transport``."""
    from neuron_sim.sim import Sim

    target, controls = cases.inputs(COUNT, 0, None)
    extra = {}
    if transport == 'material':
        marker = np.zeros((COUNT, 1, 5, 2), np.float32)
        marker[..., 0] = 1
        extra = dict(parameters={'cable_material_transport': feed}, state={'cable_marker': marker})
    sim = Sim(XML, COUNT, device)
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, transport=transport, **extra))
    return sim


def _grid(snapshot):
    return {name: snapshot[name] for name in cases.schema.AXES}


def schedule(device, folder, transport='material'):
    """The records of the schedule on ``device`` (``folder`` holds the saved state): after each step the committed
    snapshot, the added fields of the transport and the time."""
    sim = attached(device, transport)
    handle = sim.solver('cable')
    records = []

    def record():
        values = handle.committed()
        if transport == 'material':
            values.update(handle.read(*ADDED))
        values['time'] = sim.read('time')['time'].copy()
        records.append(values)

    def step(count=1):
        for _ in range(count):
            sim.step()
            record()

    step()
    bound, controls = cases.inputs(COUNT, 1, _grid(handle.read()))        # new arcs, a dropped node
    handle.write(target=bound, **controls)
    step()
    sim.step(3)                                                            # no bind between: one step at a time
    record()
    grid = _grid(handle.read())
    grid['arc'] = grid['arc'].copy()
    grid['arc'][0::7] -= np.float32(0.25)                                  # payout at the start: the feed enters
    grid['arc'][5::7] *= np.float32(1.25)                                  # every segment longer
    handle.write(target=grid)
    step(2)
    handle.write(speed=-0.25)                                              # same grid, new controls
    step(2)
    path = str(folder / f'{device}.npz')
    sim.save(path)
    sim.reset([3])
    step(3)
    sim.restore(path)
    step(3)
    return records


def assert_same(actual, expected):
    """Two records equal bit for bit, every field after every step (NaN where the other has NaN)."""
    assert len(actual) == len(expected)
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert got.keys() == want.keys()
        for name, value in want.items():
            np.testing.assert_array_equal(got[name], value, err_msg=f'record {index + 1}: {name}')


@pytest.mark.simulator
def test_trainium_transport_as_on_the_simulator(tmp_path):
    """Fifteen steps through changing grids, a reset and a restore: trainium gives the simulator's cable, mass,
    momentum, markers and scalar bit for bit; the transport launches on trainium, the resident program launches
    every step, and the transport changes the cable (the same schedule with ``transport='batch'`` differs)."""
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        actual = schedule('trn', tmp_path)
    expected = schedule('sim', tmp_path)
    assert_same(actual, expected)
    assert runtime.executed.count('cable_step_entry') == runtime.executed.count('cable_handoff') == 15
    assert runtime.operators > 0
    batch = schedule('sim', tmp_path, transport='batch')
    assert any(not np.array_equal(got['mass'], want['mass'], equal_nan=True)
               for got, want in zip(batch, expected, strict=True))


@pytest.mark.simulator
def test_trainium_unchanged_grid_steps_as_batch():
    """With no grid change the transport is the identity on mass and momentum: on trainium ``sim.step(4)`` gives the
    cable of ``transport='batch'`` bit for bit, as on the simulator (``test_cable_material_transport``)."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        sim = attached('trn')
        sim.step(4)
        got = sim.solver('cable').committed()
        plain = attached('trn', transport='batch')
        plain.step(4)
        want = plain.solver('cable').committed()
    for name, value in want.items():
        np.testing.assert_array_equal(got[name], value, err_msg=name)


@pytest.mark.simulator
def test_trainium_transport_compiles_once_per_grid_size(monkeypatch):
    """The transport launches cable_material_transport for every step that follows a step; on trainium the program
    of each segment count compiles once and later steps reuse it. Chip day r2: a new kernel per call compiled at every
    launch, 3.8 s a step against 4.9 ms for ``transport='batch'``."""
    from neuron_sim.runtime import device as _device
    from tests.support.simulated_trainium import trainium

    compiled = []
    with trainium() as runtime:
        compile_ = _device._compile
        monkeypatch.setattr(_device, '_compile', lambda kernel: compiled.append(kernel.segment) or compile_(kernel))
        sim = attached('trn')
        sim.step(2)
        first, launched = len(compiled), runtime.operators
        sim.step(3)
    assert first and runtime.operators > launched, (first, runtime.operators, launched)
    assert compiled[first:] == [], compiled[first:]


@pytest.mark.simulator
@pytest.mark.parametrize(('name', 'value'), [('marker', (0., 1., 2.)), ('density', (1., 2., 3.))])
def test_trainium_refuses_a_feed_of_the_wrong_shape_at_attach(name, value):
    """The feed check of the simulator, on trainium: refused when the options are attached (two marker labels
    here, so three markers do not broadcast)."""
    from neuron_sim.errors import OptionsError
    from tests.support.simulated_trainium import trainium

    with trainium(), pytest.raises(OptionsError, match=f'cable_material_transport {name} must broadcast'):
        attached('trn', feed={**FEED, name: value})


@pytest.mark.simulator
def test_trainium_still_refuses_the_other_variants():
    """The resident program takes the transport only: another step variant is refused at attach, as before."""
    from neuron_sim.sim import Sim
    from tests.support.simulated_trainium import trainium

    target, controls = cases.inputs(COUNT, 0, None)
    with trainium(), pytest.raises(NotImplementedError, match='cable_axial_implicit is not in the resident cable'):
        Sim(XML, COUNT, 'trn').attach(ns.cable.Options(target, cases.MATERIALS, controls, axial='implicit',
                                                       transport='material',
                                                       parameters={'cable_material_transport': FEED}))
