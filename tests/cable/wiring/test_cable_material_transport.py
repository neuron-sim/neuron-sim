"""Material transport selected for the frames ``write`` binds: the segment mass and momentum of the next step and
the stored markers match the operator remapping the committed segments onto the bound grid in material order."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.cable.core.cable_material_transport.reference import Inflow
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close

FEED = dict(density=0.5, velocity=(0.25, 0, 0), marker=(0, 1), scalar=2.0)


def ordered(snapshot, index):
    """Live node slots of one cable in increasing arc and the lower slots of the segments between them."""
    slots = np.flatnonzero(snapshot['node_id'][index] >= 0)
    slots = slots[np.argsort(snapshot['arc'][index][slots], kind='stable')]
    return slots, np.minimum(slots[:-1], slots[1:])


@pytest.mark.simulator
def test_material_transport_rebind():
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    target, controls = cases.inputs(COUNT, 0, None)
    marker = np.zeros((COUNT, 1, 5, 2), np.float32)
    marker[..., 0] = 1
    sim = Sim(XML, COUNT, 'sim')
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, transport='material',
                                parameters={'cable_material_transport': FEED}, state={'cable_marker': marker}))
    sim.step()
    solver = sim.solver('cable')
    last = solver.read()
    stored = solver.read('cable_marker', 'cable_scalar')
    # read() also returns the added fields (cable_marker, cable_scalar); the case builds the next grid from the
    # cable snapshot fields alone.
    bound, controls = cases.inputs(COUNT, 1, {name: last[name] for name in cases.schema.AXES})
    solver.write(target=bound, **controls)
    kept = solver.read('cable_marker')['cable_marker']
    sim.step()
    got = solver.read()
    transport = ops.reference('cable_material_transport')
    feed = Inflow(np.full(2, FEED['density'], np.float32), np.broadcast_to(np.float32(FEED['velocity']), (2, 3)),
                  np.broadcast_to(np.float32(FEED['marker']), (2, 2)), np.full(2, FEED['scalar'], np.float32))
    moved = False
    for index in np.ndindex(bound['cable_id'].shape):
        old, source = ordered(last, index)
        new, place = ordered(bound, index)
        if old.size < 2 or new.size < 2:
            continue
        count = max(old.size, new.size) - 1
        length, new_length, mass, scalar = (np.zeros((1, count), np.float32) for _ in range(4))
        momentum = np.zeros((1, count, 3), np.float32)
        label = np.zeros((1, count, 2), np.float32)
        length[0, :source.size] = np.diff(last['arc'][index][old])
        new_length[0, :place.size] = np.diff(bound['arc'][index][new])
        mass[0, :source.size] = last['mass'][index][source]
        momentum[0, :source.size] = last['momentum'][index][source]
        label[0, :source.size] = stored['cable_marker'][index][source]
        scalar[0, :source.size] = stored['cable_scalar'][index][source]
        payout = np.array([last['arc'][index][old[0]] - bound['arc'][index][new[0]]], np.float32)
        want = transport(length, mass, momentum, label, scalar, payout, feed, new_length)
        moved |= bool(np.any(new_length != length))
        close(got['mass'][index][place], want.mass[0, :place.size])
        close(got['momentum'][index][place], want.momentum[0, :place.size])
        close(kept[index][place], want.marker[0, :place.size])
    assert moved


def _attach(feed, **state):
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    target, controls = cases.inputs(COUNT, 0, None)
    sim = Sim(XML, COUNT, 'sim')
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, transport='material',
                                parameters={'cable_material_transport': feed}, state=state))
    return sim


@pytest.mark.simulator
def test_transport_runs_at_the_bind_before_every_step():
    """``sim.step`` binds the next frame from the last commit before each step, as ``write()`` does, so the transport
    runs there too: on the unchanged grid it remaps every segment onto itself (mass and momentum exactly; the
    markers are mass-weighted, so only within rounding), and the steps are those of
    ``transport='batch'`` bit for bit."""
    from unittest import mock

    from neuron_sim.cable.wiring import cable_material_transport as wiring
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    marker = np.zeros((COUNT, 1, 5, 2), np.float32)
    marker[..., 0] = 1
    sim = _attach(FEED, cable_marker=marker)
    with mock.patch.object(wiring, 'transfer', side_effect=wiring.transfer) as transfer:
        sim.step(4)
    assert transfer.call_count == 3
    target, controls = cases.inputs(COUNT, 0, None)
    plain = Sim(XML, COUNT, 'sim')
    plain.attach(ns.cable.Options(target, cases.MATERIALS, controls))
    plain.step(4)
    got, want = sim.solver('cable').committed(), plain.solver('cable').committed()
    for name, value in want.items():
        np.testing.assert_array_equal(got[name], value, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize(('name', 'value'), [('marker', (0., 1.)), ('velocity', (1., 0.)), ('density', (1., 2., 3.))])
def test_a_feed_of_the_wrong_shape_is_refused_at_attach(name, value):
    """A feed value that does not broadcast to its per-end shape is refused when the options are attached. Before,
    it attached and the first bind (the one before the second step) raised numpy's broadcast error; with one marker
    label a per-label pair such as (0, 1) is such a value."""
    from neuron_sim.errors import OptionsError

    with pytest.raises(OptionsError, match=f'cable_material_transport {name} must broadcast'):
        _attach({**FEED, name: value})
