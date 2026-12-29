"""A reset environment of the cable-rigid link takes the controls given at attach, the same on cpu, the simulator and
trainium.

The link keeps its controls (``speed``, ``link_stiffness``, ...) in each row's state, not on the host as a free cable
does (tests/cable/test_solver_reset_controls.py), so ``Sim.reset`` puts a row's controls back to those of attach with
the rest of its state, and a later ``write`` sets them in every row. ``stepped`` attaches the link of
``test_cable_rigid_controls``, steps, writes one control, steps, resets environment 1 and steps three times: the reset
row steps as in a run without the write, the other row with the written control, and the three devices agree (cpu and
the simulator within 16 float32 eps of 1 + |value|, trainium code whose launches run in the NKI simulator bit
for bit with the simulator).
"""

from unittest import mock

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

import neuron_sim as ns
from tests.coupling.cable_rigid import test_cable_rigid_controls as controls

WRITES = {'speed': dict(speed=np.float32(-.5)), 'stiffness': dict(link_stiffness=np.float32(20))}
RESET = 1


def stepped(device, write):
    """The records (qpos, qvel and the link's float fields) of the three steps after ``Sim.reset([RESET])``."""
    made = ns.Sim

    with mock.patch.object(ns, 'Sim', lambda source, nenv, _device: made(source, nenv, device)):
        sim = controls._attached()
    handle = sim.solver('coupling')
    sim.step()
    if write:
        handle.write(**WRITES[write])
    sim.step()
    sim.reset([RESET])
    records = []
    for _ in range(3):
        sim.step()
        record = dict(sim.read('qpos', 'qvel'))
        record.update({name: np.array(value) for name, value in handle.read().items()
                       if np.asarray(value).dtype.kind == 'f'})
        records.append(record)
    return records


@pytest.mark.parametrize('write', sorted(WRITES))
def test_reset_row_takes_the_attach_controls_on_cpu(write):
    """The reset row steps as without the write; the other row differs (the write matters)."""
    written, plain = stepped('cpu', write), stepped('cpu', None)
    for got, want in zip(written, plain, strict=True):
        for name, value in want.items():
            equal(got[name][RESET], value[RESET], err_msg=name)
    assert any(not np.array_equal(got[name][0], want[name][0])
               for got, want in zip(written, plain, strict=True) for name in want)


@pytest.mark.simulator
@pytest.mark.parametrize('write', sorted(WRITES))
def test_every_device_resets_the_link_controls_alike(write):
    from tests.support.simulated_trainium import trainium

    cpu, sim = stepped('cpu', write), stepped('sim', write)
    with trainium():
        trn = stepped('trn', write)
    for got, want in zip(sim, cpu, strict=True):
        for name, value in want.items():
            error = np.abs(got[name].astype(np.float64) - value)
            assert np.all(error <= 16 * np.finfo(np.float32).eps * (1 + np.abs(value))), (name, error.max())
    for got, want in zip(trn, sim, strict=True):
        shared = got.keys() & want.keys()          # trainium reads the resident grid, without the host's old_ fields
        assert {'qpos', 'qvel', 'position', 'length'} <= shared
        for name in shared:
            equal(got[name], want[name], err_msg=name)
