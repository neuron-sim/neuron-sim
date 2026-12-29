"""``drive_dc_link`` keeps each environment to itself, and a bad environment gets the same result on every device.

The kernel computes each environment on its own: a NaN or an Inf in one environment's voltage, capacitance or any
current leaves every output of the other environments bit for bit as it was, in several batch layouts. A NaN
``torque_constant`` (refused at attach) is a constant of every environment, so every environment's current is NaN;
that is why every link's sag changed when the attach check was patched out
(``docs/design/wiring-audit-actuation.md``), not a reduction across environments.

The NumPy reference refuses a non-finite or negative current on a connected channel and a link voltage outside
``[0, voltage_limit]``; the kernel took them, and gave a link with a NaN current a full charge (sag 0). Now the
chain's rule for a diverged environment (``chain.per_environment``) refuses an environment whose state is not finite
before the member runs, on every device: it gets the standard actuation and keeps its state, the others step as
without it (``docs/topics/actuation.md``); the member refuses on the simulator and on trainium what the reference
refuses of a finite batch (``drive_dc_link._refuse``), so a sag out of range refuses the step on every device.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.device_routing import bound
from tests.actuation.wiring.test_drive_lag import case
from tests.actuation.wiring.test_motor_current import MOTOR

GROUP_ID = np.array([0, 0, -1])
LIMIT = np.float32(48)
CONSTANTS = dict(capacitance=np.float32(.002), voltage_limit=LIMIT, torque_constant=MOTOR['torque_constant'])
SAG = np.array([[47.9], [40], [0]], np.float32)
SUPPLY = np.array([[.5, 0, 0], [0, .2, 0], [3, 3, 3]], np.float32)
BAD, GOOD = 1, [0, 2]
STEPS = 3


def stepped(device, kind=None):
    """``STEPS`` records (the actuation solver state, ``actuator_force``, ``qfrc_actuator``, ``qvel``) of the
    ``drive_dc_link`` wiring scene on ``device``, with environment ``BAD``'s ``kind`` bad first."""
    sag, supply = SAG.copy(), SUPPLY.copy()
    if kind == 'sag':
        sag[BAD] = np.nan
    elif kind == 'supply':
        supply[BAD, 0] = np.nan
    elif kind == 'range':
        sag[BAD] = -1                                    # a link voltage above voltage_limit: finite, refused
    sim = case(actuation.Options(inserts=(ops.Use('drive_dc_link', group_id=GROUP_ID, **CONSTANTS),),
                                 initial={'drive_dc_link_sag': sag}), device=device)
    solver = sim.solver('actuation')
    solver.write(drive_dc_link_supply_current=supply)
    if kind == 'qvel':
        qvel = sim.read('qvel')['qvel'].copy()
        qvel[BAD] = np.nan
        sim.write(qvel=qvel)
    records = []
    for _ in range(STEPS):
        sim.step()
        record = dict(solver.read())
        record.update(sim.read('actuator_force', 'qfrc_actuator', 'qvel'))
        records.append({name: np.array(value, copy=True) for name, value in record.items()})
    return records


def assert_close(actual, expected):
    """Every record within the bound of the actuation step (``device_routing.bound``), NaN where cpu has NaN."""
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        for name, value in want.items():
            same = (got[name] == value) | (np.isnan(got[name]) & np.isnan(value))
            with np.errstate(invalid='ignore'):
                over = ~same & ~(np.abs(got[name].astype(np.float64) - value) <= bound(value))
            assert not over.any(), f'step {index + 1}: {name}: {got[name]} vs {value}'


def assert_rows(actual, expected, rows):
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        for name, value in want.items():
            equal(got[name][rows], value[rows], err_msg=f'step {index + 1}: {name}')


@pytest.mark.simulator
def test_kernel_keeps_each_environment_to_itself():
    """A NaN, +Inf or -Inf in one environment of any input leaves the other environments' outputs bit for bit, with
    one and with several environments per launch."""
    from neuron_sim.actuation.drives.drive_dc_link import kernel

    rng = np.random.default_rng(1)
    groups, branches = 2, 4
    group_id = np.array([0, 1, 0, -1], np.int32)
    for nenv, size in ((3, 1), (6, 4)):
        values = dict(voltage=rng.uniform(0, 48, (nenv, groups)), capacitance=rng.uniform(1e-3, 3e-3, (nenv, groups)),
                      supply=rng.uniform(0, 2, (nenv, branches)), drive=rng.uniform(0, 50, (nenv, branches)),
                      regen=rng.uniform(0, 5, (nenv, branches)))
        values = {name: value.astype(np.float32) for name, value in values.items()}

        def run(values, size=size):
            return kernel.run(values['voltage'], values['capacitance'], LIMIT, group_id, values['supply'],
                              values['drive'], values['regen'], np.float32(.01), G=size)

        clean = run(values)
        others = np.arange(nenv) != BAD
        for name in values:
            for fill in (np.nan, np.inf, -np.inf):
                bad = {key: value.copy() for key, value in values.items()}
                bad[name][BAD, 0] = fill
                result = run(bad)
                for field in kernel.BINDING.writes:
                    equal(getattr(result, field)[others], getattr(clean, field)[others],
                          err_msg=f'{nenv} environments, {name} {fill}: {field}')


@pytest.mark.parametrize('kind', ['sag', 'supply'])
def test_cpu_keeps_a_diverged_environment_to_itself(kind):
    """On cpu the chain refuses the environment: it keeps its state and the other environments step bit for bit as
    without it."""
    bad, clean = stepped('reference', kind), stepped('reference')
    assert_rows(bad, clean, GOOD)
    kept = SAG[BAD] if kind == 'supply' else np.nan
    for record in bad:
        equal(record['drive_dc_link_sag'][BAD], np.broadcast_to(kept, (1,)))


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['sag', 'supply', 'qvel'])
def test_simulator_gives_cpus_result_in_every_environment(kind):
    """On the simulator the other environments step bit for bit as without the bad one, and every environment,
    the bad one included, gets cpu's result within the bound of the actuation step. Before, the bad environment's
    link had sag 0 (a full charge) where cpu kept its state."""
    bad = stepped('sim', kind)
    assert_rows(bad, stepped('sim'), GOOD)
    assert_close(bad, stepped('reference', kind))


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['sag', 'supply'])
def test_trainium_gives_the_simulators_result_in_every_environment(kind):
    """On trainium (trainium code, every launch in the NKI simulator) the chain is a host stage of the resident step
    and refuses as on the simulator: the records equal the simulator's bit for bit."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        actual = stepped('trn', kind)
    assert_rows(actual, stepped('sim', kind), slice(None))


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_a_link_voltage_out_of_range_refuses_the_step(device):
    """A finite sag that puts the link voltage outside ``[0, voltage_limit]`` is no diverged state: the step is
    refused with the reference's message, on cpu and now on the simulator (which stepped it before)."""
    with pytest.raises(ValueError, match='voltage outside finite link limits'):
        stepped(device, 'range')
