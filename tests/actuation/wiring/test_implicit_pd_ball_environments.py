"""``pd_law="implicit_pd_ball"`` with a diverged environment: the same result on cpu, the simulator and trainium.

The law with a device build follows the drive chain's rule for a diverged environment (``chain.per_environment``):
an environment with a NaN or an infinity in a field the law takes (``M``, ``qpos``, ``qvel``, ``qfrc_applied``,
``qfrc_actuator``, its inputs and its state), or in what it writes, keeps ``qfrc_actuator`` as ordinary actuation left
it and its law state. On cpu the host step makes that check; on the simulator and on trainium the law's kernel makes
it in each environment's row (``implicit_pd_ball._refusal``), inside the resident step. Before, cpu refused the
environment and the kernel gave it its own NaN result (and stepped a refused cpu row on). Each case: environment
``BAD`` poisoned before the first step, two steps; the other environments bit for bit as in the run without the
poison on that device; ``BAD`` within the bound of the actuation step (``device_routing.bound``) of cpu's, NaN where
cpu has NaN; on trainium (``tests.support.simulated_trainium``, every launch in the NKI simulator) every record the
simulator's bit for bit, and the law launched on the device (no host stage).
"""

import numpy as np
import pytest

from neuron_sim.actuation.wiring import pd_law
from tests.actuation.wiring import device_routing
from tests.actuation.wiring.test_implicit_pd_ball import NAME, ball_case, law_inputs, law_options

BAD = 1
STEPS = 2
FIELDS = ('qpos', 'qvel', 'qfrc_actuator', 'actuator_force')
# what a diverged environment carries: the step's state, a law input and the law's own state
KINDS = ('qvel', 'qpos', 'target_qvel', 'kp', 'target_qpos', 'rotation_error', 'force', 'qvel:inf', 'kd:inf')


def _poison(sim, kind):
    field, fill = (kind.split(':') + ['nan'])[:2]
    fill = np.inf if fill == 'inf' else np.nan
    name = field if field in ('qpos', 'qvel') else f'{NAME}_{field}'
    value = (sim.read(name) if field in ('qpos', 'qvel') else sim.solver('actuation').read())[name].copy()
    value[BAD] = fill
    if field in ('qpos', 'qvel'):
        sim.write(**{name: value})
    elif sim._adapter is not None:
        sim._store(name, np.arange(sim.nenv), value)      # a diverged step leaves it in the resident batch
    else:
        sim._data = sim._data.replace(**{name: value})


def records(device, kind=None):
    """``STEPS`` records (the Sim fields and the law state) on ``device``, environment ``BAD`` poisoned by ``kind``."""
    sim = ball_case(law_options(law_inputs()), device)
    if kind:
        _poison(sim, kind)
    found = []
    for _ in range(STEPS):
        sim.step()
        found.append({**sim.read(*FIELDS), **sim.solver('actuation').read()})
    return found, sim


def other_rows(got, clean):
    for index, (record, want) in enumerate(zip(got, clean, strict=True)):
        for key, value in want.items():
            rows = np.arange(len(value)) != BAD
            np.testing.assert_array_equal(record[key][rows], value[rows], err_msg=f'record {index}, {key}')


def bad_row_close(got, cpu):
    for index, (record, want) in enumerate(zip(got, cpu, strict=True)):
        for key, value in want.items():
            value, other = np.asarray(value), np.asarray(record[key])
            if value.dtype.kind in 'biu':
                np.testing.assert_array_equal(other[BAD], value[BAD], err_msg=f'record {index}, {key}')
                continue
            with np.errstate(invalid='ignore'):
                error = np.abs(other[BAD].astype(np.float64) - value[BAD])
            limit = np.broadcast_to(device_routing.bound(value), value.shape)[BAD]
            same = (other[BAD] == value[BAD]) | (np.isnan(other[BAD]) & np.isnan(value[BAD])) | (error <= limit)
            assert same.all(), (index, key, other[BAD], value[BAD])


@pytest.mark.parametrize('kind', KINDS)
def test_cpu_keeps_the_diverged_environments_state(kind):
    clean, _ = records('reference')
    poisoned, _ = records('reference', kind)
    other_rows(poisoned, clean)
    initial = ball_case(law_options(law_inputs())).solver('actuation').read()
    poisoned_field = f"{NAME}_{kind.split(':')[0]}"
    for name in (f'{NAME}_{field}' for field in ('rotation_error', 'force', 'valid')):
        if name != poisoned_field:
            np.testing.assert_array_equal(poisoned[-1][name][BAD], initial[name][BAD], err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', KINDS)
def test_simulator_gives_cpus_result_in_every_environment(kind):
    cpu, _ = records('reference', kind)
    clean, _ = records('sim')
    sim, _ = records('sim', kind)
    other_rows(sim, clean)
    bad_row_close(sim, cpu)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', KINDS)
def test_trainium_gives_the_simulators_result_and_stays_resident(kind):
    from tests.support.simulated_trainium import trainium

    sim, _ = records('sim', kind)
    with trainium():
        clean, _ = records('trainium')
        trn, stepped = records('trainium', kind)
    other_rows(trn, clean)
    device_routing.same(trn, sim, f'{kind}: trainium against the simulator')
    run = stepped.last_run()
    law = [step for step in run['steps'] if step.get('segment') == pd_law.SEGMENT]
    assert law and all(step['device'] == 'trainium' and step.get('execution') != 'host' for step in law), law
