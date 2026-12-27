# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
"""contact_dual_reduction: a mindist and a maxforce contact sensor read from the same records by one resident caller."""

import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.contact_sensor_reduction_sources import run
from neuron_sim.types import SensorType
from tests.support import compiled as compiler
from tests.sensors.contact import test_contact_sensor_reduction_sources as sources


def _probe(model, group, count):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.sensors.contact import contact_dual_reduction as dual
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    target = cx.temp(model.nsensordata, 1)
    cx.fields['sensordata'] = target
    geom = cx.temp(count, 2, nl.int32)
    fields = [cx.temp(count, width) for width in (1, 6, 1, 3, 9)]
    before = cx.live
    dual.emit(cx, model, geom, *fields)
    assert cx.live == before and cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(initial, geom, active, wrench, dist, pos, frame):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((initial, geom, active, wrench, dist, pos, frame)):
            nisa.dma_copy(dst=slots[num], src=field)
        dual.execute_ops(slots, ops)
        out = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[0])
        return out

    return kernel, cx.peak


def _states(mjm):
    states = []
    for nearest, base in enumerate(sources._states(mjm, np.float32, 1., False)):
        swapped = copy.copy(base)
        rows = base.contact.efc_address[:, None] + np.arange(3)
        swapped.efc_force[rows] = base.efc_force[rows[::-1]]
        mujoco.mj_sensorAcc(mjm, swapped)
        for state, strongest in ((base, 1 - nearest), (swapped, nearest)):
            for mode, winner in (('mindist', nearest), ('maxforce', strongest)):
                reading = state.sensordata[sources._interval(mjm, mode)]
                np.testing.assert_array_equal(reading[4:7], base.contact.pos[winner])
            states.append(state)
    return states


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('order', [('mindist', 'maxforce'), ('maxforce', 'mindist')], ids=['near-first', 'force-first'])
def test_dual_readout(order, nenv, compiled, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing

    mjm = sources._model(order)
    model = put_model(mjm)
    samples = _states(mjm)
    states = [samples[env % len(samples)] for env in range(nenv)]
    data = put_data(mjm, states, model, np.float32)
    initial = (1000 + np.arange(nenv * model.nsensordata, dtype=np.float32)).reshape(nenv, -1)
    numpy_ref = run(model, data.replace(sensordata=initial.copy())).sensordata
    address = table(model, (SensorType.CONTACT,)).address
    oracle = initial.astype(np.float64)
    oracle[:, address] = np.stack([state.sensordata[address] for state in states])

    active = data.contact_cand >= 0
    count = active.shape[1]
    records = [data.contact_geom, active[..., None].astype(np.float32), contact_force(model, data),
               data.contact_dist[..., None], data.contact_pos, data.contact_frame.reshape(nenv, count, 9)]
    slots = np.broadcast_to(np.arange(count), (nenv, count)).copy()
    for env in np.flatnonzero((np.arange(nenv) // len(samples)) % 2):
        first, second = np.flatnonzero(active[env])
        slots[env, [first, second]] = [second, first]
    group = (nenv + 127) // 128
    padded = np.arange(128 * group) % nenv
    fields = [initial[..., None], *(field[np.arange(nenv)[:, None], slots] for field in records)]
    args = [field[padded].reshape(128, group, *field.shape[1:]) for field in fields]
    kernel, _ = _probe(model, group, count)
    if compiled:
        neff, result = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    actual = result.reshape(128 * group, -1)[:nenv]
    got = {'sensordata': actual}
    assert_fields(got, {'sensordata': oracle}, 'sensor_acc', dtype=np.float32)
    _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': numpy_ref})
    guards = np.setdiff1d(np.arange(model.nsensordata), address)
    np.testing.assert_array_equal(actual[:, guards], initial[:, guards])
