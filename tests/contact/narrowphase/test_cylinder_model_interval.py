"""cylinder_model_interval: the legacy and native cylinder-cylinder slot intervals chosen per model, both modes in one batch."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.narrowphase import cylinder_model_interval as device
import mujoco
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_cylinder_cylinder import reference as narrowphase_cylinder_cylinder
from neuron_sim.types import DisableBit
from tests.runtime.test_cylinder_cap_mode_cardinality import XML
from tests.contact.core.test_native_cap_slots_reference import FIELDS, SEGMENT
from tests.contact.core.test_narrowphase_sdf_reference import _cap_points
from tests.support import compiled as compiler


def _case(native, dtype):
    spec = mujoco.MjSpec.from_string(XML)
    spec.pairs[0].name = 'cap'
    for name, kind, pos in [('floor', mujoco.mjtGeom.mjGEOM_PLANE, [0, 0, -5]),
                            ('far', mujoco.mjtGeom.mjGEOM_CYLINDER, [5, 0, 0])]:
        spec.worldbody.add_geom(name=name, type=kind, size=[.2, .3, .1], pos=pos)
        spec.add_pair(geomname1=name, geomname2='tip')
    spec.add_pair(geomname1='base', geomname2='far')
    mjm = spec.compile()
    geom = [mjm.geom(name).id for name in ('base', 'tip')]
    state = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, state)
    if native:
        state.geom_xpos[geom[1], 2] = dtype(.55)
    else:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        mjm.geom_size[geom[1], :2] = np.float32([.17, .36])
        state.geom_xpos[geom] = np.float32([[2, 0, 0], [2.02, .03, .55]])
    precision = dtype if native else np.float32
    mjm.opt.ccd_tolerance = precision(mjm.opt.ccd_tolerance)
    mjm.geom_size[:] = mjm.geom_size.astype(precision)
    cylinders = mjm.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER
    mjm.geom_rbound[cylinders] = np.linalg.norm(mjm.geom_size[cylinders, :2], axis=1)
    state.geom_xpos[:] = state.geom_xpos.astype(dtype)
    state.geom_xmat[:] = state.geom_xmat.astype(dtype)
    return mjm, state, geom


def _reference(mjm, state, geom, reverse=False):
    from tests.support.mujoco_reference import mjref

    if reverse:
        for field in (mjm.geom_size, mjm.geom_rbound, state.geom_xpos):
            field[geom] = field[geom[::-1]]
    mujoco.mj_collision(mjm, state)
    want = mjref.contacts(mjm, state)
    assert want['active'].all() and np.all(want['geom'] == geom)
    if reverse:
        want['frame'].reshape(-1, 3, 3)[:, ::2] *= -1
    return want


def _check_records(mjm, got, choices, dtype, native, centers):
    from tests.support.mujoco_reference import metrics

    want = choices[0]
    if native and dtype == np.float32:
        want = dict(want, pos=_cap_points(want['pos'], got['pos'], mjm.geom('base').size[0]))
    key = SEGMENT if native else SEGMENT + '@mpr'
    for reference in (want, *choices[1:]):
        pairs, excused, problems = metrics.boundary_align(mjm, reference, got, np.dtype(dtype).name)
        assert len(pairs) == len(reference['dist']) == len(got['dist']) and not excused and not problems
        oracle, actual = np.array(pairs).T
        if not native:
            delta = centers[1] - centers[0]
            perpendicular = np.array([-delta[1], delta[0]])
            tilted = oracle != 0
            actual_side = (got['pos'][actual[tilted], :2] - centers[0, :2]) @ perpendicular
            c_side = (reference['pos'][oracle[tilted], :2] - centers[0, :2]) @ perpendicular
            if not np.array_equal(np.sign(actual_side), np.sign(c_side)):
                continue
        testing.assert_fields({'cand_' + name: got[name][actual] for name in FIELDS},
                              {'cand_' + name: reference[name][oracle].reshape(got[name].shape) for name in FIELDS},
                              key, dtype=dtype)
        return
    pytest.fail('Tilted cap contacts do not match a complete C manifold')


def _run(native, dtype, baseline=None):
    mjm, state, geom = _case(native, dtype)
    model = loader.put_model(mjm).cast(dtype)
    assert not model.opt.disableflags & DisableBit.MULTICCD
    assert bool(model.opt.disableflags & DisableBit.NATIVECCD) == (not native)
    layout = make_contact_layout(model)
    interval, = layout.candidates[(*geom, mjm.pair('cap').dim.item())]
    pair, start, width = interval
    stop = start + width
    assert width == (4 if native else 5) and 0 < start < stop < layout.ncand
    data = loader.make_data(model, 1, dtype)
    data.geom_xpos[0] = state.geom_xpos
    data.geom_xmat[0] = state.geom_xmat.reshape(-1, 3, 3)
    data.pair_hit[:] = False
    data.pair_hit[0, pair] = True
    if baseline is None:
        choices = [_reference(mjm, state, geom)]
        if not native and dtype == np.float32:
            choices.append(_reference(*_case(native, dtype), reverse=True))
    else:
        expected_interval, choices = baseline
        assert interval == expected_interval

    outside = np.r_[0:start, stop:layout.ncand]
    family = next(group for group in layout.families if group.name == 'cylinder_cylinder')
    assert 0 < family.slots.start < start < stop < family.slots.stop
    guards = {}
    for name in FIELDS:
        field = getattr(data, 'cand_' + name)
        field[:] = -1 - np.arange(field.size).reshape(field.shape)
        for guard in (slice(family.slots.start, start), slice(stop, family.slots.stop)):
            field[:, guard] = CONTACT_INACTIVE_DIST if name == 'dist' else 0
        guards[name] = field[:, outside].copy()
    result = narrowphase_cylinder_cylinder.candidates(model, data)
    got = {}
    for name in FIELDS:
        field = getattr(result, 'cand_' + name)
        np.testing.assert_array_equal(field[:, outside], guards[name])
        got[name] = field[0, start:stop]
    margin = make_contact_params(model).includemargin[start:stop]
    valid = got['dist'] < margin
    expected = np.isin(np.arange(width), range(4) if native else [0, 3, 4])
    testing.assert_fields({'cand_valid': valid}, {'cand_valid': expected}, SEGMENT, dtype=dtype)
    got.update(geom=np.tile(layout.pair_geom[pair], (width, 1)), includemargin=margin)
    _check_records(mjm, {name: values[valid] for name, values in got.items()}, choices, dtype, native,
                   state.geom_xpos[geom])
    return interval, choices


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('first', [True, False], ids=['native-first', 'legacy-first'])
def test_reference_model_switch(first, dtype):
    baselines = {native: _run(native, dtype) for native in (first, not first)}
    for native in (first, not first, first):
        _run(native, dtype, baselines[native])


def _probe(model, pair, group, capacity):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    interval = device.build(model)[pair]
    cx = _conv.Context(group)
    table = cx.temp(capacity, 1, nl.int32)
    for offset in range(interval.width):
        row = table.rows(interval.start + offset, 1)
        cx.issue('fill', row, row, offset + 1)
    shape = cx.shapes[table.slot]

    @nki.jit
    def kernel(sentinels):
        resident = nl.ndarray(shape, nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=resident, src=sentinels)
        _conv.execute_ops([resident], cx.ops)
        result = nl.ndarray(shape, nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=resident)
        return result

    return kernel, interval


@pytest.mark.parametrize('native_first', [True, False], ids=['native-first', 'legacy-first'])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_model_switch(native_first, compiled, nenv, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing

    group = (nenv + 127) // 128
    for native in (native_first, not native_first):
        mjm, _, _ = _case(native, np.float32)
        model = loader.put_model(mjm)
        layout = make_contact_layout(model)
        pair, = np.flatnonzero(layout.pair_id == mjm.pair('cap').id)
        kernel, interval = _probe(model, int(pair), group, layout.ncand)
        source = np.full((128 * group, layout.ncand), -1, np.int32)
        source[:nenv] -= np.arange(1, nenv * layout.ncand + 1, dtype=np.int32).reshape(nenv, layout.ncand)
        source = source.reshape(128, group, layout.ncand, 1)
        start, width, stop = (8, 4, 12) if native else (9, 5, 14)
        expected = source.copy()
        expected[:, :, start:stop, 0] = np.arange(1, width + 1)
        if compiled:
            neff, actual = compiler.compile_trn2(kernel, source, artifacts_dir=str(tmp_path / str(native)),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            with _testing.simulator_only():
                actual = nki.simulate(kernel)(source)
        np.testing.assert_array_equal(actual, expected)
        assert interval == (start, width, stop)
