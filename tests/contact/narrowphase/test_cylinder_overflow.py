"""cylinder_overflow: the cylinder-cylinder contact count clipped to the slot capacity, with the overflow flag."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from tests.constraint.core.test_efc_jac import compile_program
from copy import copy
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_compact.reference import assemble
from neuron_sim.contact.narrowphase.cylinder_cylinder_contacts import cylinder_cylinder_contacts


GEOMETRY = ('dist', 'pos', 'frame')
PARAMETERS = ('geom', 'dim', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp')


@pytest.fixture(scope='module')
def seed7(tmp_path_factory):
    from tests.support.mujoco_reference.boundary32 import legacy_cylinder_pair_cases

    model, poses, _ = legacy_cylinder_pair_cases(3, 7, False)
    xml = tmp_path_factory.mktemp('seed7') / 'model.xml'
    mujoco.mj_saveLastXML(str(xml), model)
    return model, poses, xml


@pytest.fixture(scope='module', params=[np.float32, np.float64], ids=['float32', 'float64'])
def records(seed7, request):
    model, poses, _ = seed7
    dtype = request.param
    ref = copy(model)
    size = model.geom_size.astype(dtype)
    ref.geom_size[:] = size
    ref.geom_rbound[:] = np.linalg.norm(ref.geom_size[:, :2], axis=1)
    pos = np.array([data.geom_xpos for data in poses], dtype=dtype)
    mat = np.array([data.geom_xmat for data in poses], dtype=dtype).reshape(-1, 2, 3, 3)
    valid, *geometry = cylinder_cylinder_contacts(
        pos[:, 0], mat[:, 0], size[0], pos[:, 1], mat[:, 1], size[1],
        ccd_tolerance=ref.opt.ccd_tolerance, ccd_iterations=ref.opt.ccd_iterations)
    numpy_ref = dict(zip(GEOMETRY, geometry, strict=True))
    c_rows = {name: np.zeros_like(field) for name, field in numpy_ref.items()}
    c_valid = np.zeros_like(valid)
    data = mujoco.MjData(ref)
    for env in range(len(poses)):
        data.geom_xpos[:] = pos[env]
        data.geom_xmat[:] = mat[env].reshape(2, 9)
        mujoco.mj_collision(ref, data)
        assert data.ncon and np.all(data.contact.dist < data.contact.includemargin)
        c_valid[env, :data.ncon] = True
        for name, field in c_rows.items():
            rows = field[env, :data.ncon]
            rows[:] = getattr(data.contact, name).reshape(rows.shape)
    params = {name: getattr(data.contact, name)[0].copy() for name in PARAMETERS}
    if dtype == np.float32:
        assert np.any(c_valid.sum(axis=1) != valid.sum(axis=1))
    else:
        np.testing.assert_array_equal(c_valid.sum(axis=1), valid.sum(axis=1))
        assert_fields({'contact_' + name: numpy_ref[name][valid] for name in GEOMETRY},
                      {'contact_' + name: c_rows[name][c_valid] for name in GEOMETRY},
                      'contact_assemble', dtype=dtype)
    return dtype, params, ((c_valid, c_rows), (valid, numpy_ref))


def _expected_sources(mask, selected, capacity, dtype):
    if capacity == mask.size:
        return np.where(mask, np.arange(capacity), -1)
    sources = np.flatnonzero(mask)
    winners = sources[:capacity]
    if dtype == np.float32:
        winners = selected[:len(winners)]
        assert np.isin(winners, sources).all() and len(np.unique(winners)) == len(winners)
    expected = np.full(capacity, -1)
    expected[:len(winners)] = winners
    return expected


@pytest.mark.parametrize('capacity', [5, 3, 2], ids=['full', 'three', 'two'])
def test_count_capacity(seed7, records, capacity):
    dtype, params, routes = records
    spec = mujoco.MjSpec.from_file(str(seed7[2]))
    if capacity < 5:
        spec.add_numeric(name='max_contact_points', data=[capacity])
    model = loader.put_model(spec.compile())
    layout = make_contact_layout(model)
    assert (layout.npair, layout.ncand, layout.ncon_max) == (1, 5, capacity)
    for valid, raw in routes:
        counts = valid.sum(axis=1)
        kept = np.minimum(counts, capacity)
        output = assemble(layout, make_contact_params(model), *(raw[name] for name in GEOMETRY),
                          np.ones((len(valid), 1), bool), validity=[(slice(None), valid)])
        assert_fields(output, dict(ncon=kept, contact_overflow=counts - kept), 'contact_assemble', dtype=dtype)
        for env, selected in enumerate(output['contact_cand']):
            depths = raw['dist'][env, valid[env]]
            assert np.all(depths == depths[0])
            expected = _expected_sources(valid[env], selected, capacity, dtype)
            active = expected >= 0
            want = {'contact_cand': expected}
            for name, value in params.items():
                want['contact_' + name] = np.broadcast_to(value, (capacity, *value.shape))
            for name, fill in zip(GEOMETRY, (CONTACT_INACTIVE_DIST, 0, 0), strict=True):
                field = raw[name][env, expected].copy()
                field[~active] = fill
                want['contact_' + name] = field
            assert_fields({key: output[key][env] for key in want}, want, 'contact_assemble', dtype=dtype)
            for name in GEOMETRY:
                key = 'contact_' + name
                np.testing.assert_array_equal(output[key][env, active], want[key][active], err_msg=key)


@pytest.mark.parametrize('capacity,count', [(5, 7), (3, 129), (2, 1)])
@pytest.mark.parametrize('route', [0, 1], ids=['rounded-C', 'pair'])
@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
def test_replay(seed7, records, capacity, count, route, level, tmp_path):
    from neuron_sim.contact.narrowphase import cylinder_overflow as kernel
    from tests.support import kernel_contract_checks as _testing

    dtype, params, streams = records
    mask, rows = streams[route]
    np.testing.assert_array_equal(mask.sum(axis=1), [4, 4, 3] if route and dtype == np.float32 else [3, 3, 3])
    for valid, depths in zip(mask, rows['dist'], strict=True):
        assert np.all(depths[valid] == depths[valid][0])

    spec = mujoco.MjSpec.from_file(str(seed7[2]))
    if capacity < mask.shape[1]:
        spec.add_numeric(name='max_contact_points', data=[capacity])
    group = (count + 127) // 128
    built = kernel.build(loader.put_model(spec.compile()), group)
    batch = 128 * group
    env = np.arange(batch) % len(mask)
    hit = np.arange(batch) < count
    payload = [rows[key][env].copy() for key in GEOMETRY]
    payload[0][~mask[env]] = -1
    args = tuple(np.ascontiguousarray(value, input_dtype).reshape(shape) for value, input_dtype, shape in
                 zip((*payload, hit, mask[env]), built.dtypes, built.shapes, strict=True))
    if level == 1:
        with _testing.simulator_only():
            output = built.simulate_batch(*args)
    else:
        output, _, _ = compile_program(built, args, tmp_path)
    got = {key: value.reshape(batch, -1) for key, value in zip(built.writes, output, strict=True)}
    original = mask[env].sum(axis=1) * hit
    kept = np.minimum(original, capacity)
    want = dict(ncon=kept[:, None], contact_overflow=(original - kept)[:, None])
    expected = np.stack([_expected_sources(mask[index] & enabled, selected, capacity, dtype)
                         for index, enabled, selected in zip(env, hit, got['contact_cand'], strict=True)])
    want['contact_cand'] = expected
    for key, value in params.items():
        field = np.broadcast_to(value, (batch, capacity, *value.shape)).reshape(batch, -1)
        want['contact_' + key] = field.astype(np.float32) if field.dtype.kind == 'f' else field
    for name, fill in zip(GEOMETRY, (CONTACT_INACTIVE_DIST, 0, 0), strict=True):
        field = rows[name][env[:, None], expected].astype(np.float32)
        field[expected < 0] = fill
        want['contact_' + name] = field.reshape(batch, -1)
        np.testing.assert_array_equal(got['contact_' + name], want['contact_' + name])
    _testing.assert_kernel_fields('contact_assemble', '*', got, want)
