"""fixed_slot_contact_dim: the contact dimension of each fixed slot written from the pair tables, swapped and missing records."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
import mujoco
from tests.support import compiled as compiler
from tests.support import fixtures as testing
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.contact.core.contact_params import make_contact_params


def build_witness(dtype):
    """Return MjModel, Model, forwarded sources and per-env {slot: (candidate, C index)}."""
    dims = (3, 3, 6, 3)
    bodies = ''.join(f'<body pos="{index} 0 .125"><joint/><geom name="ball{index}"/></body>'
                     for index in range(len(dims)))
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{index}" condim="{dim}"/>'
                    for index, dim in enumerate(dims))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <default><joint type="slide" axis="0 0 1"/><geom size=".25" contype="0" conaffinity="0"/></default>
        <worldbody><geom name="floor" type="plane" size="5 5 .125"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    assert layout.ncand == layout.npair == layout.ncon_max == len(dims)
    destinations = {}
    grouped = {}
    for (*geom, dim), ((_, candidate, width),) in layout.candidates.items():
        assert width == 1
        grouped.setdefault(dim, []).append((candidate, tuple(geom)))
    for dim, group in grouped.items():
        for position, (candidate, geom) in enumerate(sorted(group)):
            destinations[geom] = slot_of_candidate(layout, dim, position), candidate

    sources, owners = [], []
    for raised in range(2):
        source = mujoco.MjData(mjm)
        source.qpos[raised] = dtype(.5)
        mujoco.mj_forward(mjm, source)
        active = {}
        for index, contact in enumerate(source.contact):
            slot, candidate = destinations[tuple(sorted(contact.geom))]
            assert slot not in active and contact.efc_address >= 0
            active[slot] = candidate, index
        sources.append(source)
        owners.append(active)
    return mjm, model, sources, owners


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 2])
def test_fixed_slot_dim(dtype, nenv):
    mjm, model, sources, owners = build_witness(dtype)
    sources = sources[:nenv]
    data = loader.make_data(model, nenv, dtype)
    for env, source in enumerate(sources):
        data.geom_xpos[env] = source.geom_xpos
        data.geom_xmat[env] = source.geom_xmat.reshape(-1, 3, 3)
    result = contact_assemble.run(model, data)
    params = make_contact_params(model)
    assert owners[0].keys() != owners[1].keys()
    for env, source in enumerate(sources):
        active = owners[env]
        slots = np.flatnonzero(result.contact_cand[env] >= 0)
        assert source.ncon == result.ncon[env] == len(params.dim) - 1
        by_geom = {tuple(contact.geom): index for index, contact in enumerate(source.contact)}
        assert (mjm.geom('floor').id, mjm.geom(f'ball{env}').id) not in by_geom
        expected_slots = sorted(active)
        candidates, indices = np.array([active[slot] for slot in expected_slots]).T
        got = {'slot': slots, 'contact_cand': result.contact_cand[env, slots],
               'contact_geom': result.contact_geom[env, slots], 'contact_dim': result.contact_dim[env, slots]}
        want = {'slot': expected_slots, 'contact_cand': candidates,
                'contact_geom': source.contact.geom[indices], 'contact_dim': source.contact.dim[indices]}
        testing.assert_fields(got, want, 'contact_assemble', dtype=dtype)
        recovered = [by_geom[tuple(geom)] for geom in got['contact_geom']]
        testing.assert_fields({'contact': recovered, 'dim': params.dim[got['contact_cand']]},
                              {'contact': indices, 'dim': source.contact.dim[recovered]},
                              'contact_assemble', dtype=dtype)
        hole, = set(range(len(params.dim))) - active.keys()
        assert np.any((slots > hole) & (params.dim[indices] != want['contact_dim']))


def _run(kernel, args, compiled, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    if compiled:
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    return dict(zip(kernel.writes, outputs, strict=True))


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def testdevice(nenv, compiled, tmp_path):
    from neuron_sim.contact.slots import fixed_slot_contact_dim as device
    from tests.support import kernel_contract_checks as _testing

    _, model, sources, owners = build_witness(np.float32)
    layout = make_contact_layout(model)
    data = loader.make_data(model, len(sources), np.float32)
    for scene, source in enumerate(sources):
        data.geom_xpos[scene] = source.geom_xpos
        data.geom_xmat[scene] = source.geom_xmat.reshape(-1, 3, 3)
    numpy_ref = contact_assemble.run(model, data)

    group = (nenv + 127) // 128
    kernel = device.build(model, group)
    slot, valid, pair_dim = (np.zeros(shape, np.int32) for shape in kernel.shapes)
    slot.fill(-1)
    pair_dim[..., 0] = layout.pair_dim
    expected = np.zeros_like(slot)
    numpy_ref_dim, numpy_ref_valid = np.zeros_like(slot), np.zeros_like(valid)
    for env in range(nenv):
        scene = env % len(sources)
        lane = divmod(env, group)
        order = np.roll(np.arange(layout.ncon_max), env + 1)
        slot[lane][:, 0] = order
        for query, fixed in enumerate(order):
            if fixed in owners[scene]:
                _, record = owners[scene][fixed]
                valid[lane][query, 0] = 1
                expected[lane][query, 0] = sources[scene].contact.dim[record]
        active = numpy_ref.contact_cand[scene, order] >= 0
        numpy_ref_valid[lane][:, 0] = active
        numpy_ref_dim[lane][:, 0] = np.where(active, numpy_ref.contact_dim[scene, order], 0)

    got = _run(kernel, (slot, valid, pair_dim), compiled, tmp_path)
    for flags, dims in ((valid, expected), (numpy_ref_valid, numpy_ref_dim)):
        _testing.assert_kernel_fields('contact_assemble', '*', got, {'contact_valid': flags, 'contact_dim': dims})


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_runtime_pair_table(compiled, tmp_path):
    from neuron_sim.contact.slots import fixed_slot_contact_dim as device
    from tests.support import kernel_contract_checks as _testing

    _, model, sources, owners = build_witness(np.float32)
    layout = make_contact_layout(model)
    kernel = device.build(model)
    slot, valid, pair_dim = (np.zeros(shape, np.int32) for shape in kernel.shapes)
    slot[..., 0] = np.arange(layout.ncon_max)
    valid[:2] = 1
    pair_dim[0, 0, :, 0] = [1, 3, 4, 6]
    pair_dim[1, 0, :, 0] = [6, 4, 3, 1]
    expected = np.zeros_like(slot)
    pair_of = {tuple(geom): pair for pair, geom in enumerate(layout.pair_geom)}
    for source, active in zip(sources, owners, strict=True):
        for fixed, (_, record) in active.items():
            pair = pair_of[tuple(source.contact.geom[record])]
            expected[:2, 0, fixed] = pair_dim[:2, 0, pair]
    got = _run(kernel, (slot, valid, pair_dim), compiled, tmp_path)
    _testing.assert_kernel_fields('contact_assemble', '*', got, {'contact_valid': valid, 'contact_dim': expected})
