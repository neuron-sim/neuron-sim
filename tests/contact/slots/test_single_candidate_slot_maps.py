"""single_candidate_slot_maps: slot maps for single-candidate contact pairs, sphere scenes and a lookup scene, after a refresh."""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.slots.single_candidate_slot_map import single_candidate_slot_map
from tests.contact.slots.test_single_candidate_slot_map import sphere_scene
from tests.contact.slots.test_single_candidate_lookup import scene
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run


def _probe(layout, dim, groups, capacity):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import single_candidate_slot_maps as device

    cx = _conv.Context(groups)
    geom, count = cx.temp(capacity, 2, nl.int32), cx.temp(1, 1, nl.int32)
    forward, inverse = device.emit(cx, layout, dim, geom, count)
    assert cx.live == groups * 4 * (3 * capacity + 1 + layout.ncon_max)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(first, first_count, second, second_count):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        snapshots = []
        for pairs, counts in ((first, first_count), (second, second_count)):
            nisa.dma_copy(dst=tiles[geom.slot], src=pairs)
            nisa.dma_copy(dst=tiles[count.slot], src=counts)
            device.execute_ops(tiles, ops)
            for target in (forward.slot, inverse.slot):
                out = nl.ndarray(shapes[target], nl.int32, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=out, src=tiles[target])
                snapshots.append(out)
        return tuple(snapshots)

    return kernel


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frames(compiled, nenv, tmp_path):
    from tests.support.mujoco_reference.kernel_compare import metrics

    model, _, layout = sphere_scene([3, 1, 3, 3])
    state = mujoco.MjData(model)
    groups, capacity = (nenv + 127) // 128, 5
    lanes = 128 * groups
    heights = [[.12, .1, 1, .14], [1, .1, .15, 1], [1, .1, 1, 1], [.12, .1, .15, .14], [1, .1, 1, .14]]
    args, expected, lengths = [], [], []
    for transitions in ((0, 1, 2, 3), (4, 2, 3, 1)):
        pairs = np.empty((lanes, capacity, 2), np.int32)
        pairs[:] = (0, 3)
        counts = np.zeros(lanes, np.int32)
        for env in range(nenv):
            state.qpos[:] = np.asarray(heights[transitions[(env + env // 128) % 4]], np.float32)
            mujoco.mj_forward(model, state)
            contacts = state.contact.geom[state.contact.dim == 3]
            counts[env] = len(contacts)
            pairs[env, :len(contacts)] = contacts[:, ::-1] if env % 2 else contacts
        args.extend((pairs.reshape(128, groups, capacity, 2), counts.reshape(128, groups, 1, 1)))
        expected.extend(single_candidate_slot_map(layout, 3, pairs, counts))
        lengths.append(counts)

    assert expected[0][0, 0] != 0 and lengths[1][0] < lengths[0][0]
    outputs = _run(_probe(layout, 3, groups, capacity), args, compiled, tmp_path)
    for index, (actual, reference) in enumerate(zip(outputs, expected, strict=True)):
        assert actual.shape == (128, groups, 1, reference.shape[1]) and actual.dtype == np.int32
        field = ('record_to_slot', 'slot_to_record')[index % 2]
        result = metrics.check_array(field, actual.reshape(reference.shape), reference, 0, 0, np.float32,
                                     exact_int=True)
        assert result.ok, result.line()
    for frame, counts in enumerate(lengths):
        forward, inverse = (table.reshape(lanes, -1) for table in outputs[2 * frame:2 * frame + 2])
        env, record = np.nonzero(np.arange(capacity) < counts[:, None])
        np.testing.assert_array_equal(inverse[env, forward[env, record]], record)
        env, slot = np.nonzero(inverse >= 0)
        np.testing.assert_array_equal(forward[env, inverse[env, slot]], slot)


@pytest.mark.simulator
@pytest.mark.parametrize('shapes,cap', [(['sphere', 'sphere'], 1), (['sphere', 'capsule'], None)])
def test_reject_unsupported_group(shapes, cap):
    _, _, layout = scene(shapes, [('floor', 's0', 3), ('floor', 's1', 3)], cap)
    with pytest.raises(ValueError, match='uncapped group'):
        _probe(layout, 3, 1, 2)
