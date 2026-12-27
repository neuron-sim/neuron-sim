"""gather_contact_friction: per-slot contact friction gathered from the fixed slot tables after a refresh."""

import numpy as np
import pytest

from neuron_sim.contact.slots.contact_friction_to_dense import contact_friction_to_dense
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run


def _probe(group, slots, records):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import gather_contact_friction as gather

    cx = _conv.Context(group)
    friction = cx.temp(slots, 5)
    inverse = cx.temp(1, records, nl.int32)
    borrowed = cx.live
    targets = tuple(tile.slot for tile in gather.emit(cx, friction, inverse))
    assert cx.live == borrowed + 4 * group * (1 + 5 * min(slots, records))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(field, mapping):
        tiles = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        nisa.dma_copy(dst=tiles[friction.slot], src=field)
        nisa.dma_copy(dst=tiles[inverse.slot], src=mapping)
        gather.execute_ops(tiles, ops)
        outputs = []
        for target in targets:
            result = nl.ndarray(shapes[target], types[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[target])
            outputs.append(result)
        return tuple(outputs)

    return kernel


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,records', [(1, 4), (7, 7), (129, 7)])
def test_swap_active_slots(nenv, records, compiled, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    slots = 5
    group = (nenv + 127) // 128
    padded = 128 * group
    friction = 1 + np.arange(padded * slots * 5, dtype=np.float32).reshape(padded, slots, 5)
    inverse = np.full((padded, records), -1, np.int32)
    for env in range(nenv):
        if env % 4 != 2:
            inverse[env, [0, 2, 3]] = (np.array([4, 0, 3]) + env) % slots
        if records >= 7 and env % 4 == 1:
            inverse[env, [4, 6]] = (np.array([1, 2]) + env) % slots
    swapped = inverse.copy()
    changed_env = 128 if nenv > 128 else 0
    swapped[changed_env, [0, 3]] = inverse[changed_env, [3, 0]]
    kernel = _probe(group, slots, records)
    for frame, mapping in enumerate((inverse, swapped)):
        args = friction.reshape(128, group, slots, 5), mapping.reshape(128, group, 1, records)
        count, dense = _run(kernel, args, compiled, tmp_path / str(frame))
        expected = contact_friction_to_dense(friction, mapping)
        counts = np.asarray([len(rows) for rows in expected], np.int32)
        np.testing.assert_array_equal(count, counts.reshape(128, group, 1, 1), strict=True)
        want = np.zeros((padded, min(slots, records), 5), np.float32)
        for env, rows in enumerate(expected):
            want[env, :len(rows)] = rows
        want = want.reshape(128, group, min(slots, records), 5)
        _testing.assert_kernel_fields('contact_assemble', '*', {'contact_friction': dense},
                                      {'contact_friction': want})
        np.testing.assert_array_equal(dense, want, strict=True)
