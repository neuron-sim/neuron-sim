"""gather_contact_solver_params: per-slot contact solver parameters gathered from the fixed slot tables after a refresh."""

import numpy as np
import pytest

from neuron_sim.contact.slots.contact_solver_params_to_dense import contact_solver_params_to_dense
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run
from tests.contact.slots.test_contact_slot_solver_params import sources  # noqa: F401  (fixture)

FIELDS = ('contact_solref', 'contact_solimp')


def _probe(group, records, slots):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import gather_contact_solver_params as gather

    cx = _conv.Context(group)
    inputs = cx.temp(1, records, nl.int32), cx.temp(slots, 2), cx.temp(slots, 5)
    before = cx.live
    targets = tuple(tile.slot for tile in gather.emit(cx, *inputs))
    assert cx.live == before + 4 * group * (1 + min(records, slots) * 7)
    assert cx.peak <= _conv.CAPACITY
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(inverse, solref, solimp):
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate((inverse, solref, solimp)):
            nisa.dma_copy(dst=tiles[num], src=source)
        gather.execute_ops(tiles, ops)
        outputs = []
        for num in targets:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[num])
            outputs.append(out)
        return tuple(outputs)

    return kernel


@pytest.mark.parametrize('sources', [np.float32], indirect=True)
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('perturb', FIELDS)
def test_one_contact(sources, nenv, compiled, perturb, tmp_path):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    scenes, dtype = sources
    rules = metrics.Tolerances.load()
    group = (nenv + 127) // 128
    padded = 128 * group
    lane = np.arange(padded)
    inverse = np.array([[3, 1], [0, 2], [-1, 1], [-1, -1]], np.int32)[lane % 4]
    slots = 2 if nenv == 7 else 4
    if slots == 2:
        inverse //= 2
    inverse[nenv:] = -1
    env, row = np.nonzero(inverse >= 0)
    tables, original = {}, {}
    for name, width in zip(FIELDS, (2, 5), strict=True):
        field = name.removeprefix('contact_')
        original[name] = np.stack([getattr(scene.contact, field) for scene in scenes])[lane % len(scenes)]
        tables[name] = np.full((padded, slots, width), np.nan, dtype)
        tables[name][env, inverse[env, row]] = original[name][env, row]

    kernel = _probe(group, 2, slots)
    for frame in range(3):
        if frame == 1:
            target = 0 if perturb == 'contact_solref' else 1
            tables[perturb][0, inverse[0, target]] += np.float32(.125)
            original[perturb][0, target] += np.float32(.125)
        if frame == 2:
            inverse[0] = inverse[0, ::-1].copy()
            for values in original.values():
                values[0] = values[0, ::-1].copy()
        expected = contact_solver_params_to_dense(*tables.values(), inverse)
        args = (inverse[:, None, :], *tables.values())
        outputs = _run(kernel, tuple(arg.reshape(128, group, *arg.shape[1:]) for arg in args),
                       compiled, tmp_path / f'frame{frame}')
        counts = (inverse >= 0).sum(axis=1, dtype=np.int32)
        np.testing.assert_array_equal(outputs[0], counts.reshape(128, group, 1, 1), strict=True)
        for name, out in zip(FIELDS, outputs[1:], strict=True):
            width = tables[name].shape[-1]
            assert out.shape == (128, group, 2, width)
            actual = out.reshape(padded, 2, width)
            want = np.zeros_like(actual)
            from_c = np.zeros_like(original[name])
            for index, count in enumerate(counts):
                want[index, :count] = expected[index][name]
                from_c[index, :count] = original[name][index, inverse[index] >= 0]
            _testing.assert_kernel_fields('contact_assemble', '*', {name: actual}, {name: want})
            np.testing.assert_array_equal(actual, want, strict=True, err_msg=name)
            bounds = rules.lookup('contact_assemble', name, 'kernel')
            result = metrics.check_array(name, actual, from_c, *bounds, dtype)
            assert result.ok, result.line()
