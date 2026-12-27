"""tendon_shifted_path: a spatial tendon path whose wrap address moves between frames, against MuJoCo C and the NumPy reference."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.rigid.tendons.test_tendon import c_path, offset_frames, reference_paths
from tests.support import compiled as compiler


def _segments(frames, capacity):
    adr, num = (np.stack([getattr(frame, field) for frame in frames]) for field in ('ten_wrapadr', 'ten_wrapnum'))
    obj = np.full((*num.shape, capacity), -71, np.int32)
    xpos = np.full((*obj.shape, 3), np.nan, np.float32)
    for index, frame in enumerate(frames):
        for tendon, count in enumerate(num[index]):
            obj[index, tendon, :count], xpos[index, tendon, :count] = c_path(frame, tendon)
    return adr, num, obj, xpos


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('kind,nenv,new_index,clear_second', [
    ('sphere', 1, 1, False), ('cylinder', 7, 0, False), ('sphere', 129, 1, True)])
def test_shifted_path(kind, nenv, new_index, clear_second, backend, tmp_path):
    from neuron_sim.rigid.tendons import tendon_shifted_path as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    mjm, frames = offset_frames(kind)
    mjm.site('start').pos[1] += 2 if clear_second else 0.125
    mujoco.mj_forward(mjm, frames[0 if clear_second else 1])
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, frames, model, dtype=np.float32)
    references = {index: path for index, tendon, path in reference_paths(model, data) if tendon == 1}
    capacity = 4
    adr, num, obj, xpos = _segments(frames, capacity)
    np.testing.assert_array_equal(num, [[4, 2 if clear_second else 4], [2, 4]])
    np.testing.assert_array_equal(adr[:, 1], [4, 2])
    assert not np.array_equal(xpos[0, 1, 0], xpos[1, 1, 0])
    points = 2 * mjm.nwrap
    for index, frame in enumerate(frames):
        stale = adr[1 - index, 1]
        assert 0 <= stale < stale + num[index, 1] <= points
        assert stale < num[index].sum()
        wrong_obj, wrong_xyz = c_path(frame, 1, addresses=adr[1 - index])
        assert wrong_obj[0] != obj[index, 1, 0]
        assert not np.array_equal(wrong_xyz[0], xpos[index, 1, 0])

    group = (nenv + 127) // 128
    kernel = device.build(model, group, capacity=capacity)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    current = (new_index + np.arange(nenv)) % 2
    physical = np.zeros(128 * group, dtype=np.intp)
    physical[:nenv] = np.arange(nenv)
    fields = [field[frame[physical]] for frame in (1 - current, current) for field in (adr, num, obj, xpos)]
    args = [field.reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True)]
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0

    for out, width, dtype in zip(outputs, (1, 1, 3), (np.int32, np.int32, np.float32), strict=True):
        assert (out.shape, out.dtype) == ((128, group, points, width), dtype)
    valid, objects, positions = [out.reshape(-1, points, out.shape[-1]) for out in outputs]
    for env, index in enumerate(current):
        ids, coords = c_path(frames[index], 1)
        count = len(ids)
        np.testing.assert_array_equal(valid[env, :, 0], np.arange(points) < count)
        np.testing.assert_array_equal(objects[env, :count, 0], ids)
        np.testing.assert_array_equal(positions[env, :count], coords.astype(np.float32))
        np.testing.assert_array_equal(objects[env, count:], 0)
        np.testing.assert_array_equal(positions[env, count:], 0)
        reference_ids, reference_xyz = references[index]
        np.testing.assert_array_equal(objects[env, :count, 0], reference_ids)
        testing.assert_fields({'ten_length': positions[env, :count]}, {'ten_length': reference_xyz},
                              'tendon', dtype=np.float32)
