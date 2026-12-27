"""tendon_empty_interval: tendon wrap intervals with empty, shared and full ranges written into the path pair tables."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.tendons.tendon_path_pair_write import tendon_path_pair_write
from tests.rigid.tendons.test_tendon_path_pair_write import _inputs
from tests.support import compiled as compiler

MODEL = """
<mujoco><worldbody>
  <site name="start" pos="0 1 0"/><body><joint name="slide" type="slide"/>
  <geom size=".1"/><site name="end" pos="1 0 2"/></body>
</worldbody><tendon>
  <fixed><joint joint="slide" coef="1"/></fixed><fixed><joint joint="slide" coef="2"/></fixed>
  <spatial><site site="start"/><site site="end"/></spatial>
  <spatial><site site="end"/><site site="start"/></spatial>
</tendon></mujoco>
"""


def _intervals(nenv):
    lane = np.arange(nenv) % 4
    adr = np.array([[1, 1, 1, 6], [2, 4, 4, 4], [0, 3, 3, 5], [7, 7, 7, 7]], np.int32)[lane]
    num = np.array([[0, 0, 3, 0], [2, 0, 0, 2], [3, 0, 2, 1], [0, 0, 0, 0]], np.int32)[lane]
    serial = np.arange(nenv * 4 * 3, dtype=np.int32).reshape(nenv, 4, 3)
    obj = 2**25 + serial
    xpos = serial[..., None] * 3 + np.array([.25, .5, .75], np.float32)
    return adr, num, obj, xpos.astype(np.float32)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_empty_interval(nenv, backend, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.tendons import tendon_empty_interval as _tendon_empty_interval
    from tests.support import kernel_contract_checks as _testing

    model = mujoco.MjModel.from_xml_string(MODEL)
    if nenv == 1:
        frame = mujoco.MjData(model)
        mujoco.mj_forward(model, frame)
        np.testing.assert_array_equal(frame.ten_wrapnum, [0, 0, 2, 2])
        adr, num, obj, xpos = _inputs([frame], np.float32)
    else:
        adr, num, obj, xpos = _intervals(nenv)

    old_obj = -2**25 - np.arange(nenv * model.nwrap * 2, dtype=np.int32).reshape(nenv, -1, 2)
    old_xpos = -np.arange(nenv * model.nwrap * 6, dtype=np.float32).reshape(nenv, -1, 6)
    expected = (old_obj.copy(), old_xpos.copy())
    tendon_path_pair_write(adr, num, obj, xpos, *expected)
    if nenv == 1:
        stop = frame.ten_wrapnum.sum()
        for table, source, width in zip(expected, (frame.wrap_obj, frame.wrap_xpos), (1, 3), strict=True):
            np.testing.assert_array_equal(table.reshape(-1, width)[:stop],
                                          source.reshape(-1, width)[:stop].astype(table.dtype))

    group = (nenv + 127) // 128
    kernel = _tendon_empty_interval.build(loader.put_model(model), group, capacity=obj.shape[-1])
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.minimum(np.arange(128 * group), nenv - 1)
    fields = adr, num, obj, xpos, old_obj, old_xpos
    args = [field[lanes].reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True)]
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0

    got, want = {}, {}
    for name, out, ref, shape in zip(kernel.writes, outputs, expected, kernel.shapes[-2:], strict=True):
        assert (out.shape, out.dtype) == (shape, ref.dtype)
        got[name] = out.reshape(-1, *ref.shape[1:])[:nenv].view(np.uint32)
        want[name] = ref.view(np.uint32)
    _testing.assert_kernel_fields(kernel.segment, '*', got, want)
