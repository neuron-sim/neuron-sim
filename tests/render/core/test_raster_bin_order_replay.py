"""Replay the frame ABI; no bins, ranking keys or pixels in the input."""

from contextlib import nullcontext
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles
from neuron_sim.render.core.raster_setup import reference as numpy_ref
from tests.render.core.test_raster_setup import execute

SCENE = '''<mujoco><worldbody>
  <camera pos="1 0 1" fovy="90" resolution="48 8"/>
  <geom type="plane" pos="-1 0 -1" size=".5 .25 .1"/>
  <geom type="plane" pos="-1 0 -3" size=".25 .5 .1"/>
</worldbody></mujoco>'''
POSES = ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')


def freeze(path):
    from neuron_sim.render.core.raster_setup import kernel

    source = mujoco.MjModel.from_xml_string(SCENE)
    model = loader.put_model(source).cast(np.float32)
    states = [mujoco.MjData(source) for _ in range(2)]
    for state in states:
        mujoco.mj_forward(source, state)
    states[1].geom_xpos[:, 2] = states[0].geom_xpos[::-1, 2]
    data = loader.put_data(source, states, model, np.float32)
    np.savez_compressed(path, scene=SCENE, coordinates=kernel.frame_coordinates(model),
                        **{name: getattr(data, name) for name in POSES})


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    path = tmp_path_factory.mktemp('raster') / 'frames.npz'
    freeze(path)
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def inputs(packet, count):
    model = loader.put_model(mujoco.MjModel.from_xml_string(packet['scene'].item())).cast(np.float32)
    frames = np.arange(count) % 2
    data = SimpleNamespace(nenv=count, dtype=np.float32, **{name: packet[name][frames] for name in POSES})
    return model, data


def expected(model, data):
    tiles = make_raster_tiles(model)
    coef, valid = numpy_ref.coefficients(numpy_ref.transform(model, data))
    bins = numpy_ref.bin(coef, valid & drawn_primitives(model), tiles)
    ids = bins.indices[:, 0]
    frame, tile, slot = np.nonzero(ids >= 0)
    rows = coef[frame, 0, ids[frame, tile, slot]]
    origin = tiles.corners[0, tile, 0, :2]
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy[0]) / 2) / model.cam_resolution[0, 1].astype(np.float32)
    base = (rows[..., 0] * origin[:, :1] + rows[..., 1] * origin[:, 1:]) - rows[..., 2]
    local = np.stack((rows[..., 0] * pitch, rows[..., 1] * -pitch, base), axis=-1)
    return dict(ids=ids, lengths=(ids >= 0).sum(axis=-1), overflow=bins.overflow[:, 0],
                raster_depth=local.reshape(-1, 12))


def check(outputs, want):
    ids, local, overflow, lengths = outputs
    assert local.shape == (*want['ids'].shape, 12)
    got = dict(ids=ids, lengths=lengths, overflow=overflow, raster_depth=local[want['ids'] >= 0])
    testing.assert_fields(got, want, 'raster', dtype=np.float32)


@pytest.mark.simulator
def test_depth_only_reversal(packet):
    model, data = inputs(packet, 2)
    for name in ('geom_xmat', 'cam_xpos', 'cam_xmat'):
        values = getattr(data, name)
        np.testing.assert_array_equal(values[0], values[1])
    np.testing.assert_array_equal(data.geom_xpos[0, :, :2], data.geom_xpos[1, :, :2])
    np.testing.assert_array_equal(data.geom_xpos[0, :, 2], data.geom_xpos[1, ::-1, 2])
    want = expected(model, data)
    assert not want['overflow'].any()
    np.testing.assert_array_equal(want['lengths'], [[1, 4, 0], [1, 4, 0]])
    np.testing.assert_array_equal(want['ids'][:, 1, :4], [[0, 1, 2, 3], [2, 3, 0, 1]])


def replay(packet, count, compiled, folder):
    from neuron_sim.render.core.raster_setup import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = inputs(packet, count)
    want = expected(model, data)
    with nullcontext() if compiled else _testing.simulator_only():
        built = kernel.build(model)
        built.coordinates = packet['coordinates']
        batches = [execute(built, args, compiled, folder / str(index))
                   for index, args in enumerate(built.batches(data))]
    outputs = tuple(np.concatenate(field, axis=0)[:count, 0] for field in zip(*batches, strict=True))
    check(outputs, want)
    return outputs, want


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_replay(packet, count, compiled, tmp_path):
    replay(packet, count, compiled, tmp_path)


@pytest.mark.simulator
def test_reject_swapped_slot_coefficients(packet, tmp_path):
    (ids, local, overflow, lengths), want = replay(packet, 2, False, tmp_path)
    wrong = local.copy()
    wrong[0, 1, [0, 2]] = local[0, 1, [2, 0]]
    with pytest.raises(AssertionError, match='raster_depth:'):
        check((ids, wrong, overflow, lengths), want)
