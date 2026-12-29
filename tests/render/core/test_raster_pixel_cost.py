"""The quick start's camera (docs/quickstart.md) stays inside the chip runtime's 30 s execution limit.

On the chip (r2, 2026-12-29) one resident batch_camera launch took 0.236 s per 128-pixel tile for 128 rows of
the quick-start hand, linear in the tile count (16x16 to 96x72): about 0.33 us per emitted instruction. Its
(320, 240) frame was then 142 s per launch and the runtime stopped it at 30 s (NRT_TIMEOUT). The frame is
drawn by one launch per 128-row batch, so these checks bound what that launch does, without a chip:

- the pixel stage's static Vector instructions per pixel (349 before the normal lookup, which picked a flat
  primitive's normal with one masked copy per primitive: 1191 of them per 128-pixel tile in the hand);
- the overflow replay, which draws every flat primitive again, sits in a run-time branch, and so does each
  batch of curved geoms, skipped when no ray of the tile passes near one (349 to 48 Vector instructions per
  pixel when no branch is taken);
- a Sim of 16 environments draws 2 packs of 8 frames per launch, not the 16 packs of a full batch.

The images of the changed program are checked against the reference on the simulator.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.runtime import loader, launcher
from neuron_sim.types import GeomType
from tests.support import fixtures as testing

pytestmark = pytest.mark.simulator

IMAGES = ('raster_depth', 'raster_geomid', 'raster_rgb', 'raster_normal')


def hand(resolution, pos=(2.0, 0.0, 1.0), lookat=(0.3, 0.0, 0.2), nenv=16):
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(ns.asset("arm"), name="arm", pos=(0.0, 0.0, 0.15), world=False, kp=50.0, kv=5.0)
    scene.add_camera("front", pos=pos, lookat=lookat, resolution=resolution)
    return scene.build(nenv=nenv, device="cpu")


def test_quick_start_frame_cost():
    from neuron_sim.render.core import raster_device
    from neuron_sim.render.core.raster import kernel as raster
    from neuron_sim.runtime import device
    from neuron_sim.runtime.layout import _counter_count

    model = hand((320, 240))._model.cast(np.float32)
    leaf = raster.build(model)
    pixels = 320 * 240
    assert leaf.instructions['Vector'] / pixels <= 130
    # A tile whose frames did not overflow and see no curved geom near its rays skips the run-time branches.
    # Binning takes the 1,191 flat triangles and the plane only (raster_setup.static.drawn_primitives).
    assert (leaf.instructions['Vector'] - leaf.branched['Vector']) / pixels <= 38
    ops = _ops(model, leaf)
    replays = [instruction for instruction in ops if instruction[0] == 'when']
    assert replays and all(any(op == 'outer' for op, *_ in body) for *_, body in replays)
    curves = [instruction for instruction in ops if instruction[0] == 'when_any']
    batches = sum(-(-len(group) // 8) for _, group in raster.candidates(model)[3])
    assert batches and len(curves) == batches * leaf.window_tiles

    assert device._live_rows(SimpleNamespace(nenv=16, global_size=0)) == 16
    assert device._live_rows(SimpleNamespace(nenv=3, global_size=17)) == 17
    assert device._live_rows(SimpleNamespace(nenv=128, global_size=300)) == 128
    counters = _counter_count(model)
    assert raster_device.build(model, leaf, counters, 16).passes == 2
    assert raster_device.build(model, leaf, counters, 17).passes == 3
    assert raster_device.build(model, leaf, counters).passes == 128 // leaf.frames
    with pytest.raises(ValueError):
        raster_device.build(model, leaf, counters, 0)

    # 128 environments: the batch is drawn by launches that each stay inside LAUNCH_SECONDS at
    # SECONDS_PER_INSTRUCTION, above the 0.22 to 0.37 us per counted instruction measured on the chip.
    passes = 128 // leaf.frames
    split = raster_device.build(model, leaf, counters, 128, split=True)
    per_pack = sum(leaf.instructions.values()) * raster_device.SECONDS_PER_INSTRUCTION
    count = passes - split.parts[-1]
    assert len(split.parts) > 1 and split.input_names[0] == raster_device.PART
    assert count * per_pack <= raster_device.LAUNCH_SECONDS < 30.0
    assert split.parts[0] == 0 and all(0 < b - a <= count for a, b in zip(split.parts[:-1], split.parts[1:], strict=True))
    assert raster_device.build(model, leaf, counters, 128).parts == (0,)


def _ops(model, leaf):
    """The emitted pixel-stage instructions of the raster leaf of ``model``, branches kept as branches."""
    from neuron_sim.render.core.raster import kernel as raster

    captured = []
    original = raster._flat_ops

    def capture(ops):
        captured.extend(ops)
        return original(ops)

    raster._flat_ops = capture
    try:
        raster._build(model, 1, leaf.frames, leaf.window_tiles)
    finally:
        raster._flat_ops = original
    return captured


def test_hand_close_up_matches_the_reference():
    """Boxes, a mesh and curved geoms of the hand in one 16 x 8 tile: the looked-up normals are the reference's."""
    from neuron_sim.render.core.batch_camera import host as batch_camera

    sim = hand((16, 8), pos=(0.5, 0.1, 0.4), lookat=(0.25, 0.0, 0.25), nenv=2)
    sim.forward()
    model = sim._model
    poses = sim.read('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat', 'light_xdir')
    data = loader.make_data(model, 2, np.float32).replace(**{k: v.astype(np.float32) for k, v in poses.items()})
    expected, _ = batch_camera.run(model, data)
    actual, record = batch_camera.run(model, data, device='sim')
    assert record['executed'] == 'simulator'
    kinds = model.geom_type[np.unique(expected.raster_geomid[expected.raster_geomid >= 0])]
    assert {int(GeomType.MESH), int(GeomType.BOX)} <= set(kinds.tolist())
    testing.assert_fields({name: getattr(actual, name) for name in IMAGES},
                          {name: getattr(expected, name) for name in IMAGES}, "raster", dtype=np.float32)


def test_resident_batch_draws_only_its_rows():
    """The trainium resident raster of 8 live rows, simulated: drawn rows match the reference, padding rows
    keep their flags and counters."""
    from neuron_sim.render.core import raster_device
    from neuron_sim.render.core.raster import kernel as raster
    from neuron_sim.runtime import executor
    from neuron_sim.runtime.layout import _counter_count

    nenv = 8
    sim = hand((16, 8), pos=(0.5, 0.1, 0.4), lookat=(0.25, 0.0, 0.25), nenv=nenv)
    sim.forward()
    model = sim._model.cast(np.float32)
    poses = sim.read('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat', 'light_xdir')
    counters = _counter_count(model)
    kernel = raster_device.build(model, raster.build(model), counters, nenv)
    assert kernel.passes == 1

    def rows(name):
        value = poses[name].astype(np.float32)
        value = value.reshape(nenv, value.shape[1], -1)
        return np.concatenate((value, np.zeros((128 - nenv, *value.shape[1:]), np.float32)))

    flags = np.zeros((128, 1), np.int32)
    flags[nenv:] = 5
    counts = np.tile(np.arange(counters, dtype=np.int32), (128, 1))
    counts[nenv:] += 100
    args = [flags, counts, *(rows(name) for name in ('cam_xpos', 'cam_xmat', 'geom_xpos', 'geom_xmat'))]
    if model.nlight:
        args.append(rows('light_xdir'))
    outputs = executor.launch(kernel, *args)
    data = loader.make_data(model, nenv, np.float32).replace(
        **{k: v.astype(np.float32) for k, v in poses.items()}, flags=flags[:nenv, 0].copy(),
        overflow_count=counts[:nenv].copy())
    expected = launcher.run_segment(model, data, 'raster', device='reference')
    drawn = {name: np.asarray(value)[:nenv].reshape(getattr(expected, name).shape)
             for name, value in zip(IMAGES, outputs[:4], strict=True)}
    testing.assert_fields(drawn, {name: getattr(expected, name) for name in IMAGES}, "raster", dtype=np.float32)
    np.testing.assert_array_equal(np.asarray(outputs[4])[:nenv, 0], expected.flags)
    np.testing.assert_array_equal(np.asarray(outputs[4])[nenv:], flags[nenv:])
    np.testing.assert_array_equal(np.asarray(outputs[5])[:nenv], expected.overflow_count)
    np.testing.assert_array_equal(np.asarray(outputs[5])[nenv:], counts[nenv:])


def test_split_batch_draws_each_pack_once_per_launch(monkeypatch):
    """A batch split into launches, simulated: each launch draws its own packs (from its raster_part) like the
    reference, the packs of two launches overlap identically, and padding rows pass through every launch."""
    from neuron_sim.render.core import raster_device
    from neuron_sim.render.core.raster import kernel as raster
    from neuron_sim.runtime import executor
    from neuron_sim.runtime.layout import _counter_count

    nenv = 24
    sim = hand((16, 8), pos=(0.5, 0.1, 0.4), lookat=(0.25, 0.0, 0.25), nenv=nenv)
    sim.forward()
    # Every environment holds its own pose (the geoms shifted sideways by up to 5 cm), so a launch that draws
    # a neighbour's row is seen.
    poses = sim.read('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat', 'light_xdir')
    shift = np.linspace(-0.05, 0.05, nenv)
    poses['geom_xpos'] = poses['geom_xpos'] + shift[:, None, None] * np.array([0.0, 1.0, 0.0])
    model = sim._model.cast(np.float32)
    counters = _counter_count(model)
    leaf = raster.build(model)
    per_pack = model.ncam * sum(leaf.instructions.values()) * raster_device.SECONDS_PER_INSTRUCTION
    monkeypatch.setattr(raster_device, 'LAUNCH_SECONDS', 2.5 * per_pack)
    kernel = raster_device.build(model, leaf, counters, nenv, split=True)
    frames = leaf.frames
    assert (kernel.passes, kernel.parts) == (3, (0, 1))

    def rows(name):
        value = poses[name].astype(np.float32)
        value = value.reshape(nenv, value.shape[1], -1)
        return np.concatenate((value, np.zeros((128 - nenv, *value.shape[1:]), np.float32)))

    flags = np.zeros((128, 1), np.int32)
    flags[nenv:] = 5
    counts = np.tile(np.arange(counters, dtype=np.int32), (128, 1))
    counts[nenv:] += 100
    args = [flags, counts, *(rows(name) for name in ('cam_xpos', 'cam_xmat', 'geom_xpos', 'geom_xmat'))]
    if model.nlight:
        args.append(rows('light_xdir'))
    data = loader.make_data(model, nenv, np.float32).replace(
        **{k: v.astype(np.float32) for k, v in poses.items()}, flags=flags[:nenv, 0].copy(),
        overflow_count=counts[:nenv].copy())
    expected = launcher.run_segment(model, data, 'raster', device='reference')
    reference = {name: getattr(expected, name) for name in IMAGES}
    assert len({np.asarray(row).tobytes() for row in reference['raster_depth']}) == nenv
    for first in kernel.parts:
        outputs = executor.launch(kernel, np.full((128, 1), first, np.int32), *args)
        live = slice(first * frames, (first + 2) * frames)
        drawn = {name: np.asarray(value)[live].reshape(reference[name][live].shape)
                 for name, value in zip(IMAGES, outputs[:4], strict=True)}
        testing.assert_fields(drawn, {name: value[live] for name, value in reference.items()}, "raster",
                              dtype=np.float32)
        np.testing.assert_array_equal(np.asarray(outputs[4])[live, 0], expected.flags[live])
        np.testing.assert_array_equal(np.asarray(outputs[5])[live], expected.overflow_count[live])
        np.testing.assert_array_equal(np.asarray(outputs[4])[nenv:], flags[nenv:])
        np.testing.assert_array_equal(np.asarray(outputs[5])[nenv:], counts[nenv:])
