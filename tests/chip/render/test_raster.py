"""Check in-tile depth crossings against world-space rays and the float32 NumPy reference.

Successive device launches move a finite plane into an empty tile and back.
Reverse mesh declarations, not poses, and recover scene IDs on trn2.
Trainium: consume the localized setup slots in the pixel kernel before release.
Replay a visibility sequence with retained and freshly initialized trn2 outputs.
Unmasked chip grading and primitive provenance for the humanoid camera sweep.
Full-frame resident raster checks and unmasked per-pose measurements.
Single-camera trn2 setup -> pixel leaf.
"""

import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from tests.support import machine
from neuron_sim.render.core.raster import reference as raster
from tests.render.core.test_raster_bucket_chain import EPS, MOTION, check_slots, ordered, replay
from tests.render.core.test_raster_bucket_chain import WORLD as RASTER_BUCKET_OCCLUSION_CHAIN_WORLD
from tests.render.core.test_raster import OUTPUTS, loaded, scene
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles
from neuron_sim.render.core.raster_setup import reference as setup
from neuron_sim.render.core.raster import reference
from neuron_sim.render.core.raster import reference as numpy_ref
from neuron_sim.runtime import launcher, loader
from neuron_sim.render.core.raster.static import BINDING, pixels
from neuron_sim.render.core.raster_setup import reference as raster_humanoid_depth_reference
from neuron_sim.types import GeomType
from tests.render.core.test_raster_setup import check_outputs
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.runtime.layout_render import BIN_CAPACITY, FLAG_BITS
from tests.chip.render import test_raster_setup as probe
from tests.chip.render.test_raster_setup import PLANES
from tests.support.segment_chip_measure import ResidentAdapter, compare, harness_path, kernel_compare, metrics, runner
from tests.support.segment_chip_measure import segments
from tests.support.chip_raster import Chip, check_frame, engines, local_kernel, render

pytestmark = pytest.mark.chip

SHIFTS = (-1.1, -.7, -.32)


def inputs(order):
    camera = '<camera pos="0 0 4" resolution="28 16" fovy="90"/>'
    planes = ''.join(f'<geom name="{name}" type="plane" pos="0 .137 0" size="13 8 .1" '
                     f'quat="1 0 {0.0625 if name == "A" else -0.0625} 0"/>' for name in order)
    _, _, model, data = scene(camera + planes, np.float32, len(SHIFTS) if 'A' in order else 1)
    if 'A' in order:
        positions = data.geom_xpos.copy()
        positions[:, order.index('A'), 2] = SHIFTS
        data = data.replace(geom_xpos=positions)
    return model, data


def intersect(model, data, env, rows, cols):
    """Axial distance and perspective-correct triangle weights, independent of setup."""
    width, height = model.cam_resolution[0]
    pitch = 2 * np.tan(np.deg2rad(float(model.cam_fovy[0])) / 2) / height
    rays = np.stack(((cols - width / 2) * pitch, (height / 2 - rows) * pitch, -np.ones_like(rows)), axis=-1)
    rotation = data.geom_xmat[env].astype(float)
    offset = data.cam_xpos[env, 0].astype(float) - data.geom_xpos[env]
    normal = rotation[..., 2]
    depth = -(offset * normal).sum(axis=-1) / (rays @ normal.T)
    points = offset + rays[..., None, :] * depth[..., None]
    local = np.einsum('...gi,gij->...gj', points, rotation[..., :2])
    horizontal, vertical = np.moveaxis(.5 + local / (2 * model.geom_size[:, :2]), -1, 0)
    lower = np.stack((1 - horizontal, horizontal - vertical, vertical), axis=-1)
    upper = np.stack((1 - vertical, horizontal, vertical - horizontal), axis=-1)
    weights = np.stack((lower, upper), axis=-2) / depth[..., None, None]
    return depth, weights.reshape(*rows.shape, -1, 3)


def check_buckets(model, data, env, buckets, depths, edges):
    worst = 0.
    for tile in range(4):
        ids, local, overflow, length = (field[env, 0, tile] for field in buckets)
        top, left = tile // 2 * 8, tile % 2 * 16
        width = min(16, 28 - left)
        distance, corners = intersect(model, data, env, top + np.array([0, 0, 8]), left + np.array([0, width, 0]))
        values = np.concatenate((corners, np.repeat(1 / distance, 2, axis=-1)[..., None]), axis=-1)
        base, right, bottom = values
        margin = np.maximum(values.max(axis=0), right + bottom - base).min(axis=-1)
        assert np.all(abs(margin) >= EPS)
        live = ids[:length]
        np.testing.assert_array_equal(np.sort(live), np.flatnonzero(margin > 0))
        assert overflow == 0 and np.all(ids[length:] == -1)
        expected = np.stack(((right - base) / width, (bottom - base) / 8, base), axis=-1)[live]
        packets = local[:length].reshape(-1, 4, 3)
        error = np.max(abs(packets - expected) / (1 + abs(expected)))
        assert error <= EPS
        worst = max(worst, float(error))
        rows, cols = np.indices((8, width)) + .5
        xy = np.stack((cols, rows, np.ones_like(rows)), axis=-1)
        samples = np.einsum('...j,kij->...ki', xy, packets)
        region = np.s_[top:top + 8, left:left + width]
        hits = np.zeros(edges[region].shape[:-1], bool)
        hits[..., live] = (samples[..., :3] >= 0).all(axis=-1)
        np.testing.assert_array_equal(hits, (edges[region] >= 0).all(axis=-1))
        inverse = 1 / depths[region][..., live // 2]
        assert np.all(abs(samples[..., 3] - inverse) <= EPS * (1 + inverse))
    return worst


def check_pixels(ids, depth, distances):
    from tests.support import kernel_contract_checks as _testing

    assert ids.dtype == np.int32 and depth.dtype == np.float32
    nearest = distances.min(axis=-1)
    legal = abs(1 / distances - 1 / nearest[..., None]) < EPS * (1 + 1 / nearest[..., None])
    assert np.all((ids >= 0) & (ids < distances.shape[-1])), 'invalid geometry'
    assert np.take_along_axis(legal, ids[..., None], axis=-1).all(), 'occlusion identity'
    target = nearest.astype(np.float32)
    _testing.assert_kernel_fields('raster', '*', {'raster_depth': depth}, {'raster_depth': target})
    return int((legal.sum(axis=-1) > 1).sum())


@pytest.fixture(scope='module', params=['AB', 'BA', 'B'])
def chain(request):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup

    order = request.param
    model, data = inputs(order)
    front = Chip(_raster_setup.build(model))
    batch, = front.kernel.batches(data)
    buckets = tuple(field[:data.nenv] for field in front(*batch))
    ids, local, overflow, lengths = buckets
    assert ids.dtype == lengths.dtype == overflow.dtype == np.int32 and local.dtype == np.float32
    np.testing.assert_array_equal(lengths, (ids >= 0).sum(axis=-1))
    np.testing.assert_array_equal(np.sort(ids), np.sort(ordered(model, data)))
    image, stats = render(model, data)
    numpy_ref = raster.run(model, data)
    return order, model, data, buckets, image, numpy_ref


def test_crossing(chain):
    from tests.support import kernel_contract_checks as _testing

    order, model, data, buckets, image, numpy_ref = chain
    rows, cols = np.indices((16, 28)) + .5
    splits = []
    for env in range(data.nenv):
        depths, edges = intersect(model, data, env, rows, cols)
        assert np.all(depths > 0) and np.all(abs(edges.min(axis=-1)) >= EPS)
        assert (edges >= 0).all(axis=-1).reshape(16, 28, model.ngeom, 2).any(axis=-1).all()
        check_buckets(model, data, env, buckets, depths, edges)
        ids, depth = image.raster_geomid[env, 0], image.raster_depth[env, 0]
        reference = numpy_ref.raster_depth[env, 0]
        ties = check_pixels(ids, depth, depths)
        assert ties <= .01 * ids.size
        check_pixels(numpy_ref.raster_geomid[env, 0], reference, depths)
        testing.assert_fields({'raster_depth': reference}, {'raster_depth': depths.min(axis=-1)},
                              'raster', dtype=np.float32)
        _testing.assert_kernel_fields('raster', '*', {'raster_depth': depth}, {'raster_depth': reference})
        if model.ngeom == 2:
            moving = order.index('A')
            assert np.all(np.diff(depths[..., moving], axis=1) > 0)
            assert np.all(np.diff(depths[..., 1 - moving], axis=1) < 0)
            split = int((depths[0, :, moving] < depths[0, :, 1 - moving]).sum())
            assert 1 < split < 15
            splits.append(split)
    assert np.all(np.diff(splits) > 0)


def test_tile_profile(chain):
    order, _, data, _, image, _ = chain
    tile = image.raster_depth[:, 0, :8, :16]
    ids = image.raster_geomid[:, 0, :8, :16]
    if order == 'B':
        assert (ids == 0).all() and (np.diff(tile, axis=-1) < 0).all()
        return
    moving = ids == order.index('A')
    assert moving[..., 0].all() and not moving[..., -1].any()
    assert (np.diff(moving, axis=-1).sum(axis=-1) == 1).all()
    assert (np.diff(moving.sum(axis=-1), axis=0) > 0).all()
    for env in range(data.nenv):
        slope = np.diff(tile[env], axis=-1)
        assert (slope[moving[env, :, 1:]] > 0).all()
        assert (slope[~moving[env, :, :-1]] < 0).all()


def test_reject_tile_winner(chain):
    order, model, data, buckets, image, _ = chain
    for env in range(data.nenv):
        depths, _ = intersect(model, data, env, *(np.indices((16, 28)) + .5))
        ids, depth = image.raster_geomid[env, 0].copy(), image.raster_depth[env, 0].copy()
        if order == 'B':
            ids[:8, :16] = -1
            with pytest.raises(AssertionError, match='invalid geometry'):
                check_pixels(ids, depth, depths)
            return
        winner = buckets[0][env, 0, 0, 0] // 2
        ids[:8, :16] = winner
        depth[:8, :16] = depths[:8, :16, winner]
        with pytest.raises(AssertionError, match='occlusion identity'):
            check_pixels(ids, depth, depths)
        with pytest.raises(AssertionError, match='raster_depth'):
            check_pixels(image.raster_geomid[env, 0], depth, depths)


WORLD = '''
    <camera pos="0 0 4" resolution="28 16" fovy="90"/>
    <geom type="plane" pos="-1.9 -2.7 .5" size="2.125 .375 .1" rgba=".2 .4 .8 1"/>
    <geom type="plane" size=".625 .5625 .1" rgba=".9 .3 .1 1"/>
'''
PHASES = ('start', 'enter', 'return')
EYES = ((0, 0, 4), (.13, -.07, 4.23))


def compile_chip(kernel):
    start = perf_counter()
    chip = Chip(kernel)
    chip.stats['compile_load_s'] = round(perf_counter() - start, 3)
    return chip


def capture(data, front, fused):
    batch, = front.kernel.batches(data)
    buckets = tuple(field[:data.nenv] for field in front(*batch))
    rows, cols = np.indices((8, 16), dtype=np.float32).reshape(2, 128) + .5
    xy = np.tile(np.stack((cols, rows)), (1, 1, len(fused.kernel.tiles.indices), 1))

    def launch(*args):
        return fused(*args[:6], xy, *args[7:])

    image = fused.kernel.render(data, launch)
    return buckets, image


def verify(model, data, buckets, image):
    from tests.support import kernel_contract_checks as _testing

    check_slots(buckets, ordered(model, data))
    reference = raster.run(model, data)
    for name in ('flags', 'overflow_count'):
        np.testing.assert_array_equal(getattr(image, name), getattr(reference, name), strict=True)
    errors = {}
    background = reference.raster_geomid < 0
    for name in OUTPUTS:
        actual, expected = getattr(image, name), getattr(reference, name)
        if name == 'raster_geomid':
            np.testing.assert_array_equal(actual, expected, strict=True, err_msg=name)
        else:
            _testing.assert_kernel_fields('raster', '*', {name: actual}, {name: expected})
            errors[name] = float(abs(actual.astype(float) - expected).max())
        np.testing.assert_array_equal(actual[background], expected[background])
    views = []
    for env in range(data.nenv):
        signed, depths, hits, ratio = replay(model, data, buckets, env, 0)
        assert np.all(abs(signed) >= EPS)
        covered = hits.reshape(16, 28, 2, 2).any(axis=-1)
        absolute, scaled = check_frame(image, env, 0, covered, depths)
        ids = image.raster_geomid[env, 0]
        views.append(dict(eye=EYES[env], slots=[row[row >= 0].tolist() for row in buckets[0][env, 0]],
                          lengths=buckets[3][env, 0].tolist(), local_scaled=float(ratio),
                          depth_abs=absolute, depth_scaled=scaled, moving=int((ids == 1).sum()),
                          stable=int((ids == 0).sum()), background=int((ids == -1).sum())))
    return dict(max_abs_vs_reference=errors, views=views)


@pytest.fixture(scope='module')
def sequence():
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup

    _, _, model, initial = scene(WORLD, np.float32, len(EYES))
    eyes = np.asarray(EYES, dtype=np.float32)[:, None, :]
    front = compile_chip(_raster_setup.build(model))
    fused = compile_chip(local_kernel(model))
    frames = {}
    report = dict(visible_cores=machine.visible_cores(), front=front.stats, fused=fused.stats, runs={})
    for phase in PHASES:
        positions = initial.geom_xpos.copy()
        positions[:, 1] = (2.42 if phase == 'enter' else -1.45, .96, 2)
        data = initial.replace(geom_xpos=positions, cam_xpos=eyes)
        buckets, image = capture(data, front, fused)
        frames[phase] = data, buckets, image
        report['runs'][phase] = verify(model, data, buckets, image)
    for chip in (front, fused):
        assert len(chip.stats['launch_us']) == len(PHASES)
    return model, frames


@pytest.mark.parametrize('phase', PHASES)
@pytest.mark.parametrize('env', range(len(EYES)))
def test_empty_tile(sequence, phase, env):
    model, frames = sequence
    _, buckets, image = frames[phase]
    occupied = int(phase == 'enter')
    empty = 1 - occupied
    ids = image.raster_geomid[env, 0]
    depth = image.raster_depth[env, 0]
    assert ids.shape == depth.shape == (16, 28)
    columns = (slice(0, 16), slice(16, 28))
    assert buckets[3][env, 0, empty] == 0
    np.testing.assert_array_equal(buckets[0][env, 0, empty], -1)
    np.testing.assert_array_equal(ids[:8, columns[empty]], -1)
    np.testing.assert_array_equal(depth[:8, columns[empty]], -1)
    live = buckets[0][env, 0, occupied]
    moving = np.flatnonzero(make_render_mesh(model).tri_geom == 1)
    np.testing.assert_array_equal(np.sort(live[live >= 0]), moving)
    assert (ids[:8, columns[occupied]] == 1).any()
    assert (ids[8:, :16] == 0).any()
    original = frames['start'][2]
    for name in OUTPUTS:
        current = getattr(image, name)[env, 0]
        first = getattr(original, name)[env, 0]
        np.testing.assert_array_equal(current[8:], first[8:])
        if phase == 'return':
            np.testing.assert_array_equal(current, first)
    if phase != 'start':
        previous = frames[PHASES[PHASES.index(phase) - 1]][2].raster_geomid[env, 0]
        assert (previous == 1).any()
        np.testing.assert_array_equal(previous[ids == 1], -1)
        np.testing.assert_array_equal(ids[previous == 1], -1)
        np.testing.assert_array_equal(depth[previous == 1], -1)


@pytest.mark.parametrize('phase', ['enter', 'return'])
@pytest.mark.parametrize('fault', ['length', 'primitive', 'vacated-length', 'vacated-primitive', 'geomid', 'depth'])
def test_reject_stale(sequence, phase, fault):
    model, frames = sequence
    data, buckets, image = frames[phase]
    _, old, previous = frames[PHASES[PHASES.index(phase) - 1]]
    if fault.endswith(('length', 'primitive')):
        occupied = int(phase == 'enter')
        vacated = fault.startswith('vacated-')
        key = (0, 0, 1 - occupied if vacated else occupied)
        assert (old[3][key] > 0) == vacated
        assert (buckets[3][key] == 0) == vacated
        index = 3 if fault.endswith('length') else 0
        if index == 0:
            key = (*key, 0)
        buckets = list(buckets)
        buckets[index] = buckets[index].copy()
        buckets[index][key] = old[index][key]
        reason = 'Arrays are not equal' if index == 3 else 'bucket address/order'
    else:
        reason = 'raster_' + fault
        stale = getattr(image, reason).copy()
        mask = previous.raster_geomid == 1
        stale[mask] = getattr(previous, reason)[mask]
        image = image.replace(**{reason: stale})
    with pytest.raises(AssertionError, match=reason):
        verify(model, data, buckets, image)


NAMES = ('near', 'far', 'middle')
POSITIONS = ((1.05, -.42, 2.), (1.3, .9, 0.), (-.12, -.05, 1.))
RASTER_REVERSE_DECLARATION_EPS = 16 * np.finfo(np.float32).eps


def raster_reverse_declaration_scene(reverse):
    declarations = [f'<geom name="{name}" type="mesh" mesh="face" pos="{xx} {yy} {zz}"/>'
                    for name, (xx, yy, zz) in zip(NAMES, POSITIONS, strict=True)]
    if reverse:
        declarations.reverse()
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
        <mesh name="face" inertia="shell" vertex="-2.52 -1.85 0 2.52 -1.85 0 0 1.85 0 0 0 -1" face="0 1 2"/>
        </asset><worldbody>
        <camera pos="0 0 4" resolution="28 16" fovy="90"/>
        <camera pos=".67 .21 4.25" resolution="28 16" fovy="78"/>
        {''.join(declarations)}</worldbody></mujoco>''')
    _, _, model, data = loaded(source, np.float32, 1)
    objects = np.array([NAMES.index(source.geom(index).name) for index in range(model.ngeom)], np.int32)
    mesh = make_render_mesh(model)
    primitives = objects[mesh.tri_geom]
    np.testing.assert_array_equal(primitives, np.arange(3)[::-1] if reverse else np.arange(3))
    world = mesh.tri_vert @ data.geom_xmat[0, mesh.tri_geom].transpose(0, 2, 1)
    world += data.geom_xpos[0, mesh.tri_geom, None]
    return SimpleNamespace(model=model, data=data, objects=objects, primitives=primitives,
                           world=world[np.argsort(primitives)], numpy_ref=reference.run(model, data))


def intersections(frame):
    model, data = frame.model, frame.data
    height, width = data.raster_depth.shape[-2:]
    rows, cols = np.indices((height, width)) + .5
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy.astype(float)) / 2) / height
    rays = np.stack(((cols - width / 2) * pitch[:, None, None], (height / 2 - rows) * pitch[:, None, None],
                     -np.ones((model.ncam, height, width))), axis=-1)
    origins = data.cam_xpos[0].astype(float)
    vertices = (frame.world.astype(float)[None] - origins[:, None, None]) @ data.cam_xmat[0, :, None]
    weights = np.einsum('chwi,cpij->chwpj', rays, np.linalg.inv(vertices))
    assert np.min(abs(weights)) > RASTER_REVERSE_DECLARATION_EPS
    return np.where((weights > 0).all(-1), 1 / weights.sum(-1), np.inf)


@pytest.fixture(scope='module')
def frames():
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster

    forward, reverse = raster_reverse_declaration_scene(False), raster_reverse_declaration_scene(True)
    np.testing.assert_array_equal(forward.world, reverse.world)
    for name in ('cam_xpos', 'cam_xmat'):
        np.testing.assert_array_equal(getattr(forward.data, name), getattr(reverse.data, name))
    for name in ('cam_fovy', 'cam_resolution'):
        np.testing.assert_array_equal(getattr(forward.model, name), getattr(reverse.model, name))
    for frame in (forward, reverse):
        front = Chip(_raster_setup.build(frame.model))
        batch, = front.kernel.batches(frame.data)
        frame.buckets = tuple(array[:frame.model.ncam, 0] for array in front(*batch))
        pixels = Chip(raster.build(frame.model))
        frame.image = pixels.kernel.render(frame.data, pixels)
        for name in ('flags', 'overflow_count'):
            np.testing.assert_array_equal(getattr(frame.image, name), getattr(frame.data, name))
    return forward, reverse


def restore(ids, mapping):
    assert ids.dtype == np.int32 and np.all((ids >= -1) & (ids < len(mapping)))
    return np.where(ids == -1, -1, mapping[ids])


def raster_reverse_declaration_check_buckets(frame, buckets):
    ids, local, overflow, lengths = buckets
    assert ids.dtype == overflow.dtype == lengths.dtype == np.int32
    assert local.dtype == np.float32 and local.shape == (*ids.shape, 12)
    tiles = make_raster_tiles(frame.model)
    coef, valid = setup.coefficients(setup.transform(frame.model, frame.data))
    expected = setup.bin(coef, valid & drawn_primitives(frame.model), tiles)
    np.testing.assert_array_equal(ids, expected.indices[0])
    np.testing.assert_array_equal(overflow, expected.overflow[0])
    np.testing.assert_array_equal(overflow, 0)
    np.testing.assert_array_equal(lengths, (ids >= 0).sum(-1))
    cam, tile, slot = np.nonzero(ids >= 0)
    source = coef[0, cam, ids[cam, tile, slot]]
    basis = np.zeros((len(cam), 3, 3))
    basis[:, :, 2] = tiles.corners[cam, tile, 0]
    pitch = 2 * np.tan(np.deg2rad(frame.model.cam_fovy.astype(float)) / 2) / frame.data.raster_depth.shape[-2]
    basis[:, 0, 0], basis[:, 1, 1] = pitch[cam], -pitch[cam]
    target = (source @ basis).reshape(-1, 12)
    error = abs(local[ids >= 0] - target) / (1 + abs(target))
    assert error.max() <= RASTER_REVERSE_DECLARATION_EPS, 'slot source'
    return restore(ids, frame.primitives)


def test_bucket_sources(frames):
    first, second = (raster_reverse_declaration_check_buckets(frame, frame.buckets) for frame in frames)
    np.testing.assert_array_equal(first, second)
    membership = (first[..., None] == np.arange(3)).any(axis=-2)
    assert (membership.sum(axis=1) >= 2).all() and not membership.all()


def test_reject_swapped_sources(frames):
    frame = frames[1]
    ids, local, overflow, lengths = frame.buckets
    assert lengths[0, 0] >= 2
    swapped = local.copy()
    swapped[0, 0, :2] = local[0, 0, [1, 0]]
    with pytest.raises(AssertionError, match='slot source'):
        raster_reverse_declaration_check_buckets(frame, (ids, swapped, overflow, lengths))


def check_image(ids, depth, expected_ids, expected_depth):
    from tests.support import kernel_contract_checks as _testing

    np.testing.assert_array_equal(ids, expected_ids, err_msg='scene identity')
    hit = expected_ids >= 0
    np.testing.assert_array_equal(depth > 0, hit)
    np.testing.assert_array_equal(depth[~hit], -1)
    _testing.assert_kernel_fields('raster', '*', dict(raster_geomid=ids, raster_depth=depth),
                                  dict(raster_geomid=expected_ids, raster_depth=expected_depth))


@pytest.mark.parametrize('order', [0, 1])
@pytest.mark.parametrize('cam', [0, 1])
def test_device_frame(frames, order, cam):
    frame = frames[order]
    ids, depth = frame.image.raster_geomid[0, cam], frame.image.raster_depth[0, cam]
    target = frame.numpy_ref.raster_depth[0, cam]
    check_image(ids, depth, frame.numpy_ref.raster_geomid[0, cam], target)
    distances = intersections(frame)[cam]
    count = np.isfinite(distances).sum(-1)
    winner = np.where(count, distances.argmin(-1), -1).astype(np.int32)
    nearest = np.where(count, distances.min(-1), -1).astype(np.float32)
    check_image(restore(ids, frame.objects), depth, winner, nearest)
    assert set(np.unique(winner)) == {-1, 0, 1, 2}
    assert set(np.unique(count)) == {0, 1, 2, 3}


def test_cross_tile_recovery(frames):
    first, second = frames
    check_image(restore(second.image.raster_geomid, second.objects), second.image.raster_depth,
                first.image.raster_geomid, first.image.raster_depth)
    triple = np.isfinite(intersections(first)[0]).all(-1)
    assert triple[7:9, 15:17].all()
    assert np.all(first.image.raster_geomid[0, 0, 7:9, 15:17] == 0)


@pytest.mark.parametrize('fault', ['first-declared', 'last-declared', 'unmapped', 'depth-only'])
def test_reject_fault(frames, fault):
    first, second = frames
    frame = first if fault == 'last-declared' else second
    ids = restore(frame.image.raster_geomid, frame.objects)
    depth = frame.image.raster_depth.copy()
    if fault == 'unmapped':
        ids = frame.image.raster_geomid
    else:
        distances = intersections(frame)
        mask = np.isfinite(distances).all(-1)
        declared = frame.objects[-1 if fault == 'last-declared' else 0]
        if fault != 'depth-only':
            ids[0, mask] = declared
        depth[0, mask] = distances[..., declared][mask]
    with pytest.raises(AssertionError, match='raster_depth' if fault == 'depth-only' else 'scene identity'):
        check_image(ids, depth, first.numpy_ref.raster_geomid, first.numpy_ref.raster_depth)


RASTER_BUCKET_OCCLUSION_CHAIN_PHASES = ('left', 'seam', 'behind', 'partial', 'outside', 'return')


@pytest.fixture(scope='module', params=[0, 1], ids=['moving-first', 'moving-last'])
def raster_bucket_occlusion_chain_chain(request):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup

    moving = request.param
    lines = RASTER_BUCKET_OCCLUSION_CHAIN_WORLD.strip().splitlines()
    cameras, planes = lines[:2], lines[2:]
    world = ''.join(cameras + (planes if moving else planes[::-1]))
    _, _, model, data = scene(world, np.float32, len(RASTER_BUCKET_OCCLUSION_CHAIN_PHASES))
    positions = data.geom_xpos.copy()
    positions[:, moving] = [MOTION[phase] for phase in RASTER_BUCKET_OCCLUSION_CHAIN_PHASES]
    data = data.replace(geom_xpos=positions)
    front = Chip(_raster_setup.build(model))
    batch, = front.kernel.batches(data)
    buckets = tuple(array[:data.nenv * model.ncam].reshape(data.nenv, model.ncam, *array.shape[2:])
                    for array in front(*batch))
    ids, coefficients, overflow, lengths = buckets
    assert ids.dtype == lengths.dtype == overflow.dtype == np.int32
    assert coefficients.dtype == np.float32 and coefficients.shape == (*ids.shape, 12)
    np.testing.assert_array_equal(lengths, (ids >= 0).sum(axis=-1))
    np.testing.assert_array_equal(overflow, 0)
    image, stats = render(model, data)
    return model, data, buckets, image, moving


@pytest.mark.parametrize('phase', RASTER_BUCKET_OCCLUSION_CHAIN_PHASES)
@pytest.mark.parametrize('cam', [0, 1])
def test_bucket_to_image(raster_bucket_occlusion_chain_chain, phase, cam):
    model, data, buckets, image, moving = raster_bucket_occlusion_chain_chain
    env = RASTER_BUCKET_OCCLUSION_CHAIN_PHASES.index(phase)
    signed, depths, hits, ratio = replay(model, data, buckets, env, cam)
    threshold = int((abs(signed) < EPS).any(axis=-1).sum())
    assert threshold == 0
    covered = hits.reshape(16, 28, 2, 2).any(axis=-1)
    error, scaled = check_frame(image, env, cam, covered, depths)


def test_seams_and_recovery(raster_bucket_occlusion_chain_chain):
    model, data, buckets, image, moving = raster_bucket_occlusion_chain_chain
    ids = image.raster_geomid
    depth = image.raster_depth
    seam, behind, partial, outside, returned = map(RASTER_BUCKET_OCCLUSION_CHAIN_PHASES.index,
                                                   ('seam', 'behind', 'partial', 'outside', 'return'))
    for env, winner in ((seam, moving), (behind, 1 - moving)):
        _, _, hits, _ = replay(model, data, buckets, env, 0)
        pairs = hits.reshape(16, 28, 2, 2)
        for rows, cols in (([8, 8], [15, 16]), ([7, 8], [13, 13])):
            assert pairs[rows, cols, moving].all(axis=0).any()
            assert pairs[rows, cols, 1 - moving].any(axis=-1).all()
            np.testing.assert_array_equal(ids[env, 0, rows, cols], winner)
    assert np.all(depth[seam, 0, 7:9, 15:17] < depth[behind, 0, 7:9, 15:17])
    assert np.all(ids[returned, 0, 7:9, 15:17] == moving)
    previous = ids[partial, 0] == moving
    assert previous[:, -1].any() and previous[:, :-1].any()
    assert not (ids[outside, 0] == moving).any() and (ids[outside, 1] == moving).any()
    np.testing.assert_array_equal(ids[outside, 0][previous], -1)
    np.testing.assert_array_equal(depth[outside, 0][previous], -1)


@pytest.mark.parametrize('fault', ['mismatched-coefficients', 'stale-occlusion', 'stale-depth'])
def test_reject_fault_raster_bucket_occlusion_chain(raster_bucket_occlusion_chain_chain, fault):
    model, data, buckets, image, moving = raster_bucket_occlusion_chain_chain
    if fault == 'mismatched-coefficients':
        env = RASTER_BUCKET_OCCLUSION_CHAIN_PHASES.index('seam')
        bad, stats = render(model, data, mismatch=True)
    else:
        old, env = RASTER_BUCKET_OCCLUSION_CHAIN_PHASES.index('seam'), RASTER_BUCKET_OCCLUSION_CHAIN_PHASES.index('behind')
        mask = (image.raster_geomid[old, 0] == moving) & (image.raster_geomid[env, 0] == 1 - moving)
        assert mask.any()
        ids, depth = image.raster_geomid.copy(), image.raster_depth.copy()
        if fault == 'stale-occlusion':
            ids[env, 0][mask] = image.raster_geomid[old, 0][mask]
        depth[env, 0][mask] = image.raster_depth[old, 0][mask]
        bad = image.replace(raster_geomid=ids, raster_depth=depth)
    _, depths, hits, _ = replay(model, data, buckets, env, 0)
    covered = hits.reshape(16, 28, 2, 2).any(axis=-1)
    changed = int((bad.raster_geomid[env, 0] != image.raster_geomid[env, 0]).sum())
    changed_depth = int((bad.raster_depth[env, 0] != image.raster_depth[env, 0]).sum())
    assert changed_depth and (changed > 0) == (fault != 'stale-depth')
    with pytest.raises(AssertionError, match='raster_depth' if fault == 'stale-depth' else 'occlusion identity'):
        check_frame(bad, env, 0, covered, depths)


RASTER_DISAPPEAR_WORLD = '''
    <camera pos="0 0 4" resolution="28 16" fovy="90"/>
    <geom type="plane" pos=".17 .09 .5" size="1.81 1.21 .1" rgba=".2 .4 .8 1"/>
    <geom type="plane" size=".9375 .48 .1" rgba=".9 .3 .1 1"/>
'''
RASTER_DISAPPEAR_EYES = ((0, 0, 4), (.13, -.07, 4.23))
RASTER_DISAPPEAR_PHASES = ('occluded', 'revealed', 'empty', 'return')
TRANSITIONS = tuple(zip(RASTER_DISAPPEAR_PHASES[:-1], RASTER_DISAPPEAR_PHASES[1:], strict=True))
FIELDS = raster.BINDING.writes[:3]


class Leaf(Chip):
    def __init__(self, kernel):
        from neuron_sim.runtime import conv as _conv

        start = perf_counter()
        super().__init__(kernel)
        self.stats['compile_load_s'] = round(perf_counter() - start, 3)
        self.retained = self.allocate(-7)
        self.stats.update(sbuf_allocated=kernel.sbuf_allocated, sbuf_peak=kernel.sbuf_peak,
                          sbuf_estimate=kernel.sbuf_estimate, output_shapes=self.shapes)
        assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert sum(self.stats['engines'].values()) > 0

    def allocate(self, fill):
        from neuron_sim.runtime import device as _device

        runtime, _ = _device._runtime()
        outputs = {}
        for (key, name), shape in zip(self.targets.items(), self.shapes, strict=True):
            real = name in ('coefficients', 'raster_depth', 'raster_rgb', 'raster_normal')
            array = np.full(shape, fill, np.float32 if real else np.int32)
            assert array.nbytes == self.model.output_tensors_info[key].size
            outputs[key] = runtime.NrtpyTensor.from_numpy(array, key, core_id=0)
        return outputs

    def run(self, *args, fresh):
        from neuron_sim.runtime import device as _device

        runtime, session = _device._runtime()
        arrays = dict(zip(self.kernel.input_names, args, strict=True))
        inputs = {key: runtime.NrtpyTensor.from_numpy(arrays[name], key, core_id=0)
                  for key, name in self.sources.items()}
        outputs = self.allocate(0) if fresh else self.retained
        reads = {key: tensor.tensor_ref for key, tensor in inputs.items()}
        writes = {key: tensor.tensor_ref for key, tensor in outputs.items()}
        start = perf_counter()
        session.execute(self.model.model_ref, reads, writes)
        self.stats['launch_us'].append(round((perf_counter() - start) * 1e6, 2))
        return tuple(tensor.numpy().copy() for tensor in outputs.values())


def raster_disappear_capture(data, setup, pixels, fresh):
    batch, = setup.kernel.batches(data)
    buckets = tuple(array[:data.nenv] for array in setup.run(*batch, fresh=fresh))
    image = pixels.kernel.render(data, lambda *args: pixels.run(*args, fresh=fresh))
    return buckets, image


def compare_reset(buckets, image, reset_buckets, reset_image):
    from neuron_sim.render.core.raster import kernel as raster

    for index, (actual, expected) in enumerate(zip(buckets, reset_buckets, strict=True)):
        if index == 1:
            live = reset_buckets[0] >= 0
            actual, expected = actual[live], expected[live]
        np.testing.assert_array_equal(actual, expected, strict=True)
    for name in raster.BINDING.writes:
        np.testing.assert_array_equal(getattr(image, name), getattr(reset_image, name), strict=True, err_msg=name)


def raster_disappear_check_pixels(model, image, env, covered, depths):
    from tests.support import kernel_contract_checks as _testing

    distance = np.where(covered, depths, np.inf)
    blank = ~covered.any(axis=-1)
    winner = np.where(blank, -1, distance.argmin(axis=-1)).astype(np.int32)
    target = np.where(blank, -1, distance.min(axis=-1)).astype(np.float32)
    color = np.where(blank[..., None], 0, model.geom_rgba[winner, :3])
    expected = dict(zip(FIELDS, (target, winner, color), strict=True))
    errors = {}
    for name, target_depth in expected.items():
        actual = getattr(image, name)[env, 0]
        np.testing.assert_array_equal(actual[blank], target_depth[blank], strict=True, err_msg=name)
        if name == 'raster_geomid':
            np.testing.assert_array_equal(actual, target_depth, strict=True, err_msg=name)
        else:
            _testing.assert_kernel_fields('raster', '*', {name: actual}, {name: target_depth})
            errors[name] = float(abs(actual.astype(float) - target_depth).max())
    return errors


def raster_disappear_inputs(initial, phase):
    positions = initial.geom_xpos.copy()
    positions[:, 1] = {'occluded': (.57, .09, 2), 'return': (.73, -.11, 1.85)}.get(phase, (24, -.17, 2))
    if phase == 'empty':
        positions[:, 0, 0] = -24
    return initial.replace(geom_xpos=positions, cam_xpos=np.asarray(RASTER_DISAPPEAR_EYES, np.float32)[:, None])


def raster_disappear_sequence():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster

    _, _, model, initial = scene(RASTER_DISAPPEAR_WORLD, np.float32, len(RASTER_DISAPPEAR_EYES))
    setup = Leaf(_raster_setup.build(model))
    pixels = Leaf(raster.build(model))
    report = dict(target='trn2', visible_cores=machine.visible_cores(), eyes=RASTER_DISAPPEAR_EYES,
                  scope='Separate setup probe and raster with internal setup; not a resident frame',
                  resolution=model.cam_resolution[0].tolist(), launch_order=['retained', 'fresh'],
                  setup=setup.stats, raster=pixels.stats, frames={})
    frames = {}
    for phase in RASTER_DISAPPEAR_PHASES:
        data = raster_disappear_inputs(initial, phase)
        buckets, image = raster_disappear_capture(data, setup, pixels, False)
        compare_reset(buckets, image, *raster_disappear_capture(data, setup, pixels, True))
        check_slots(buckets, ordered(model, data))
        if phase == 'empty':
            np.testing.assert_array_equal(buckets[3], 0)
        reference = numpy_ref.run(model, data)
        for name in raster.BINDING.writes:
            actual, expected = getattr(image, name), getattr(reference, name)
            if actual.dtype.kind == 'f':
                _testing.assert_kernel_fields('raster', '*', {name: actual}, {name: expected})
            else:
                np.testing.assert_array_equal(actual, expected, strict=True, err_msg=name)
        views = []
        for env in range(data.nenv):
            signed, depths, hits, ratio = replay(model, data, buckets, env, 0)
            assert np.all(abs(signed) >= EPS)
            covered = hits.reshape(*hits.shape[:2], 2, 2).any(axis=-1)
            errors = raster_disappear_check_pixels(model, image, env, covered, depths)
            ids = image.raster_geomid[env, 0]
            views.append(dict(lengths=buckets[3][env, 0].tolist(), local_scaled=float(ratio), max_abs=errors,
                              blank=int((ids == -1).sum()), back=int((ids == 0).sum()), front=int((ids == 1).sum())))
            frames[phase, env] = image, covered, depths
        report['frames'][phase] = dict(positions=data.geom_xpos[0].tolist(), views=views, reset_equal=True)
    for leaf in (setup, pixels):
        assert len(leaf.stats['launch_us']) == 2 * len(RASTER_DISAPPEAR_PHASES)
    return model, frames, report


@pytest.fixture(scope='module')
def run():
    return raster_disappear_sequence()


@pytest.mark.parametrize('phase', RASTER_DISAPPEAR_PHASES)
@pytest.mark.parametrize('env', range(len(RASTER_DISAPPEAR_EYES)))
def test_visibility(run, phase, env):
    _, frames, _ = run
    image, covered, depths = frames[phase, env]
    ids = image.raster_geomid[env, 0]
    original = frames['occluded', env][0].raster_geomid[env, 0]
    overlap = frames['occluded', env][1].all(axis=-1)
    assert overlap.any()
    if phase == 'empty':
        assert not covered.any()
        np.testing.assert_array_equal(ids, -1)
    elif phase == 'revealed':
        assert not covered[..., 1].any()
        np.testing.assert_array_equal(ids[overlap], 0)
    else:
        assert depths[1] < depths[0] and covered.all(axis=-1).any()
        assert set(np.unique(ids)) == {-1, 0, 1}
        np.testing.assert_array_equal(ids[covered.all(axis=-1)], 1)
        if phase == 'return':
            assert (ids != original).any() and (ids[overlap] == 1).any()


@pytest.mark.parametrize('env', range(len(RASTER_DISAPPEAR_EYES)))
@pytest.mark.parametrize(('before', 'after'), TRANSITIONS)
def test_transition(run, env, before, after):
    _, frames, _ = run
    old = frames[before, env][0]
    new = frames[after, env][0]
    changed = old.raster_geomid[env, 0] != new.raster_geomid[env, 0]
    assert changed.any() and (~changed).any()
    np.testing.assert_array_equal(old.raster_depth[env, 0] != new.raster_depth[env, 0], changed)
    np.testing.assert_array_equal((old.raster_rgb[env, 0] != new.raster_rgb[env, 0]).any(axis=-1), changed)


@pytest.mark.parametrize('field', FIELDS)
@pytest.mark.parametrize(('before', 'after'), TRANSITIONS)
def test_reject_stale_pixel(run, field, before, after):
    model, frames, _ = run
    old = frames[before, 0][0]
    image, covered, depths = frames[after, 0]
    overlap = frames['occluded', 0][1].all(axis=-1)
    row, col = np.argwhere(overlap & (old.raster_geomid[0, 0] != image.raster_geomid[0, 0]))[0]
    values = getattr(image, field).copy()
    values[0, 0, row, col] = getattr(old, field)[0, 0, row, col]
    with pytest.raises(AssertionError, match=field):
        raster_disappear_check_pixels(model, image.replace(**{field: values}), 0, covered, depths)


PIXEL = (17, 2, 5, 27)
SWEEPS = {'translation': slice(0, 20), 'direction': slice(20, 40), 'quaternion': slice(40, 46)}


def sweep(model, data):
    env, camera = PIXEL[:2]
    fields = {name: np.repeat(getattr(data, name)[env:env+1], 46, axis=0) for name in BINDING.reads}
    offsets = np.linspace(-.15, .15, 20)
    fields['cam_xpos'][:20, camera, 2] += offsets
    rotations = fields['cam_xmat'][:, camera]
    angles = offsets / 2
    pitch = np.zeros((20, 4))
    pitch[:, 0], pitch[:, 1] = np.cos(angles), np.sin(angles)
    random = np.random.default_rng(955).standard_normal((6, 4))
    random /= np.linalg.norm(random, axis=1, keepdims=True)
    for index, quat in enumerate(np.concatenate((pitch, random)), 20):
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quat)
        rotations[index] = data.cam_xmat[env, camera] @ matrix.reshape(3, 3)
    return loader.make_data(model, len(rotations), np.float32).replace(**fields)


def check_precision_changes(model, data, numpy_ref, truth):
    same = numpy_ref.raster_geomid == truth.raster_geomid
    env, cam, row, col = np.nonzero(~same)
    key = env, cam, row, col
    nearer = np.where(numpy_ref.raster_depth[key] < 0, np.inf, numpy_ref.raster_depth[key])
    wider = np.where(truth.raster_depth[key] < 0, np.inf, truth.raster_depth[key])
    geom = np.where(nearer < wider, numpy_ref.raster_geomid[key], truth.raster_geomid[key])
    assert np.all(geom >= 0) and np.all(model.geom_type[geom] == GeomType.SPHERE)
    radius = model.geom_size[geom, 0]
    distance = np.linalg.norm(data.cam_xpos[env, cam].astype(float) - data.geom_xpos[env, geom], axis=1)
    np.testing.assert_allclose(distance, radius, rtol=0, atol=np.finfo(np.float32).eps)
    return same


def raster_humanoid_depth_render(case, model, data):
    actual = launch(model, data).read(*SEGMENT.writes)
    numpy_ref = launcher.run_segment(model, data, 'raster', device='reference')
    grade(case, actual, numpy_ref)
    wide = model.cast(np.float64)
    fields = {name: getattr(data, name).astype(np.float64) for name in BINDING.reads
              if getattr(data, name).dtype.kind == 'f'}
    promoted = loader.make_data(wide, data.nenv, np.float64).replace(**fields)
    truth = launcher.run_segment(wide, promoted, 'raster', device='reference')
    check_precision_changes(model, data, numpy_ref, truth)
    error = np.abs(numpy_ref.raster_depth - truth.raster_depth)
    assert np.isfinite(error).all()
    return actual, numpy_ref, truth


@pytest.fixture(scope='module')
def original():
    plan, = [item for item in PLANS if item['model'] == 'humanoid']
    assert (plan['seed'], plan['group'], plan['nenv']) == (0, 0, 128)
    case, model, data = case_inputs(plan, 128)
    packing(model, data)
    return case, model, data


@pytest.fixture(scope='module')
def front(original):
    _, model, data = original
    result, stats = capture_front(model, data)
    # The humanoid's only primitive the pixel stage draws as such is its floor plane: capsules and spheres are
    # intersected exactly and their tessellation is not binned, so the widest setup batch holds one primitive.
    assert stats['batch_size'] == 1
    return result


def test_default_sources(original, front):
    """Every bucket holds the plane alone where it reaches and none overflows; its localized source is finite."""
    _, model, _ = original
    ids, local, overflow, lengths = front
    mesh = make_render_mesh(model)
    tile = (*PIXEL[:2], 1)
    assert mesh.plane_geom[0] == 0 and mesh.ntri > BIN_CAPACITY
    assert not overflow.any() and lengths[tile] == 1
    assert ids[tile][0] == mesh.ntri and (ids[tile][1:] == -1).all()
    np.testing.assert_array_equal(np.unique(ids), [-1, mesh.ntri])
    assert np.isfinite(local[tile][0]).all()


@pytest.mark.parametrize('field', ['index', 'source'])
def test_wrong_source(original, front, field):
    """A bucket naming a tessellation triangle, or holding another tile's localized plane, is caught."""
    _, model, data = original
    changed = list(front)
    port = int(field == 'source')
    tile = (*PIXEL[:2], 1)
    changed[port] = front[port].copy()
    if field == 'index':
        changed[port][tile][0] = make_render_mesh(model).ntri - 1
    else:
        changed[port][tile][0] = front[port][(*PIXEL[:2], 2)][0]
        assert not np.array_equal(changed[port][tile][0], front[port][tile][0])
    with pytest.raises(AssertionError):
        check_outputs(model, data, changed)


@pytest.fixture(scope='module')
def baseline(original):
    return raster_humanoid_depth_render(*original)


def test_full_frame_and_tile(original, baseline):
    _, model, data = original
    actual, numpy_ref, truth = baseline
    assert actual['raster_depth'].size == 294912
    np.testing.assert_array_equal(actual['raster_geomid'], numpy_ref.raster_geomid)
    env, camera, row, col = PIXEL
    tiles, rays = pixels(model)
    tile, lane = np.argwhere(tiles.indices == row * numpy_ref.raster_depth.shape[-1] + col)[0]
    assert (tile, lane) == (1, 91)
    assert numpy_ref.raster_geomid[PIXEL] == truth.raster_geomid[PIXEL] == 0
    coef, valid = raster_humanoid_depth_reference.coefficients(raster_humanoid_depth_reference.transform(model, data))
    plane = make_render_mesh(model).ntri
    assert valid[env, camera, plane]
    inverse = np.einsum('ij,j->i', rays[camera, tile], coef[env, camera, plane, 3])
    indices = tiles.indices[tile]
    ids = numpy_ref.raster_geomid[env, camera].ravel()[indices]
    depth = actual['raster_depth'][env, camera].ravel()[indices]
    ground = ids == 0
    np.testing.assert_array_equal(depth[ground], 1 / inverse[ground])
    assert depth[lane] == numpy_ref.raster_depth[PIXEL]


@pytest.fixture(scope='module')
def poses(original):
    case, model, data = original
    changed = sweep(model, data)
    return changed, *raster_humanoid_depth_render(case, model, changed)


@pytest.mark.parametrize('name', SWEEPS)
def test_sweep(poses, name):
    data, actual, numpy_ref, truth = poses
    rows = SWEEPS[name]
    camera = PIXEL[1]
    source = data.cam_xpos if name == 'translation' else data.cam_xmat
    assert len(np.unique(source[rows, camera], axis=0)) == rows.stop - rows.start
    np.testing.assert_array_equal(actual['raster_geomid'][rows], numpy_ref.raster_geomid[rows])
    selection = numpy_ref.raster_geomid[rows, camera] == truth.raster_geomid[rows, camera]
    assert np.any(selection)


def test_stale_depth(original, baseline, poses):
    case, _, _ = original
    _, actual, numpy_ref, _ = poses
    stale = actual['raster_depth'].copy()
    stale[0] = baseline[0]['raster_depth'][PIXEL[0]]
    with pytest.raises(AssertionError, match='raster_depth'):
        grade(case, dict(actual, raster_depth=stale), numpy_ref)


@pytest.fixture(scope='module', params=[(24, 32), (64, 64)])
def model(request):
    height, width = request.param
    xml = f'''<mujoco><worldbody>
      <camera resolution="{width} {height}" fovy="52"/>
      <camera resolution="{width} {height}" fovy="67"/>
      <geom type="box" size=".48 .37 .18" rgba="1 .2 0 1"/>
      <geom type="box" size=".56 .41 .21" rgba="0 .4 1 1"/>
      <light/>
    </worldbody></mujoco>'''
    return loader.put_model(loader.compile_source(xml)).cast(np.float32)


def raster_resident_scene(model, nenv):
    data = loader.make_data(model, nenv, np.float32)
    positions = np.zeros((nenv, 2, 3), np.float32)
    positions[:, :, 2] = (1, 0)
    positions[1::2, :, 2] = (0, 1)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (nenv, 2, 3, 3)).copy()
    cameras = np.zeros_like(positions)
    cameras[:, :, 2] = 4
    cameras[:, 1, 0] = .73
    cameras[:, :, 1] = ((np.arange(nenv) // 128) % 2)[:, None] * .17
    light = np.zeros((nenv, 1, 3), np.float32)
    light[:, :, 2] = -1
    light[2::3, :, 2] = 1
    counts = np.arange(data.overflow_count.size, dtype=np.int32).reshape(data.overflow_count.shape)
    return data.replace(geom_xpos=positions, geom_xmat=rotations, cam_xpos=cameras, cam_xmat=rotations.copy(),
                        light_xdir=light, flags=np.arange(nenv, dtype=np.int32), overflow_count=counts)


def launch(model, data):
    from tests.support import kernel_contract_checks as _testing

    state = launcher.run_segment(model, data, 'raster', device='trn')
    record = launcher.last_run()
    assert record['execution'] == 'chip'
    assert [item['nenv'] for item in record['launches']] == [min(128, data.nenv - start)
                                                            for start in range(0, data.nenv, 128)]
    assert all(item['executed'] == 'chip' for item in record['launches'])
    assert state.written.issuperset(BINDING.writes)
    return _testing.resident_view(model, state)


@pytest.mark.parametrize('nenv', [128, 1024])
def test_frames(model, nenv):
    from neuron_sim.runtime import device as _device

    data = raster_resident_scene(model, nenv)
    view = launch(model, data)
    actual = view.read(*BINDING.writes)
    ids = actual['raster_geomid']
    height, width = ids.shape[-2:]
    np.testing.assert_array_equal(ids[:, 0, height // 2, width // 2], np.arange(nenv) % 2)
    depth = actual['raster_depth'][:, 0, height // 2, width // 2]
    front = 3 - model.geom_size[np.arange(nenv) % 2, 2]
    assert np.all(np.abs(depth - front) <= 16 * np.finfo(np.float32).eps * (1 + front))
    assert np.all(ids[:, :, 0, 0] == -1)
    assert np.all(actual['raster_depth'][:, :, 0, 0] == -1)
    assert np.all(actual['raster_normal'][:, :, 0, 0] == 0)
    assert np.all(actual['raster_rgb'][:, :, 0, 0] == 0)
    assert np.any(actual['raster_rgb'][0] != actual['raster_rgb'][2])
    assert np.all(np.any(ids[:, 0] != ids[:, 1], axis=(1, 2)))
    if nenv > 128:
        assert np.any(ids[0] != ids[128])
    replay = launch(model, view._data)
    assert launcher.last_run()['uploads'] == 0
    for name, value in actual.items():
        field = getattr(data, name)
        assert value.shape == field.shape and value.dtype == field.dtype
        assert np.isfinite(value).all()
        assert value.tobytes() == replay.read(name)[name].tobytes()
        np.testing.assert_array_equal(value, _device.read_field(view._data, name))
    np.testing.assert_array_equal(actual['flags'], data.flags)
    np.testing.assert_array_equal(actual['overflow_count'], data.overflow_count)


def test_single_row_update(model):
    from neuron_sim.runtime import device as _device

    data = raster_resident_scene(model, 129)
    view = launch(model, data)
    before = view.read(*BINDING.writes)
    _device.write(view._data, 'geom_xpos', np.array([128]), data.geom_xpos[1:2], view._recorder)
    after = launch(model, view._data).read(*BINDING.writes)
    for name in before:
        np.testing.assert_array_equal(before[name][:128], after[name][:128])
    assert np.any(before['raster_geomid'][128] != after['raster_geomid'][128])


def test_pose_scan(model):
    data = raster_resident_scene(model, 40)
    data.cam_xpos[:20, 0, 0] = np.linspace(-.8, .8, 20)
    quats = np.random.default_rng(145).normal(size=(20, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    for index, quat in enumerate(quats, 20):
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quat)
        data.geom_xmat[index, index % 2] = matrix.reshape(3, 3)
    expected = launcher.run_segment(model, data, 'raster', device='reference')
    actual = launch(model, data).read(*BINDING.writes)
    samples = []
    for index in range(data.nenv):
        row = {}
        for name, field in actual.items():
            reference = getattr(expected, name)[index]
            value = field[index]
            assert value.shape == reference.shape and np.isfinite(value).all()
            if value.dtype.kind in 'iu':
                row[name] = int(np.count_nonzero(value != reference))
            else:
                delta = np.abs(value.astype(np.float64) - reference)
                bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(np.float64)))
                row[name] = {'max_abs': float(delta.max()), 'max_ratio': float((delta / bound).max())}
        samples.append(row)
    assert np.unique(actual['raster_geomid'][:20, 0], axis=0).shape[0] >= 10
    for name in ('flags', 'overflow_count'):
        np.testing.assert_array_equal(actual[name], getattr(expected, name))
    np.testing.assert_array_equal(actual['raster_geomid'], expected.raster_geomid)
    for name in ('raster_normal', 'raster_rgb'):
        assert max(row[name]['max_ratio'] for row in samples) <= 1
    assert np.array_equal(actual['raster_depth'] == -1, expected.raster_depth == -1)
    assert np.all(actual['raster_depth'][actual['raster_geomid'] >= 0] > 0)


CAMERAS = {
    'A': '<camera pos="0 0 4" resolution="41 7" fovy="66"/>',
    'B': '<camera pos=".63 -.23 4.25" xyaxes="0 1 0 -1 0 0" resolution="41 7" fovy="83"/>',
}
RASTER_SINGLE_CAMERA_HANDOFF_PHASES = ('near', 'far', 'edge', 'gone', 'clear', 'return')
FAULTS = ('stale', 'swapped', 'ghost')
PORTS = ('indices', 'camera', 'overflow', 'lengths')
FLOATS = ('camera', 'coefficients', 'raster_depth', 'raster_rgb', 'raster_normal')


def pixel_leaf(model, layout, outputs):
    """G=pack=1. Bind HBM views of the raster setup's camera callback to the pixel kernel, never re-emit setup."""
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.ray_extra import kernel as _ray_extra
    from neuron_sim.render.core.raster import kernel as raster
    from neuron_sim.render.core.raster_setup import kernel as setup

    mesh = make_render_mesh(model)
    _, rank, flat, curves = raster.candidates(model)
    assert not curves and len(rank) <= BIN_CAPACITY and not model.nlight
    geom = np.concatenate((mesh.tri_geom, mesh.plane_geom))
    constants = mesh, tuple(raster._runs(flat, geom, rank)), curves, len(rank)
    context = setup.ResidentContext(1)
    names = ('geom_xmat', 'cam_xmat', 'pixel', 'xy', 'ones', 'flags', 'overflow_count')
    fields = {}
    for name, index in zip(names, (1, 3, 5, 6, 7, 9, 10), strict=True):
        fields[name] = context.temp(*layout.shapes[index][2:], nl.int32 if index >= 9 else nl.float32)
    scratch = context.temp(1, BIN_CAPACITY).slot
    ids = context.temp(BIN_CAPACITY, 1, nl.int32)
    camera = context.temp(BIN_CAPACITY, 12)
    overflow = context.temp(1, 1, nl.int32)
    length = context.temp(1, 1, nl.int32)
    positions, limit, valid, masked = (context.temp(BIN_CAPACITY, 1, nl.int32) for _ in range(4))
    context.ops.append(('ids', positions.ref(), 0, None))
    context.instructions['Vector'] += 1
    persistent = context.begin_stream()
    count = len(layout.tiles.indices)
    context.instructions['DMA'] += len(names) + 2
    for tile in range(count):
        context.ops.append(('load_bucket', (ids.slot, camera.slot, overflow.slot, length.slot), tile, None))
        context.instructions['DMA'] += 4
        setup._broadcast(context, limit, length)
        context.issue('greater', valid, limit, positions)
        context.issue('fill', masked, masked, -1)
        context.issue('copy_if', masked, ids, valid)
        segment = setup.Segment(tile, 1, (True,), (masked,), (camera,), (overflow,), (length,))
        raster._pixel_tile(context, model, fields, segment, 0, constants)
    shapes, types, addresses = tuple(context.shapes), tuple(context.dtypes), tuple(context.addresses)
    operations = tuple(context.ops)
    context.instructions['Vector'] += sum(op == 'outer' for op, *_ in operations) + 2 * count
    context.instructions['GpSimd'] -= 2 * count
    flag_bit = 1 << FLAG_BITS['RASTER_OVERFLOW']
    narrow = tuple(range(3, persistent))

    @nki.jit
    def run(rotations, camera_rot, pixel, xy, ones, flags, counts, indices, coefficients, over, lengths):
        slots = [None for _ in shapes]
        for index in range(persistent):
            extent = (1 if index in narrow else 128, *shapes[index][1:])
            slots[index] = nl.ndarray(extent, types[index], buffer=nl.sbuf, address=addresses[index])
        for index, source in enumerate((rotations, camera_rot, pixel, xy, ones, flags, counts)):
            nisa.dma_copy(dst=slots[index], src=source)
        images = [nl.ndarray((128, 1, count, channels), dtype, buffer=nl.shared_hbm)
                  for channels, dtype in ((1, nl.float32), (1, nl.int32), (3, nl.float32), (3, nl.float32))]
        with nl.no_reorder():
            for instruction in operations:
                op, dest, left, right = instruction
                if op == 'load_bucket':
                    nisa.dma_copy(dst=slots[dest[0]][:, :, :, 0], src=indices[:1, :, left, :])
                    nisa.dma_copy(dst=slots[dest[1]], src=coefficients[:1, :, left, :, :])
                    nisa.dma_copy(dst=slots[dest[2]][:, :, 0, 0], src=over[:1, :, left])
                    nisa.dma_copy(dst=slots[dest[3]][:, :, 0, 0], src=lengths[:1, :, left])
                elif op == 'outer':
                    target = _conv._view(slots, dest)
                    size = target.shape[-1]
                    moving = slots[scratch][:, 0, 0, :size]
                    nisa.tensor_copy(dst=moving, src=_conv._view(slots, right)[:1, 0, :, 0])
                    acc = nl.ndarray((128, size), nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=acc, stationary=_conv._view(slots, left)[:, 0, 0, :], moving=moving,
                                   accumulate=False)
                    nisa.tensor_copy(dst=target[:, 0, 0, :], src=acc, engine=nisa.vector_engine)
                elif op == 'spread':
                    target = _conv._view(slots, dest)
                    nisa.tensor_copy(dst=target, src=_conv._view(slots, left).broadcast(3, target.shape[3]))
                elif op == 'diagnose':
                    marked = slots[scratch][:, :, :, :1].view(nl.int32)
                    nisa.tensor_scalar(dst=marked, data=slots[dest[0]], op0=nl.bitwise_or, operand0=flag_bit,
                                       engine=nisa.vector_engine)
                    nisa.tensor_copy_predicated(dst=slots[dest[0]], src=marked, predicate=slots[left].view(nl.uint32))
                    nisa.tensor_tensor(dst=slots[dest[1]], data1=slots[dest[1]], data2=slots[left], op=nl.add,
                                       engine=nisa.gpsimd_engine)
                elif op == 'write_tile':
                    for index in range(4):
                        nisa.dma_copy(dst=images[index][:, :, left:left+1, :], src=slots[dest[index]])
                else:
                    setup.execute_ops(slots, (instruction,), _ray_extra.execute_ops)
        diagnostics = [nl.ndarray((1, 1, 1, 1), nl.int32, buffer=nl.shared_hbm) for _ in range(2)]
        for index in range(2):
            nisa.dma_copy(dst=diagnostics[index], src=slots[5+index])
        return (*images, *diagnostics)

    sizes = tuple((1 if idx in narrow else 128, *shapes[idx][1:]) for idx in range(len(names)))
    inputs = sizes + tuple(outputs[name] for name in PORTS)
    dtypes = (np.float32,) * 5 + (np.int32, np.int32, np.int32, np.float32, np.int32, np.int32)
    return _conv.Kernel('raster_pixel', names + PORTS, layout.writes, 1, context.instructions, context.peak,
                        run, inputs, dtypes)


class Program:
    def __init__(self, kernel):
        from neuron_sim.runtime import conv as _conv, device as _device

        self.kernel = kernel
        compile_neff = _device._compile_neff
        counts = Counter()

        def observe(kernel, folder):
            result = compile_neff(kernel, folder)
            debug, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
            graph = json.loads(debug.read_text())
            for function in graph.get('nki_functions', graph)['functions']:
                counts.update(engines(function))
            return result

        with patch.object(_device, '_compile_neff', observe):
            self.executable, self.stats = probe.compile_probe(kernel)
        assert sum(counts.values()) > 0
        self.stats['compiled_engines'] = counts
        self.model, self.sources, self.targets = self.executable
        assert self.executable.build_key == kernel.build_key
        assert 0 < self.executable.sbuf_allocated == kernel.sbuf_allocated <= _conv.CAPACITY
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        self.stats.update(sbuf_allocated=kernel.sbuf_allocated, sbuf_peak=kernel.sbuf_peak,
                          inputs=self.sources, outputs=self.targets, segment=kernel.segment)
        self.shapes = dict(zip(kernel.writes, self.stats['shapes'], strict=True))

    def allocate(self):
        from neuron_sim.runtime import device as _device

        runtime, session = _device._runtime()
        result = {}
        for key, name in self.targets.items():
            size = self.model.output_tensors_info[key].size
            assert size == 4 * np.prod(self.shapes[name])
            ref = session.allocate_tensor(size=size, core_id=0, name=key)
            dtype = np.float32 if name in FLOATS else np.int32
            result[name] = runtime.NrtpyTensor(ref, self.shapes[name], dtype, key)
        return result

    def launch(self, inputs, outputs, recorder):
        from neuron_sim.runtime import device as _device

        _, session = _device._runtime()
        assert self.executable.build_key == self.kernel.build_key
        assert self.kernel.sbuf_allocated == self.executable.sbuf_allocated
        reads = {key: inputs[name].tensor_ref for key, name in self.sources.items()}
        writes = {key: outputs[name].tensor_ref for key, name in self.targets.items()}
        start = perf_counter()
        session.execute(self.model.model_ref, reads, writes)
        recorder.record('raster', 'trn', perf_counter() - start, kernel=self.kernel.segment, nenv=1,
                        instructions=self.kernel.instructions, sbuf_peak=self.kernel.sbuf_peak)
        return ({self.sources[key]: ref for key, ref in reads.items()},
                {self.targets[key]: ref for key, ref in writes.items()})


def frame(model, initial, phase):
    from neuron_sim.render.core.raster_setup import kernel as setup

    positions = initial.geom_xpos.copy()
    if phase != 'empty':
        positions[0, 1] = (.47, .13, -.47 if phase == 'far' else 2.)
        if phase == 'edge':
            pitch = setup.frame_coordinates(model)[0, 0, 6]
            positions[0, 1] = initial.cam_xpos[0, 0] + initial.cam_xmat[0, 0] @ [40 * pitch, 0., -2.]
        if phase in ('gone', 'clear'):
            positions[0, 1, 2] = 8
        if phase == 'clear':
            positions[0, 0, 2] = 8
    return initial.replace(geom_xpos=positions, flags=np.full_like(initial.flags, 2),
                           overflow_count=np.full_like(initial.overflow_count, 7))


def raster_single_camera_handoff_check_image(image, expected):
    from tests.support import kernel_contract_checks as _testing

    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    background = expected.raster_geomid == -1
    assert background.any()
    stats = {}
    for name in ('raster_geomid', 'raster_depth', 'raster_normal', 'raster_rgb', 'flags', 'overflow_count'):
        got, want = getattr(image, name), getattr(expected, name)
        assert got.dtype == want.dtype
        _testing.assert_kernel_fields('raster', '*', {name: got}, {name: want})
        if name.startswith('raster_'):
            np.testing.assert_array_equal(got[background], want[background], strict=True)
        if name in FLOATS:
            rule = testing._comparison_entry(table, 'raster', '*', name, want)
            errors = compare(got, want, rule['floor'])
            stats[name] = dict(max_abs=errors['max_abs'], fraction=errors['max_rel'] / rule['kernel'])
        else:
            stats[name] = compare(got, want, 0, True)
    return stats


class Chain:
    def __init__(self, world):
        import nki.language as nl
        from neuron_sim.render.core.raster import kernel as raster
        from neuron_sim.render.core.raster_setup import kernel as setup

        class FrameContext(setup.ResidentContext):
            """Mirror raster._build's single physical padding row when ngeom is zero."""

            def temp(self, rows, width, dtype=nl.float32):
                return super().temp(max(1, rows), width, dtype)

        self.views = {key: scene(camera + world, np.float32)[2:] for key, camera in CAMERAS.items()}
        self.layouts = {key: raster._build(model, 1, 1, 3) for key, (model, _) in self.views.items()}
        model = self.views['A'][0]
        with patch.object(setup, 'ResidentContext', FrameContext):
            setup_kernel = probe.build(model)
        setup_kernel.segment = setup.BINDING.segment
        self.front = Program(setup_kernel)
        self.leaf = Program(pixel_leaf(model, self.layouts['A'], self.front.shapes))
        self.buckets = self.front.allocate()
        self.images = self.leaf.allocate()
        self.stats = dict(setup=self.front.stats, leaf=self.leaf.stats, frames=[])

    def run(self, key, phase, *, previous=None, swap=False):
        from neuron_sim.runtime import device as _device

        model, initial = self.views[key]
        data = frame(model, initial, phase)
        layout = self.layouts[key]
        recorder = Recorder()
        runtime, session = _device._runtime()
        source = data
        if swap:
            other = self.views['B' if key == 'A' else 'A'][1]
            source = data.replace(cam_xpos=other.cam_xpos, cam_xmat=other.cam_xmat)
        record = {}

        def track(method, direction):
            def transfer(instance, ref, array, *args, **kwargs):
                result = method(instance, ref, array, *args, **kwargs)
                recorder.transfer(direction, memoryview(array).nbytes)
                return result
            return transfer

        def launch(*args):
            host = {name: np.broadcast_to(array, shape).copy() for name, array, shape in
                    zip(self.front.kernel.reads, args[:5], self.front.kernel.shapes, strict=True)}
            host.update(pixel=args[5], xy=args[6], ones=args[7], flags=args[9], overflow_count=args[10])
            inputs = {name: runtime.NrtpyTensor.from_numpy(array, name, core_id=0) for name, array in host.items()}
            record['uploads'] = {name: array.nbytes for name, array in host.items()}
            before = recorder.report()['host_copies']
            _, written = self.front.launch(inputs, self.buckets, recorder)
            linked = self.buckets if previous is None else previous
            consumed, _ = self.leaf.launch(inputs | linked, self.images, recorder)
            record['intermediate_copies'] = recorder.report()['host_copies'] - before
            assert record['intermediate_copies'] == 0
            record['same_ref'] = {name: consumed[name] is written[name] for name in PORTS}
            assert all(equal == (previous is None) for equal in record['same_ref'].values())
            return tuple(self.images[name].numpy().copy() for name in layout.writes)

        cls = type(session)
        with (patch.object(cls, 'tensor_write_from_pybuffer', track(cls.tensor_write_from_pybuffer, 'in')),
              patch.object(cls, 'tensor_read_to_pybuffer', track(cls.tensor_read_to_pybuffer, 'out'))):
            image = layout.render(source, launch)
            actual = {name: tensor.numpy()[:1].copy() for name, tensor in self.buckets.items()}
        report = recorder.report()
        assert report['copies'] == {'in': len(record['uploads']), 'out': len(self.images) + len(self.buckets)}
        assert report['totals']['bytes_in'] == sum(record['uploads'].values())
        assert report['totals']['bytes_out'] == sum(4 * np.prod(shape) for program in (self.front, self.leaf)
                                                   for shape in program.shapes.values())
        assert [event['executed'] for event in report['launches']] == ['chip', 'chip']
        record.update(camera=key, phase=phase, launches=report['launches'], copies=report['copies'],
                       bytes_in=report['totals']['bytes_in'], bytes_out=report['totals']['bytes_out'])
        return data, actual, image, record

    def verify(self, key, phase):
        model, _ = self.views[key]
        data, buckets, image, record = self.run(key, phase)
        record['buckets'] = probe.check(model, data, buckets)
        record['image'] = raster_single_camera_handoff_check_image(image, numpy_ref.run(model, data))
        ids = image.raster_geomid[0, 0]
        record['pixels'] = {str(int(value)): int((ids == value).sum()) for value in np.unique(ids)}
        self.stats['frames'].append(record)
        return ids, buckets['indices'][0, 0]


def exercise():
    chain = Chain(PLANES)
    frames = {(key, phase): chain.verify(key, phase) for phase in RASTER_SINGLE_CAMERA_HANDOFF_PHASES
              for key in CAMERAS}
    empty = Chain('')
    for key in CAMERAS:
        assert empty.views[key][0].ngeom == 0
        frames[key, 'empty'] = empty.verify(key, 'empty')
    return chain, frames, dict(target='trn2', visible_cores=os.environ.get('NEURON_RT_VISIBLE_CORES'), core_id=0,
                               scope='two alternating single-camera inputs, not multi-camera residency or a step',
                               timing='blocking execute seconds; excludes compile, transfers and comparison',
                               cameras=CAMERAS, geometry=PLANES, populated=chain.stats, no_primitives=empty.stats)


@pytest.fixture(scope='module')
def raster_single_camera_handoff_sequence():
    return exercise()


@pytest.mark.parametrize('key', CAMERAS)
@pytest.mark.parametrize('phase', (*RASTER_SINGLE_CAMERA_HANDOFF_PHASES, 'empty'))
def test_frame(raster_single_camera_handoff_sequence, key, phase):
    _, frames, _ = raster_single_camera_handoff_sequence
    ids, buckets = frames[key, phase]
    assert ids.shape == (7, 41) and (ids == -1).any()
    if phase in ('clear', 'empty'):
        assert (ids == -1).all() and (buckets == -1).all()
    elif phase == 'edge':
        assert (ids[:, -1] == 1).any() and (buckets[-1] >= 2).any()
    elif phase == 'gone':
        assert not (buckets >= 2).any() and (ids == 0).any()
        assert (ids[frames[key, 'edge'][0] == 1] == -1).all()
    elif phase == 'return':
        for actual, original in zip((ids, buckets), frames[key, 'near'], strict=True):
            np.testing.assert_array_equal(actual, original)
    else:
        assert ids[3, 20] == (1 if phase == 'near' else 0)
        assert (buckets >= 2).any() and (buckets == 0).any()
        assert not np.array_equal(ids, frames['B' if key == 'A' else 'A', phase][0])


def reject_fault(chain, fault):
    model, _ = chain.views['A']
    runs = []
    if fault == 'swapped':
        data, buckets, image, record = chain.run('A', 'near', swap=True)
        with pytest.raises(AssertionError):
            probe.check(model, data, buckets)
    else:
        runs.append(chain.run('A', 'near' if fault == 'stale' else 'edge')[-1])
        old = chain.buckets
        chain.buckets = chain.front.allocate()
        data, buckets, image, record = chain.run('A', 'far' if fault == 'stale' else 'gone', previous=old)
        probe.check(model, data, buckets)
    runs.append(record)
    expected = numpy_ref.run(model, data)
    with pytest.raises(AssertionError, match='raster_geomid'):
        raster_single_camera_handoff_check_image(image, expected)
    changed = int(np.count_nonzero(image.raster_geomid != expected.raster_geomid))
    assert changed > 0
    return dict(changed_geomid_pixels=changed, runs=runs)


@pytest.mark.parametrize('fault', FAULTS)
def test_reject_fault_raster_single_camera_handoff(raster_single_camera_handoff_sequence, fault):
    reject_fault(raster_single_camera_handoff_sequence[0], fault)


BASE = 1.91e-6
CAPS = {'raster_depth': 6.3e-5, 'raster_normal': 3.1e-4, 'raster_rgb': 1.2e-4}
SEGMENT = segments.get('raster')
MODELS = ['humanoid', 'boxstack', 'convex']
PLANS = runner.plan_cases(SEGMENT, MODELS, nenv=128, seed=0, groups=1)


@harness_path()
def case_inputs(plan, size, model=None):
    case = runner.build_case(SEGMENT, plan['model'], plan['xml'], variant=plan['variant'],
                             nenv=size, seed=plan['seed'], group=plan['group'])
    assert case is not None and not case.extras and SEGMENT.engine_chain() == ('raster',)
    adapter = ResidentAdapter(str(Path(__file__).resolve().parents[3]))
    if model is None:
        model = adapter.put_model(case.mjm_e).cast(np.float32)
    data = adapter.put_data(case.mjm_e, case.inputs, model, np.dtype('float32'))
    assert data.raster_depth.shape == (size, model.ncam, *segments.RASTER_HW)
    return case, model, data


def raster_inputs(plan, size, model=None):
    return case_inputs(plan, size, model)[1:]


@harness_path()
def grade(case, actual, expected):
    reference = {name: getattr(expected, name) for name in SEGMENT.writes}
    results = kernel_compare.kernel_vs_reference(case, actual, reference, metrics.Tolerances.load(), 'chip')
    assert len(results) == len(reference)
    for result in results:
        assert result.ok, result.line()
    return {result.field: dict(count=result.n, error=result.err, tolerance=result.tol) for result in results}


def witness(model, data, pending):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup

    POSES = _raster_setup.BINDING.reads
    for trial in range(64):
        if not pending:
            return
        targets = sorted({(*tuple(item['index'][:2]), item['geom']) for item in pending})
        env, cam, geom = np.array(targets).T
        rows = np.arange(len(env))
        subset = {name: getattr(data, name)[env] for name in BINDING.reads}
        for offset, name in enumerate(POSES):
            source = subset[name]
            index = (rows, cam if name.startswith('cam') else geom)
            values = source[index]
            rng = np.random.default_rng([141, trial, offset])
            sign = rng.choice([-1, 1], size=values.shape[1:]).astype(np.float32)
            source[index] = np.nextafter(values, sign * np.float32(np.inf))
        probe = loader.make_data(model, len(env), np.float32).replace(**subset)
        changed = launcher.run_segment(model, probe, 'raster', device='reference')
        for item in pending.copy():
            original, camera, *pixel = item['index']
            row = targets.index((original, camera, item['geom']))
            index = (row, camera, *pixel)
            if changed.raster_geomid[index[:4]] != item['geom']:
                continue
            value = float(getattr(changed, item['field'])[index])
            if np.isfinite(value) and abs(value - item['numpy_ref']) >= item['abs'] / 4:
                item.update(trial=trial, perturbed=value)
                pending.remove(item)
    assert not pending, pending[:5]


def raster_compare(name, model, data, actual, expected):
    stats, exceptions = {}, []
    for field in ('raster_geomid', 'flags', 'overflow_count', *CAPS):
        got, want = actual[field], getattr(expected, field)
        assert got.shape == want.shape and got.dtype == want.dtype, field
        if field not in CAPS:
            np.testing.assert_array_equal(got, want, err_msg=field)
            stats[field] = dict(count=got.size, mismatches=0)
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all()
        delta = abs(got.astype(float) - want)
        scaled = delta / (1 + abs(want.astype(float)))
        limit = CAPS[field] if name == 'humanoid' else BASE
        assert scaled.max() <= limit, (field, scaled.max(), limit, np.unravel_index(scaled.argmax(), scaled.shape))
        outliers = np.argwhere(scaled > BASE)
        stats[field] = dict(max_abs=float(delta.max()), max_scaled=float(scaled.max()), count=got.size,
                            max_limit_ratio=float(scaled.max() / limit), over_base=len(outliers))
        for coords in outliers:
            index = tuple(coords)
            geom = int(expected.raster_geomid[index[:4]])
            assert geom >= 0
            exceptions.append(dict(field=field, index=coords.tolist(), geom=geom, chip=float(got[index]),
                                   numpy_ref=float(want[index]), abs=float(delta[index]), scaled=float(scaled[index])))
    witness(model, data, exceptions.copy())
    return dict(fields=stats, exceptions=exceptions)


def packing(model, data):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster

    leaf = raster.build(model)
    _, rays = pixels(model)
    batches = leaf.batches(data)
    for start in range(0, data.nenv, leaf.frames):
        rows = slice(start, start + leaf.frames)
        for camera in range(model.ncam):
            args = next(batches)
            light = data.light_xdir[rows, :1] if model.nlight else np.zeros((leaf.frames, 1, 3), np.float32)
            static = (_raster_setup.frame_coordinates(model)[camera], rays[camera].transpose(1, 0, 2)[:, None],
                      rays[camera, :, :, :2].transpose(0, 2, 1), np.ones(128, np.float32))
            expected = (data.geom_xpos[rows], data.geom_xmat[rows], data.cam_xpos[rows, camera],
                        data.cam_xmat[rows, camera], *static, light, data.flags[rows],
                        data.overflow_count[rows, leaf.counter])
            ports = zip(args, expected, leaf.shapes, leaf.dtypes, strict=True)
            for port, (got, want, shape, dtype) in enumerate(ports):
                assert got.shape == shape and got.dtype == dtype
                if 4 <= port <= 7:
                    want = np.broadcast_to(want.reshape(shape[0], 1, *shape[2:]), shape)
                np.testing.assert_array_equal(got, want.reshape(shape), err_msg=f'{start}/{camera}/{port}')
    assert next(batches, None) is None
    return leaf.frames


def first_launch(model, data, stats):
    from nki.compiler import driver
    from neuron_sim.runtime import device as _device

    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, tensors):
        start = perf_counter()
        compiled = compile_neff(graph, options, tensors)
        stats['compile_s'] = perf_counter() - start
        debug, = (Path(options.artifacts_dir) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        info = json.loads(debug.read_text())
        functions = info.get('nki_functions', info)['functions']
        stats.update(neff_bytes=Path(compiled.neff_path).stat().st_size,
                     engines=Counter(engine for function in functions for engine in engines(function)))
        return compiled

    with patch.object(driver, '_compile_bir_to_neff', observe):
        view = launch(model, data)
    event, = launcher.last_run()['launches']
    allocation, = _device.last_allocations()
    stats.update(emitted=event['instructions'], sbuf_bytes_per_partition=event['sbuf_peak'],
                 allocated=allocation['sbuf_allocated'], first_launch_s=event['seconds'])
    assert stats['neff_bytes'] and stats['engines'] and 0 < stats['allocated'] <= 212984
    return view


@pytest.fixture(scope='module', params=PLANS, ids=lambda plan: Path(plan['xml']).stem)
def official(request):
    plan = request.param
    case, model, data = case_inputs(plan, 128)
    report = dict(model=plan['model'], xml=Path(plan['xml']).name, ncam=model.ncam, raster={})
    view = first_launch(model, data, report['raster'])
    actual = view.read(*BINDING.writes)
    expected = launcher.run_segment(model, data, 'raster', device='reference')
    if plan['model'] == 'humanoid':
        report['official_chip'] = grade(case, actual, expected)
    yield plan, model, data, actual, expected, report


def test_signed_level3(official):
    plan, model, data, actual, expected, report = official
    report['level3'] = raster_compare(plan['model'], model, data, actual, expected)
    report['frames_per_group'] = packing(model, data)
    if plan['model'] != 'humanoid':
        check_image(actual['raster_geomid'], actual['raster_depth'], expected.raster_geomid, expected.raster_depth)


def capture_front(model, data, **options):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup

    POSES = _raster_setup.BINDING.reads
    front = Chip(_raster_setup.build(model, **options))
    batches = []
    for batch, args in enumerate(front.kernel.batches(data)):
        env, cam = divmod(batch * 128 + np.arange(128), model.ncam)
        for name, packed in zip(POSES, args[:4], strict=True):
            index = (env, cam) if name.startswith('cam') else env
            np.testing.assert_array_equal(packed, getattr(data, name)[index].reshape(packed.shape))
        np.testing.assert_array_equal(args[4][:, 0], _raster_setup.frame_coordinates(model)[cam])
        batches.append(front(*args))
    assert len(batches) == model.ncam
    result = tuple(np.concatenate(field).reshape(data.nenv, model.ncam, *field[0].shape[2:])
                   for field in zip(*batches, strict=True))
    check_outputs(model, data, result)
    ids, _, overflow, lengths = result
    assert 0 < front.kernel.sbuf_allocated <= 212984 and lengths.sum() > 0
    stats = dict(front.stats, allocated=front.kernel.sbuf_allocated, launches=len(batches),
                 batch_size=front.kernel.batch_size, spans=front.kernel.spans,
                 buckets=lengths.size, slots=int(lengths.sum()), overflow=int(overflow.sum()),
                 primitives=int(np.unique(ids[ids >= 0]).size))
    return result, stats


def test_front(official):
    _, model, data, _, _, report = official
    _, report['front'] = capture_front(model, data, max_batch=192)


def change_frame(model, data, view, before, increment, name):
    from neuron_sim.runtime import device as _device

    rows = np.array([0, data.nenv - 1])
    fields = {key: getattr(data, key)[rows] for key in BINDING.reads}
    for key in ('flags', 'overflow_count'):
        fields[key] = before[key][rows]
    for key in ('cam_xpos', 'cam_xmat'):
        fields[key][0] = np.roll(fields[key][0], 1, axis=0)
    fields['cam_xpos'][1] += fields['cam_xmat'][1, :, :, 0] * .75
    fields['geom_xpos'][0, 1:] += fields['cam_xmat'][0, 0, :, 0] * .35
    changed = loader.make_data(model, len(rows), np.float32).replace(**fields)
    for key in ('geom_xpos', 'cam_xpos', 'cam_xmat'):
        _device.write(view._data, key, rows, fields[key], view._recorder)
    after = launch(model, view._data).read(*BINDING.writes)
    for key in after:
        target = before[key][1:-1]
        if key == 'overflow_count':
            target = target + increment[1:-1]
        np.testing.assert_array_equal(after[key][1:-1], target)
    expected = launcher.run_segment(model, changed, 'raster', device='reference')
    current = {key: value[rows] for key, value in after.items()}
    stats = raster_compare(name, model, changed, current, expected)
    ids = current['raster_geomid']
    differences = np.count_nonzero(ids != before['raster_geomid'][rows], axis=(1, 2, 3))
    assert np.all(differences > 0)
    faults = {'stale': before['raster_geomid'][rows], 'environment': ids[::-1]}
    if model.ncam > 1:
        for key in ('cam_xpos', 'cam_xmat'):
            _device.write(view._data, key, rows, np.roll(fields[key], 1, axis=1), view._recorder)
        wrong_view = launch(model, view._data)
        faults['camera'] = wrong_view.read('raster_geomid')['raster_geomid'][rows]
    for wrong in faults.values():
        with pytest.raises(AssertionError, match='raster_geomid'):
            raster_compare(name, model, changed, dict(current, raster_geomid=wrong), expected)
    return dict(rows=rows.tolist(), changed_ids=differences.tolist(), rejected=list(faults),
                exceptions=stats['exceptions'])


@pytest.mark.parametrize('size', [128, 1024])
def test_resident(official, size):
    plan, model, data, actual, _, report = official
    if size != data.nenv:
        _, data = raster_inputs(plan, size, model)
    view = launch(model, data)
    before = view.read(*BINDING.writes)
    for key in before:
        np.testing.assert_array_equal(before[key][:128], actual[key])
    times = []
    for _ in range(3):
        view = launch(model, view._data)
        record = launcher.last_run()
        assert record['uploads'] == 0 and record['bytes_in'] == 0
        times.append([event['seconds'] for event in record['launches']])
    replay = view.read(*BINDING.writes)
    increment = before['overflow_count'] - data.overflow_count
    for field, value in replay.items():
        target = before[field] + len(times) * increment if field == 'overflow_count' else before[field]
        np.testing.assert_array_equal(value, target)
    report.setdefault('resident', {})[size] = dict(launches_per_step=size // 128, launch_s=times,
                                                   median_step_s=float(np.median(np.sum(times, axis=1))))
    report['resident'][size]['update'] = change_frame(model, data, view, replay, increment, plan['model'])
