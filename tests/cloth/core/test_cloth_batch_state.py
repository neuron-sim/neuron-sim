"""Material-space reference for a strip with three independently releasable edges, then the kernel against it.

Kernel part: replay changing snapshots, then advance two independent device histories.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.cloth.core.cloth_batch_state import reference as numpy_ref
from neuron_sim.cloth.core.cloth_crease_history.reference import cloth_crease_history
from neuron_sim.cloth.seams.cloth_seam_damage.reference import advance
from tests.rigid.tendons.test_current_path import _compile

POINTS = [[0, 0, 0], [1, 0, 0], [0, 1, .25], [1, -1, .5], [2, -1, -.25], [2, -2, .5]]
FACES = np.array([[0, 1, 2], [1, 0, 3], [1, 3, 4], [4, 3, 5]])
SIDES = [[[0, 0], [1, 0]], [[1, 2], [3, 1]], [[2, 0], [0, 2]]]
COORD = [[.25, .5], [.75, .125], [.5, .75]]
REST = [.125, -.25, .375]
CREASE = dict(yield_min=[-.3, -.4, -.25], yield_max=[.4, .2, .5], stiffness=[2, 3, 4], damping=[.1, .2, .3])
SEAM = dict(stiffness=[3, 2, 1], damping=[.25, .125, .5], strength=[1., .25, .5], rate=[.3, 5., .125], dt=.125,
            rest_gap=[[.125, 0, 0], [0, .25, 0], [0, 0, .125]])
NODE = ('position', 'velocity', 'mass', 'fixed')
FACE = ('plastic_stretch', 'previous', 'direction', 'reversal', 'damage')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def binding(dtype, capacity=12):
    return cloth.bind(np.array(POINTS, dtype), np.arange(18, dtype=dtype).reshape(6, 3) / 32,
                      FACES, [1, 2, 3, 4], [1, 2, 3, 4, 5, 6], capacity,
                      fixed=[True, False, False, True, False, False], rest_angle=REST,
                      plastic_stretch=[1., 1.25], seam_sides=SIDES, coordinate=COORD)


def topology(cut):
    first, middle, last = cut
    faces = FACES.copy()
    keys = [(0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (5, 3)]
    if first:
        faces[1, :2] = [len(keys) + 1, len(keys)]
        faces[2, 0] = faces[1, 0]
        keys.extend([(0, 1), (1, 1)])
    if middle:
        faces[2, :2] = [len(keys), len(keys) + 1]
        faces[3, 1] = faces[2, 1]
        keys.extend([(1, 2), (3, 2)])
    if last:
        faces[3, :2] = [len(keys) + 1, len(keys)]
        keys.extend([(3, 3), (4, 3)])
    hinges = np.array([[0, 1, 2, 3], [3, faces[1, 0], faces[1, 1], 4], [faces[2, 1], 4, faces[2, 0], 5]])
    hinges[cut] = 0
    boundary = [[first, True, True], [first, True, middle], [middle, last, True], [last, True, True]]
    edges = np.array([[faces[0, :2], faces[1, :2]], [faces[1, [2, 0]], faces[3, 1:]],
                      [faces[2, :2], faces[0, [2, 0]]]])
    return np.array(keys), faces, hinges, np.array(boundary), edges


def reference(dtype, number, cut):
    keys, faces, hinges, boundary, edges = topology(cut)
    material, anchor = keys.T
    offset = (number + 1) / 1024
    position = np.array(POINTS, dtype)[material] + anchor[:, None] * np.array([.125, .0625, -.125]) + offset
    velocity = np.arange(3 * len(keys)).reshape(-1, 3) / 64 - offset
    modes = np.arange(12).reshape(4, 3) / 32 + offset
    fields = dict(position=position, velocity=velocity, mass=material + anchor / 8 + offset,
                  fixed=material % 3 == 0, plastic_stretch=modes[:, :2] + 1, previous=modes,
                  direction=np.sign(modes - .2), reversal=-modes, damage=modes / 2,
                  rest_angle=np.where(cut, 0, np.array(REST) + offset),
                  seam_damage=[.375, .75, .125 + offset])
    return dict(node_id=keys, faces=faces, hinges=hinges, boundary=boundary, seam_edges=edges, active=~cut,
                seam_active=np.array([False, True, True]),
                **{name: np.asarray(value, bool if name == 'fixed' else dtype) for name, value in fields.items()})


def shuffled(model, numbers, masks, seed):
    rng = np.random.default_rng(seed)
    data = cloth.create(model, numbers)
    for row, number in enumerate(numbers):
        ref = reference(data.position.dtype, number, masks[row])
        count = len(ref['node_id'])
        data.count[row] = count
        node = rng.permutation(count)
        face, hinge, seam = rng.permutation(4), rng.permutation(3), rng.permutation(3)
        for name in (*NODE, 'node_id'):
            getattr(data, name)[row, node] = ref[name]
        data.face_id[row], data.hinge_id[row], data.seam_id[row] = face, hinge, seam
        data.faces[row] = node[ref['faces'][face]]
        for name in (*FACE, 'boundary'):
            getattr(data, name)[row] = ref[name][face]
        data.active[row] = ref['active'][hinge]
        data.rest_angle[row] = ref['rest_angle'][hinge]
        data.hinges[row] = np.where(data.active[row, :, None], node[ref['hinges'][hinge]], 0)
        data.seam_edges[row] = node[ref['seam_edges'][seam]]
        data.seam_active[row] = ref['seam_active'][seam]
        data.seam_damage[row] = ref['seam_damage'][seam]
    return data


def check_row(data, row, ref):
    count = len(ref['node_id'])
    assert data.count[row] == count
    keys = list(map(tuple, data.node_id[row, :count]))
    node = np.array([keys.index(tuple(key)) for key in ref['node_id']])
    face, hinge, seam = (np.argsort(ids[row]) for ids in (data.face_id, data.hinge_id, data.seam_id))
    for name in NODE:
        assert_array_equal(getattr(data, name)[row, node], ref[name], strict=True)
        assert not getattr(data, name)[row, count:].any()
    assert_array_equal(data.node_id[row, count:], -1)
    for name in (*FACE, 'boundary'):
        assert_array_equal(getattr(data, name)[row, face], ref[name], strict=True)
    assert_array_equal(data.faces[row, face], node[ref['faces']])
    assert_array_equal(data.hinges[row, hinge], np.where(ref['active'][:, None], node[ref['hinges']], 0))
    assert_array_equal(data.seam_edges[row, seam], node[ref['seam_edges']])
    for name in ('active', 'rest_angle'):
        assert_array_equal(getattr(data, name)[row, hinge], ref[name], strict=True)
    for name in ('seam_active', 'seam_damage'):
        assert_array_equal(getattr(data, name)[row, seam], ref[name], strict=True)
    return node, hinge, seam


def masks(numbers):
    return (np.asarray(numbers)[:, None] & [1, 2, 4]) != 0


@pytest.mark.parametrize('size', [1, 7, 129])
def test_restore_and_two_loads(dtype, size):
    model = binding(dtype)
    numbers = np.arange(1, size + 1)
    source = shuffled(model, numbers[::-1], masks(numbers[::-1]), 44)
    target = shuffled(model, numbers, ~masks(numbers), 45)
    batch = cloth.restore(model, target, numbers[::-1], source)
    for ids in ('env_id', 'face_id', 'hinge_id', 'seam_id'):
        assert_array_equal(getattr(batch, ids), getattr(target, ids))
    refs = [reference(dtype, number, cut) for number, cut in zip(numbers, masks(numbers), strict=True)]
    worst = 0.
    for step in range(2):
        updated, bends, pairs = cloth.loads(model, batch, crease=CREASE, seam=SEAM)
        for row, ref in enumerate(refs):
            node, hinge, seam = check_row(batch, row, ref)
            vectors = ref['position'][None], ref['velocity'][None]
            bend = cloth_crease_history(*vectors, ref['hinges'], ref['rest_angle'], fixed=ref['fixed'],
                                        active=ref['active'], **CREASE)
            pair = advance(*vectors, ref['seam_edges'], COORD, damage=ref['seam_damage'],
                           active=ref['seam_active'], **SEAM)
            scale = np.zeros(ref['position'].shape, np.float64)
            np.add.at(scale, ref['hinges'], abs(bend.force[0]))
            for actual, expected, order in ((bends, bend, hinge), (pairs, pair, seam)):
                for name in expected._fields:
                    slots = node if name in ('node_force', 'reaction') else order
                    got, want = getattr(actual, name)[row, slots], getattr(expected, name)[0]
                    if expected is bend and slots is node:
                        assert got.dtype == dtype
                        ratio = abs(got.astype(float) - want) / (16 * np.finfo(dtype).eps * (1 + scale))
                        assert np.all(ratio <= 1)
                        worst = max(worst, ratio.max())
                        assert_array_equal(got[scale == 0], 0)
                        if name == 'reaction':
                            assert_array_equal(got, np.where(ref['fixed'][:, None], -bends.node_force[row, node], 0))
                    else:
                        assert_array_equal(got, want, strict=True)
            ref['rest_angle'] = bend.rest_angle[0]
            ref['seam_damage'] = pair.damage[0]
            ref['seam_active'] &= ~pair.failed[0]
            check_row(updated, row, ref)
            assert_array_equal(ref['seam_active'], [False, False, True])
            if not step:
                ref['position'][2, 2] += .25
                updated.position[row, node[2], 2] += .25
        batch = updated


@pytest.mark.parametrize('size', [1, 7, 129])
def test_local_reset_and_snapshot(dtype, size):
    model = binding(dtype)
    numbers = np.arange(size)
    data = shuffled(model, numbers, masks(numbers + 1), 46)
    before = [field.tobytes() for field in data]
    same = cloth.restore(model, data, numbers, data)
    reset = cloth.restore(model, data, numbers[::2])
    for original, restored, cleared in zip(data, same, reset, strict=True):
        assert original.tobytes() == restored.tobytes()
        assert not np.shares_memory(original, restored)
        assert original[1::2].tobytes() == cleared[1::2].tobytes()
    keys, faces, hinges, boundary, edges = topology(np.zeros(3, bool))
    ref = dict(node_id=keys, faces=faces, hinges=hinges, boundary=boundary, seam_edges=edges,
               position=np.array(POINTS, dtype), velocity=np.arange(18, dtype=dtype).reshape(6, 3) / 32,
               mass=np.arange(1, 7, dtype=dtype), fixed=np.array([True, False, False, True, False, False]),
               plastic_stretch=np.tile(np.array([1, 1.25], dtype), (4, 1)), rest_angle=np.array(REST, dtype),
               active=np.ones(3, bool), seam_active=np.ones(3, bool), seam_damage=np.zeros(3, dtype),
               **{name: np.zeros((4, 3), dtype) for name in FACE[1:]})
    for row in numbers[::2]:
        check_row(reset, row, ref)
    reset.position.fill(-1)
    assert before == [field.tobytes() for field in data]
    assert all(not value.flags.writeable for value in (*model.initial, model.coordinate, model.seam_sides))


def test_overlap_reused_split_slot(dtype):
    model = binding(dtype)
    numbers = [1, 2, 4, 7]
    data = shuffled(model, numbers, masks(numbers), 47)
    result = cloth.restore(model, data, [2, 4, 1, 7], data, [1, 2, 4, 1])
    for row, number in enumerate([4, 1, 2, 1]):
        check_row(result, row, reference(dtype, number, masks([number])[0]))
    result.mass[1] = 0
    assert result.mass[3].any()


@pytest.mark.parametrize('field', ['faces', 'hinges', 'seam_edges', 'boundary', 'node_id', 'face_id', 'hinge_id',
                                   'seam_id', 'count', 'env_id'])
def test_bad_last_reference_is_atomic(dtype, field):
    model = binding(dtype)
    source = shuffled(model, [1, 2], masks([1, 2]), 48)
    target = cloth.create(model, [1, 2])
    value = getattr(source, field)
    if field in ('env_id', 'count'):
        value[1] = 1
    elif field == 'boundary':
        value[1, 0, 0] ^= True
    elif field.endswith('_id'):
        value[1, 0] = value[1, 1]
    else:
        value[1].flat[0] = (value[1].flat[0] + 1) % source.count[1]
    before = [array.tobytes() for array in (*source, *target)]
    with pytest.raises(ValueError):
        cloth.restore(model, target, [1, 2], source)
    assert before == [array.tobytes() for array in (*source, *target)]


def test_capacity_and_empty_stitches(dtype):
    model = binding(dtype, 7)
    with pytest.raises(ValueError, match='capacity'):
        cloth.create(model, [1], [True, False, False])
    points = np.array(POINTS[:3], dtype)
    model = cloth.bind(points, np.zeros_like(points), FACES[:1], 1, 1, 3)
    data = cloth.create(model, [5])
    result, bend, pair = cloth.loads(model, data, crease=dict(yield_min=-1, yield_max=1),
                                     seam=dict(stiffness=1, damping=0, strength=1, rate=1, dt=1))
    assert result.active.shape == result.seam_active.shape == (1, 0)
    assert_array_equal(bend.node_force, 0)
    assert_array_equal(pair.node_force, 0)


def test_new_material_in_same_slot_and_partial_restore(dtype):
    model = binding(dtype, 8)
    target = cloth.create(model, [37, 12, 86], [False, True, False])
    source = cloth.create(model, [91], [True, False, False], [True, False, True])
    assert_array_equal(target.node_id[1, 6:], [[1, 2], [3, 2]])
    target.position[:, 6:] = -20
    target.seam_damage[:] = .25
    source.position[0, 6:] = [[3, 2, 1], [5, 6, 7]]
    source.seam_damage[0] = [.5, .625, 1]
    result = cloth.restore(model, target, [12], source, [91])
    for original, restored in zip(target, result, strict=True):
        assert original[::2].tobytes() == restored[::2].tobytes()
    assert_array_equal(result.node_id[1, 6:], [[0, 1], [1, 1]])
    assert_array_equal(result.position[1, 6:], [[3, 2, 1], [5, 6, 7]])
    assert_array_equal(result.faces[1], [[0, 1, 2], [7, 6, 3], [7, 3, 4], [4, 3, 5]])
    assert_array_equal(result.hinges[1], [[0, 0, 0, 0], [3, 7, 6, 4], [3, 4, 7, 5]])
    assert_array_equal(result.seam_edges[1, 0], [[0, 1], [7, 6]])
    assert_array_equal(result.seam_active[1], [False, True, False])
    assert_array_equal(result.seam_damage[1], [.5, .625, 1])
    source.position.fill(0)
    assert_array_equal(result.position[1, 7], [5, 6, 7])


def test_closed_fans_do_not_rejoin_released_edge(dtype):
    points = np.array(POINTS[:4], dtype)
    faces = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]])
    model = cloth.bind(points, points, faces, 1, 1, 4, rest_angle=.25)
    target = cloth.create(model, [10])
    source = cloth.create(model, [10], [True, False, False, False, False, False])
    result = cloth.restore(model, target, [10], source)
    assert_array_equal(result.count, [4])
    assert_array_equal(result.faces[0], faces)
    assert_array_equal(result.boundary[0], [[True, False, False], [True, False, False],
                                            [False, False, False], [False, False, False]])
    assert_array_equal(result.active[0], [False, True, True, True, True, True])
    assert_array_equal(result.hinges[0, 0], 0)
    assert_array_equal(result.rest_angle[0], [0, .25, .25, .25, .25, .25])


def test_bad_environment_map(dtype):
    model = binding(dtype)
    batch = cloth.create(model, [15, 22])
    for dst, src in (([15, 15], [15, 22]), ([15], [22, 15]), ([22], [2]), ([True, 22], [15, 22])):
        with pytest.raises(ValueError):
            cloth.restore(model, batch, dst, batch, src)
    for original, same in zip(batch, cloth.restore(model, batch, []), strict=True):
        assert original.tobytes() == same.tobytes()


LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    builds = {}

    def execute(program, *args):
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with simulator_only():
                outputs = program.simulate_batch(*args)
        else:
            first = None
            if id(program) not in builds:
                folder = tmp_path_factory.mktemp(program.segment)
                first, replay = _compile(program, args, folder)
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                paths = [folder / 'sg00' / f'value_output_{index}-birsim.npy'
                         for index in range(1, len(program.writes))]
                builds[id(program)] = program, replay, paths
            built, replay, paths = builds[id(program)]
            assert built is program
            for path in paths:
                path.unlink()
            outputs = (replay(args), *(np.load(path) for path in paths))
            if first is not None:
                for initial, repeated in zip(first, outputs, strict=True):
                    assert_array_equal(repeated, initial, strict=True)
        for name, value in zip(program.writes, outputs, strict=True):
            if name in ('accepted', 'active', 'seam_active', 'fixed', 'boundary', 'hinge_valid', 'seam_failed'):
                assert value.dtype == np.int32 and np.isin(value, (0, 1)).all()
        return outputs

    return execute


@pytest.fixture(scope='module')
def strip():
    from neuron_sim.cloth.core.cloth_batch_state import kernel

    model = binding(np.float32)
    return model, kernel.build(model), kernel.build_loads(model)


def _exact(got, want):
    assert got._fields == want._fields
    for name, value, expected in zip(got._fields, got, want, strict=True):
        assert_array_equal(value, expected, strict=True, err_msg=name)


def _compare(got, want):
    worst = (0., '', 0, 0.)
    for name, value, expected in zip(got._fields, got, want, strict=True):
        if expected.dtype != np.float32:
            assert_array_equal(value, expected, strict=True, err_msg=name)
            continue
        assert value.dtype == np.float32 and value.shape == expected.shape
        error = abs(value.astype(float) - expected)
        ratio = error / (LIMIT * (1 + abs(expected.astype(float))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, value[index], expected[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0]), float(error.max())))


def _frames(model, program, launch, got, want):
    from neuron_sim.cloth.core.cloth_batch_state import kernel

    for frame in range(2):
        if frame:
            for batch in (got, want):
                batch.position[:, :, 2] += batch.velocity[:, :, 1] * np.float32(.125)
                batch.velocity[:] *= np.float32(-.75)
        old = got
        got, bend, pair = kernel.loads(model, got, crease=CREASE, seam=SEAM, program=program, launch=launch)
        want, expected_bend, expected_pair = numpy_ref.loads(model, want, crease=CREASE, seam=SEAM)
        _compare(got, want)
        _compare(bend, expected_bend)
        _compare(pair, expected_pair)
        assert_array_equal(bend.reaction, np.where(old.fixed[..., None], -bend.node_force, 0))
        assert_array_equal(bend.force[~bend.valid], 0)
        assert_array_equal(bend.rest_angle[~bend.valid], old.rest_angle[~bend.valid])
        assert_array_equal(pair.trial_force[~old.seam_active], 0)
        assert_array_equal(pair.point_force[pair.failed], 0)
        assert_array_equal(pair.damage[~old.seam_active], old.seam_damage[~old.seam_active])
        assert_array_equal(got.seam_active, old.seam_active & ~pair.failed)
        if not frame:
            assert (old.seam_active & pair.failed).any()


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['intact', 'split', 'rejoin', 'permuted', 'overlap', 'reset', 'slots',
                                  'broken', 'tail'])
def test_restore_and_loads(strip, launch, case):
    from neuron_sim.cloth.core.cloth_batch_state import kernel

    model, program, loads = strip
    size = {'intact': 1, 'tail': 129}.get(case, 7)
    ids = np.arange(size)
    cuts = masks(ids + 1)
    old = masks(ids + 3)
    if case in ('intact', 'rejoin'):
        cuts.fill(False)
    if case in ('intact', 'split'):
        old.fill(False)
    if case in ('split', 'rejoin'):
        (cuts if case == 'split' else old).fill(True)
    target = shuffled(model, ids, old, 122)
    source = shuffled(model, ids[::-1], cuts[::-1], 341)
    dst, src = ids, None
    if case == 'overlap':
        source, src = target, [4, 2, 1, 4, 6, 0, 0]
    if case == 'reset':
        source, dst = None, ids[::2]
    if case == 'slots':
        dst, src = ids[1::2], [0, 4, 0]
        for row, count in enumerate(source.count):
            source.position[row, count:] = np.nan
            source.node_id[row, count:] = 42
        target.mass[:] += .25
    if case == 'broken':
        source.seam_active[::2] = False
        source.seam_damage[::2] = [1, .25, .75]
    if case == 'tail':
        source.velocity[0] *= -2
        source.seam_damage[0] = [.875, .625, .25]
        dst = np.r_[ids[::3], 128]
    inputs = (*target, *(source or ()))
    before = [value.tobytes() for value in inputs]
    want = numpy_ref.restore(model, target, dst, source, src)
    got, accepted = kernel.restore(model, target, dst, source, src, program=program, launch=launch)
    assert_array_equal(accepted, np.isin(ids, dst), strict=True)
    _exact(got, want)
    for value, original in zip(got, target, strict=True):
        assert not np.shares_memory(value, original)
        assert value[~accepted].tobytes() == original[~accepted].tobytes()
    assert before == [value.tobytes() for value in inputs]
    if case == 'tail':
        source.mass[0] += 1
        source.seam_damage[0] = [.5, .25, .375]
        changed, mask = kernel.restore(model, target, dst, source, src, program=program, launch=launch)
        assert_array_equal(mask, accepted)
        _exact(changed, numpy_ref.restore(model, target, dst, source, src))
        for value, previous in zip(changed, got, strict=True):
            assert value[:128].tobytes() == previous[:128].tobytes()
        assert not np.array_equal(changed.seam_damage[-1], got.seam_damage[-1])
    _frames(model, loads, launch, got, want)


@pytest.mark.simulator
@pytest.mark.parametrize('layout', [(2, 3), (3, 5)])
@pytest.mark.parametrize('case', ['split', 'rejoin', 'overlap', 'reset', 'bad'])
def test_restore_blocks(launch, layout, case):
    """The restore two or three rows at a time, with the tables of more than three or five rows left in HBM (read
    a block at a time): the same bits as the reference, a rejected row unchanged."""
    from unittest.mock import patch

    from neuron_sim.cloth.core.cloth_batch_state import kernel

    model = binding(np.float32)
    with patch.object(kernel, '_CHUNKS', (layout,)):
        program = kernel.build(model)
    assert program.cloth_layout == layout
    _blocks_case(model, program, launch, case)


@pytest.mark.simulator
@pytest.mark.parametrize('layout', [(2, 3), (3, 5)])
@pytest.mark.parametrize('case', ['split', 'rejoin', 'overlap', 'reset', 'bad'])
def test_restore_leaves(launch, layout, case):
    """The restore split into leaf kernels (``kernel._leaves``, the program ``build`` gives when one restore
    kernel does not fit a partition), two or three rows at a time with the tables of more than three or five rows
    in HBM: the same bits as the reference, a rejected row unchanged."""
    from neuron_sim.cloth.core.cloth_batch_state import kernel

    model = binding(np.float32)
    program = kernel._leaves(model, layouts=(layout,))
    assert {leaf.cloth_layout for leaf in program.leaves} == {layout}
    assert len(program.leaves) > 1
    _blocks_case(model, program, launch, case)


@pytest.mark.simulator
def test_restore_leaves_of_closed_and_empty_fans(launch):
    """The leaf restore (``kernel._leaves``) of the closed fan and the empty mesh of ``test_closed_fan`` and
    ``test_empty_connections``, and of the mixed transaction of ``test_mixed_transaction``: the reference's bits."""
    from neuron_sim.cloth.core.cloth_batch_state import kernel

    points = np.array(POINTS[:4], np.float32)
    model = numpy_ref.bind(points, points, [[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]], 1, 1, 6, rest_angle=.25)
    target = numpy_ref.create(model, [1, 7])
    source = numpy_ref.create(model, [7, 1], [[True, False, False, False, False, False],
                                              [True, True, True, False, False, False]])
    got, accepted = kernel.restore(model, target, [7, 1], source, launch=launch,
                                   program=kernel._leaves(model, layouts=((2, 3),)))
    assert accepted.all()
    _exact(got, numpy_ref.restore(model, target, [7, 1], source))

    model = numpy_ref.bind(points, -points, [[0, 1, 2]], 1, 1, 6)
    target = numpy_ref.create(model, [17, 5])
    target.mass[:] += 1
    target.node_id[:, 4:] = 37
    target.position[:, 4:] = -8
    got, accepted = kernel.restore(model, target, [5], launch=launch, program=kernel._leaves(model))
    assert_array_equal(accepted, [False, True])
    _exact(got, numpy_ref.restore(model, target, [5]))

    model = binding(np.float32)
    ids = np.arange(13)
    target = shuffled(model, ids, masks(ids + 1), 222)
    source = shuffled(model, ids, masks(ids + 2), 223)
    for row, name in enumerate(('face_id', 'hinge_id', 'seam_id', 'node_id'), 1):
        getattr(source, name)[row, 0] = getattr(source, name)[row, 1]
    for row, name in enumerate(('faces', 'hinges', 'seam_edges'), 5):
        getattr(source, name)[row].flat[0] += 1
    source.boundary[8, 0, 1] ^= True
    source.count[9] -= 1
    source.node_id[11, 0, 1] += 1
    want = numpy_ref.restore(model, target, [0, 10, 12], source)
    got, accepted = kernel.restore(model, target, ids, source, launch=launch,
                                   program=kernel._leaves(model, layouts=((3, 5),)))
    assert_array_equal(accepted, np.isin(ids, [0, 10, 12]))
    _exact(got, want)


def _blocks_case(model, program, launch, case):
    from neuron_sim.cloth.core.cloth_batch_state import kernel

    ids = np.arange(7)
    old, cuts = masks(ids + 3), masks(ids + 1)
    (cuts if case == 'split' else old).fill(case in ('split', 'rejoin'))
    target = shuffled(model, ids, old, 122)
    source = shuffled(model, ids[::-1], cuts[::-1], 341)
    dst, src, rows = ids, None, ids
    if case == 'overlap':
        source, src = target, [4, 2, 1, 4, 6, 0, 0]
    if case == 'reset':
        source, dst, rows = None, ids[::2], ids[::2]
    if case == 'bad':
        source.hinges[5].flat[0] += 1
        source.node_id[3, 0, 1] += 1
        rows = np.setdiff1d(ids, [3, 1])
    got, accepted = kernel.restore(model, target, dst, source, src, program=program, launch=launch)
    assert_array_equal(accepted, np.isin(ids, rows), strict=True)
    want = numpy_ref.restore(model, target, rows, source, None if src is None else np.asarray(src)[rows])
    _exact(got, want)


@pytest.mark.simulator
@pytest.mark.parametrize('bad_target', [False, True], ids=['bad_source', 'bad_target'])
def test_mixed_transaction(strip, launch, bad_target):
    from neuron_sim.cloth.core.cloth_batch_state import kernel

    model, program, loads = strip
    ids = np.arange(13)
    target = shuffled(model, ids, masks(ids + 1), 222)
    source = shuffled(model, ids, masks(ids + 2), 223)
    bad = target if bad_target else source
    for row, name in enumerate(('face_id', 'hinge_id', 'seam_id', 'node_id'), 1):
        getattr(bad, name)[row, 0] = getattr(bad, name)[row, 1]
    for row, name in enumerate(('faces', 'hinges', 'seam_edges'), 5):
        getattr(bad, name)[row].flat[0] += 1
    bad.boundary[8, 0, 1] ^= True
    bad.count[9] -= 1
    dead = np.flatnonzero(~bad.active[10])
    bad.rest_angle[10, dead[0]] = .25
    bad.node_id[11, 0, 1] += 1
    for row in ids[1:-1]:
        with pytest.raises(ValueError):
            numpy_ref.restore(model, target, [row], source)
    want = numpy_ref.restore(model, target, [0, 12], source)
    got, accepted = kernel.restore(model, target, ids, source, program=program, launch=launch)
    assert_array_equal(accepted, np.isin(ids, [0, 12]))
    _exact(got, want)
    if not bad_target:
        _frames(model, loads, launch, got, want)


@pytest.mark.simulator
def test_closed_fan(launch):
    from neuron_sim.cloth.core.cloth_batch_state import kernel

    points = np.array(POINTS[:4], np.float32)
    faces = [[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]]
    model = numpy_ref.bind(points, points, faces, 1, 1, 6, rest_angle=.25)
    target = numpy_ref.create(model, [1, 7])
    source = numpy_ref.create(model, [7, 1], [[True, False, False, False, False, False],
                                              [True, True, True, False, False, False]])
    got, accepted = kernel.restore(model, target, [7, 1], source, launch=launch)
    assert accepted.all()
    _exact(got, numpy_ref.restore(model, target, [7, 1], source))
    assert_array_equal(got.count, [6, 4])
    assert_array_equal(got.hinges[~got.active], 0)


@pytest.mark.simulator
def test_empty_connections(launch):
    from neuron_sim.cloth.core.cloth_batch_state import kernel

    points = np.array(POINTS[:4], np.float32)
    model = numpy_ref.bind(points, -points, [[0, 1, 2]], 1, 1, 6)
    target = numpy_ref.create(model, [17, 5])
    target.mass[:] += 1
    target.node_id[:, 4:] = 37
    target.position[:, 4:] = -8
    bound = kernel.Bound(model)
    assert kernel.build(bound) is kernel.build(bound)
    got, accepted = kernel.restore(bound, target, [5], launch=launch)
    assert_array_equal(accepted, [False, True])
    _exact(got, numpy_ref.restore(model, target, [5]))
    assert_array_equal(got.node_id[1, 3], [3, -1])
    for name in ('position', 'velocity', 'mass', 'fixed'):
        assert_array_equal(getattr(got, name)[1, 4:], 0)
