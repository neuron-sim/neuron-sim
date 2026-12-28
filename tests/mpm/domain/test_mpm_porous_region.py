"""Exercise the same runtime frames on NKI and a reused, scheduled trn2 graph.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_porous_region.reference import mpm_porous_region
from neuron_sim.mpm.domain.mpm_porous_region.reference import mpm_porous_region as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    return dict(
        position=batch([[0, 0, 0], [0, .5, 0], [.625, 0, 0], [0, 0, 0]]),
        mass=batch([2, 1, 1, 0]), momentum=batch([[6, -4, 2], [1, 2, -3], [0, 1, 0], [7, 8, 9]]),
        center=batch([[-1, 0, 1]]), region_velocity=batch([[1, 0, -1]]),
        half_extent=batch([[.25, .75, .375]]), rotation=batch([np.eye(3)]),
        enabled=batch([True], bool), drag=batch([[2, 6, 0]]), time=1, dt=.5,
        node_index=batch([[0, 1, 1], [2, 3, -1], [-1, -1, -1]], int),
        weight=batch([[.5, .125, .125], [.5, .5, 0], [1, 1, 1]]),
        particle_valid=batch([True, True, False], bool), neighbor_valid=np.ones((count, 3, 3), bool),
    )


def principal_solution():
    return (
        [[4, -1, 2], [1, .5, -3], [0, 1, 0], [7, 8, 9]],
        [[2, -.5, 1], [1, .5, -3], [0, 1, 0], [0, 0, 0]],
        [[-2, 3, 0], [0, -1.5, 0], [0, 0, 0], [0, 0, 0]],
        [[2, -1.5, 0]], [8.625], [[1.25, -.125, -.25], [0, .5, 0], [0, 0, 0]],
    )


def test_principal_axes(dtype):
    data = scene(dtype)
    original = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    for result, values in zip(mpm_porous_region(**data), principal_solution(), strict=True):
        np.testing.assert_array_equal(result, np.array([values], dtype=dtype), strict=True)
    for key, value in original.items():
        np.testing.assert_array_equal(data[key], value)


def test_global_rotation(dtype):
    count = 129
    data = scene(dtype, count)
    random = np.random.default_rng(47)
    frame, _ = np.linalg.qr(random.normal(size=(count, 3, 3)))
    frame[:, :, 2] *= np.linalg.det(frame)[:, None].round()

    def world(vectors):
        return np.asarray(vectors) @ frame.transpose(0, 2, 1)

    for name in ('position', 'momentum', 'center', 'region_velocity'):
        data[name] = world(data[name]).astype(dtype)
    data['rotation'] = frame[:, None].astype(dtype)
    momentum, velocity, impulse, reaction, energy, particle = principal_solution()
    expected = (world(momentum), world(velocity), world(impulse), world(reaction),
                np.tile(energy, (count, 1)), world(particle))
    actual = mpm_porous_region(**data)
    ratios = []
    for result, target in zip(actual, expected, strict=True):
        assert result.dtype == dtype and result.shape == target.shape
        assert np.all(np.isfinite(result))
        bound = 16 * np.finfo(dtype).eps * (1 + abs(target))
        ratios.append(np.max(abs(result.astype(float) - target) / bound))
    residual = actual[2].sum(axis=1, dtype=float) + actual[3][:, 0]
    scale = abs(expected[2]).sum(axis=1) + abs(expected[3][:, 0])
    ratios.append(np.max(abs(residual) / (16 * np.finfo(dtype).eps * (1 + scale))))
    assert max(ratios) <= 1
    np.testing.assert_array_equal(actual[0][:, 2:], data['momentum'][:, 2:])


@pytest.mark.parametrize('mode', ['disabled', 'zero_drag', 'zero_step', 'outside', 'comoving', 'empty_regions'])
def test_no_response(dtype, mode):
    data = scene(dtype)
    data['momentum'][0, 2, 0] = -0.
    data['position'][0, 3] = np.nan
    fields = ('center', 'region_velocity', 'rotation', 'drag', 'half_extent')
    if mode == 'disabled':
        data['enabled'][:] = False
        for name in fields:
            data[name][:] = np.nan
    elif mode == 'zero_drag':
        data['drag'][:] = 0
    elif mode == 'zero_step':
        data['dt'] = 0
    elif mode == 'outside':
        data['time'] = 0
    elif mode == 'comoving':
        data['momentum'][0, :2] = [[2, 0, -2], [1, 0, -1]]
    else:
        for name in (*fields, 'enabled'):
            data[name] = data[name][:, :0]
    data['neighbor_valid'][0, 0] = False
    data['node_index'][0, 0] = 999
    data['weight'][0, 0] = np.nan
    updated, velocity, impulse, reaction, energy, particle = mpm_porous_region(**data)
    assert updated.tobytes() == data['momentum'].tobytes()
    np.testing.assert_array_equal(velocity[0, :3], data['momentum'][0, :3] / [[2], [1], [1]])
    np.testing.assert_array_equal(velocity[0, 3], 0)
    for result in (impulse, reaction, energy):
        np.testing.assert_array_equal(result, 0)
    np.testing.assert_array_equal(particle, [[[0, 0, 0], [0, .5, 0], [0, 0, 0]]])


@pytest.mark.parametrize('reverse', [False, True])
def test_overlap_order(dtype, reverse):
    data = scene(dtype)
    for key in ('center', 'half_extent', 'rotation', 'region_velocity', 'drag', 'enabled'):
        data[key] = data[key].repeat(2, axis=1)
    data['half_extent'][:] = .25
    data['drag'][:] = [2, 0, 0]
    data['region_velocity'][0, int(not reverse)] = [-1, 0, 0]
    data['center'] = -data['region_velocity']
    updated, velocity, impulse, reaction, energy, particle = mpm_porous_region(**data)
    speed = 1 if reverse else .5
    np.testing.assert_array_equal(velocity[0, 0], [speed, -2, 1])
    np.testing.assert_array_equal(updated[0, 0], [2 * speed, -4, 2])
    np.testing.assert_array_equal(reaction[0, :, 0], [4, 0] if reverse else [2, 3])
    np.testing.assert_array_equal(energy[0], [12, 0] if reverse else [3, 6.75])
    np.testing.assert_array_equal(impulse.sum(axis=1), -reaction.sum(axis=1))
    np.testing.assert_array_equal(particle[0, 0], [.5 * speed + .25, -.5, -.25])


def test_medium_drives_stationary_grid(dtype):
    data = scene(dtype)
    data['momentum'][:] = 0
    data['drag'][:] = 2
    updated, velocity, impulse, reaction, energy, particle = mpm_porous_region(**data)
    np.testing.assert_array_equal(velocity[0, :2], [[.5, 0, -.5], [.5, 0, -.5]])
    np.testing.assert_array_equal(updated, impulse)
    np.testing.assert_array_equal(reaction, [[[-1.5, 0, 1.5]]])
    np.testing.assert_array_equal(energy, [[2.25]])
    np.testing.assert_array_equal(particle[0, 0], [.375, 0, -.375])
    work = -np.sum(data['region_velocity'] * reaction)
    assert work == .5 * np.sum(updated * velocity) + energy.sum()


def test_isotropic_steps(dtype):
    data = scene(dtype)
    data['drag'][:] = 2
    data['half_extent'][:] = 8
    medium = np.array([1, 0, -1])
    relative = np.array([[2, -2, 2], [0, 2, -2], [-1, 1, 1]])
    for step in range(1, 9):
        updated, velocity, impulse, reaction, energy, particle = mpm_porous_region(**data)
        expected = medium + relative / 2**step
        np.testing.assert_array_equal(velocity[0, :3], expected)
        np.testing.assert_array_equal(impulse.sum(axis=1), -reaction.sum(axis=1))
        np.testing.assert_array_equal(energy, [[.5 * (24 + 8 + 3) * 3 / 4**step]])
        np.testing.assert_array_equal(particle[0, 0], .5 * expected[0] + .25 * expected[1])
        data['momentum'] = updated
        data['time'] += data['dt']


def test_translating_weak_drag(dtype):
    data = scene(dtype, 7)
    arrival = np.arange(7)
    data['center'] *= arrival[:, None, None] * data['dt']
    data['enabled'][3] = False
    data['half_extent'][:] = .25
    data['drag'][:] = [2 / 127, 0, 0]
    for step in range(8):
        data['time'] = step * data['dt']
        updated, velocity, impulse, reaction, energy, _ = mpm_porous_region(**data)
        hit = (arrival == step) & (arrival != 3)
        passed = (arrival <= step) & (arrival != 3)
        np.testing.assert_array_equal(velocity[:, 0, 0], 3 - passed / 64)
        np.testing.assert_array_equal(impulse[:, 0, 0], hit * (-1 / 32))
        np.testing.assert_array_equal(reaction[:, 0, 0], hit / 32)
        np.testing.assert_array_equal(energy[:, 0], hit * (4 - (2 - 1 / 64)**2))
        data['momentum'] = updated


def test_closed_face_and_stiff_drag(dtype):
    data = scene(dtype)
    data['half_extent'][0, 0, 1] = .5
    data['drag'][:] = [0, np.finfo(dtype).max, 0]
    data['dt'] = 2
    with np.errstate(all='raise'):
        updated, velocity, impulse, reaction, energy, _ = mpm_porous_region(**data)
    np.testing.assert_array_equal(velocity[0, :2], [[3, 0, 1], [1, 0, -3]])
    np.testing.assert_array_equal(energy, [[6]])
    np.testing.assert_array_equal(reaction, [[[0, -2, 0]]])
    np.testing.assert_array_equal(updated - data['momentum'], impulse)


@pytest.mark.parametrize(('field', 'bad'), [
    ('mass', -1), ('mass', np.nan), ('drag', -1), ('drag', np.inf), ('half_extent', -1),
    ('center', np.nan), ('region_velocity', np.inf), ('position', np.nan), ('momentum', np.nan),
    ('rotation', -1), ('rotation', .5), ('time', np.inf), ('dt', -1), ('dt', np.nan), ('weight', np.nan),
])
def test_invalid(dtype, field, bad):
    data = scene(dtype)
    if field in ('time', 'dt'):
        data[field] = bad
    else:
        data[field].flat[0] = bad
    with pytest.raises(ValueError):
        mpm_porous_region(**data)


@pytest.mark.parametrize('index', [-1, 4])
def test_bad_node(dtype, index):
    data = scene(dtype)
    data['node_index'][0, 0, 0] = index
    with pytest.raises(IndexError):
        mpm_porous_region(**data)


BOUND = 16 * np.finfo(np.float32).eps


def _frame(case, count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    identity = np.eye(3)
    turn = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]
    data = SimpleNamespace(
        nenv=count, position=batch([[0, 0, 0], [.6, .8, 0], [.6, -.8, 0], [-.2, .1, .4], [3, 4, 1], [0, 0, 0]]),
        mass=batch([1, 2, .5, 1, 2, 0]),
        momentum=batch([[1, -1, .5], [0, 1, -2], [.5, .5, 1], [-1, 0, 1], [2, 3, 4], [8, -3, 1]]),
        center=batch([[0, 0, 0], [.1, -.1, 0]]), half_extent=batch([[1.3, .45, .7], [.85, .95, .6]]),
        rotation=batch([turn, identity]), region_velocity=batch([[.25, -.5, 0], [-.5, 0, .25]]),
        drag=batch([[4, 1, 0], [0, 3, 2]]), enabled=batch([True, False], bool), time=batch(0), dt=batch(.25),
        node_index=batch([[1, 0, 3], [2, 4, -1], [999, 0, 2]], np.int32),
        weight=batch([[.5, .25, .5], [1, -.25, 0], [1, 1, 1]]), particle_valid=batch([1, 1, 0], bool),
        neighbor_valid=batch([[1, 1, 1], [1, 1, 1], [1, 0, 0]], bool),
    )
    if case == 'axis':
        data.rotation[:] = identity
    elif case == 'boundary':
        data.rotation[:, 0] = identity
        data.position[-1, 0, 0] = data.half_extent[-1, 0, 0]
    elif case == 'fractional_mass':
        data.mass[:, :4] = [1.3, 2.7, .9, 1.8]
    elif case == 'comoving':
        data.momentum[:] = data.mass[..., None] * data.region_velocity[:, :1]
    elif case == 'zero_drag':
        data.drag.fill(0)
    elif case == 'zero_step':
        data.dt.fill(0)
    elif case == 'disabled':
        data.enabled.fill(False)
        data.rotation.fill(np.nan)
    elif case in ('overlap', 'reverse'):
        data.enabled.fill(True)
        if case == 'reverse':
            for name in ('center', 'half_extent', 'rotation', 'region_velocity', 'drag'):
                values = getattr(data, name)
                values[:] = values[:, ::-1].copy()
    elif case == 'empty':
        data.mass.fill(0)
    elif case == 'moving':
        data.time.fill(1.25)
    elif case == 'departed':
        data.time.fill(20)
    elif case == 'stencil':
        data.neighbor_valid[:, 0, 0] = False
        data.weight[:, 0, 0] = np.nan
        data.node_index[:, 0, 0] = -50
        data.node_index[:, 1, 1] = 2
    elif case == 'stationary':
        data.momentum.fill(0)
    elif case == 'subnormal':
        # subnormal node masses inside region 0 (moving, at rest, the smallest subnormal) and, in even environments,
        # exactly the smallest normal mass: empty (mpm_grid_update.static.held); the kernel's reciprocal of them
        # overflowed to inf and NaN velocities, impulses and particle velocities (2026-12-28)
        data.mass[:, [0, 2, 3]] = [1e-40, 3e-39, 2.**-149]
        data.momentum[:, [0, 2]] = [[1e-40, -1e-40, 5e-41], [0, 0, 0]]
        data.mass[::2, 1] = np.finfo(np.float32).tiny
    elif case == 'tilted':
        data.rotation[:, 0] = [[0, .8, .6], [0, .6, -.8], [-1, 0, 0]]
        data.drag[:, 0] = [1.1, 2.2, 3.3]
    elif case in ('mixed', 'tail'):
        rng = np.random.default_rng(147 + count)
        data.momentum[:] = rng.uniform(-1, 1, data.momentum.shape)
        data.enabled[::2, 1] = True
        data.rotation[1::2, 0] = identity
        data.center[:, 0, 0] = np.linspace(-.12, .12, count)
        data.drag[:] = rng.uniform(.1, 5, data.drag.shape)
        data.region_velocity[:] = rng.uniform(-.5, .5, data.region_velocity.shape)
        data.node_index[:, 0] = rng.integers(0, 6, (count, 3))
    return data


def _compiled(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    inputs, = program.batches(_frame('rotated', 1))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, initial = compiler['compile_trn2'](program.function, *inputs, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(initial))]

    def replay(*ports):
        for name, value in zip(program.reads, ports, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
                        '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def runner(request, tmp_path_factory):
    from neuron_sim.mpm.domain.mpm_porous_region import kernel as mpm_porous_region

    program = mpm_porous_region.build(nnode=6, nregion=2, nparticle=3, nneighbor=3)
    launch = program.simulate_batch if request.param == 'nki' else _compiled(program, tmp_path_factory.mktemp('porous'))

    def run(data):
        batches = [launch(*args) for args in program.batches(data)]
        assert len(batches) == (data.nenv + 127) // 128
        args = [getattr(data, name) for name in program.reads]
        args[9:11] = data.time[0], data.dt[0]
        expected = reference(*args)
        origin = data.center + data.time[:, None, None] * data.region_velocity
        offset = data.position[:, :, None] - origin[:, None]
        local = np.einsum('enri,erij->enrj', offset, data.rotation)
        extent = data.half_extent[:, None]
        near = (abs(abs(local) - extent) < BOUND * (extent + 1)).any(-1)
        candidates = data.enabled[:, None] & (data.mass > 0)[:, :, None]
        thresholds = np.count_nonzero(near & candidates)
        assert 100 * thresholds <= candidates.sum()
        actual = []
        for name, parts, target in zip(program.writes, zip(*batches, strict=True), expected, strict=True):
            value = np.concatenate(parts)[:data.nenv].reshape(target.shape)
            assert value.dtype == target.dtype == np.float32
            error = abs(value.astype(float) - target)
            ratio = error / (BOUND * (1 + abs(target.astype(float))))
            assert ratio.max() <= 1, name
            actual.append(value)
        updated, velocity, impulse, reaction, dissipation, particle = actual
        unchanged = np.all(expected[2] == 0, axis=-1)
        np.testing.assert_array_equal(updated[unchanged].view('u4'), data.momentum[unchanged].view('u4'))
        np.testing.assert_array_equal(impulse[unchanged], 0)
        np.testing.assert_array_equal(velocity[data.mass <= np.finfo(np.float32).tiny], 0)
        np.testing.assert_array_equal(particle[~data.particle_valid], 0)
        np.testing.assert_array_equal(reaction[~data.enabled], 0)
        np.testing.assert_array_equal(dissipation[~data.enabled], 0)
        if unchanged.all():
            for value, target in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(value.view('u4'), target.view('u4'))
        assert np.all(dissipation >= 0)
        balance = impulse.sum(1, dtype=float) + reaction.sum(1, dtype=float)
        scale = abs(expected[2]).sum(1, dtype=float) + abs(expected[3]).sum(1, dtype=float)
        assert np.all(abs(balance) <= BOUND * (1 + scale))
        return actual

    return run


@pytest.mark.parametrize('case', [
    'axis', 'rotated', 'tilted', 'comoving', 'zero_drag', 'zero_step', 'disabled', 'overlap', 'reverse',
    'empty', 'moving', 'departed', 'stencil', 'stationary', 'mixed', 'tail', 'boundary', 'fractional_mass',
    'subnormal',
])
def test_response(runner, case):
    count = 129 if case in ('tail', 'boundary') else (1 if case == 'axis' else 7)
    result = runner(_frame(case, count))
    if case in ('comoving', 'zero_drag', 'zero_step', 'disabled', 'empty', 'departed'):
        for value in result[2:5]:
            np.testing.assert_array_equal(value, 0)
    else:
        assert np.any(result[2]) and np.any(result[4])
    if case == 'departed':
        assert np.any(runner(_frame('rotated', count))[2])
    if case == 'reverse':
        assert not np.array_equal(result[0], runner(_frame('overlap', count))[0])
    if case == 'boundary':
        assert np.any(result[2][-1, 0])
    if case == 'subnormal':
        for value in result:
            assert np.isfinite(value).all()
        np.testing.assert_array_equal(result[2][:, [0, 2, 3]], 0)



_READS = ('position', 'mass', 'momentum', 'center', 'half_extent', 'rotation', 'region_velocity', 'drag', 'enabled',
          'time', 'dt', 'node_index', 'weight', 'particle_valid', 'neighbor_valid')


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal number is empty (``mpm_grid_update.static.held``): velocity 0,
    momentum kept, no impulse; the other nodes take their drag."""
    data = _frame('subnormal', 2)
    args = [getattr(data, name) for name in _READS]
    args[9:11] = data.time[0], data.dt[0]
    updated, velocity, impulse, *_ = reference(*args)
    empty = data.mass <= np.finfo(np.float32).tiny  # 3 subnormal and 1 massless per environment, 1 smallest normal
    assert empty.sum() == 9
    np.testing.assert_array_equal(velocity[empty], 0)
    np.testing.assert_array_equal(impulse[empty], 0)
    np.testing.assert_array_equal(updated[empty], data.momentum[empty])
    assert np.any(impulse[~empty])
