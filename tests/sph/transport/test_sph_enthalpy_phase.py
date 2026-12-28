"""Calorimetry and closed-form neighbor balances.

The kernel cases compare physical batches against the independent float32 reference step.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_enthalpy_phase.reference import sph_enthalpy_phase
from neuron_sim.sph.transport.sph_enthalpy_phase.reference import sph_enthalpy_phase as reference
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    def field(values):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    return dict(pos=field([[0, 0, 0], [0, 1, 0]]), vel=field([[1, 0, -1], [-1, 1, 2]]),
                mass=field([1, 2]), density=field([2, 2]), enthalpy=field([8, 48]),
                specific_heat=2, solidus=4, liquidus=8, latent_heat=8, conductivity=field([.75, 1.5]),
                solid_viscosity=4, liquid_viscosity=1, smoothing_length=2, dt=.25,
                valid=np.ones((count, 2), bool), pair=np.tile([[[0, 1]]], (count, 1, 1)),
                pair_valid=np.ones((count, 1), bool))


def _check(result, **expected):
    for name, target in expected.items():
        actual = result[name]
        assert actual.shape == np.shape(target)
        if actual.dtype == np.float64:
            np.testing.assert_array_equal(actual, target, err_msg=name)
        else:
            error = np.abs(actual.astype(np.float64) - target)
            ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(target) + 1))
            assert np.all(ratio <= 1), name


@pytest.mark.parametrize(('upper', 'latent', 'temperature', 'fraction'), [
    (8, 8, -2, 0), (8, 8, 4, 0), (8, 8, 5, .25), (8, 8, 8, 1), (8, 8, 10, 1),
    (4, 8, 4, .125), (4, 8, 4, .75), (4, 8, 4, 1), (8, 0, 6, .5), (4, 0, 4, 0), (4, 0, 5, 1),
])
def test_isolated_calorimetry(dtype, upper, latent, temperature, fraction):
    case = _case(dtype)
    case.update(liquidus=upper, latent_heat=latent, pair=case['pair'][:, :0], pair_valid=case['pair_valid'][:, :0])
    case['enthalpy'] = case['mass'] * (2 * temperature + latent * fraction)
    result = sph_enthalpy_phase(**case)
    assert all(value.dtype == dtype for value in result.values())
    assert result['pair_heat'].shape == (1, 0, 2)
    assert result['pair_force'].shape == (1, 0, 2, 3)
    for name, value in dict(temperature=temperature, liquid_fraction=fraction, viscosity=4 - 3 * fraction,
                            heat=0, force=0, vel=case['vel'], enthalpy=case['enthalpy']).items():
        np.testing.assert_array_equal(result[name], value)


@pytest.mark.parametrize('distance', [0, .5, 1.25, 2, 3])
def test_unequal_pair(dtype, distance):
    case = _case(dtype)
    case['pos'][0, 1, 1] = distance
    initial = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    result = sph_enthalpy_phase(**case)
    for key, value in initial.items():
        np.testing.assert_array_equal(case[key], value)
    assert all(value.dtype == dtype for value in result.values())
    received = 45 / (128 * np.pi) * max(2 - distance, 0)
    energy = np.array([[8 + received, 48 - received]])
    fraction = (energy / [1, 2] - 8) / 16
    mu = 4 * (1 - fraction) + fraction
    push = received * mu.mean() * np.array([-2, 1, 3])
    force = np.array([[push, -push]])
    _check(result, enthalpy=energy, heat=[[received, -received]], pair_heat=[[[received, -received]]],
           liquid_fraction=fraction, temperature=4 + 4 * fraction, viscosity=mu, force=force,
           pair_force=force[:, None], vel=initial['vel'] + force * np.array([[.25], [.125]]))
    for name in ('pair_heat', 'pair_force'):
        np.testing.assert_array_equal(result[name][:, :, 0], -result[name][:, :, 1])
    if distance >= 2:
        for name in ('enthalpy', 'vel'):
            assert result[name].tobytes() == initial[name].tobytes()


@pytest.mark.parametrize('direction', [-1, 1])
def test_latent_plateau(dtype, direction):
    case = _case(dtype)
    case.update(liquidus=4, enthalpy=np.array([[12, 40 if direction > 0 else 8]], dtype))
    result = sph_enthalpy_phase(**case)
    received = direction * 45 / (256 * np.pi)
    fraction = (12 + received - 8) / 8
    other = int(direction > 0)
    _check(result, heat=[[received, -received]], liquid_fraction=[[fraction, other]],
           temperature=[[4, (case['enthalpy'][0, 1].item() - received - 16 * other) / 4]],
           viscosity=[[4 * (1 - fraction) + fraction, 4 - 3 * other]])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_center(dtype, count):
    case = _case(dtype, count)
    pos = np.tile(np.array([[0, 0, 0], [-1, 0, 0], [0, 0, 1.75]], dtype), (count, 1, 1))
    valid = np.ones((count, 3), bool)
    slots = sph_cell_neighbors(pos, valid, [-2, -2, -2], 2, 2, 2)
    assert slots.pair_valid.all()
    step = np.linspace(.01, .25, count, dtype=dtype)
    mass = np.tile(np.array([2, 1, 4], dtype), (count, 1))
    vel = np.tile(np.array([[0, 0, 0], [1, 2, 0], [0, -1, 1]], dtype), (count, 1, 1))
    case.update(pos=pos, vel=vel, mass=mass, density=mass, valid=valid, dt=step, conductivity=1,
                pair=slots.pair, pair_valid=slots.pair_valid, liquidus=4, enthalpy=mass * np.array([12, 24, 4], dtype))
    result = sph_enthalpy_phase(**case)
    assert all(value.dtype == dtype for value in result.values())
    scale = 45 / (64 * np.pi)
    incoming = step.astype(np.float64) * scale * 4
    outgoing = incoming / 8
    heat = np.column_stack((incoming - outgoing, -incoming, outgoing))
    energy = case['enthalpy'].astype(np.float64) + heat
    fraction = np.zeros_like(energy)
    fraction[:, 0] = (energy[:, 0] - 16) / 16
    fraction[:, 1] = 1
    mu = 4 * (1 - fraction) + fraction
    hot = ((mu[:, 0] + 1) * scale / 2)[:, None] * [1, 2, 0]
    cold = ((mu[:, 0] + 4) * scale / 8)[:, None] * [0, -1, 1]
    force = np.stack((hot + cold, -hot, -cold), axis=1)
    _check(result, heat=heat, enthalpy=energy, liquid_fraction=fraction, viscosity=mu,
           temperature=(energy / mass - 8 * fraction) / 2, force=force,
           pair_heat=np.stack((incoming, -incoming, -outgoing, outgoing), axis=1).reshape(count, 2, 2),
           pair_force=np.stack((hot, -hot, cold, -cold), axis=1).reshape(count, 2, 2, 3),
           vel=vel + step.astype(np.float64)[:, None, None] * force / mass[..., None])


def test_mixed_slots_and_materials(dtype):
    case = _case(dtype)
    case.update(pair=[[[1, 0], [99, -9], [0, 1]]], pair_valid=[[True, False, True]],
                specific_heat=[[1, 4]], solidus=[[1, 3]], liquidus=[[3, 3]], latent_heat=[[2, 4]],
                solid_viscosity=[[8, 4]], liquid_viscosity=[[0, 2]], enthalpy=np.array([[3, 28]], dtype),
                smoothing_length=1, dt=1 / 64)
    case['pos'][0, 1, 1] = .5
    result = sph_enthalpy_phase(**case)
    amount = 45 / (256 * np.pi)
    energy = np.array([[3 + 2 * amount, 28 - 2 * amount]])
    fraction = (energy - [1, 24]) / [4, 8]
    mu = (1 - fraction) * [8, 4] + fraction * [0, 2]
    push = mu.mean() * (45 / (4 * np.pi)) * np.array([-2, 1, 3])
    velocity = case['vel'] + np.array([[push / 32, -push / 64]])
    _check(result, pair_heat=[[[-amount, amount], [0, 0], [amount, -amount]]],
           heat=[[2 * amount, -2 * amount]], enthalpy=energy, liquid_fraction=fraction,
           temperature=[[1 + 2 * fraction[0, 0], 3]], viscosity=mu, force=np.array([[2 * push, -2 * push]]),
           vel=velocity)
    for name in ('heat', 'force'):
        np.testing.assert_array_equal(result[name].sum(axis=1), 0)
    np.testing.assert_array_equal(result['pair_force'][:, 1], 0)
    np.testing.assert_array_equal(result['pair_force'][:, 0], -result['pair_force'][:, 2])
    for field, target in (('enthalpy', energy), ('vel', velocity)):
        old = case[field].astype(np.float64)
        new = result[field].astype(np.float64)
        if field == 'vel':
            old *= case['mass'][..., None]
            new *= case['mass'][..., None]
            target = velocity * case['mass'][..., None]
        if dtype == np.float64:
            np.testing.assert_array_equal(new.sum(axis=1), target.sum(axis=1))
        else:
            scale = (np.abs(old) + np.abs(target)).sum(axis=1) + 1
            ratio = np.abs((new - old).sum(axis=1)) / (16 * np.finfo(np.float32).eps * scale)
            assert np.all(ratio <= 1)


@pytest.mark.parametrize('mode', ['zero', 'insulated', 'single', 'uniform', 'padding', 'inactive'])
def test_limits(dtype, mode):
    case = _case(dtype)
    if mode == 'zero':
        case['dt'] = 0
    elif mode == 'insulated':
        case['conductivity'][0, 1] = 0
    elif mode == 'single':
        case.update(latent_heat=0, solid_viscosity=1)
    elif mode == 'uniform':
        case['vel'][:] = 0
        case['enthalpy'][:] = [12, 24]
    elif mode == 'padding':
        case.update(pair=np.array([[[-23, 999]]]), pair_valid=[[False]])
    else:
        case['valid'][0, 1] = False
        case['density'][0, 1] = 0
        case['enthalpy'][0, 1] = np.nan
        case['vel'][0, 1] = np.inf
    with np.errstate(all='raise'):
        result = sph_enthalpy_phase(**case)
    if mode == 'single':
        amount = 45 / (64 * np.pi)
        _check(result, heat=[[amount, -amount]], temperature=[[(8 + amount) / 2, (48 - amount) / 4]])
        np.testing.assert_array_equal(result['viscosity'], 1)
        return
    assert result['enthalpy'].tobytes() == case['enthalpy'].tobytes()
    np.testing.assert_array_equal(result['pair_heat'], 0)
    if mode in ('zero', 'insulated'):
        assert np.any(result['force'])
    else:
        np.testing.assert_array_equal(result['pair_force'], 0)
    if mode != 'insulated':
        assert result['vel'].tobytes() == case['vel'].tobytes()
    if mode == 'inactive':
        for name in ('temperature', 'liquid_fraction', 'viscosity'):
            assert result[name][0, 1] == 0


@pytest.mark.parametrize(('key', 'value'), [('dt', -1), ('smoothing_length', 0), ('latent_heat', -1),
                                          ('solidus', 9), ('liquid_viscosity', np.nan), ('conductivity', -1),
                                          ('pair', [[[0, 0]]]), ('pair', [[[-1, 1]]]), ('pair', [[[0, 2]]])])
def test_invalid_input(key, value):
    case = _case(np.float64)
    case[key] = value
    with pytest.raises(ValueError):
        sph_enthalpy_phase(**case)


def _kernel_case(name, nenv):
    rng = np.random.default_rng(141)

    def rows(values):
        return np.tile(np.array(values, np.float32), (nenv, 1))

    pos = rng.uniform(-.35, .35, (nenv, 4, 3)).astype(np.float32)
    vel = rng.uniform(-1, 1, pos.shape).astype(np.float32)
    pair = np.tile(np.array([[0, 1], [2, 0], [0, 3], [1, 2]], np.int32), (nenv, 1, 1))
    pair[1::2] = (pair[1::2] + 1) % 4
    flags = np.ones((nenv, 4), bool)
    flags[2::3, 1] = False
    mass = rows([1, 2, .75, 1.5])
    data = dict(pos=pos, vel=vel, mass=mass, density=rows([3, 4, 2, 5]),
                enthalpy=mass * rows([-.25, 4, 1.5, .625]), specific_heat=rows([1, 1.5, 2, .75]),
                solidus=rows([0, .25, .5, -.25]), liquidus=rows([1, .75, .5, .25]),
                latent_heat=rows([1, 2, 1, .5]), conductivity=rows([1, 2, .25, .75]),
                solid_viscosity=rows([.8, .5, .6, .4]), liquid_viscosity=rows([.1, .2, .3, .05]),
                smoothing_length=1.25, dt=rng.uniform(.01, .08, nenv).astype(np.float32),
                valid=np.ones_like(flags), pair=pair, pair_valid=flags)
    if name == 'cross':
        pos[:] = 0
        flags[:, 1:] = False
        data.update(smoothing_length=1., dt=.125, specific_heat=1., solidus=0., liquidus=0., latent_heat=1.)
    elif name == 'empty':
        data.update(pair=pair[:, :0], pair_valid=flags[:, :0])
    elif name == 'padding':
        flags[:] = False
        pair[:] = [-999, 999]
        data['enthalpy'][:, 0] = -0.
        vel[:, 2] = -0.
    elif name == 'repeat':
        pair[:, 1] = pair[:, 0]
        pair[:, 2] = pair[:, 0, ::-1]
    elif name == 'invalid':
        data['valid'][::2, 0] = False
        mass[1::2, 1] = 0
        data['density'][::3, 2] = -1
        pos[1::3, 3, 1] = np.nan
        data['enthalpy'][::2, 0] = np.nan
        data['conductivity'][::2, 0] = np.inf
    elif name == 'insulated':
        data.update(conductivity=0., latent_heat=0., solidus=.5, liquidus=.5)
        data['enthalpy'][:, 0] = .5
    elif name == 'support':
        pos[:, 3] = 4
        pos[:, 2] = pos[:, 0]
        data['dt'][::2] = 0
    elif name == 'subnormal':
        # particles 2 and 3 of normal mass (2**-40 kg) and specific heat (2**-90 J/kg/K): heat capacities of 2**-130
        # J/K, below the smallest normal float32, liquid; particle 3 has no latent heat (a subnormal phase span)
        mass[:, 2:] = 2.**-40
        data['specific_heat'][:, 2:] = 2.**-90
        data['latent_heat'][:, 3] = 0
        data['enthalpy'][:, 2:] = mass[:, 2:] * 4
    elif name == 'tail':
        pair[-1] = [[3, 2], [0, 1], [3, 1], [1, 2]]
        data['specific_heat'][-1] *= 2
        data['solid_viscosity'][-1] *= 3
    return data


def _compare(actual, expected, data, frame):
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        scale = np.abs(target.astype(np.float64)) + 1
        if name in ('heat', 'force'):
            scale.fill(1.)
            env, slot = np.nonzero(data['pair_valid'])
            terms = expected['pair_' + name][env, slot]
            np.add.at(scale, (env[:, None], data['pair'][env, slot]), np.abs(terms))
            scale *= frame
        ratio = np.zeros_like(scale)
        error = np.abs(value[finite].astype(np.float64) - target[finite])
        ratio[finite] = error / (16 * np.finfo(np.float32).eps * scale[finite])
        if ratio.size:
            worst = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[worst] <= 1, (name, worst, value[worst], target[worst])
        if name in ('enthalpy', 'vel'):
            unchanged = target.view(np.uint32) == data[name].view(np.uint32)
            np.testing.assert_array_equal(value.view(np.uint32)[unchanged], target.view(np.uint32)[unchanged])
        elif name in ('pair_heat', 'pair_force', 'heat', 'force'):
            np.testing.assert_array_equal(value[target == 0], 0.)


def _exercise(case, nenv, launch=None):
    from neuron_sim.sph.transport.sph_enthalpy_phase import kernel as device
    from tests.support import kernel_contract_checks as _testing

    data = _kernel_case(case, nenv)
    state = data.copy()
    for frame in range(1, 3 if case == 'feedback' else 2):
        expected = reference(**data)
        if launch is None:
            with _testing.simulator_only():
                actual = device.sph_enthalpy_phase(**state)
        else:
            actual = device.sph_enthalpy_phase(**state, launch=launch)
        _compare(actual, expected, data, frame)
        if case == 'cross':
            assert actual['liquid_fraction'][0, 0] == 1
        for name in ('enthalpy', 'vel'):
            data[name], state[name] = expected[name], actual[name]
        if case == 'feedback':
            data['pair'][:, 0] = [3, 2]
            data['pair_valid'][:, 1] ^= True
            data['conductivity'][:, 2] = 2.5


cases = pytest.mark.parametrize('case,nenv', [
    ('cross', 1), ('empty', 7), ('padding', 7), ('repeat', 7), ('invalid', 7),
    ('insulated', 7), ('support', 7), ('shared', 7), ('feedback', 7), ('subnormal', 7), ('tail', 129),
])


@pytest.mark.simulator
@cases
def test_nki(case, nenv):
    _exercise(case, nenv)


@pytest.mark.compiled
@cases
def test_trn2(case, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.fresh()

    def launch(kernel, *args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        path, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        stats = compiler.instruction_counts(folder)
        assert Path(path).stat().st_size > 0 and stats['COPY_PREDICATED'] > 0
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        return outputs

    _exercise(case, nenv, launch)


def test_reference_subnormal_capacity():
    """A heat capacity (m c) or a phase span at or below the smallest normal float32 has no reciprocal
    (``mpm_grid_update.static.held``, ``mpm_phase_enthalpy._phase``): the liquid particles of such capacities have
    temperature 0, and the heat they exchange stays finite. The kernel divides with emit_div, finite there, and now
    applies the same rule (test_nki case 'subnormal', 2026-12-28)."""
    result = reference(**_kernel_case('subnormal', 7))
    for value in result.values():
        assert np.isfinite(value).all()
    np.testing.assert_array_equal(result['temperature'][:, 2:], 0)
    np.testing.assert_array_equal(result['liquid_fraction'][:, 2:], 1)
