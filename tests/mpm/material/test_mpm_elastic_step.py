"""Small-grid checks using physical hat functions and spatial StVK stress.

The kernel cases run the complete step, including both sides of the grid transfer.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_elastic_step.reference import ParticleState, mpm_elastic_step
from neuron_sim.mpm.material.mpm_elastic_step.reference import _stencil


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _scene(dtype, count=1, particles=1):
    shape = (count, particles)
    position = np.full((*shape, 3), 0.5, dtype=dtype)
    deformation = np.broadcast_to(np.eye(3, dtype=dtype), (*shape, 3, 3)).copy()
    state = ParticleState(position, np.zeros_like(position), deformation)
    params = dict(mass=np.ones(shape, dtype=dtype), valid=np.ones(shape, bool),
                  reference_volume=np.full(shape, 0.5, dtype=dtype), lame_lambda=0, shear_modulus=2,
                  origin=np.zeros(3, dtype=dtype), spacing=1, grid_shape=(3, 2, 2),
                  gravity=np.zeros(3, dtype=dtype), dt=0.25, external_force=np.zeros((count, 12, 3), dtype=dtype))
    return state, params


def _wall(dtype, speed, friction=0):
    return dict(point=np.zeros((1, 3), dtype=dtype), normal=np.array([[2, 0, 0]], dtype=dtype),
                wall_velocity=np.array([[speed, 0, 0]], dtype=dtype), distance=np.zeros(1, dtype=dtype),
                friction=np.array([friction], dtype=dtype), enabled=np.ones(1, bool))


def _reference(state, params):
    position, velocity, deformation = (field.astype(np.float64) for field in state)
    mass = params['mass'].astype(np.float64)
    step = params['dt']
    shape = params['grid_shape']
    spacing = np.broadcast_to(params['spacing'], (3,)).astype(np.float64)
    origin = params['origin'].astype(np.float64)
    upper = origin + spacing * (np.array(shape) - 1)
    active = params['valid'] & ((position >= origin) & (position <= upper)).all(axis=-1)
    wall = params.get('boundary')
    node_mass = np.zeros((len(mass), np.prod(shape)))
    momentum, internal, free, constrained, impulse = np.zeros((5, *node_mass.shape, 3))
    reaction = np.zeros((len(mass), int(wall is not None), 3))
    recovered = velocity.copy()
    recovered[active] = 0
    rate = np.zeros_like(deformation)
    for env in range(len(mass)):
        for node, coords in enumerate(np.ndindex(shape)):
            location = origin + spacing * coords
            support = []
            for particle in np.flatnonzero(active[env]):
                key = (env, particle)
                offset = position[key] - location
                if np.any((offset < -spacing) | (offset > spacing)):
                    continue
                if np.any(((offset == spacing) & (position[key] != upper)) |
                          ((offset == -spacing) & (position[key] == upper))):
                    continue
                hat = 1 - abs(offset) / spacing
                derivative = np.where((offset < 0) | ((offset == 0) & (location == upper)), 1, -1) / spacing
                grad = np.array([derivative[axis] * np.prod(np.delete(hat, axis)) for axis in range(3)])
                weight = np.prod(hat)
                support.append((key, weight, grad))
                amount = mass[key] * weight
                node_mass[env, node] += amount
                momentum[env, node] += amount * velocity[key]
                left = deformation[key] @ deformation[key].T
                stress = (params['shear_modulus'] * (left @ left - left)
                          + 0.5 * params['lame_lambda'] * (np.trace(left) - 3) * left)
                internal[env, node] -= params['reference_volume'][key] * (stress @ grad)
            total = node_mass[env, node]
            if not total:
                continue
            load = internal[env, node] + params['external_force'][env, node] + total * params['gravity']
            current = (momentum[env, node] + step * load) / total
            free[env, node] = current
            if wall is not None and wall['enabled'][0] and location[0] <= wall['point'][0, 0]:
                normal_change = max(0, wall['wall_velocity'][0, 0] - current[0])
                current[0] += normal_change
                tangent = np.hypot(*current[1:])
                if tangent:
                    current[1:] *= 1 - min(1, wall['friction'][0] * normal_change / tangent)
                impulse[env, node] = total * (current - free[env, node])
                reaction[env, 0] -= impulse[env, node]
            constrained[env, node] = current
            for key, weight, grad in support:
                recovered[key] += weight * current
                rate[key] += np.outer(current, grad)
    position[active] += step * recovered[active]
    updated = deformation + step * (rate @ deformation)
    first, second, third = np.moveaxis(updated, -2, 0)
    ratio = np.sum(first * (np.roll(second, -1, -1) * np.roll(third, 1, -1)
                            - np.roll(second, 1, -1) * np.roll(third, -1, -1)), axis=-1)
    return dict(position=position, velocity=recovered, deformation_gradient=updated, velocity_gradient=rate,
                volume_ratio=ratio, volume=ratio * params['reference_volume'], material_valid=active,
                flipped=ratio < 0, grid_mass=node_mass, grid_momentum=momentum, internal_force=internal,
                free_velocity=free, grid_velocity=constrained, impulse=impulse, reaction=reaction)


def reference_check(state, params):
    original = [field.copy() for field in state]
    expected = _reference(state, params)
    result = mpm_elastic_step(state, **params)
    for name, value in expected.items():
        actual = getattr(result.state if name in state._fields else result, name)
        assert actual.dtype == (np.bool_ if value.dtype == np.bool_ else state.position.dtype), name
        np.testing.assert_array_equal(actual, value, err_msg=name)
    for old, entry, output in zip(original, state, result.state, strict=True):
        np.testing.assert_array_equal(old, entry)
        assert not np.shares_memory(entry, output)
    return result


@pytest.mark.parametrize('case', ['rest', 'translation', 'gravity', 'nodal', 'zero_dt', 'anisotropic'])
def test_transfer_and_load(dtype, case):
    state, params = _scene(dtype)
    if case != 'rest':
        state.velocity[:] = [1, -2, 0.5]
    if case in ('gravity', 'zero_dt'):
        params['gravity'][:] = [2, -4, -8]
    if case in ('nodal', 'zero_dt'):
        params['external_force'][0, [1, 10]] = [1, -2, 3]
    if case == 'zero_dt':
        params['dt'] = 0
    if case == 'anisotropic':
        params['origin'][:] = [-1, 2, 3]
        params['spacing'] = [2, 0.5, 1]
        state.position[:] = [1.5, 2.25, 3.5]
        params['external_force'][0, 8] = [0, 0.5, 0]
    reference_check(state, params)


@pytest.mark.parametrize('case', ['stretch', 'compression', 'shear', 'rotation', 'flip'])
def test_elastic_response(dtype, case):
    state, params = _scene(dtype)
    gradient = state.deformation_gradient[0, 0]
    if case == 'rotation':
        gradient[:2, :2] = [[0, -1], [1, 0]]
    elif case == 'shear':
        gradient[0, 1] = 0.5
        params['lame_lambda'] = 2
    elif case == 'flip':
        gradient[0, 0] = 2
    else:
        params['dt'] = 0.125
        gradient[0, 0] = 1.5 if case == 'stretch' else 0.5
    result = reference_check(state, params)
    if case in ('stretch', 'compression'):
        assert abs(result.volume_ratio.item() - 1) < abs(gradient[0, 0] - 1)
    if case == 'flip':
        assert result.flipped.item()


@pytest.mark.parametrize('case', ['moving', 'slide', 'stick', 'depart', 'disabled'])
def test_wall_after_force(dtype, case):
    state, params = _scene(dtype)
    params['boundary'] = _wall(dtype, 1, {'slide': 0.5, 'stick': 2}.get(case, 0))
    params['boundary']['enabled'][0] = case != 'disabled'
    params['gravity'][0] = -4
    state.velocity[:] = [3 if case == 'depart' else 0, 2, 0]
    result = reference_check(state, params)
    np.testing.assert_array_equal(result.reaction.sum(axis=1), -result.impulse.sum(axis=1))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_reference_shared_nodes(dtype, count):
    state, params = _scene(dtype, count, 2)
    state.position[:, 1, 0] = 1.5
    params['mass'][:, 1] = 3
    state.velocity[:, 0, 0] = -1
    state.velocity[:, 1, 0] = 3
    state.deformation_gradient[:, :, 0, 0] = [0.5, 1.5]
    params['reference_volume'][:, 1] = 0.25
    state.velocity[-1, 1, 1] = 2
    reference_check(state, params)


@pytest.mark.parametrize('case', ['empty', 'masked', 'outside', 'upper', 'knot'])
def test_domain(dtype, case):
    state, params = _scene(dtype, particles=2)
    params['mass'][0, 1] = 0.5
    state.velocity[0, 1] = [4, -1, 0]
    state.deformation_gradient[0, 1, 0, 0] = 1.5
    if case == 'empty':
        params['valid'][:] = False
    elif case == 'masked':
        params['valid'][0, 1] = False
    else:
        state.position[0, 1, 0] = {'outside': -0.25, 'upper': 2, 'knot': 1}[case]
    reference_check(state, params)


def test_two_steps_cross_cell(dtype):
    state, params = _scene(dtype)
    params['boundary'] = _wall(dtype, 2)
    params['dt'] = 0.5
    state.velocity[..., 0] = 1
    first = reference_check(state, params)
    assert first.state.position[0, 0, 0] == 1.25
    assert first.volume_ratio.item() == 0.5
    second = reference_check(first.state, params)
    assert np.any(second.internal_force)
    assert not np.any(second.reaction)
    assert second.volume_ratio.item() > first.volume_ratio.item()


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def compiler(request, tmp_path_factory, monkeypatch):
    if request.param == 'level1':
        return None

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    def compile_batch(function, *args):
        folder = tmp_path_factory.mktemp('elastic')
        path, outputs = compile_trn2(function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        return outputs

    return compile_batch


@pytest.fixture
def launch(compiler):
    from neuron_sim.mpm.material.mpm_elastic_step import kernel as step

    if compiler is None:
        def simulate(model, data):
            from neuron_sim.runtime import conv as _conv
            from tests.support.kernel_contract_checks import simulator_only

            with simulator_only():
                result, info = _conv.run_segment(model, data, step.BINDING.segment)
            assert info['executed'] == 'simulator'
            return result

        return simulate

    def compiled(model, data):
        kernel = step.build(model)
        chunks = {name: [] for name in kernel.output_names}
        for args in kernel.batches(data):
            outputs = compiler(kernel.function, *args)
            for name, values in zip(kernel.output_names, outputs, strict=True):
                field = getattr(data, name)
                if field.dtype == bool:
                    assert values.dtype == np.int32 and np.isin(values, (0, 1)).all()
                else:
                    assert values.dtype == np.float32
                chunks[name].append(values.reshape(128 * kernel.G, *field.shape[1:]).astype(field.dtype, copy=False))
        return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})

    return compiled


def kernel_check(data, reference, before, params):
    from neuron_sim.mpm.material.mpm_elastic_step import kernel as step

    expected = dict(zip(step.STATE, reference.state, strict=True), grid_force=reference.internal_force)
    expected.update(reference._asdict())
    worst = (0., 'none', 0)
    bad = np.zeros((2, data.nenv), bool)
    for name in step.BINDING.writes:
        actual, target = getattr(data, name), expected[name]
        assert actual.dtype == target.dtype and actual.shape == target.shape, name
        if target.dtype == bool:
            np.testing.assert_array_equal(actual, target, err_msg=name)
            continue
        for kind in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(kind(actual), kind(target), err_msg=name)
        finite = np.isfinite(target)
        for mask, array in zip(bad, (actual, target), strict=True):
            mask |= ~np.isfinite(array).reshape(data.nenv, -1).all(axis=1)
        if finite.any():
            ratio = np.zeros(target.shape, np.float64)
            values = target[finite].astype(np.float64)
            ratio[finite] = np.abs(actual[finite] - values) / ((np.abs(values) + 1) * 16 * np.finfo(np.float32).eps)
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            worst = max(worst, (float(ratio[index]), name, int(index[0])))
    assert worst[0] <= 1, worst
    np.testing.assert_array_equal(*bad)
    upper = params['origin'] + (np.array(params['grid_shape'], np.float32) - 1) * np.asarray(params['spacing'], 'f')
    inactive = ~params['valid'] | ~((before.position >= params['origin']) & (before.position <= upper)).all(axis=-1)
    for name, prior in zip(step.STATE, before, strict=True):
        actual = getattr(data, name)
        np.testing.assert_array_equal(actual[inactive], prior[inactive])
    np.testing.assert_array_equal(data.velocity_gradient[inactive], 0.)
    if params['dt'] == 0:
        np.testing.assert_array_equal(data.deformation_gradient, before.deformation_gradient)
        np.testing.assert_array_equal(data.particle_position, before.position)
    empty = reference.grid_mass == 0
    for name in ('grid_mass', 'grid_momentum', 'free_velocity', 'grid_velocity', 'impulse'):
        np.testing.assert_array_equal(getattr(data, name)[empty], expected[name][empty])
    for name in ('impulse', 'reaction'):
        unchanged = (expected[name] == 0).all(axis=-1)
        np.testing.assert_array_equal(getattr(data, name)[unchanged], 0.)


def _advance(launch, state, params, steps=1):
    from neuron_sim.mpm.material.mpm_elastic_step import kernel as step

    model, data = step.bind(state, **params)
    for _ in range(steps):
        data = launch(model, data)
        reference = mpm_elastic_step(state, **params)
        kernel_check(data, reference, state, params)
        state = reference.state
    return data


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['rest', 'translation', 'gravity', 'force', 'zero_dt', 'anisotropic', 'stretch',
                                  'shear', 'compression', 'inverted', 'singular', 'flip', 'knot', 'upper', 'outside',
                                  'masked', 'empty', 'nonfinite', 'moving', 'slide', 'stick', 'depart', 'disabled'])
def test_step(launch, case):
    state, params = _scene(np.float32, 7, 2)
    state.position[:, 1] = [1.5, .25, .75]
    params['mass'][:, 1] = .5
    if case != 'rest':
        state.velocity[:, 0] = [.25, -.5, .125]
        state.velocity[:, 1, 2] = np.arange(7) / 8
    if case in ('gravity', 'force', 'zero_dt'):
        params['gravity'][:] = [1, -2, -4]
        if case != 'gravity':
            params['external_force'][:, [1, 10]] = [.5, -.125, .25]
        if case == 'zero_dt':
            params['dt'] = 0
    elif case == 'anisotropic':
        params['origin'][:] = [-1, 2, 3]
        params['spacing'] = [2, .5, 1]
        state.position[:] = [[.5, 2.25, 3.5], [1.5, 2.125, 3.75]]
        state.deformation_gradient[..., 0, 1] = .25
    elif case in ('stretch', 'compression', 'inverted', 'singular', 'flip'):
        scale = dict(stretch=1.25, compression=.5, inverted=-1, singular=0, flip=3)
        state.deformation_gradient[:, 0, 0, 0] = scale[case]
    elif case == 'shear':
        params['lame_lambda'] = np.array([2, 3], 'f')
        state.deformation_gradient[..., 0, 1] = [.25, -.125]
    elif case in ('knot', 'upper', 'outside', 'empty', 'masked', 'nonfinite'):
        state.deformation_gradient[:, 1, 0, 0] = 1.125
        if case in ('knot', 'upper', 'outside'):
            state.position[:, 1, 0] = dict(knot=1., upper=2., outside=-.25)[case]
        elif case == 'empty':
            params['valid'][:] = False
        else:
            params['valid'][::2, 1] = False
            if case == 'nonfinite':
                state.position[2, 1, 1] = np.nan
                state.velocity[4, 1, 0] = -np.inf
                state.deformation_gradient[5, 1, 1, 2] = np.nan
    elif case in ('moving', 'slide', 'stick', 'depart', 'disabled'):
        params['boundary'] = _wall(np.float32, 1, {'slide': .25, 'stick': 2}.get(case, 0))
        params['boundary']['enabled'][0] = case != 'disabled'
        params['gravity'][0] = -4
        state.velocity[:, 0] = [3 if case == 'depart' else 0, 2, 0]
    result = _advance(launch, state, params)
    if case == 'flip':
        assert result.flipped[:, 0].all() and result.material_valid[:, 0].all()


@pytest.mark.simulator
def test_cross_cell(launch):
    state, params = _scene(np.float32)
    params.update(boundary=_wall(np.float32, 2), dt=.5)
    state.velocity[..., 0] = 1
    result = _advance(launch, state, params, 2)
    assert result.grid_mass[0, 8:].sum() > 0 and result.grid_mass[0, :4].sum() == 0
    assert result.grid_force.any() and not result.reaction.any()


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['translation', 'nonfinite', 'moving'])
def test_rolled_nodes(case):
    """Deposit and force node loops rolled at run time give the same bits as the unrolled step."""
    from neuron_sim.mpm.material.mpm_elastic_step import kernel as step
    from tests.support.kernel_contract_checks import simulator_only

    state, params = _scene(np.float32, 7, 2)
    state.position[:, 1] = [1.5, .25, .75]
    state.velocity[:, 0] = [.25, -.5, .125]
    if case == 'nonfinite':
        params['valid'][::2, 1] = False
        state.position[2, 1, 1] = np.nan
        state.velocity[4, 1, 0] = -np.inf
        state.deformation_gradient[5, 1, 1, 2] = np.nan
    elif case == 'moving':
        params['boundary'] = _wall(np.float32, 1)
        params['gravity'][0] = -4
    model, data = step.bind(state, **params)
    unrolled, rolled = step.build(model), step.build(model, roll=True)
    with simulator_only():
        first, second = unrolled.simulate(data), rolled.simulate(data)
    for name in step.BINDING.writes:
        actual, target = getattr(second, name), getattr(first, name)
        assert actual.dtype == target.dtype and actual.shape == target.shape, name
        np.testing.assert_array_equal(np.ascontiguousarray(actual).view(np.uint8),
                                      np.ascontiguousarray(target).view(np.uint8), err_msg=name)
    kernel_check(second, mpm_elastic_step(state, **params), state, params)


@pytest.mark.simulator
def test_stencil_indices(compiler):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.material.mpm_elastic_step import kernel as step
    from tests.support.kernel_contract_checks import simulator_only

    model = step.Grid(5, (-1, 0, 2), (2, .5, .25), (3, 4, 5))
    cx = _conv.Context(1)
    cx.fields['particle_position'] = cx.temp(model.nparticle, 3)
    cx.fields['particle_valid'] = cx.temp(model.nparticle, 1, nl.int32)
    step._stencil(cx, model.axes())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in ('particle_valid', 'node_index', 'neighbor_valid'))

    @nki.jit
    def probe(position, valid):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=position)
        nisa.dma_copy(dst=slots[1], src=valid)
        step.execute_ops(slots, ops)
        results = [nl.ndarray(shapes[index], nl.int32, buffer=nl.shared_hbm) for index in outputs]
        for number, index in enumerate(outputs):
            nisa.dma_copy(dst=results[number], src=slots[index])
        return tuple(results)

    rng = np.random.default_rng(111)
    origin, spacing = np.array(model.origin, 'f'), np.array(model.spacing, 'f')
    position = rng.uniform(origin, [3, 1.5, 3], (128, 5, 3)).astype('f')
    position[0] = [origin, [3, 1.5, 3], [1, .5, 2.75], [4, 1, 2], [2, 0, 3]]
    valid = np.ones((128, 5), bool)
    valid[::3, -1] = False
    active, indices, _, _ = _stencil(position, valid, origin, spacing, model.grid_shape)
    args = position[:, None], valid[:, None, :, None].astype(np.int32)
    if compiler is None:
        with simulator_only():
            results = nki.simulate(probe)(*args)
    else:
        results = compiler(probe, *args)
    expected = active, indices, np.broadcast_to(active[..., None], indices.shape)
    for actual, target in zip(results, expected, strict=True):
        assert actual.dtype == np.int32
        np.testing.assert_array_equal(actual.reshape(target.shape), target)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_shared_nodes(launch, nenv):
    from neuron_sim.mpm.material.mpm_elastic_step import kernel as step

    rng = np.random.default_rng(111 + nenv)
    state, params = _scene(np.float32, nenv, 3)
    state.position[:] = rng.uniform(.25, .75, state.position.shape)
    state.position[:, 2, 0] += 1
    state.velocity[:] = rng.uniform(-.3, .3, state.velocity.shape)
    state.deformation_gradient[:] += rng.uniform(-.08, .08, state.deformation_gradient.shape).astype('f')
    params['mass'][:] = rng.uniform(.5, 2, params['mass'].shape)
    params.update(dt=.03125, lame_lambda=.75, shear_modulus=1.25, reference_volume=.125)
    params['external_force'][:] = rng.uniform(-.01, .01, params['external_force'].shape)
    params['boundary'] = _wall(np.float32, .25, .125)
    params['boundary']['enabled'] = (np.arange(nenv)[:, None] % 3 != 1)
    result = _advance(launch, state, params, 2)
    if nenv > 1:
        state.velocity[-1, 0, 1] += .5
        changed = _advance(launch, state, params, 2)
        assert not np.array_equal(result.particle_position[-1], changed.particle_position[-1])
        for name in step.BINDING.writes:
            np.testing.assert_array_equal(getattr(result, name)[:-1], getattr(changed, name)[:-1], err_msg=name)



def _light_scene():
    """Subnormal node masses: particle 0 of 1 kg stands 2**-45 m from the origin node on all three axes, so the node
    diagonally past it gets a weight 2**-135; in odd environments a particle of 2**-100 kg a 2**-12 fraction past a
    node does the same. Particle 1 stands two cells away (grid 4 x 2 x 2). Particle 0 moves in environments 0 and 1
    and rests in 2 and 3; gravity acts on every node."""
    nenv = 4
    state, params = _scene(np.float32, nenv, 2)
    state.position[:, 0] = 2.**-45
    state.position[1::2, 0] = 2.**-12
    state.position[:, 1] = [2.5, .25, .75]
    params.update(grid_shape=(4, 2, 2), external_force=np.zeros((nenv, 16, 3), np.float32))
    params['mass'][:, 0] = np.where(np.arange(nenv) % 2, np.float32(2.**-100), np.float32(1))
    params['mass'][:, 1] = .5
    state.velocity[:2, 0] = [.25, -.5, .125]
    state.velocity[:, 1] = [-.125, .25, .5]
    params['gravity'][:] = [0, 0, -4]
    expected = mpm_elastic_step(state, **params)
    grid = expected.grid_mass
    subnormal = (grid > 0) & (grid <= np.finfo(np.float32).tiny)
    assert subnormal.sum(1).min() >= 1, grid  # every environment has a subnormal node mass
    return state, params, expected, subnormal


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 (``mpm_grid_update.static.held``) is empty: velocity
    0, no force, no gravity."""
    _, _, expected, subnormal = _light_scene()
    for name in ('free_velocity', 'grid_velocity'):
        np.testing.assert_array_equal(getattr(expected, name)[subnormal], 0., err_msg=name)
    held = expected.grid_mass > np.finfo(np.float32).tiny
    assert np.isfinite(expected.grid_velocity).all() and (expected.grid_velocity[held, 2] != 0).all()


@pytest.mark.simulator
def test_subnormal_node_mass(launch):
    """The kernel empties the same nodes and matches the reference. Before the rule it multiplied their momenta by a
    reciprocal that overflows: inf grid velocities where particle 0 moves, NaN where it rests (0 * inf), and the
    particles sampling them non-finite, where the reference divided (2026-12-28)."""
    state, params, _, subnormal = _light_scene()
    result = _advance(launch, state, params)
    np.testing.assert_array_equal(result.grid_velocity[subnormal], 0.)
    for name in ('particle_position', 'particle_velocity', 'velocity_gradient', 'grid_velocity', 'free_velocity'):
        assert np.isfinite(getattr(result, name)).all(), name
