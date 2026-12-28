"""Independent scalar calorimetry on a three-node line, including shared nodes.

Compare all step records and the mechanical commit at both NKI levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_thermal_subcycle import reference as numpy_ref
from neuron_sim.mpm.thermal.mpm_thermal_subcycle.reference import run


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    def rows(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    return dict(mass=rows([1, 2, 1, 1]), specific_heat=rows([2, 1, 1, 2]), solidus=rows([2, 3, 4, 2]),
                liquidus=rows([4, 3, 6, 2]), latent_heat=rows([4, 2, 1, 2]), enthalpy=rows([2, 8, 9, 3]),
                valid=rows([True, True, True, True], bool), grid_shape=(3, 1, 1),
                node_index=rows([[0, 0, -1], [0, 1, 1], [2, 2, 7], [-1, -1, -1]], np.int32),
                weight=rows([[1, 2, 0], [1, 2, 1], [2, 0, 5], [0, -1, 0]]),
                neighbor_valid=rows([[True, True, True], [True, True, True], [True, True, False],
                                     [True, True, True]], bool), conductance=dtype(.25),
                substep_dt=rows([.125, .25, .125]), frame_heat=rows([3, -1, 0, 6]), power=rows([2, 0, -1, 2]),
                history=rows([11, 8, 1, -2]), enabled=rows([True, False, True, False, False, False], bool)[:, None],
                fixed=rows([True, False, False, False, False, False], bool)[:, None], fixed_temperature=dtype(5),
                area=dtype(.5), flux=dtype(.25), convection=dtype(.125), ambient=dtype(2))


def _phase(heat, capacity, start, end, latent):
    if heat <= capacity * start:
        return heat / capacity, 0.
    if heat >= capacity * end + latent:
        return (heat - latent) / capacity, 1.
    fraction = (heat - capacity * start) / (capacity * (end - start) + latent)
    return start + (end - start) * fraction, fraction


def _reference(case, env):
    def row(name):
        return case[name][env].tolist()

    mass, specific = row('mass'), row('specific_heat')
    state = row('enthalpy')
    particles = range(len(state))
    materials = [(mass[part] * specific[part], row('solidus')[part], row('liquidus')[part],
                  mass[part] * row('latent_heat')[part]) for part in particles]
    links = [[], [], []]
    for part in particles:
        valid = [(node, value) for node, value, keep in zip(row('node_index')[part], row('weight')[part],
                                                           row('neighbor_valid')[part], strict=True)
                 if keep and value > 0]
        for node, value in valid:
            links[node].append((part, value / sum(weight for _, weight in valid)))
    times = row('substep_dt')
    records = []
    for interval in times:
        portion = [value * interval / sum(times) for value in row('frame_heat')]
        power = [value * interval for value in row('power')]
        for part in particles:
            state[part] += portion[part] + power[part]
        phase = [_phase(state[part], *materials[part]) for part in particles]
        grid, capacity = [], []
        for group in links:
            capacity.append(sum(materials[part][0] * share for part, share in group))
            grid.append(sum(materials[part][0] * share * phase[part][0] for part, share in group) / capacity[-1])
        fixed = bool(case['fixed'][env, 0, 0])
        if fixed:
            grid[0] = float(case['fixed_temperature'])
        internal, imposed, cooling, reaction, boundary = [], [], [], [], []
        after = state.copy()
        for node, group in enumerate(links):
            difference = sum(grid[other] - grid[node] for other in range(3) if abs(node - other) == 1)
            internal.append(interval * float(case['conductance']) * difference)
            exposed = (2 if node == 0 else 1) * float(case['area'])
            imposed.append(interval * exposed * float(case['flux']))
            cooling.append(interval * exposed * float(case['convection']) * (float(case['ambient']) - grid[node]))
            external = imposed[-1] + cooling[-1]
            if node == 0 and fixed:
                required = 0.
                for part, share in group:
                    cap, low, high, latent = materials[part]
                    target = grid[0]
                    if target < low:
                        liquid = 0.
                    elif target > high:
                        liquid = 1.
                    elif high == low:
                        liquid = phase[part][1]
                    else:
                        liquid = (target - low) / (high - low)
                    heat = share * (cap * target + latent * liquid - state[part])
                    required += heat
                    after[part] += heat
                external = required - internal[-1]
            else:
                for part, share in group:
                    after[part] += (internal[-1] + external) * materials[part][0] * share / capacity[node]
            boundary.append(external)
            reaction.append(external - (imposed[-1] + cooling[-1]))
        state = after
        temperature, fraction = zip(*(_phase(state[part], *materials[part]) for part in particles), strict=True)
        records.append((portion, power, grid, internal, imposed, cooling, reaction, boundary,
                        state.copy(), temperature, fraction))
    return records


def _check(case):
    dtype = case['mass'].dtype
    references = [_reference(case, env) for env in range(len(case['mass']))]
    expected = [np.array([[step[index] for step in path] for path in references]) for index in range(11)]
    result = run(**case)
    ratios = []

    def check(actual, reference, scale=None):
        assert actual.dtype == dtype and actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (abs(reference) + 1 if scale is None else scale)
        ratio = np.max(abs(actual.astype(float) - reference) / bound)
        assert ratio <= 1, (ratio, actual, reference)
        ratios.append(ratio)

    for actual, reference in zip(result.steps, expected, strict=True):
        check(actual, reference)
    for actual, reference in zip(result[5:8], expected[-3:], strict=True):
        check(actual, reference[:, -1])
    initial = case['enthalpy'].astype(float)
    final = expected[-3][:, -1]
    change = final - initial
    check(result.history, case['history'].astype(float) + change)
    check(result.frame_heat, case['frame_heat'].astype(float).sum(axis=1))
    check(result.power_heat, case['power'].astype(float).sum(axis=1) * case['substep_dt'].astype(float).sum(axis=1))
    check(result.boundary_heat, expected[7].sum(axis=(1, 2)))
    rounds = expected[0].shape[1]
    scale = rounds * ((abs(initial) + abs(final)).sum(axis=1) + 1)
    check(result.enthalpy_change, change.sum(axis=1), scale)
    balance = sum(expected[index].sum(axis=(1, 2)) for index in (0, 1, 7))
    check(result.enthalpy_change, balance, scale)


@pytest.mark.parametrize('times', [[.5], [.125] * 4, [.0625, .1875, .25], [0, .375, .125]])
@pytest.mark.parametrize('fixed', [True, False])
def test_substep_ledger(dtype, times, fixed):
    case = _case(dtype)
    case['substep_dt'] = np.array([times], dtype)
    if not fixed:
        case['fixed'].fill(False)
    _check(case)


@pytest.mark.parametrize('count', [7, 129])
def test_independent_frames(dtype, count):
    case = _case(dtype, count)
    random = np.random.default_rng(76)
    case['substep_dt'][:] = random.uniform(.025, .2, (count, 3))
    case['enthalpy'] += random.uniform(-.5, .5, (count, 4)).astype(dtype)
    case['fixed'][::2] = False
    case['frame_heat'] += random.uniform(-.25, .25, (count, 4)).astype(dtype)
    _check(case)


def test_no_sources(dtype):
    case = _case(dtype)
    for key in ('frame_heat', 'power', 'fixed'):
        case[key].fill(0)
    case.update(flux=0, convection=0)
    _check(case)


def test_single_commit_and_restart(dtype):
    case = _case(dtype)
    case.update(conductance=0, enabled=False, substep_dt=[1, 2, 1], frame_heat=8, power=1)
    before = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    result = run(**case)
    for key, value in before.items():
        np.testing.assert_array_equal(case[key], value)
    np.testing.assert_array_equal(result.steps.particle_enthalpy[0, :, 3], [6, 12, 15])
    np.testing.assert_array_equal(result.history, case['history'] + 12)
    np.testing.assert_array_equal(result.particle_enthalpy, case['enthalpy'] + 12)
    case.update(enthalpy=result.particle_enthalpy, history=result.history, frame_heat=0, power=-1)
    second = run(**case)
    np.testing.assert_array_equal(second.history, before['history'] + 8)
    np.testing.assert_array_equal(second.particle_enthalpy, before['enthalpy'] + 8)


@pytest.mark.parametrize('direction', [1, -1])
def test_plateau(dtype, direction):
    case = _case(dtype)
    case.update(conductance=0, enabled=False, substep_dt=[1, 1, 2, 1, 1], frame_heat=6 * direction, power=0)
    case['enthalpy'][0, 1] = 5 if direction == 1 else 11
    result = run(**case)
    np.testing.assert_array_equal(result.steps.particle_temperature[0, :, 1], [3, 3, 3, 3, 3 + .5 * direction])
    fractions = np.array([0, .25, .75, 1, 1])
    np.testing.assert_array_equal(result.steps.liquid_fraction[0, :, 1], fractions if direction == 1 else 1 - fractions)


@pytest.mark.parametrize('target', [1, 3, 5])
def test_fixed_phase(dtype, target):
    case = _case(dtype)
    case.update(fixed_temperature=target, frame_heat=0, power=0)
    case['node_index'][0, 1] = 0
    result = run(**case)
    np.testing.assert_array_equal(result.steps.grid_temperature[0, :, 0], target)
    np.testing.assert_array_equal(result.steps.particle_temperature[0, :, :2], target)
    np.testing.assert_array_equal(result.liquid_fraction[0, :2], {1: [0, 0], 3: [.5, .5], 5: [1, 1]}[target])


def test_disabled_and_empty(dtype):
    case = _case(dtype)
    case['valid'][0, 0] = False
    case['mass'][0, 1] = 0
    case['specific_heat'][0, 2] = -1
    case['frame_heat'][0, :3] = np.nan
    result = run(**case)
    np.testing.assert_array_equal(result.history[:, :3], case['history'][:, :3])
    np.testing.assert_array_equal(result.particle_enthalpy[:, :3], case['enthalpy'][:, :3])
    np.testing.assert_array_equal(result.particle_temperature[:, :3], 0)
    np.testing.assert_array_equal(result.steps.boundary_heat, 0)
    np.testing.assert_array_equal(result.enthalpy_change, [7])


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_axis_exchange(dtype, axis):
    case = _case(dtype)
    case.update(grid_shape=tuple(2 if index == axis else 1 for index in range(3)),
                conductance=np.eye(3, dtype=dtype)[axis], frame_heat=0, power=0, enabled=False,
                substep_dt=[.25, .5], history=None)
    case['valid'][0, 2:] = False
    case['node_index'][0, 1] = 1
    case['latent_heat'].fill(0)
    result = run(**case)
    np.testing.assert_array_equal(result.steps.conduction_heat[0], [[.75, -.75], [1.125, -1.125]])
    np.testing.assert_array_equal(result.history, [[1.875, -1.875, 0, 0]])
    np.testing.assert_array_equal(result.enthalpy_change, [0])


def test_no_response_preserves_signed_zero(dtype):
    case = _case(dtype)
    case.update(frame_heat=0, power=0, enabled=False, conductance=0)
    case['enthalpy'].fill(-0.)
    case['history'].fill(-0.)
    result = run(**case)
    assert np.signbit(result.steps.particle_enthalpy).all()
    assert np.signbit(result.history).all()


@pytest.mark.parametrize('times', [[], [0, 0], [.5, -.25], [np.inf], [np.nan]])
def test_invalid_schedule(times):
    case = _case(np.float64)
    case['substep_dt'] = times
    with pytest.raises(ValueError):
        run(**case)


def case(name, nenv):
    def rows(values, dtype=np.float32):
        return np.repeat(np.asarray([values], dtype), nenv, axis=0)

    inputs = dict(mass=rows([1, 2, 1, 1]), specific_heat=rows([2, 1, 1, 2]), solidus=rows([2, 3, 4, 1]),
                  liquidus=rows([4, 3, 6, 1]), latent_heat=rows([4, 2, 1, 2]), enthalpy=rows([2, 8, 9, 1]),
                  valid=rows([1, 1, 1, 1], bool), grid_shape=(2, 2, 1), conductance=[.25, .5, .125],
                  node_index=rows([[0, 0], [0, 1], [2, 3], [-1, 99]], np.int32),
                  weight=rows([[1, 2], [1, 3], [2, 1], [0, 1]]), neighbor_valid=rows([[1, 1]] * 3 + [[1, 0]], bool),
                  substep_dt=rows([.125, .25, .125]), frame_heat=rows([3, -1, 0, 6]), power=rows([2, 0, -1, 2]),
                  history=rows([11, 8, 1, -2]), enabled=[True, False, True, False, False, True],
                  area=.5, flux=.25, convection=.125, ambient=2)
    if name == 'single':
        inputs.update(substep_dt=[.375], grid_shape=(1, 2, 2))
    elif name == 'fixed':
        inputs.update(fixed=[True, False, False, False, False, False], fixed_temperature=3.,
                      substep_dt=[0., .25, .5])
    elif name == 'plateau':
        inputs.update(fixed=True, fixed_temperature=3., frame_heat=0, power=0)
    elif name == 'insulated':
        inputs.update(frame_heat=0, power=0, enabled=False, flux=np.nan, ambient=np.nan)
        inputs['enthalpy'][:, -1] = -0.
        inputs['history'][:, -1] = -0.
    elif name == 'masked':
        inputs['mass'][:, 0] = 0
        inputs['valid'][:, 2] = False
        for key in ('enthalpy', 'latent_heat', 'frame_heat', 'power'):
            inputs[key][:, [0, 2]] = np.nan
        inputs['node_index'][:, 2] = -100
    elif name == 'phase':
        inputs.update(frame_heat=[16, 7, -8, 8], power=0, enabled=False, conductance=0)
    elif name == 'switch':
        inputs.update(power=0)
    elif name == 'subnormal':
        # particle 2 of normal mass (2**-40 kg) and specific heat (2**-90 J/kg/K): a heat capacity of 2**-130 J/K,
        # below the smallest normal float32, liquid; it shares node 1 with particle 1 and is alone at node 3 (a
        # subnormal node capacity)
        inputs['mass'][:, 2] = 2.**-40
        inputs['specific_heat'][:, 2] = 2.**-90
        inputs['enthalpy'][:, 2] = 2.**-40 * 9
        inputs['frame_heat'][:, 2] = inputs['power'][:, 2] = 0
        inputs['node_index'][:, 2] = [1, 3]
    elif name == 'tail':
        rng = np.random.default_rng(176)
        inputs['substep_dt'] = rng.uniform(.01, .25, (nenv, 3)).astype(np.float32)
        inputs['frame_heat'] += rng.uniform(-.5, .5, (nenv, 4)).astype(np.float32)
        inputs['node_index'][::2, :3] = [[2, 1], [1, 3], [0, 0]]
        inputs['weight'][:, :3] = rng.uniform(.1, 1., (nenv, 3, 2)).astype(np.float32)
    return inputs


def compare(actual, expected, inputs):
    from neuron_sim.mpm.thermal.mpm_thermal_subcycle import kernel

    reference = dict(zip(kernel.BINDING.writes, (*expected.steps, *expected[1:]), strict=True))
    worst = (0., '', 0)
    for field, ref in reference.items():
        got = actual[field]
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite], err_msg=field)
        scale = abs(ref.astype(float))
        if field == 'enthalpy_change':
            scale = np.nansum(abs(expected.particle_enthalpy.astype(float)) + abs(inputs['enthalpy']), axis=1)
        elif field in ('frame_heat', 'power_heat', 'boundary_heat'):
            scale = abs(getattr(expected.steps, field).astype(float)).sum(axis=(1, 2))
        bound = 16 * np.finfo(np.float32).eps * (1 + scale[finite])
        ratio = np.zeros_like(scale)
        ratio[finite] = abs(got[finite].astype(float) - ref[finite]) / bound
        assert (ratio <= 1).all(), (field, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, (float(ratio.max()), field, int(np.unravel_index(ratio.argmax(), ratio.shape)[0])))
    for field, original in (('particle_enthalpy', 'enthalpy'), ('history', 'history')):
        ref = reference[field]
        unchanged = ref == inputs[original]
        np.testing.assert_array_equal(actual[field][unchanged].view(np.uint32), ref[unchanged].view(np.uint32))
    if 'fixed' in inputs:
        grid = expected.steps.grid_temperature
        pinned = grid == inputs['fixed_temperature']
        np.testing.assert_array_equal(actual['step_grid_temperature'][pinned], grid[pinned])


def execute(level, program, data, folder):
    from tests.support.kernel_contract_checks import simulator_only

    if level == 'nki':
        with simulator_only():
            result = program.simulate(data)
        return {name: getattr(result, name) for name in program.writes}
    from tests.support.compiled import compile_trn2, instruction_counts

    batches = []
    for batch, args in enumerate(program.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = instruction_counts(path)
        assert counts['GATHER'] > 0
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return {name: np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
            for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True)}


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,nenv', [
    ('single', 1), ('multi', 7), ('fixed', 7), ('plateau', 1), ('insulated', 7),
    ('masked', 7), ('phase', 1), ('switch', 7), ('subnormal', 7), ('tail', 129),
])
def test_frame(level, name, nenv, tmp_path):
    from neuron_sim.mpm.thermal.mpm_thermal_subcycle import kernel
    from neuron_sim.runtime.conv import CAPACITY

    inputs = case(name, nenv)
    model, data = kernel.frame(**inputs)
    program = kernel.build(model)
    assert 0 < program.sbuf_peak <= CAPACITY
    records = tuple('step_' + key for key in numpy_ref.ThermalSteps._fields)
    assert program.writes == records + numpy_ref.ThermalSubcycle._fields[1:]
    for index in range(3 if name == 'switch' else 1):
        expected = numpy_ref.run(**inputs)
        actual = execute(level, program, data, tmp_path / str(index))
        compare(actual, expected, inputs)
        if name == 'phase':
            np.testing.assert_array_equal(actual['liquid_fraction'], [[1, 1, 0, 1]])
        if name == 'switch':
            np.testing.assert_array_equal(actual['particle_enthalpy'][:, -1], [7, 9, 9][index])
            np.testing.assert_array_equal(actual['history'][:, -1], [4, 6, 6][index])
            inputs.update(enthalpy=actual['particle_enthalpy'], history=actual['history'],
                          substep_dt=[.25, 0., .75], frame_heat=0, power=2 if index == 0 else 0)
            _, data = kernel.frame(**inputs)


@pytest.mark.simulator
def test_nki_run():
    from neuron_sim.mpm.thermal.mpm_thermal_subcycle import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = case('multi', 1)
    with simulator_only():
        result = kernel.run(**inputs)
    got = dict(zip(kernel.BINDING.writes, (*result.steps, *result[1:]), strict=True))
    compare(got, numpy_ref.run(**inputs), inputs)
    for options in (dict(substep_dt=[0, 0]), dict(substep_dt=[-1, 2]), dict(fixed=True), dict(area=-1)):
        with pytest.raises(ValueError):
            kernel.frame(**(inputs | options))


def _left_out_matches(result, clean, dropped, skip):
    """Environment 1 matches the clean run; environment 0 matches the run with the left-out particle made invalid,
    except the entries ``skip[name]`` (an index into the environment-0 array) that belong to that particle."""
    for name, value in zip(result._fields, result, strict=True):
        if not isinstance(value, np.ndarray):
            continue
        np.testing.assert_array_equal(value[1], getattr(clean, name)[1], err_msg=name)
        got, expected = value[0].copy(), getattr(dropped, name)[0].copy()
        if name in skip:
            got[skip[name]] = expected[skip[name]] = 0
        np.testing.assert_array_equal(got, expected, err_msg=name)


def _poison(case, field, index, bad):
    """``(poisoned, dropped)``: ``field[index]`` set to ``bad``, and the particle ``index`` made invalid instead."""
    poisoned = case | {field: case[field].copy()}
    poisoned[field][index] = bad
    dropped = case | {'valid': case['valid'].copy()}
    dropped['valid'][index] = False
    return poisoned, dropped


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_non_finite_enthalpy_leaves_only_its_particle_out(dtype, bad):
    case = _case(dtype, 2)
    poisoned, dropped = _poison(case, 'enthalpy', (0, 1), bad)
    clean, result, left_out = run(**case), run(**poisoned), run(**dropped)
    _left_out_matches(result, clean, left_out, dict.fromkeys(
        ('particle_enthalpy', 'particle_temperature', 'liquid_fraction'), (1,)))
    _left_out_matches(result.steps, clean.steps, left_out.steps, {'particle_enthalpy': (slice(None), 1)})
    np.testing.assert_array_equal(result.particle_enthalpy[0, 1], poisoned['enthalpy'][0, 1])
    np.testing.assert_array_equal(result.history[0, 1], case['history'][0, 1])
    assert np.isnan(result.particle_temperature[0, 1]) and np.isnan(result.liquid_fraction[0, 1])


def test_reference_subnormal_capacity():
    """A particle or node heat capacity at or below the smallest normal float32 has no reciprocal
    (``mpm_grid_update.static.held``, ``mpm_phase_enthalpy._phase``): the liquid particle of such a capacity has
    temperature 0, the node is empty (no heat back). The kernel's reciprocals overflowed: infinite temperatures and
    heat (test_frame case 'subnormal' checks the device, 2026-12-28)."""
    inputs = case('subnormal', 1)
    result = numpy_ref.run(**inputs)
    for field in (*result.steps, *result[1:]):
        assert np.isfinite(field).all()
    np.testing.assert_array_equal(result.particle_temperature[:, 2], 0)
    np.testing.assert_array_equal(result.liquid_fraction[:, 2], 1)
