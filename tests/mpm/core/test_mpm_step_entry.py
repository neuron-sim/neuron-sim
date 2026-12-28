"""Two actual launches per trajectory, with a separate float32 PIC trajectory.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_fiber_batch import reference as mpm_fiber_batch
from neuron_sim.mpm.core import mpm_particle_grid
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.material.mpm_elastic_step.reference import _stencil
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter
from neuron_sim.types import make_data_class

ORIGIN = np.array([-.5, 0, -.25], 'f')
SPACING = np.array([1, .5, 1], 'f')


def _scene(nenv, fiber=False, mass_floor=None):
    sizes = dict(nparticle=3, grid_shape='3 2 2', nneighbor=8, nplane=int(fiber))
    if mass_floor is not None:
        sizes.update(mass_floor=repr(float(mass_floor)))
    if fiber:
        sizes.update(ngroup=1, fiber_materials='1 0 0 1 1 2 0 1 0 .5 1 4')
    numeric = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in sizes.items())
    xml = f'<mujoco><option timestep=".0625" gravity="0 0 -1"/><custom>{numeric}</custom></mujoco>'
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    plan = state.build(model, nenv, np.float32)
    values = {name: np.zeros(shape, plan.dtypes[name]) for name, shape in plan.shapes.items()}
    data = make_data_class(values)(nenv, np.float32, **values)
    data.env_id[:] = np.arange(nenv) + 100
    data.particle_id[:] = [40, 19, -1]
    data.particle_valid[:] = [True, True, False]
    data.particle_mass[:] = [2, .75, 25]
    data.reference_volume[:] = [.03125, .0625, .5]
    data.lame_lambda[:] = [1, 2, 30]
    data.shear_modulus[:] = [1.5, .5, 20]
    data.deformation_gradient[:] = np.eye(3)
    data.deformation_gradient[:, 0, 0, 0] = 1.125
    data.deformation_gradient[:, 1, 1, 1] = 1.0625
    data.volume_ratio[:] = [1.125, 1.0625, 1]
    data.plastic_ratio[:] = [.75, 1, 1.25]
    data.affine[..., 1, 0] = data.particle_mass
    data.particle_position[:] = [[.46875, .25, .25], [.125, .125, .125], [.875, .25, .5]]
    data.particle_velocity[:] = [[1, 0, -.25], [.75, .125, -.125], [10, 12, 14]]
    data.grid_position[:] = ORIGIN + np.indices(plan.dimensions.grid_shape, dtype='f').reshape(3, -1).T * SPACING
    data.external_force[..., 1] = .001
    if nenv > 1:
        data.particle_position[1, 1, 0] = 3
        data.particle_mass[:, 0] += np.arange(nenv, dtype='f') / 256
    if fiber:
        data.group_id[..., 0] = [5, 6, -1]
        data.material_slot[..., 0] = [0, 1, -1]
        data.activation[..., 0] = [.75, .5, 0]
        data.reference_direction[:, :2, 0] = [[1, 0, 0], [0, 1, 0]]
        data.normal[..., 2] = 1
        data.distance[:] = .05
        data.enabled[:] = True
    plan.validate(values, plan.axes)
    return model, plan, data


def _reference(model, plan, data, origin=ORIGIN, spacing=SPACING):
    dims = plan.dimensions
    dt, gravity = np.float32(model.opt.timestep), np.asarray(model.opt.gravity, 'f')
    geometry = (origin, spacing, dims.grid_shape)
    mass, momentum = mpm_particle_grid.run(data.particle_position, data.particle_mass, data.particle_velocity,
                                         data.particle_valid, *geometry)
    mass, momentum = mass.reshape(data.grid_mass.shape), momentum.reshape(data.grid_momentum.shape)
    active, index, weight, gradient = _stencil(data.particle_position, data.particle_valid, *geometry)
    neighbors = np.broadcast_to(active[..., None], index.shape).copy()
    result = data.replace(**{name: np.zeros_like(getattr(data, name)) for name in state.CLEAR})
    result = result.replace(grid_mass=mass, grid_momentum=momentum, node_index=index.astype(np.int32),
                            weight=weight, weight_gradient=gradient, neighbor_valid=neighbors)
    if plan.ngroup:
        local = result.replace(particle_valid=active, group_id=np.where(active[..., None], data.group_id, -1),
                               material_slot=np.where(active[..., None], data.material_slot, -1))
        result = mpm_fiber_batch.run(model, local).replace(
            particle_valid=data.particle_valid, group_id=data.group_id, material_slot=data.material_slot)
    else:
        response = mpm_stress_scatter(data.deformation_gradient, data.reference_volume, data.lame_lambda,
                                      data.shear_modulus, index, gradient, active, neighbors, dims.nnode)
        names = ('piola', 'tau', 'slot_force', 'grid_force', 'material_valid')
        result = result.replace(**dict(zip(names, response, strict=True)))
    free = mpm_grid_update(mass, momentum, result.grid_force + data.external_force, gravity, dt)
    _, velocity, impulse, reaction = mpm_grid_boundary(
        data.grid_position, mass, mass[..., None] * free, data.point, data.normal, data.wall_velocity,
        data.distance, data.friction, data.enabled)
    if not dims.nplane:
        velocity = free.copy()
    recovered = mpm_grid_to_particle(velocity, index, weight, active, neighbors)
    position = mpm_particle_advection(data.particle_position, recovered, dt, active)
    rate, updated, ratio, valid, flipped = mpm_deformation_update(
        velocity, index, gradient, data.deformation_gradient, dt, active, neighbors)
    return result.replace(free_velocity=free, grid_velocity=velocity, impulse=impulse, reaction=reaction,
                          particle_velocity_new=recovered, particle_position=position,
                          particle_velocity=np.where(active[..., None], recovered, data.particle_velocity),
                          velocity_gradient=rate, deformation_gradient=updated, volume_ratio=ratio,
                          volume=data.reference_volume * ratio, deformation_valid=valid, flipped=flipped)


def _check(plan, got, expected):
    worst = (0., '', 0)
    for name in plan.binding.writes:
        actual, target = getattr(got, name), getattr(expected, name)
        assert actual.shape == target.shape and actual.dtype == target.dtype, name
        if target.dtype.kind != 'f' or name in ('affine', 'plastic_ratio', 'activation', 'reference_direction'):
            assert_array_equal(actual, target, err_msg=name)
            continue
        for special in (np.isnan, np.isposinf, np.isneginf):
            assert_array_equal(special(actual), special(target), err_msg=name)
        finite = np.isfinite(target)
        reference = target[finite].astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (abs(reference) + 1)
        ratio = np.zeros(target.shape, np.float64)
        ratio[finite] = abs(actual[finite] - reference) / bound
        if ratio.size:
            env = int(np.unravel_index(ratio.argmax(), ratio.shape)[0])
            worst = max(worst, (float(ratio.max()), name, env))
    assert worst[0] <= 1, worst
    empty = expected.grid_mass == 0
    for name in ('grid_mass', 'grid_momentum', 'grid_velocity', 'free_velocity', 'impulse'):
        assert_array_equal(getattr(got, name)[empty], getattr(expected, name)[empty])
    inactive = ~expected.deformation_valid
    for name in ('particle_position', 'particle_velocity', 'deformation_gradient', 'velocity_gradient',
                 'particle_velocity_new', 'piola', 'tau', 'slot_force'):
        assert_array_equal(getattr(got, name)[inactive], getattr(expected, name)[inactive], err_msg=name)


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry
    from tests.support.kernel_contract_checks import instruction_report, simulator_only

    with pytest.MonkeyPatch.context() as patch:
        if request.param == 'trn2':
            patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            from tests.support.compiled import compile_trn2, instruction_counts

        def run(model, plan, data):
            before = {name: getattr(data, name).copy() for name in plan.shapes}
            kernel = entry.build(model)
            assert kernel is entry.build(model)
            assert (kernel.reads, kernel.writes) == (plan.binding.reads, plan.binding.writes)
            assert not set(kernel.reads).intersection(state.CLEAR)
            assert kernel.sbuf_peak <= _conv.CAPACITY
            instruction_report(kernel)
            if request.param == 'nki':
                with simulator_only():
                    actual, info = _conv.run_segment(model, data, 'mpm_step_entry')
                assert info['executed'] == 'simulator'
            else:
                chunks = {name: [] for name in kernel.output_names}
                for args in kernel.batches(data):
                    folder = tmp_path_factory.mktemp('mpm_step')
                    path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                    assert Path(path).stat().st_size > 0
                    instruction_counts(folder)
                    for name, array in zip(kernel.output_names, outputs, strict=True):
                        assert array.shape == (128, 1, *plan.shapes[name][1:])
                        assert array.dtype == (np.float32 if plan.dtypes[name] == np.float32 else np.int32)
                        if plan.dtypes[name] == np.bool_:
                            assert np.isin(array, [0, 1]).all()
                        chunks[name].append(array[:, 0].astype(plan.dtypes[name], copy=False))
                actual = data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})
            for name, value in before.items():
                assert_array_equal(getattr(data, name), value)
                if name in plan.read_only:
                    assert_array_equal(getattr(actual, name), value)
                else:
                    assert not np.shares_memory(getattr(actual, name), getattr(data, name))
            plan.validate({name: getattr(actual, name) for name in plan.shapes}, plan.axes)
            return actual

        yield run


def _next(plan, data):
    committed = {name: getattr(data, name) for name in plan.shapes}
    incoming = {name: np.zeros_like(value) if name in state.CLEAR else value.copy()
                for name, value in committed.items()}
    result = data.replace(**incoming)
    result.particle_valid[:, 2] = True
    result.particle_id[:, 2] = 101
    result.particle_velocity[:, 2] = [-.25, 0, .125]
    result.particle_mass[:, 2] = 1.5
    result.lame_lambda[:, 0] = .375
    if plan.ngroup:
        result.material_slot[:, 0, 0] = 1
    plan.validate_exchange(committed, incoming, plan.axes)
    return result


@pytest.fixture(scope='module')
def trajectory(launch):
    model, plan, data = _scene(129)
    first = launch(model, plan, data)
    incoming = _next(plan, first)
    for name in state.CLEAR:
        getattr(incoming, name).fill(7)
    second = launch(model, plan, incoming)
    expected = _reference(model, plan, data)
    return model, plan, data, first, second, expected, _reference(model, plan, _next(plan, expected))


@pytest.mark.simulator
@pytest.mark.parametrize('step', [1, 2])
def test_all_fields(trajectory, step):
    _, plan, _, first, second, expected, final = trajectory
    _check(plan, (first, second)[step - 1], (expected, final)[step - 1])


@pytest.mark.simulator
def test_cross_cell(trajectory):
    _, _, _, first, second, _, _ = trajectory
    assert (first.node_index[:, 0, 0] == 0).all()
    assert (second.node_index[:, 0, 0] == 4).all()
    assert (second.grid_mass[:, 8:] > 0).all()


@pytest.mark.simulator
def test_new_identity(trajectory):
    _, _, data, first, second, _, _ = trajectory
    assert not first.neighbor_valid[:, 2].any() and second.neighbor_valid[:, 2].all()
    assert_array_equal(first.particle_velocity[:, 2], data.particle_velocity[:, 2])
    assert second.material_valid[:, 2].all()
    assert (second.grid_mass.sum(axis=1) > first.grid_mass.sum(axis=1)).all()


@pytest.mark.simulator
def test_outside(trajectory):
    _, _, data, first, second, _, _ = trajectory
    for result in (first, second):
        assert not result.material_valid[1, 1]
        assert_array_equal(result.particle_position[1, 1], data.particle_position[1, 1])
        assert_array_equal(result.slot_force[1, 1], 0)


@pytest.mark.simulator
def test_material_history(trajectory):
    _, _, data, first, second, _, _ = trajectory
    assert not np.array_equal(first.deformation_gradient, data.deformation_gradient)
    assert not np.array_equal(second.piola[:, 0], first.piola[:, 0])
    assert_array_equal(second.affine, data.affine)
    assert_array_equal(second.plastic_ratio, data.plastic_ratio)


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['grid_mass', 'grid_velocity', 'grid_force'])
def test_detect_stale_grid(trajectory, field):
    _, plan, _, first, second, _, final = trajectory
    stale = second.replace(**{field: getattr(first, field)})
    with pytest.raises(AssertionError, match=field):
        _check(plan, stale, final)


@pytest.mark.simulator
def test_tail_only(launch, trajectory):
    model, plan, data, first, _, _, _ = trajectory
    mass = data.particle_mass.copy()
    mass[-1, 0] *= 2
    changed = data.replace(particle_mass=mass)
    actual = launch(model, plan, changed)
    _check(plan, actual, _reference(model, plan, changed))
    for name in plan.binding.writes:
        assert_array_equal(getattr(actual, name)[:-1], getattr(first, name)[:-1])
    assert not np.array_equal(actual.grid_mass[-1], first.grid_mass[-1])


@pytest.mark.simulator
def test_empty(launch):
    model, plan, data = _scene(1)
    data.particle_valid[:] = False
    data.particle_mass[:] = np.nan
    for name in state.GRID:
        getattr(data, name).fill(17)
    actual = launch(model, plan, data)
    _check(plan, actual, _reference(model, plan, data))
    for name in state.GRID:
        assert_array_equal(getattr(actual, name), 0)


@pytest.mark.simulator
def test_runtime_lattice(launch):
    model, plan, data = _scene(1)
    original = launch(model, plan, data)
    _check(plan, original, _reference(model, plan, data))
    origin = np.array([-.25, 0, -.25], 'f')
    spacing = np.array([.5, .5, .75], 'f')
    data.grid_position[:] = origin + np.indices(plan.dimensions.grid_shape, dtype='f').reshape(3, -1).T * spacing
    actual = launch(model, plan, data)
    _check(plan, actual, _reference(model, plan, data, origin, spacing))
    assert not np.array_equal(actual.node_index, original.node_index)


@pytest.mark.simulator
def test_fibers_and_boundary(launch):
    model, plan, data = _scene(7, True)
    actual = launch(model, plan, data)
    expected = _reference(model, plan, data)
    _check(plan, actual, expected)
    assert (actual.fiber_energy[:, 0] > 0).all()
    assert actual.reaction.any()
    second = launch(model, plan, _next(plan, actual))
    _check(plan, second, _reference(model, plan, _next(plan, expected)))
    assert not np.array_equal(second.fiber_energy[:, 0], actual.fiber_energy[:, 0])


def _simulate(kernel, data):
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        return kernel.simulate(data)


def _same_bits(actual, expected, name):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    assert_array_equal(np.ascontiguousarray(actual).view(np.uint8), np.ascontiguousarray(expected).view(np.uint8),
                       err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('fiber', [False, True])
def test_mass_floor_takes_the_force_off_light_nodes_as_the_reference_does(fiber):
    """A model's ``mpm_mass_floor`` takes the force off the nodes at or below it (they keep momentum and gravity) in
    the kernel exactly as in the reference."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_fiber_step_entry import reference as fiber_step
    from neuron_sim.mpm.core.mpm_step_entry import reference as plain_step
    from tests.support.kernel_contract_checks import simulator_only

    step = fiber_step if fiber else plain_step

    model, plan, data = _scene(3, fiber)
    mass = step.run(model, data).grid_mass
    occupied = np.sort(mass[mass > 0])
    floor = float(occupied[len(occupied) // 2])                         # about half the occupied nodes go empty
    model, plan, data = _scene(3, fiber, floor)
    expected = step.run(model, data)
    light = (expected.grid_mass > 0) & (expected.grid_mass <= np.float32(floor))
    assert light.any() and (expected.grid_mass > np.float32(floor)).any()
    dt, gravity = np.float32(model.opt.timestep), np.asarray(model.opt.gravity, 'f')
    coasting = mpm_grid_update(expected.grid_mass, expected.grid_momentum, np.zeros_like(expected.grid_momentum),
                               gravity, dt)
    assert_array_equal(expected.free_velocity[light], coasting[light])
    with simulator_only():
        actual, info = _conv.run_segment(model, data, 'mpm_step_entry')
    assert info['executed'] == 'simulator'
    np.testing.assert_allclose(actual.free_velocity[light], coasting[light], rtol=1e-6)   # reciprocal, then product
    _check(plan, actual, expected)


@pytest.mark.simulator
def test_trimmed_ports():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    model, plan, _ = _scene(1)
    kernel = entry.build(model)
    present = {name for name, shape in plan.shapes.items() if all(shape)}
    assert set(entry.UNREAD) <= set(plan.binding.reads) and set(entry.UNCHANGED) <= set(plan.binding.writes)
    assert kernel.input_names == tuple(name for name in plan.binding.reads
                                       if name in present and name not in entry.UNREAD)
    assert kernel.output_names == tuple(name for name in plan.binding.writes if name in present)
    assert kernel.live_peak == kernel.sbuf_peak == kernel.sbuf_estimate <= _conv.CAPACITY
    # One copy out per output; the unchanged history goes HBM to HBM. Four inputs are loaded twice.
    loaded = len(kernel.input_names) - len(entry.UNCHANGED)
    assert kernel.op_kinds['store'] == len(kernel.output_names) - len(entry.UNCHANGED)
    assert kernel.op_kinds['load'] == loaded + 4
    assert kernel.instructions['DMA'] == kernel.op_kinds['load'] + kernel.op_kinds['store'] + len(entry.UNCHANGED)
    assert kernel.op_kinds['acquire'] >= kernel.op_kinds['release']


@pytest.mark.simulator
@pytest.mark.parametrize('fiber', [False, True])
def test_rolled_nodes(fiber):
    """The rolled node loops give the same bits as one instruction group per node."""
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    model, plan, data = _scene(7, fiber)
    unrolled, rolled = (entry.build(model, roll=flag) for flag in (False, True))
    assert not unrolled.rolled and rolled.rolled and entry.build(model).rolled == (plan.dimensions.nnode > 64)
    loops, nodes = (1 if fiber else 2), plan.dimensions.nnode
    assert unrolled.op_kinds['xor_node'] == loops * nodes and 'node_loop' not in unrolled.op_kinds
    assert rolled.op_kinds['node_loop'] == loops and 'xor_node' not in rolled.op_kinds
    # Per loop: a counter fill, then one counter increment per node.
    assert rolled.instructions['Vector'] == unrolled.instructions['Vector'] + loops * (nodes + 1)
    first, second = _simulate(unrolled, data), _simulate(rolled, data)
    for name in plan.binding.writes:
        _same_bits(getattr(second, name), getattr(first, name), name)
    _check(plan, second, _reference(model, plan, data))


@pytest.mark.compiled
@pytest.mark.parametrize('fiber', [False, True])
def test_compiled_rolled_nodes(fiber, monkeypatch, tmp_path_factory):
    """The rolled node loops run between the ``nl.no_reorder()`` regions (the trn2 compiler refuses a runtime loop
    inside one) on tiles placed by address; the compiler must take that program and give the bits of the unrolled
    one."""
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    model, plan, data = _scene(7, fiber)
    results = []
    for roll in (False, True):
        kernel = entry.build(model, roll=roll)
        args, = kernel.batches(data)
        folder = tmp_path_factory.mktemp('rolled')
        _, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        results.append(outputs)
    for name, first, second in zip(kernel.output_names, *results, strict=True):
        _same_bits(second, first, name)


@pytest.mark.simulator
@pytest.mark.parametrize('fiber', [False, True])
def test_subnormal_node_mass(fiber):
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``), velocity
    0, in the kernel as in the reference. Particle 0 stands a 2**-12 fraction past the origin node on x and z and
    2**-24 (environment 0) or 2**-44 (environment 1) on y, with a mass of 2**-100 or 2**-60 kg, so the node diagonally
    past it holds 2**-136 or 2**-144 kg; particle 1 stands on the last x node and gives that node nothing. Before the
    rule the kernel multiplied those momenta by a reciprocal that overflows: inf or NaN grid and particle values,
    where the reference divided (2026-12-28)."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_fiber_step_entry import reference as fiber_step
    from neuron_sim.mpm.core.mpm_step_entry import reference as plain_step
    from tests.support.kernel_contract_checks import simulator_only

    model, plan, data = _scene(2, fiber, 1e-3)
    data.particle_position[:, 0] = ORIGIN + SPACING * np.float32([[2.**-12, 2.**-24, 2.**-12],
                                                                  [2.**-12, 2.**-44, 2.**-12]])
    data.particle_position[:, 1] = [1.5, .25, .25]
    data.particle_mass[:, 0] = [2.**-100, 2.**-60]
    data.deformation_gradient[:, 0] = np.eye(3)
    expected = (fiber_step if fiber else plain_step).run(model, data)
    grid = expected.grid_mass
    subnormal = (grid > 0) & (grid <= np.finfo(np.float32).tiny)
    assert subnormal.sum(1).min() >= 1, grid
    assert_array_equal(expected.free_velocity[subnormal], 0)
    with simulator_only():
        actual, info = _conv.run_segment(model, data, 'mpm_step_entry')
    assert info['executed'] == 'simulator'
    _check(plan, actual, expected)
    assert_array_equal(actual.free_velocity[subnormal], 0)
    for name in ('free_velocity', 'grid_velocity', 'particle_velocity', 'particle_position', 'velocity_gradient'):
        assert np.isfinite(getattr(actual, name)).all(), name
