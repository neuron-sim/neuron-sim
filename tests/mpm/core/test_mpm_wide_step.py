"""The wide elastic PIC step: brick plans on the host, then the kernel against the reference step on the simulator.

The wide step sums the node values in another order than the reference, so its node sums and everything computed
from them are compared to a tolerance; the stencil and the integer and boolean outputs are compared exactly.
"""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.runtime import layout
from neuron_sim.runtime.exchange_ops import static as exchange
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_wide_step import static
from neuron_sim.types import make_data_class

ORIGIN = np.array([-.5, 0., -.25], 'f')
SPACING = np.float32(.125)


def _model(grid, nparticle, partitions=None, rows=None, nplane=1, drift=None, stored=True):
    """A model with the MPM numerics; with ``partitions`` it also stores its wide fields with that P
    (``layout.with_partitions``) unless ``stored`` is False."""
    sizes = dict(nparticle=nparticle, grid_shape=' '.join(map(str, grid)), nneighbor=8, nplane=nplane)
    for name, value in (('partitions', partitions), ('brick_rows', rows), ('brick_drift', drift)):
        if value is not None:
            sizes[name] = value
    numeric = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in sizes.items())
    xml = f'<mujoco><option timestep=".015625" gravity="0 0 -1"/><custom>{numeric}</custom></mujoco>'
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    return layout.with_partitions(model, partitions) if partitions and stored else model


def _scene(model, nenv, per_brick, seed=0):
    """A bucketed frame: each brick's bucket holds up to ``per_brick`` particles whose base node is in its home."""
    plan = state.build(model, nenv, np.float32)
    bricks = static.of(model)
    dims = plan.dimensions
    values = {name: np.zeros(shape, plan.dtypes[name]) for name, shape in plan.shapes.items()}
    data = make_data_class(values)(nenv, np.float32, **values)
    rng = np.random.default_rng(seed)
    nx, ny, nz = dims.grid_shape
    data.grid_position[:] = ORIGIN + np.indices(dims.grid_shape, dtype='f').reshape(3, -1).T * SPACING
    data.env_id[:] = np.arange(nenv)
    data.particle_id[:] = -1
    home = bricks.rows * bricks.partitions
    for env in range(nenv):
        for brick in range(bricks.count):
            bases = np.arange(brick * home, min((brick + 1) * home, dims.nnode))
            i, j, k = np.unravel_index(bases, dims.grid_shape)
            bases = bases[(i < nx - 1) & (j < ny - 1) & (k < nz - 1)]
            if not len(bases):
                continue
            count = min(per_brick, bricks.capacity)
            slots = brick * bricks.capacity + np.arange(count)
            cell = np.stack(np.unravel_index(rng.choice(bases, count), dims.grid_shape), -1).astype('f')
            data.particle_position[env, slots] = ORIGIN + (cell + rng.uniform(.2, .8, cell.shape)) * SPACING
            data.particle_valid[env, slots] = True
            data.particle_id[env, slots] = slots
    shape = data.particle_mass.shape
    data.particle_velocity[:] = rng.uniform(-.5, .5, (*shape, 3))
    data.particle_mass[:] = rng.uniform(.5, 1.5, shape)
    data.reference_volume[:] = .001
    data.lame_lambda[:] = 10
    data.shear_modulus[:] = 5
    data.deformation_gradient[:] = np.eye(3) + rng.normal(0, .05, (*shape, 3, 3))
    data.volume_ratio[:] = 1
    data.plastic_ratio[:] = 1
    data.affine[:] = rng.normal(0, .1, (*shape, 3, 3))
    data.external_force[..., 2] = -.01
    if dims.nplane:
        data.point[:, 0] = [0, 0, ORIGIN[2] + 1.5 * SPACING]
        data.normal[:, 0] = [0, 0, 1]
        data.friction[:] = .5
        data.enabled[:] = True
    plan.validate(values, plan.axes)
    return plan, data


def _next(data):
    """The next frame: history carried, scratch cleared."""
    return data.replace(**{name: np.zeros_like(getattr(data, name)) for name in state.CLEAR})


def _reference(model, data):
    from neuron_sim.mpm.core.mpm_step_entry import reference

    return reference.run(model, data)


def _run(model, data):
    """One step of the model's simulator kernel, the one ``mpm_step_entry`` builds for it."""
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        actual, info = _conv.run_segment(model, data, 'mpm_step_entry')
    assert info['executed'] == 'simulator'
    return actual


def _close(plan, got, expected, tolerance=1e-3, envs=None):
    """Integer and boolean outputs and the unchanged history exactly; the rest within ``tolerance`` of the
    largest finite magnitude of the field in each environment, with the same NaN and infinity positions."""
    envs = slice(None) if envs is None else envs
    for name in plan.binding.writes:
        actual, target = getattr(got, name)[envs], getattr(expected, name)[envs]
        assert actual.shape == target.shape and actual.dtype == target.dtype, name
        if target.dtype.kind != 'f' or name in ('affine', 'plastic_ratio'):
            assert_array_equal(actual, target, err_msg=name)
            continue
        for special in (np.isnan, np.isinf):
            assert_array_equal(special(actual), special(target), err_msg=name)
        finite = np.isfinite(target)
        size = np.abs(np.where(finite, target, 0)).reshape(len(target), -1).max(axis=1, initial=0.)
        bound = tolerance * size.reshape((-1,) + (1,) * (target.ndim - 1)) + np.finfo(np.float32).tiny
        error = np.abs(np.where(finite, actual.astype(np.float64) - target, 0))
        assert (error <= bound).all(), (name, float((error / bound).max()))


# Brick plans (host)


@pytest.mark.parametrize('grid, partitions, rows, drift', [
    ((12, 6, 6), 128, 1, 1), ((8, 6, 6), 32, 2, 1), ((9, 7, 5), 16, 3, 2), ((22, 22, 22), 128, 6, 1),
    ((5, 4, 30), 64, 1, 0)])
def test_windows_hold_every_stencil(grid, partitions, rows, drift):
    """Every stencil node of a base node within ``drift`` cells of a home lies in that brick's window, and every
    window lies inside the padded node rows."""
    nnode = int(np.prod(grid))
    count = -(-nnode // (rows * partitions))
    plan = static.bricks(grid, count * partitions, partitions, rows, drift)
    assert plan.count == count and plan.capacity == partitions and plan.particle_rows == 1
    assert plan.lead + plan.node_rows <= plan.padded_rows
    assert (plan.count - 1) * plan.rows + plan.window <= plan.padded_rows
    nx, ny, nz = grid
    interior = np.zeros(grid, bool)
    interior[:-1, :-1, :-1] = True
    offsets = np.array([(a * ny + b) * nz + c for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    home = rows * partitions
    for brick in range(plan.count):
        owned = np.zeros(nnode, bool)
        owned[brick * home:(brick + 1) * home] = True
        owned = owned.reshape(grid) & interior
        if not owned.any():
            continue
        reached = owned.copy()
        for axis in range(3):
            grown = reached.copy()
            for shift in range(1, drift + 1):
                for sign in (-1, 1):
                    moved = np.roll(reached, sign * shift, axis)
                    edge = [slice(None)] * 3
                    edge[axis] = slice(0, shift) if sign > 0 else slice(-shift, None)
                    moved[tuple(edge)] = False
                    grown |= moved
            reached = grown
        bases = np.flatnonzero(reached & interior)
        slots = static.local(bases[:, None] + offsets, brick, plan)
        assert slots.min() >= 0 and slots.max() < exchange.BLOCK * plan.window, brick


def test_one_brick():
    plan = static.bricks((7, 7, 9), 1000, 128)
    assert (plan.count, plan.lead, plan.window, plan.padded_rows) == (1, 0, plan.node_rows, plan.node_rows)
    assert plan.capacity == 1000 and plan.particle_rows == 8
    node = np.arange(plan.nnode)
    assert_array_equal(static.local(node, 0, plan), node)


def test_capacity_refused():
    with pytest.raises(ValueError, match='multiple of 512'):
        static.bricks((12, 6, 6), 500, 128, 1)
    assert static.bricks((12, 6, 6), 1024, 128, 1).capacity == 256


def test_node_slots_are_the_exchange_slots():
    for partitions in (2, 32, 128):
        assert_array_equal(static.node_slots(np.arange(1000), partitions), exchange.slots(1000, partitions))


def test_stray():
    plan = static.bricks((12, 6, 6), 512, 128, 1)
    index = np.zeros((1, 512, 8), np.int64)
    valid = np.zeros((1, 512, 8), bool)
    offsets = np.array([(a * 6 + b) * 6 + c for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    index[0, 0], valid[0, 0] = 10 + offsets, True                # brick 0, base in its home
    index[0, 1], valid[0, 1] = 300 + offsets, True               # brick 0, base three homes away
    index[0, 2], valid[0, 2] = 300 + offsets, False              # the same nodes, not valid
    index[0, 130], valid[0, 130] = 300 + offsets, True           # brick 1: within its window
    flags = static.stray(index, valid, plan)
    assert flags[0].tolist() == [i == 1 for i in range(512)]


def test_settings_from_the_model():
    model = _model((12, 6, 6), 512, partitions=128, rows=1, drift=2)
    plan = static.of(model)
    assert (plan.partitions, plan.rows, plan.drift, plan.count) == (128, 1, 2, 4)
    assert static.partitions(_model((12, 6, 6), 512)) == 1
    assert static.partitions(_model((12, 6, 6), 512, partitions=64, stored=False)) == 64
    assert static.of(_model((12, 6, 6), 512, partitions=64)).count == 1
    # The model-wide P (another topic's kernels) does not move the MPM step off today's kernel.
    other = layout.with_partitions(_model((12, 6, 6), 512), 64)
    assert static.partitions(other) == 1
    assert state.build(other, 1, np.float32).fields == state.FIELDS


def test_wide_fields():
    narrow = state.build(_model((12, 6, 6), 512), 1, np.float32)
    assert narrow.fields == state.FIELDS
    wide = state.build(_model((12, 6, 6), 512, partitions=128, rows=1), 1, np.float32)
    tiles = {spec.name: (spec.tile, spec.tile_fill) for spec in wide.fields}
    assert tiles['particle_position'] == tiles['grid_mass'] == tiles['node_index'] == ('wide', None)
    assert tiles['particle_valid'] == ('wide', 0.)
    assert tiles['point'] == tiles['enabled'] == ('replicated', None)
    assert tiles['env_id'] == tiles['particle_id'] == ('env', None)
    assert [spec.name for spec in wide.fields] == [spec.name for spec in narrow.fields]


def test_prepare_stores_the_wide_fields_on_the_devices():
    """The MPM attach (``step_mpm.prepare``) gives the stored fields the P of the numeric, on the devices only."""
    step_mpm = pytest.importorskip('neuron_sim.mpm.core.step_mpm')
    model = _model((12, 6, 6), 512, partitions=128, stored=False)
    assert layout.partitions(model) == 1
    for device in ('sim', 'trn'):
        prepared = step_mpm.prepare(model, device)
        assert layout.partitions(prepared) == static.partitions(prepared) == 128
        assert step_mpm.prepare(prepared, device) is prepared
    assert step_mpm.prepare(model, 'cpu') is model
    narrow = _model((12, 6, 6), 512)
    assert step_mpm.prepare(narrow, 'sim') is narrow
    with pytest.raises(ValueError, match='one model stores one P'):
        step_mpm.prepare(layout.with_partitions(model, 64), 'trn')


# The kernel (simulator)


@pytest.mark.simulator
def test_kernel_choice_and_ports():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.exchange_ops import kernel as exchange_kernel
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    # Today's kernel needs a scene that fits one partition: 125 particles on 7 x 7 x 9 nodes (512 on 12 x 6 x 6
    # would not, at most 434 particles fit even on the smallest grid).
    narrow = entry.build(_model((7, 7, 9), 125))
    assert narrow.partitions == 1 and not narrow.port_tiles and 'brick_loop' not in narrow.op_kinds
    assert not set(narrow.op_kinds) & set(exchange_kernel.OPS)
    other = entry.build(layout.with_partitions(_model((7, 7, 9), 125), 64))
    assert other.partitions == 1 and other.op_kinds == narrow.op_kinds
    one = entry.build(_model((12, 6, 6), 512, partitions=128))
    assert one.bricks.count == 1 and 'brick_loop' not in one.op_kinds and one.op_kinds['xo_scatter']
    model = _model((12, 6, 6), 512, partitions=128, rows=1)
    kernel = entry.build(model)
    assert kernel is entry.build(model) and kernel.partitions == 128 and kernel.G == 1
    assert kernel.bricks == static.of(model) and kernel.op_kinds['brick_loop'] == 2
    assert kernel.sbuf_estimate == kernel.live_peak + exchange_kernel.IDENTITY_BYTES <= _conv.CAPACITY
    assert kernel.port_fills == {'particle_valid': 0.}
    assert kernel.placement('particle_valid') == layout.Placement(128, 'wide', 0.)
    assert kernel.placement('grid_mass') == layout.Placement(128, 'wide')
    assert kernel.placement('normal') == layout.Placement(128, 'replicated')
    assert kernel.input_names == tuple(name for name in narrow.input_names)
    assert kernel.output_names == narrow.output_names
    rows = -(-512 // 128)
    assert kernel.shapes[kernel.input_names.index('deformation_gradient')] == (128, 1, rows, 3, 3)


@pytest.mark.simulator
def test_stored_partitions_must_match():
    """A model whose MPM numeric asks for P but whose fields are stored with another P is refused at build."""
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    with pytest.raises(ValueError, match='with_partitions'):
        entry.build(_model((12, 6, 6), 512, partitions=128, rows=1, stored=False))
    with pytest.raises(ValueError, match='with_partitions'):
        entry.build(layout.with_partitions(_model((12, 6, 6), 512, partitions=128, stored=False), 64))


@pytest.mark.simulator
def test_brick_views():
    """With several bricks a view is a scratch tile acquired before the loop and released after it, copied in and
    out as its mode says; with one brick it is the whole tile and the body is emitted in place."""
    from neuron_sim.mpm.core.mpm_wide_step import kernel as wide

    cx = wide._Wide(128)
    whole, sums = cx.temp(8, 4), cx.temp(10, 2)
    with pytest.raises(ValueError, match='leaves its tile'):
        with wide._bricks(cx, 4) as loop:
            loop.view(whole, 3, 2)
    assert cx.ops[-1][0] == 'acquire'                      # nothing was recorded, the op list is back
    with pytest.raises(ValueError, match='before the loop body'):
        with wide._bricks(cx, 4) as loop:
            first = loop.view(whole, 2, 2)
            cx.issue('fill', first, first, 0.)
            loop.view(sums, 4, 2)
    assert cx.ops[-1][0] == 'acquire'
    vector = cx.instructions['Vector']
    with wide._bricks(cx, 4) as loop:
        items = loop.view(whole, 2, 2, 'rw')
        window = loop.view(sums, 4, 2)
        cx.issue('fill', items, items, 1.)
    *acquired, op, released, released_too = cx.ops[-5:]
    assert [kind for kind, *_ in acquired] == ['acquire', 'acquire']
    assert op[0] == 'brick_loop' and op[2] == (('fill', items.ref(), items.ref(), 1.),)
    assert op[3] == (4, ((items.slot, whole.slot, 2, 2, 'rw'), (window.slot, sums.slot, 2, 4, 'r')))
    assert (released[:2], released_too[:2]) == (('release', window.slot), ('release', items.slot))
    assert cx.instructions['Vector'] - vector == 4 * (1 + 3)
    count = len(cx.ops)
    with wide._bricks(cx, 1) as loop:
        assert loop.view(whole, 8, 8, 'rw') == whole
        cx.issue('fill', whole, whole, 2.)
    assert cx.ops[count:] == [('fill', whole.ref(), whole.ref(), 2.)]


@pytest.mark.simulator
def test_against_the_reference_step():
    """Four bricks at 128 partitions: one step and the step after it, through the simulator dispatch."""
    model = _model((12, 6, 6), 512, partitions=128, rows=1)
    plan, data = _scene(model, 2, 60)
    first = _run(model, data)
    expected = _reference(model, data)
    _close(plan, first, expected)
    assert not first.abnormal.any()
    assert first.reaction.any()
    second = _run(model, _next(first))
    _close(plan, second, _reference(model, _next(expected)))


@pytest.mark.simulator
def test_partitions_below_128():
    """32 partitions: four environments per launch, the last launch padded; a NaN in one environment stays in
    the nodes it reaches and leaves the others as the reference has them."""
    model = _model((8, 6, 6), 160, partitions=32, rows=2)
    plan, data = _scene(model, 5, 20, seed=1)
    first = _run(model, data)
    _close(plan, first, _reference(model, data))
    assert not first.abnormal.any()
    poisoned = data.replace(particle_mass=data.particle_mass.copy())
    victim = int(np.flatnonzero(data.particle_valid[3])[0])
    poisoned.particle_mass[3, victim] = np.nan
    actual, expected = _run(model, poisoned), _reference(model, poisoned)
    _close(plan, actual, expected, envs=[0, 1, 2, 4])
    assert_array_equal(np.isnan(actual.grid_mass[3]), np.isnan(expected.grid_mass[3]))
    assert np.isnan(actual.grid_mass[3]).sum() == 8
    assert np.isfinite(actual.grid_mass[3][~np.isnan(expected.grid_mass[3])]).all()


@pytest.mark.simulator
def test_bad_grid_position_stays_in_its_node():
    """32 partitions: a NaN position at a node off the lattice lines, in the row the stencil's corners are read
    from, leaves the stencil of its environment and every other environment as the reference has them."""
    model = _model((8, 6, 6), 160, partitions=32, rows=2)
    plan, data = _scene(model, 5, 20, seed=5)
    data.grid_position[2, 7] = np.nan                      # node (0, 1, 1): row 0, as nodes 0, 1 and 6
    actual, expected = _run(model, data), _reference(model, data)
    _close(plan, actual, expected, envs=[0, 1, 3, 4])
    for name in ('node_index', 'neighbor_valid'):
        assert_array_equal(getattr(actual, name)[2], getattr(expected, name)[2], err_msg=name)
    for name in ('weight', 'weight_gradient'):
        np.testing.assert_allclose(getattr(actual, name)[2], getattr(expected, name)[2], rtol=1e-6, atol=1e-6,
                                   err_msg=name)


@pytest.mark.simulator
def test_stray_particle_flagged():
    model = _model((12, 6, 6), 512, partitions=128, rows=1)
    plan, data = _scene(model, 1, 60, seed=2)
    victim = int(np.flatnonzero(data.particle_valid[0, :128])[0])
    data.particle_position[0, victim] = ORIGIN + (np.array([8, 2, 0], 'f') + .5) * SPACING
    actual = _run(model, data)
    flags = static.stray(actual.node_index, actual.neighbor_valid, static.of(model))
    assert flags[0, victim] and flags.sum() == 1
    assert_array_equal(actual.abnormal, flags)


@pytest.mark.simulator
def test_against_the_bucketed_model():
    """The kernel against the NumPy model of the bucketed transfer (``mpm_spatial_step``), which sums the nodes
    block by block as the exchange ops do."""
    import inspect

    bucketed = pytest.importorskip('neuron_sim.mpm.core.mpm_spatial_step.reference')
    if list(inspect.signature(bucketed.run).parameters)[:3] != ['model', 'data', 'bricks']:
        pytest.skip('the bucketed transfer model has another run signature than run(model, data, bricks=None)')
    model = _model((12, 6, 6), 512, partitions=128, rows=1)
    plan, data = _scene(model, 2, 60, seed=3)
    expected = bucketed.run(model, data)
    assert not expected.abnormal.any()
    _close(plan, _run(model, data), expected)

    # A NaN velocity component flags the whole particle: all three sums are NaN at its eight nodes, as the bucketed
    # model has them, where the step's reference keeps the mass finite.
    victim = int(np.flatnonzero(data.particle_valid[0])[0])
    poisoned = data.replace(particle_velocity=data.particle_velocity.copy())
    poisoned.particle_velocity[0, victim, 0] = np.nan
    actual, expected = _run(model, poisoned), bucketed.run(model, poisoned)
    _close(plan, actual, expected, envs=[1])
    stencil = np.zeros(static.of(model).nnode, bool)
    stencil[actual.node_index[0, victim]] = True
    assert stencil.sum() == 8
    for name in ('grid_mass', 'grid_momentum', 'grid_force'):
        got = np.isnan(getattr(actual, name)[0]).reshape(len(stencil), -1)
        assert_array_equal(got, np.isnan(getattr(expected, name)[0]).reshape(len(stencil), -1), err_msg=name)
        assert_array_equal(got.all(axis=1), stencil, err_msg=name)
        assert_array_equal(got.any(axis=1), stencil, err_msg=name)
    assert np.isfinite(_reference(model, poisoned).grid_mass[0]).all()


@pytest.mark.simulator
def test_resident_program():
    from neuron_sim.mpm.core import mpm_resident

    model = _model((12, 6, 6), 512, partitions=128, rows=1)
    program = mpm_resident.build(model)
    leaf, = program.steps
    assert program.partitions == leaf.kernel.partitions == 128
    for name, spec in program.specs.items():
        assert spec.placement == leaf.kernel.placement(name.removeprefix('next_')), name
    assert program.specs['particle_valid'].placement == layout.Placement(128, 'wide', 0.)
    assert program.specs['next_reaction'].placement == layout.Placement(128, 'replicated')
    narrow = mpm_resident.build(_model((7, 7, 9), 125))     # fits one partition (512 on 12 x 6 x 6 does not)
    assert narrow.partitions == 1
    assert {spec.placement for spec in narrow.specs.values()} == {layout.DEFAULT_PLACEMENT}


@pytest.mark.simulator
def test_ten_thousand_particles():
    """10,010 particles on a 22 x 22 x 22 grid, 14 bricks at 128 partitions: one step against the reference."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    model = _model((22, 22, 22), 14 * 768, partitions=128, rows=6)
    plan, data = _scene(model, 1, 715, seed=4)
    assert data.particle_valid.sum() >= 10000
    kernel = entry.build(model)
    assert kernel.bricks.count == 14 and kernel.bricks.window == 18
    assert kernel.sbuf_estimate <= _conv.CAPACITY
    actual = _run(model, data)
    _close(plan, actual, _reference(model, data))
    assert not actual.abnormal.any()
    total = data.particle_mass[data.particle_valid].astype(np.float64).sum()
    assert np.isclose(actual.grid_mass.astype(np.float64).sum(), total, rtol=1e-5)


@pytest.mark.simulator
def test_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``), velocity
    0, in the wide kernel as in the reference, also through the plane boundary. In environment 0 a particle of
    2**-100 kg stands a 2**-12 fraction past its base node on every axis: the node diagonally past it, which no other
    particle reaches, holds 2**-136 kg. Before the rule the kernel multiplied that momentum by a reciprocal that overflows (inf, or NaN for the
    boundary's zero momentum times it) and the particle sampled it (2026-12-28)."""
    model = _model((8, 6, 6), 160, partitions=32, rows=2)
    plan, data = _scene(model, 2, 20, seed=1)
    lone = int(np.flatnonzero(data.particle_valid[0])[0])
    cell = np.floor((data.particle_position[0, lone] - ORIGIN) / SPACING)
    data.particle_position[0, lone] = ORIGIN + (cell + np.float32(2.**-12)) * SPACING
    data.particle_mass[0, lone] = 2.**-100
    # no other particle reaches the node diagonally past it; no stress and no external force on the lone particle's
    # nodes: without mpm_mass_floor a node of 1e-31 kg would take them in full and overflow on every device,
    # reference included (the instability the mass floor removes)
    bases = np.floor((data.particle_position[0] - ORIGIN) / SPACING)
    data.particle_valid[0] &= ~((bases >= cell) & (bases <= cell + 1)).all(-1)
    data.particle_valid[0, lone] = True
    data.deformation_gradient[0, lone] = np.eye(3)
    data.external_force[0] = 0
    expected = _reference(model, data)
    grid = expected.grid_mass
    subnormal = (grid > 0) & (grid <= np.finfo(np.float32).tiny)
    assert subnormal[0].sum() == 1 and not subnormal[1].any(), grid[0][grid[0] > 0]
    assert_array_equal(expected.free_velocity[subnormal], 0)
    actual = _run(model, data)
    _close(plan, actual, expected)
    assert not actual.abnormal.any()
    for name in ('free_velocity', 'grid_velocity', 'particle_velocity', 'particle_position'):
        assert np.isfinite(getattr(actual, name)).all(), name
    assert_array_equal(actual.free_velocity[subnormal], 0)
    assert_array_equal(actual.grid_velocity[subnormal], 0)
