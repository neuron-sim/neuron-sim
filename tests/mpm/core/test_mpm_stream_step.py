"""The streamed elastic PIC step: block plans and the block-order model on the host, then the kernel on the simulator
against the wide step with one brick, the reference step and the block-order model, on a cube of particles.

The streamed step computes every per-particle value with the wide step's emitters, so the stencil and the integer
and boolean outputs are compared exactly. Its node sums add one block of particles after another: with one block,
with several bricks (a block is a bucket) or with another number of tile sets the order is the wide step's or the
same, and every output is compared bit for bit; otherwise the node sums and everything computed from them are
compared to a tolerance.

Tests without a marker use NumPy alone.
"""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import layout, loader
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_spatial_step import host
from neuron_sim.mpm.core.mpm_stream_step import static
from neuron_sim.mpm.core.mpm_wide_step import static as wide
from neuron_sim.types import make_data_class

ORIGIN = np.array([-.5, 0., -.25], 'f')
SPACING = np.float32(.125)
# The cube: SIDE x SIDE x SIDE particles, two per cell and axis, from node CORNER on, in a GRID node grid. Its bottom
# nodes (k = CORNER = 1) lie behind the ground plane at 1.5 spacings, so the plane pushes back; with four particles a
# side on (12, 6, 6) nodes and one row per brick, every particle is homed in the first bucket.
GRID, SIDE, CORNER = (12, 12, 12), 10, 1
# Against the reference step: the integer and boolean outputs and the history the step passes through, exactly.
PASSED = ('affine', 'plastic_ratio')
# Against the wide step: also the stencil, its weights and what the step computes from them before any node sum.
EXACT = PASSED + ('weight', 'weight_gradient', 'stress', 'pressure')


def _model(grid, nparticle, partitions=128, rows=None, buffers=None, brick_rows=None, nplane=1, stream=True,
           stored=True):
    """A model with the MPM numerics and ``partitions`` partitions per environment, stored with that P unless
    ``stored`` is False; it streams (``mpm_stream_rows`` = ``rows``, 0 for the default) unless ``stream`` is False,
    which keeps the wide step."""
    sizes = dict(nparticle=nparticle, grid_shape=' '.join(map(str, grid)), nneighbor=8, nplane=nplane,
                 partitions=partitions)
    if brick_rows is not None:
        sizes['brick_rows'] = brick_rows
    if stream:
        sizes['stream_rows'] = 0 if rows is None else rows
        if buffers is not None:
            sizes['stream_buffers'] = buffers
    numeric = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in sizes.items())
    xml = f'<mujoco><option timestep=".015625" gravity="0 0 -1"/><custom>{numeric}</custom></mujoco>'
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    return layout.with_partitions(model, partitions) if stored else model


def _cube(model, nenv=1, seed=0, side=SIDE):
    """A cube of ``side ** 3`` particles, two per cell and axis with a jitter, in the first slots; the slots after
    it hold invalid particles. One ground plane under the cube."""
    plan = state.build(model, nenv, np.float32)
    dims = plan.dimensions
    values = {name: np.zeros(shape, plan.dtypes[name]) for name, shape in plan.shapes.items()}
    data = make_data_class(values)(nenv, np.float32, **values)
    rng = np.random.default_rng(seed)
    data.grid_position[:] = ORIGIN + np.indices(dims.grid_shape, dtype='f').reshape(3, -1).T * SPACING
    data.env_id[:] = np.arange(nenv)
    data.particle_id[:] = -1
    count = side ** 3
    assert count <= dims.nparticle
    lattice = np.indices((side,) * 3, dtype='f').reshape(3, -1).T
    for env in range(nenv):
        jitter = rng.uniform(.1, .4, (count, 3)).astype('f')
        data.particle_position[env, :count] = ORIGIN + (CORNER + (lattice + jitter) / 2) * SPACING
        data.particle_valid[env, :count] = True
        data.particle_id[env, :count] = np.arange(count)
    shape = data.particle_mass.shape
    data.particle_velocity[:] = rng.uniform(-.5, .5, (*shape, 3))
    data.particle_mass[:] = rng.uniform(.5, 1.5, shape)
    data.reference_volume[:] = .001
    data.lame_lambda[:] = 10
    data.shear_modulus[:] = 5
    data.deformation_gradient[:] = np.eye(3) + rng.normal(0, .02, (*shape, 3, 3))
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


def _run(model, data):
    """One step of the model's simulator kernel, the one ``mpm_step_entry`` builds for it."""
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        actual, info = _conv.run_segment(model, data, 'mpm_step_entry')
    assert info['executed'] == 'simulator'
    return actual


def _reference(model, data):
    from neuron_sim.mpm.core.mpm_step_entry import reference

    return reference.run(model, data)


def _next(data):
    """The next frame: history carried, scratch cleared."""
    return data.replace(**{name: np.zeros_like(getattr(data, name)) for name in state.CLEAR})


def _same(plan, got, expected):
    """Every output bit for bit, NaN where the other has NaN."""
    for name in plan.binding.writes:
        assert_array_equal(getattr(got, name), getattr(expected, name), err_msg=name)


def _close(plan, got, expected, tolerance=1e-3, exact=PASSED, envs=None):
    """The fields of ``exact`` and every integer and boolean output exactly; the rest within ``tolerance`` of the
    largest finite magnitude of the field in each environment of ``envs`` (all by default), with the same NaN and
    infinity positions."""
    envs = slice(None) if envs is None else envs
    for name in plan.binding.writes:
        actual, target = getattr(got, name)[envs], getattr(expected, name)[envs]
        assert actual.shape == target.shape and actual.dtype == target.dtype, name
        if target.dtype.kind != 'f' or name in exact:
            assert_array_equal(actual, target, err_msg=name)
            continue
        for special in (np.isnan, np.isinf):
            assert_array_equal(special(actual), special(target), err_msg=name)
        finite = np.isfinite(target)
        size = np.abs(np.where(finite, target, 0)).reshape(len(target), -1).max(axis=1, initial=0.)
        bound = tolerance * size.reshape((-1,) + (1,) * (target.ndim - 1)) + np.finfo(np.float32).tiny
        error = np.abs(np.where(finite, actual.astype(np.float64) - target, 0))
        assert (error <= bound).all(), (name, float((error / bound).max()))


# Block plans (host)


@pytest.mark.parametrize('nparticle, rows, buffers, blocks, tail, sets', [
    (1000, 3, 2, 2, 2, 2), (1000, 3, 1, 2, 2, 1), (1100, 1, 2, 9, 0, 2), (1000, 8, 2, 1, 0, 1),
    (1000, 64, 2, 1, 0, 1), (1000, None, 2, 1, 0, 1), (128 * 40, None, 2, 5, 0, 2)])
def test_blocks_cover_every_particle_row(nparticle, rows, buffers, blocks, tail, sets):
    plan = static.stream(wide.bricks(GRID, nparticle, 128), rows, buffers)
    assert (plan.blocks, plan.tail, plan.sets) == (blocks, tail, sets)
    assert plan.particle_rows == -(-nparticle // 128) == plan.blocks * plan.rows + plan.tail
    assert plan.window == plan.bricks.node_rows and plan.window_step == 0
    static.check(plan)
    spans = plan.spans()
    assert [first for first, _, _ in spans] == [block * plan.rows for block in range(plan.count)]
    assert sum(rows for _, rows, _ in spans) == plan.particle_rows
    assert {window for _, _, window in spans} == {0}


def test_several_bricks_stream_one_bucket_per_block():
    bricks = wide.bricks((12, 6, 6), 512, 128, 1)
    plan = static.stream(bricks)
    assert (plan.rows, plan.blocks, plan.tail, plan.window, plan.window_step) == (1, 4, 0, bricks.window, 1)
    assert static.stream(bricks, bricks.particle_rows) == plan
    assert static.as_bricks(plan) is bricks
    assert [window for _, _, window in plan.spans()] == [0, 1, 2, 3]
    static.check(plan)
    with pytest.raises(ValueError, match='one bucket'):
        static.stream(bricks, 2)


def test_stream_refusals():
    bricks = wide.bricks(GRID, 1000, 128)
    for buffers in (0, 3, True, 1.5):
        with pytest.raises(ValueError, match='buffers'):
            static.stream(bricks, 2, buffers)
    with pytest.raises(ValueError, match='rows'):
        static.stream(bricks, -1)
    with pytest.raises(ValueError, match='particle'):
        static.stream(wide.bricks(GRID, 0, 128))
    with pytest.raises(TypeError):
        static.stream(static.stream(bricks))
    with pytest.raises(ValueError, match='bucket order'):
        static.stream(wide.bricks((12, 6, 6), 512, 128, 1, rebucket=True))


def test_settings_from_the_model():
    model = _model(GRID, 1000, rows=3, buffers=1)
    assert static.streamed(model)
    plan = static.of(model)
    assert (plan.rows, plan.buffers, plan.partitions, plan.bricks) == (3, 1, 128, wide.of(model))
    default = static.of(_model(GRID, 1000))
    assert (default.rows, default.buffers) == (static.DEFAULT_ROWS, static.DEFAULT_BUFFERS)
    wide_model = _model(GRID, 1000, stream=False)
    assert not static.streamed(wide_model) and wide.partitions(wide_model) == 128
    with pytest.raises(ValueError, match='does not stream'):
        static.of(wide_model)
    # The stream setting alone does not move a model off today's step: it needs mpm_partitions above 1.
    xml = ('<mujoco><custom><numeric name="mpm_nparticle" data="1000"/><numeric name="mpm_grid_shape" '
           'data="12 12 12"/><numeric name="mpm_nneighbor" data="8"/><numeric name="mpm_stream_rows" data="3"/>'
           '</custom></mujoco>')
    narrow = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    assert not static.streamed(narrow) and wide.partitions(narrow) == 1


def test_blocks_seen_as_bricks():
    """With one brick every block is a brick whose window is the whole grid; the tail is a full block whose rows
    past the particles are empty, and the exchange counts are the wide step's."""
    plan = static.stream(wide.bricks(GRID, 1000, 128), 3)
    blocks = static.as_bricks(plan)
    assert (blocks.count, blocks.particle_rows, blocks.rows, blocks.lead) == (3, 3, 0, 0)
    assert blocks.window == blocks.padded_rows == blocks.node_rows == plan.bricks.node_rows
    assert blocks.nnode == plan.bricks.nnode and blocks.capacity == 3 * 128
    assert blocks.count * blocks.particle_rows >= plan.particle_rows
    per, total = static.exchange_counts(plan)
    assert per == 3 * plan.bricks.node_rows
    assert total == plan.bricks.particle_rows * plan.bricks.node_rows


def test_block_order_model_against_the_reference_step():
    """The block-order model (NumPy) of a cube streamed in blocks of three rows with a tail against the step's
    reference: the node sums add in another order, so to a tolerance."""
    reference = pytest.importorskip('neuron_sim.mpm.core.mpm_stream_step.reference')
    model = _model(GRID, 1000, rows=3)
    plan, data = _cube(model, 2)
    expected = _reference(model, data)
    actual = reference.run(model, data)
    _close(plan, actual, expected)
    assert not actual.abnormal.any()
    total = data.particle_mass[data.particle_valid].astype(np.float64).sum()
    assert np.isclose(actual.grid_mass.astype(np.float64).sum(), total, rtol=1e-5)


def test_block_order_model_with_bricks_is_the_bucketed_model():
    reference = pytest.importorskip('neuron_sim.mpm.core.mpm_stream_step.reference')
    bucketed = pytest.importorskip('neuron_sim.mpm.core.mpm_spatial_step.reference')
    model = _model((12, 6, 6), 512, brick_rows=1)
    _, data = _cube(model, 1, side=4)
    data, _ = host.prepare(model, data)
    _same(state.build(model, 1, np.float32), reference.run(model, data), bucketed.run(model, data))


# The kernel (simulator)


@pytest.mark.simulator
def test_kernel_choice_and_ports():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.exchange_ops import kernel as exchange_kernel
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    wide_kernel = entry.build(_model(GRID, 1000, stream=False))
    assert 'stream_loop' not in wide_kernel.op_kinds and not hasattr(wide_kernel, 'stream')
    # A scene that fits one partition (125 particles on 7 x 7 x 9 nodes; 1,000 on 12^3 would not): with
    # mpm_stream_rows but no mpm_partitions it keeps today's one-partition kernel.
    small = loader.put_model(mujoco.MjModel.from_xml_string(
        '<mujoco><custom><numeric name="mpm_nparticle" data="125"/><numeric name="mpm_grid_shape" data="7 7 9"/>'
        '<numeric name="mpm_nneighbor" data="8"/><numeric name="mpm_stream_rows" data="3"/></custom></mujoco>'))
    assert not static.streamed(small) and wide.partitions(small) == 1
    narrow = entry.build(small)
    assert narrow.partitions == 1 and 'stream_loop' not in narrow.op_kinds
    assert not set(narrow.op_kinds) & set(exchange_kernel.OPS)
    model = _model(GRID, 1000, rows=3, buffers=2)
    kernel = entry.build(model)
    assert kernel is entry.build(model) and kernel.partitions == 128 and kernel.G == 1
    assert kernel.stream == static.of(model) and kernel.bricks == wide.of(model)
    assert kernel.op_kinds['stream_loop'] == 4                  # two loops, each the full blocks and the tail
    assert 'stream_load' not in kernel.op_kinds and kernel.body_kinds['stream_load']
    # Each body emits the wide step's particle-grid exchange for its block; the grid update stays outside.
    for kind in ('xo_scatter', 'xo_gather'):
        assert kernel.body_kinds[kind] % 2 == 0, kind
        assert kernel.op_kinds.get(kind, 0) + kernel.body_kinds[kind] // 2 == wide_kernel.op_kinds[kind], kind
    assert kernel.sbuf_estimate == kernel.live_peak + exchange_kernel.IDENTITY_BYTES <= _conv.CAPACITY
    assert kernel.input_names == wide_kernel.input_names and kernel.output_names == wide_kernel.output_names
    assert kernel.shapes == wide_kernel.shapes
    for name in kernel.input_names + kernel.output_names:
        assert kernel.placement(name) == wide_kernel.placement(name), name
    assert kernel.port_fills == {'particle_valid': 0.}
    # Two full blocks on two sets: the program holds each block once. One row per block: eight blocks in a runtime
    # loop of four iterations, the program holds two.
    assert kernel.program_instructions == dict(kernel.instructions)
    looped = entry.build(_model(GRID, 1000, rows=1, buffers=2))
    assert all(looped.program_instructions[engine] <= looped.instructions[engine] for engine in looped.instructions)
    assert looped.program_instructions['Tensor'] < looped.instructions['Tensor']


@pytest.mark.simulator
def test_streamed_working_set_does_not_grow_with_the_particles():
    """The grid stays in SBUF and the particles pass through a block at a time: the same bytes and the same program
    for 40 rows of particles as for 400."""
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    small = entry.build(_model(GRID, 128 * 40, rows=4))
    large = entry.build(_model(GRID, 128 * 400, rows=4))
    assert small.sbuf_estimate == large.sbuf_estimate
    assert large.instructions['Tensor'] > 5 * small.instructions['Tensor']
    assert large.program_instructions == small.program_instructions


@pytest.mark.simulator
@pytest.mark.parametrize('rows, buffers', [(3, 2), (3, 1), (1, 2), (8, 1)])
def test_cube_against_the_wide_step_and_the_reference(rows, buffers):
    """A cube of 1,000 particles in blocks (3 rows and a tail, on two sets or one; one row on two sets, a runtime
    loop of four iterations; all eight rows in one block): one step against the wide step with one brick and the
    reference step, then the step after it."""
    model = _model(GRID, 1000, rows=rows, buffers=buffers)
    wide_model = _model(GRID, 1000, stream=False)
    plan, data = _cube(model, 2)
    actual = _run(model, data)
    expected = _reference(model, data)
    _close(plan, actual, expected)
    assert not actual.abnormal.any() and actual.reaction.any()
    wide_step = _run(wide_model, data)
    if rows >= static.of(model).particle_rows:
        _same(plan, actual, wide_step)          # one block: the wide step's order
    else:
        _close(plan, actual, wide_step, exact=EXACT)
    _close(plan, _run(model, _next(actual)), _reference(model, _next(expected)))


@pytest.mark.simulator
def test_cube_against_the_block_order_model():
    """Blocks of three rows with a tail and leftover blocks against the NumPy model of the same order."""
    reference = pytest.importorskip('neuron_sim.mpm.core.mpm_stream_step.reference')
    model = _model(GRID, 1100, rows=1, buffers=2)
    plan, data = _cube(model, 1, seed=3)
    _close(plan, _run(model, data), reference.run(model, data))
    model = _model(GRID, 1000, rows=3, buffers=2)
    plan, data = _cube(model, 1, seed=4)
    _close(plan, _run(model, data), reference.run(model, data))


@pytest.mark.simulator
def test_tile_sets_do_not_change_the_numbers():
    plan, data = _cube(_model(GRID, 1000, rows=2), 1, seed=5)
    _same(plan, _run(_model(GRID, 1000, rows=2, buffers=2), data), _run(_model(GRID, 1000, rows=2, buffers=1), data))


@pytest.mark.simulator
def test_bricks_are_the_wide_step_bit_for_bit():
    """Four bricks: a block is a bucket and its window the brick's, so the node sums add in the wide step's order."""
    model = _model((12, 6, 6), 512, brick_rows=1, buffers=2)
    _, data = _cube(model, 2, side=4)
    data, _ = host.prepare(model, data)
    plan = state.build(model, 2, np.float32)
    actual = _run(model, data)
    _same(plan, actual, _run(_model((12, 6, 6), 512, brick_rows=1, stream=False), data))
    _close(plan, actual, _reference(model, data))
    assert not actual.abnormal.any()


@pytest.mark.simulator
def test_stray_particle_flagged_with_bricks():
    model = _model((12, 6, 6), 512, brick_rows=1)
    _, data = _cube(model, 1, side=4, seed=2)
    data, _ = host.prepare(model, data)
    victim = int(np.flatnonzero(data.particle_valid[0, :128])[0])
    data.particle_position[0, victim] = ORIGIN + (np.array([8, 2, 0], 'f') + .5) * SPACING
    actual = _run(model, data)
    flags = wide.stray(actual.node_index, actual.neighbor_valid, wide.of(model))
    assert flags[0, victim] and flags.sum() == 1
    assert_array_equal(actual.abnormal, flags)


@pytest.mark.simulator
def test_partitions_below_128():
    """32 partitions: four environments per launch, the last launch padded; a NaN mass in one environment stays in
    the nodes it reaches."""
    model = _model((8, 8, 8), 288, partitions=32, rows=2)
    plan, data = _cube(model, 5, seed=1, side=6)
    _close(plan, _run(model, data), _reference(model, data))
    poisoned = data.replace(particle_mass=data.particle_mass.copy())
    poisoned.particle_mass[3, 0] = np.nan
    actual, expected = _run(model, poisoned), _reference(model, poisoned)
    _close(plan, actual, expected, envs=[0, 1, 2, 4])
    assert_array_equal(np.isnan(actual.grid_mass[3]), np.isnan(expected.grid_mass[3]))
    assert np.isnan(actual.grid_mass[3]).sum() == 8


@pytest.mark.simulator
def test_resident_program():
    from neuron_sim.mpm.core import mpm_resident

    model = _model(GRID, 1000, rows=3)
    program = mpm_resident.build(model)
    leaf, = program.steps
    assert program.partitions == leaf.kernel.partitions == 128
    assert leaf.kernel.stream == static.of(model)
    for name, spec in program.specs.items():
        assert spec.placement == leaf.kernel.placement(name.removeprefix('next_')), name


@pytest.mark.simulator
def test_kernel_refuses_a_model_stored_with_another_partitions_count():
    from neuron_sim.mpm.core.mpm_stream_step import kernel as stream

    model = _model(GRID, 1000, rows=3)
    with pytest.raises(ValueError, match='with_partitions'):
        stream.build(_model(GRID, 1000, rows=3, stored=False))
    with pytest.raises(ValueError, match='with_partitions'):
        stream.build(layout.with_partitions(_model(GRID, 1000, rows=3, stored=False), 64))
    with pytest.raises(ValueError, match='G must be 1'):
        stream.build(model, 2)
    with pytest.raises(ValueError, match='does not stream'):
        stream.build(_model(GRID, 1000, stream=False))


@pytest.mark.simulator
def test_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``), velocity
    0, in the streamed kernel as in the reference, also through the ground plane. In environment 0 a particle of
    2**-100 kg stands a 2**-12 fraction past its base node on every axis: the node diagonally past it, which no other
    particle reaches, holds 2**-136 kg. Before the rule the kernel multiplied that momentum by a reciprocal that overflows (2026-12-28)."""
    model = _model((8, 8, 8), 288, partitions=32, rows=2)
    plan, data = _cube(model, 2, seed=1, side=6)
    lone = 0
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
    for name in ('free_velocity', 'grid_velocity', 'particle_velocity', 'particle_position'):
        assert np.isfinite(getattr(actual, name)).all(), name
    assert_array_equal(actual.free_velocity[subnormal], 0)
    assert_array_equal(actual.grid_velocity[subnormal], 0)


@pytest.mark.simulator
def test_ordered_regions_refuse_dynamic_control_flow(monkeypatch):
    """The host guard of every MPM test (``tests/mpm/conftest.py``): a rolled ``fori_loop``, a ``while_loop`` or an
    ``if_else`` on a runtime value inside ``nl.no_reorder()`` raises, as neuronx-cc refuses it ("no_reorder region
    cannot contain dynamic loops", chip day r2); the same calls outside a region, an unrolled loop and an ``if_else``
    on a Python bool inside one go through."""
    from contextlib import nullcontext

    import nki.language as nl

    from tests.support.ordered_regions import DynamicControlFlowInOrderedRegion, refuse_dynamic_control_flow

    calls = []
    monkeypatch.setattr(nl, 'no_reorder', nullcontext)
    monkeypatch.setattr(nl, 'fori_loop', lambda lower, upper, body, step=1, unroll=None: calls.append('for'))
    monkeypatch.setattr(nl, 'while_loop', lambda init, body: calls.append('while'))
    monkeypatch.setattr(nl, 'if_else', lambda cond, then, other=None: calls.append('if'))
    with refuse_dynamic_control_flow():
        nl.fori_loop(0, 2, print, unroll=False)
        nl.while_loop(1, print)
        nl.if_else(object(), print)
        with nl.no_reorder():
            nl.fori_loop(0, 2, print, unroll=True)
            nl.if_else(True, print)
            for refused in (lambda: nl.fori_loop(0, 2, print, unroll=False), lambda: nl.fori_loop(0, 2, print),
                            lambda: nl.while_loop(1, print), lambda: nl.if_else(object(), print)):
                with pytest.raises(DynamicControlFlowInOrderedRegion, match='inside nl.no_reorder'):
                    refused()
        nl.fori_loop(0, 2, print, unroll=False)
    assert calls == ['for', 'while', 'if', 'for', 'if', 'for']
