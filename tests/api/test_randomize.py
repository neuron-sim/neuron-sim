"""ns.randomize host functions: per-row writes into the rigid body tables, reproducible draws, refusals, persistence."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import randomize
from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, NotAttachedError, UnknownNameError
from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream

XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="base" pos="0 0 0.5">
      <freejoint/>
      <geom name="base_geom" type="box" size="0.2 0.1 0.05" mass="2"/>
      <body name="arm" pos="0.2 0 0">
        <joint name="elbow" axis="0 1 0"/>
        <geom name="arm_geom" type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="0.5"/>
      </body>
    </body>
    <body name="ball" pos="1 0 0.5">
      <freejoint/>
      <geom name="ball_geom" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

NENV = 4
TABLES = ("body_mass", "body_ipos", "body_inertia")
BASE, ARM, BALL = 1, 2, 3


def _sim(nenv=NENV, dtype=np.float64):
    return ns.Sim(XML, nenv, "cpu", dtype, options=[ns.rigid.Options(body_override=True)])


def _tables(sim):
    return sim.solver("rigid").read(*TABLES)


def _same(left, right):
    assert left.keys() == right.keys()
    for name in left:
        assert left[name].dtype == right[name].dtype, name
        assert left[name].tobytes() == right[name].tobytes(), name


def test_mass_writes_the_requested_rows_only():
    sim = _sim()
    before = _tables(sim)
    rows = randomize.mass(sim, (0.5, 1.5), env_ids=[1, 3], seed=5)
    after = _tables(sim)
    for name in TABLES:
        np.testing.assert_array_equal(after[name][[0, 2]], before[name][[0, 2]])
        np.testing.assert_array_equal(rows[name], after[name][[1, 3]])
    base = before["body_mass"][0]
    scale = after["body_mass"][[1, 3]][:, 1:] / base[1:]
    assert np.all((scale >= 0.5) & (scale <= 1.5))
    assert not np.array_equal(after["body_mass"][1], before["body_mass"][1])
    np.testing.assert_array_equal(after["body_mass"][:, 0], before["body_mass"][:, 0])
    np.testing.assert_array_equal(after["body_ipos"], before["body_ipos"])
    ratio = after["body_mass"] / np.where(before["body_mass"] > 0, before["body_mass"], 1)
    np.testing.assert_allclose(after["body_inertia"], before["body_inertia"] * ratio[..., None, None],
                               rtol=1e-12, atol=1e-15)


def test_bodies_limit_the_change_to_those_bodies():
    sim = _sim()
    before = _tables(sim)
    randomize.com(sim, (-0.05, 0.05), bodies=["ball"], seed=1)
    after = _tables(sim)
    for name in TABLES:
        np.testing.assert_array_equal(after[name][:, :BALL], before[name][:, :BALL])
    offset = after["body_ipos"][:, BALL] - before["body_ipos"][:, BALL]
    assert np.all(np.abs(offset) <= 0.05) and np.any(offset != 0)
    np.testing.assert_array_equal(after["body_mass"], before["body_mass"])


def test_a_new_call_starts_from_the_model_values():
    sim = _sim()
    randomize.mass(sim, (2.0, 3.0), seed=1)
    second = randomize.mass(sim, (1.0, 1.0), seed=1)
    np.testing.assert_array_equal(second["body_mass"], np.broadcast_to(sim._model.body_mass, (NENV, 4)))


def test_layout_of_the_draw():
    sim = _sim()
    seed, episode, low, high = 11, 3, 0.75, 1.25
    rows = randomize.inertia(sim, mass=(low, high), seed=seed, episode=episode)
    nbody = 4
    unit, _ = randomize.stream(seed, np.arange(NENV), episode, size=7 * nbody)
    scale = np.where(low == high, low, (1 - unit[:, :nbody]) * low + unit[:, :nbody] * high)
    expected = np.asarray(sim._model.body_mass, np.float64) * scale
    np.testing.assert_array_equal(rows["body_mass"][:, 1:], expected[:, 1:])


def test_same_seed_and_episode_give_the_same_values():
    first, second = _sim(), _sim()
    one = randomize.inertia(first, mass=(0.8, 1.2), com=(-0.01, 0.01), shape=(0.9, 1.1), seed=7, episode=2)
    two = randomize.inertia(second, mass=(0.8, 1.2), com=(-0.01, 0.01), shape=(0.9, 1.1), seed=7, episode=2)
    _same(one, two)
    alone = randomize.inertia(_sim(), mass=(0.8, 1.2), com=(-0.01, 0.01), shape=(0.9, 1.1), seed=7, episode=2,
                              env_ids=[2])
    _same(alone, {name: value[[2]] for name, value in one.items()})
    other = randomize.inertia(_sim(), mass=(0.8, 1.2), seed=7, episode=3)
    assert not np.array_equal(other["body_mass"], one["body_mass"])
    channel = randomize.inertia(_sim(), mass=(0.8, 1.2), com=(-0.01, 0.01), shape=(0.9, 1.1), seed=7, episode=2,
                                channel=1)
    assert not np.array_equal(channel["body_mass"], one["body_mass"])


def test_episode_per_row():
    sim = _sim()
    rows = randomize.mass(sim, seed=4, episode=np.array([0, 1, 2, 3]))
    single = randomize.mass(_sim(), seed=4, episode=2, env_ids=[2])
    np.testing.assert_array_equal(rows["body_mass"][2], single["body_mass"][0])
    with pytest.raises(InvalidArgumentError):
        randomize.mass(sim, episode=np.array([0, 1]))
    with pytest.raises(InvalidArgumentError):
        randomize.mass(sim, episode=-1)


@pytest.mark.parametrize("arguments", [
    {"shape": (-1.0, -0.5)},
    {"mass": (-2.0, -1.0)},
    {"shape": (0.0, 0.0)},
])
def test_non_physical_draws_are_refused_and_nothing_is_written(arguments):
    sim = _sim()
    before = _tables(sim)
    with pytest.raises(InvalidArgumentError, match="nothing was written"):
        randomize.inertia(sim, env_ids=[0, 2], **arguments)
    _same(_tables(sim), before)


@pytest.mark.parametrize("arguments", [
    {},
    {"mass": (1.2, 0.8)},
    {"mass": (0.8, np.inf)},
    {"com": np.zeros((2, 3))},
    {"mass": (0.8, 1.2), "env_ids": [1, 1]},
    {"mass": (0.8, 1.2), "seed": -1},
    {"mass": (0.8, 1.2), "seed": 2**32},
])
def test_bad_arguments_are_refused(arguments):
    sim = _sim()
    before = _tables(sim)
    with pytest.raises(InvalidArgumentError):
        randomize.inertia(sim, **arguments)
    _same(_tables(sim), before)


def test_unknown_body_is_refused():
    sim = _sim()
    with pytest.raises(UnknownNameError, match="nope"):
        randomize.mass(sim, bodies=["nope"])


@pytest.mark.parametrize("call", [
    lambda sim: randomize.mass(sim, bodies=1.5),
    lambda sim: randomize.com(sim, (-0.01, 0.01), bodies=np.float64(1.5)),
    lambda sim: randomize.redistribute(sim, None, [0.2]),
])
def test_bodies_that_are_not_a_name_an_id_or_a_sequence_are_refused(call):
    sim = _sim()
    before = _tables(sim)
    with pytest.raises(InvalidArgumentError, match="bodies is a body name, an id or a sequence of them"):
        call(sim)
    _same(_tables(sim), before)


def test_persist_keeps_the_values_across_reset():
    sim = _sim()
    rows = randomize.mass(sim, (0.5, 1.5), env_ids=[0, 2], seed=9)
    sim.step(2)
    sim.reset()
    after = _tables(sim)
    for name in TABLES:
        np.testing.assert_array_equal(after[name][[0, 2]], rows[name])


def test_without_persist_reset_returns_to_the_attached_values():
    sim = _sim()
    before = _tables(sim)
    randomize.mass(sim, (0.5, 1.5), env_ids=[1], seed=9, persist=False)
    assert not np.array_equal(_tables(sim)["body_mass"][1], before["body_mass"][1])
    sim.reset([1])
    _same(_tables(sim), before)


def test_persist_follows_the_last_call():
    sim = _sim()
    randomize.mass(sim, (0.5, 1.5), seed=1)
    last = randomize.mass(sim, (2.0, 3.0), seed=2)
    sim.reset()
    np.testing.assert_array_equal(_tables(sim)["body_mass"], last["body_mass"])


def test_persist_on_one_body_leaves_the_reset_values_of_the_others():
    sim = _sim()
    before = _tables(sim)
    randomize.mass(sim, (0.5, 1.5), bodies=["ball"], seed=4, persist=False)
    kept = randomize.com(sim, (-0.05, 0.05), bodies=["base"], seed=5)
    sim.reset()
    after = _tables(sim)
    for name in TABLES:
        np.testing.assert_array_equal(after[name][:, BALL], before[name][:, BALL])
        np.testing.assert_array_equal(after[name][:, ARM], before[name][:, ARM])
        np.testing.assert_array_equal(after[name][:, BASE], kept[name][:, BASE])


def test_the_step_sees_the_new_mass():
    slider = """<mujoco><option timestep="0.01" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
    <worldbody><body name="cart"><joint type="slide" axis="1 0 0"/><geom size="0.1" mass="2"/></body></worldbody>
    </mujoco>"""
    sim = ns.Sim(slider, 3, "cpu", np.float64, options=[ns.rigid.Options(body_override=True)])
    rows = randomize.mass(sim, (0.5, 2.0), seed=3)
    sim.write(qfrc_applied=np.full((3, 1), 4.0))
    sim.step()
    expected = 0.01 * 4.0 / rows["body_mass"][:, 1]
    np.testing.assert_allclose(sim.read("qvel")["qvel"][:, 0], expected, rtol=1e-10)


@pytest.mark.parametrize("call", [
    lambda sim: randomize.mass(sim),
    lambda sim: randomize.com(sim),
    lambda sim: randomize.inertia(sim, shape=(0.9, 1.1)),
    lambda sim: randomize.payload(sim, "ball", 0.5),
    lambda sim: randomize.redistribute(sim, ["base", "arm"], [0.1, -0.1]),
])
@pytest.mark.parametrize("options", [(), (ns.rigid.Options(),)])
def test_body_functions_need_the_body_override(call, options):
    sim = ns.Sim(XML, 2, "cpu", np.float64, options=options)
    with pytest.raises(NotAttachedError, match="body_override=True"):
        call(sim)


def test_payload_point_mass():
    sim = _sim()
    before = _tables(sim)
    rows = randomize.payload(sim, "ball", 0.5, pos=(0, 0, 0.3), env_ids=[1, 2])
    after = _tables(sim)
    np.testing.assert_array_equal(after["body_mass"][[1, 2], BALL], [1.5, 1.5])
    np.testing.assert_allclose(after["body_ipos"][[1, 2], BALL], [[0, 0, 0.1]] * 2, atol=1e-15)
    # parallel axis: the ball (1 kg) sits 0.1 below the new centre, the payload (0.5 kg) 0.2 above it
    shift = 1.0 * 0.1**2 + 0.5 * 0.2**2
    expected = before["body_inertia"][0, BALL] + np.diag([shift, shift, 0.0])
    np.testing.assert_allclose(after["body_inertia"][1, BALL], expected, rtol=1e-12, atol=1e-15)
    for name in TABLES:
        np.testing.assert_array_equal(after[name][[0, 3]], before[name][[0, 3]])
        np.testing.assert_array_equal(after[name][:, :BALL], before[name][:, :BALL])
        np.testing.assert_array_equal(rows[name], after[name][[1, 2]])


def test_payload_per_row_mass_and_inertia():
    sim = _sim()
    rows = randomize.payload(sim, BALL, np.array([0.1, 0.2, 0.3, 0.4]), inertia=(0.01, 0.02, 0.03))
    np.testing.assert_allclose(rows["body_mass"][:, BALL], [1.1, 1.2, 1.3, 1.4])
    base = np.asarray(sim._model.body_inertia, np.float64)[BALL]
    np.testing.assert_allclose(np.diagonal(rows["body_inertia"][:, BALL], axis1=-2, axis2=-1),
                               np.broadcast_to(base + [0.01, 0.02, 0.03], (NENV, 3)), rtol=1e-12)


@pytest.mark.parametrize("arguments", [
    {"body": "ball", "mass": 0.0},
    {"body": "ball", "mass": -1.0},
    {"body": "ball", "mass": 0.5, "inertia": np.diag([1.0, 0.1, 0.1])},
    {"body": 0, "mass": 0.5},
    {"body": "ball", "mass": np.ones(3)},
])
def test_payload_refusals_write_nothing(arguments):
    sim = _sim()
    before = _tables(sim)
    with pytest.raises(InvalidArgumentError):
        randomize.payload(sim, **arguments)
    _same(_tables(sim), before)


def test_redistribute_keeps_the_group_mass():
    sim = _sim()
    before = _tables(sim)
    rows = randomize.redistribute(sim, ["base", "arm"], [0.2, -0.2], preserve_com=False, env_ids=[0, 3])
    after = _tables(sim)
    np.testing.assert_allclose(after["body_mass"][[0, 3]][:, [BASE, ARM]], [[2.2, 0.3]] * 2, rtol=1e-12)
    ratio = after["body_mass"][0, ARM] / before["body_mass"][0, ARM]
    np.testing.assert_allclose(after["body_inertia"][0, ARM], before["body_inertia"][0, ARM] * ratio, rtol=1e-12)
    np.testing.assert_array_equal(after["body_ipos"], before["body_ipos"])
    for name in TABLES:
        np.testing.assert_array_equal(after[name][[1, 2]], before[name][[1, 2]])
        np.testing.assert_array_equal(after[name][:, BALL], before[name][:, BALL])
    assert rows.keys() == {"body_mass", "body_inertia"}


def test_redistribute_with_preserved_centre_of_mass_keeps_the_total():
    sim = _sim()
    before = _tables(sim)
    randomize.redistribute(sim, ["base", "arm"], np.array([[0.3, -0.3]] * NENV))
    after = _tables(sim)
    np.testing.assert_allclose(after["body_mass"][:, [BASE, ARM]].sum(axis=1),
                               before["body_mass"][:, [BASE, ARM]].sum(axis=1), rtol=1e-12)


ROW = "<mujoco><worldbody>" + "".join(
    f'<body name="{name}" pos="{index} 0 0"><freejoint/><geom size=".1" mass="1"/></body>'
    for index, name in enumerate("abc")) + "</worldbody></mujoco>"


def _centres(sim):
    """The mass-weighted centre (x) of the three bodies of ROW in each row, and their total mass."""
    sim.forward()
    x = sim.read("xipos")["xipos"][:, 1:, 0]
    m = sim.solver("rigid").read("body_mass")["body_mass"][:, 1:]
    return (m * x).sum(axis=1) / m.sum(axis=1), m.sum(axis=1)


@pytest.mark.parametrize("delta", [[.25, -.5, .25], [.4, -.5, .1]], ids=["even", "uneven"])
def test_redistribute_replaces_an_earlier_centre_of_mass_offset(delta):
    """Row 0 has its middle body's centre moved 0.3 m by com(); redistribute starts the group from the model's
    values (the replacement rule), so both rows keep the model's centre, 1 m, also after a reset."""
    sim = ns.Sim(ROW, 2, "cpu", np.float64, options=[ns.rigid.Options(body_override=True)])
    model = _tables(sim)
    randomize.com(sim, ((.3, .3), (0., 0.), (0., 0.)), bodies="b", env_ids=[0])
    np.testing.assert_allclose(_centres(sim)[0], [1.1, 1.], rtol=1e-12)
    randomize.redistribute(sim, list("abc"), delta)
    after = _tables(sim)
    np.testing.assert_array_equal(after["body_ipos"], model["body_ipos"])
    for label in ("after", "after reset"):
        centre, total = _centres(sim)
        np.testing.assert_allclose(centre, [1., 1.], rtol=1e-12, err_msg=label)
        np.testing.assert_allclose(total, [3., 3.], rtol=1e-12, err_msg=label)
        sim.reset()
    _same(_tables(sim), after)


def test_redistribute_without_persist_keeps_the_reset_values():
    """With persist=False the reset values stay those of the last persisting call, the com() offset here."""
    sim = ns.Sim(ROW, 2, "cpu", np.float64, options=[ns.rigid.Options(body_override=True)])
    randomize.com(sim, ((.3, .3), (0., 0.), (0., 0.)), bodies="b", env_ids=[0])
    persisted = _tables(sim)
    randomize.redistribute(sim, list("abc"), [.25, -.5, .25], persist=False)
    np.testing.assert_allclose(_centres(sim)[0], [1., 1.], rtol=1e-12)
    sim.reset()
    _same(_tables(sim), persisted)
    np.testing.assert_allclose(_centres(sim)[0], [1.1, 1.], rtol=1e-12)


def test_redistribute_infeasible_bounds_are_refused():
    sim = _sim()
    before = _tables(sim)
    with pytest.raises(InvalidArgumentError, match="nothing was written"):
        randomize.redistribute(sim, ["base", "arm"], [1.0, 1.0], lower=[3.0, 1.0], upper=[4.0, 2.0],
                               preserve_com=False)
    _same(_tables(sim), before)


def test_material_shapes_and_bounds():
    sim = _sim()
    ngeom = sim._model.ngeom
    tables = randomize.material(sim, friction=(-0.1, 0.1), solref=[[0.0, 0.01], [0.0, 0.0]],
                                solimp=np.zeros((5, 2)), seed=2)
    assert tables["geom_friction"].shape == (NENV, ngeom, 3)
    assert tables["geom_solref"].shape == (NENV, ngeom, 2)
    assert tables["geom_solimp"].shape == (NENV, ngeom, 5)
    assert all(value.dtype == np.float64 for value in tables.values())
    base = np.asarray(sim._model.geom_friction, np.float64)
    offset = tables["geom_friction"][..., 0] - base[:, 0]
    assert np.all(np.abs(offset) <= 0.1 + 1e-12)
    # one draw per row, shared by every geom
    np.testing.assert_allclose(offset, np.broadcast_to(offset[:, :1], offset.shape), atol=1e-15)


def test_material_leaves_unselected_geoms_and_the_sim_alone():
    sim = _sim()
    before = sim.read("qpos")
    tables = randomize.material(sim, friction=(0.5, 1.0), geoms=["ball_geom"], env_ids=[0, 1])
    names = sim.names("geom")
    ball = names.index("ball_geom")
    for name in ("geom_friction", "geom_solref", "geom_solimp"):
        base = np.asarray(getattr(sim._model, name), np.float64)
        others = [index for index in range(len(names)) if index != ball]
        np.testing.assert_array_equal(tables[name][:, others], np.broadcast_to(base[others], (2, *base[others].shape)))
    assert np.all(tables["geom_friction"][:, ball, 0] >= np.asarray(sim._model.geom_friction)[ball, 0] + 0.5 - 1e-12)
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], before["qpos"])


def test_material_from_a_model_needs_env_ids():
    sim = _sim()
    with pytest.raises(InvalidArgumentError, match="env_ids"):
        randomize.material(sim._model, friction=(0, 0.1))
    from_model = randomize.material(sim._model, friction=(0, 0.1), env_ids=[0, 1, 2, 3], seed=6)
    from_sim = randomize.material(sim, friction=(0, 0.1), seed=6)
    np.testing.assert_array_equal(from_model["geom_friction"], from_sim["geom_friction"])
    with pytest.raises(InvalidTypeError):
        randomize.material("scene.xml", friction=(0, 0.1))
    with pytest.raises(InvalidArgumentError):
        randomize.material(sim)
    with pytest.raises(InvalidArgumentError):
        randomize.material(sim, solref=(0, 0.1))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stream_matches_env_random_stream(dtype):
    ids = np.array([0, 5, 9, 2**32 - 1], np.uint32)
    unit, after = randomize.stream(3, ids, 2, channel=1, size=4, counts=np.array([0, 1, 2**40, 7], np.uint64),
                                   dtype=dtype)
    _, expected, expected_after = env_random_stream(3, ids, np.full(4, 2, np.uint32), 1,
                                                    np.array([0, 1, 2**40, 7], np.uint64), size=4, dtype=dtype)
    assert unit.dtype == np.dtype(dtype) and unit.shape == (4, 4)
    np.testing.assert_array_equal(unit, expected)
    np.testing.assert_array_equal(after, expected_after)
    default, _ = randomize.stream(3, ids, [2, 2, 2, 2], channel=1, size=4, dtype=dtype)
    np.testing.assert_array_equal(default[0], expected[0])


@pytest.mark.parametrize("arguments", [
    {"seed": -1, "env_ids": [0], "episodes": 0},
    {"seed": 0, "env_ids": [[0]], "episodes": 0},
    {"seed": 0, "env_ids": [0, 1], "episodes": [0, 1, 2]},
    {"seed": 0, "env_ids": [0], "episodes": 0, "size": -1},
])
def test_stream_refusals(arguments):
    with pytest.raises(InvalidArgumentError):
        randomize.stream(**arguments)
    with pytest.raises(InvalidTypeError):
        randomize.stream(0, [0], 0, dtype=np.float16)


@pytest.mark.parametrize("arguments", [
    {"seed": 1.5, "env_ids": [0], "episodes": 0},
    {"seed": True, "env_ids": [0], "episodes": 0},
    {"seed": 0, "env_ids": [0], "episodes": 0, "channel": 2**32},
    {"seed": 0, "env_ids": [0.5], "episodes": 0},
    {"seed": 0, "env_ids": [2**32], "episodes": 0},
    {"seed": 0, "env_ids": [0, 1], "episodes": 0, "counts": np.zeros(3, np.uint64)},
    {"seed": 0, "env_ids": [0], "episodes": 0, "counts": np.array([0.5])},
    {"seed": 0, "env_ids": [0], "episodes": 0, "counts": np.array([-1])},
    {"seed": 0, "env_ids": [0], "episodes": 0, "counts": np.array([True])},
])
def test_stream_refuses_bad_values_with_package_errors(arguments):
    with pytest.raises(InvalidArgumentError):
        randomize.stream(**arguments)


@pytest.mark.parametrize("arguments", [
    {"size": 1.0},
    {"size": True},
    {"dtype": "not a dtype"},
    {"dtype": np.int32},
])
def test_stream_refuses_bad_types_with_package_errors(arguments):
    with pytest.raises(InvalidTypeError):
        randomize.stream(0, [0], 0, **arguments)
