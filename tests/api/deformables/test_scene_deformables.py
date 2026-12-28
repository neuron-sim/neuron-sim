"""Deformable bodies through ns.Scene, end to end on the cpu: one call per body, the same handle from
``sim.entity``, per-environment reads and writes, several bodies of one kind, and the cable (simulator only)."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.deformables import handles
from neuron_sim.errors import NotBuiltError, SceneError

NENV = 2
DOMAIN = ((-0.3, -0.3, 0.0), (0.3, 0.3, 0.6))


def _min_x(points):
    return points[:, 0] <= points[:, 0].min() + 1e-6


def _top_edge(points):
    return points[:, 1] >= points[:, 1].max() - 1e-6


def _top_corners(points):
    across = np.abs(points[:, 0] - points[:, 0].mean())
    return _top_edge(points) & (across >= across.max() - 1e-6)


# kind -> Scene keywords, add_deformable keywords, a position for each of two bodies, whether the body can be
# written on the cpu. Sizes and materials keep the explicit steps stable at the chosen time steps.
RECIPES = {
    "mpm": dict(scene=dict(dt=1e-3, integrator="euler"),
                add=dict(shape=nd.Box((0.1, 0.1, 0.1)), material=nd.MpmElastic(youngs_modulus=1e5),
                         resolution=0.025, domain=DOMAIN),
                pos=((0.0, -0.1, 0.2), (0.0, 0.1, 0.2)), writable=True),
    "sph": dict(scene=dict(dt=1e-3, integrator="euler"),
                add=dict(shape=nd.Box((0.2, 0.1, 0.2)), material=nd.SphLiquid(stiffness=1.0), resolution=0.05,
                         domain=DOMAIN),
                pos=((0.0, -0.1, 0.1), (0.0, 0.1, 0.1)), writable=True),
    "fem": dict(scene=dict(dt=1e-3),
                add=dict(shape=nd.Box((0.4, 0.1, 0.1)), material=nd.FemElastic(youngs_modulus=2e5),
                         resolution=0.05, pin=_min_x),
                pos=((0.0, -0.2, 0.5), (0.0, 0.2, 0.5)), writable=True),
    "pbd": dict(scene=dict(dt=2e-3, integrator="euler"),
                add=dict(shape=nd.Sheet((0.3, 0.3)), resolution=0.1, pin=_top_corners,
                         material=nd.PbdCloth(areal_density=1.0, stretch_compliance=0.1, area_compliance=1.0,
                                              bend_compliance=1.0, iterations=4)),
                pos=((-0.4, 0.0, 0.5), (0.4, 0.0, 0.5)), writable=True),
    "cloth": dict(scene=dict(dt=1e-3),
                  add=dict(shape=nd.Sheet((0.2, 0.2)), material=nd.Cloth(youngs_modulus=50.0, bending_stiffness=1e-6),
                           resolution=0.05, pin=_top_edge),
                  pos=((-0.3, 0.0, 1.0), (0.3, 0.0, 1.0)), writable=False),
}
KINDS = tuple(RECIPES)


def _scene(kind, count=1):
    """A scene with a ground plane and ``count`` bodies of ``kind`` named ``<kind>_<i>``."""
    recipe = RECIPES[kind]
    scene = ns.Scene(**recipe["scene"])
    scene.add_plane()
    bodies = [scene.add_deformable(kind, name=f"{kind}_{i}", pos=recipe["pos"][i], **recipe["add"])
              for i in range(count)]
    return scene, bodies


def _built(kind, count=1):
    scene, bodies = _scene(kind, count)
    sim = scene.build(nenv=NENV, device="cpu")
    return scene, sim, bodies


# --------------------------------------------------------------------------------------------- the handle

@pytest.mark.parametrize("kind", KINDS)
def test_the_handle_is_the_entity_of_the_sim(kind):
    scene, sim, (body,) = _built(kind)
    assert isinstance(body, handles.DeformableEntity) and isinstance(body, ns.DeformableEntity)
    assert body.kind == kind and body.bound and body.sim is sim
    assert sim.entity(body.name) is body
    assert scene.entity(body.name) is body
    assert body.name in sim.entities()
    assert body.name in scene.entities()


@pytest.mark.parametrize("kind", KINDS)
def test_reads_have_the_environment_axis_first(kind):
    _, sim, (body,) = _built(kind)
    positions = body.get_positions()
    assert positions.shape == (NENV, body.count, 3) and positions.dtype == np.float32
    assert_allclose(positions, np.broadcast_to(body.rest_positions, positions.shape), atol=1e-6)
    assert_array_equal(body.get_positions(env_ids=[1]), positions[1:2])
    assert_array_equal(body.get_positions(env_ids=[1, 0]), positions[::-1])
    velocities = body.get_velocities()
    assert velocities.shape == (NENV, body.count, 3)
    assert_allclose(velocities, 0.0, atol=1e-7)
    assert body.get_pos().shape == (NENV, 3)
    assert body.get_vel(env_ids=[0]).shape == (1, 3)


@pytest.mark.parametrize("kind", [kind for kind in KINDS if RECIPES[kind]["writable"]])
def test_set_positions_and_velocities_round_trip(kind):
    _, sim, (body,) = _built(kind)
    rest = body.get_positions()
    moved = rest[1] + np.array([0.0, 0.0, 0.01], dtype=np.float32)
    body.set_positions(moved[None], env_ids=[1])
    read = body.get_positions()
    assert_allclose(read[1], moved, atol=1e-6)
    assert_allclose(read[0], rest[0], atol=1e-6)
    body.set_velocities((0.0, 0.0, -0.5), env_ids=[0])
    velocities = body.get_velocities()
    assert_allclose(velocities[0], np.broadcast_to((0.0, 0.0, -0.5), (body.count, 3)), atol=1e-6)
    assert_allclose(velocities[1], 0.0, atol=1e-7)


@pytest.mark.parametrize("kind", [kind for kind in KINDS if not RECIPES[kind]["writable"]])
def test_writes_the_solver_cannot_take_say_so(kind):
    _, sim, (body,) = _built(kind)
    with pytest.raises(NotImplementedError):
        body.set_positions(body.rest_positions)
    with pytest.raises(NotImplementedError):
        body.set_velocities((0.0, 0.0, 0.0))


@pytest.mark.parametrize("kind", KINDS)
def test_scene_steps_keep_the_bodies_finite_and_the_pins_fixed(kind):
    scene, sim, (body,) = _built(kind)
    start = body.get_positions()
    scene.step(5)
    end = body.get_positions()
    assert end.shape == start.shape and np.isfinite(end).all()
    assert_allclose(end[0], end[1], atol=1e-6)                     # every environment starts alike
    if body.pinned.any():
        assert_allclose(end[:, body.pinned], start[:, body.pinned], atol=1e-6)
    assert not np.allclose(end, start)


@pytest.mark.parametrize("kind", KINDS)
def test_bodies_of_one_kind_keep_separate_slices(kind):
    _, sim, (first, second) = _built(kind, count=2)
    assert first.count == second.count
    a, b = first.get_positions(), second.get_positions()
    assert_allclose(a, np.broadcast_to(first.rest_positions, a.shape), atol=1e-6)
    assert_allclose(b, np.broadcast_to(second.rest_positions, b.shape), atol=1e-6)
    assert not np.allclose(a, b)
    assert sim.entity(first.name) is first and sim.entity(second.name) is second
    if RECIPES[kind]["writable"]:
        first.set_positions(first.rest_positions + np.array([0.0, 0.0, 0.01]))
        assert_allclose(first.get_positions(), a + np.float32(0.01) * np.array([0, 0, 1], np.float32), atol=1e-6)
        assert_allclose(second.get_positions(), b, atol=0.0)


# --------------------------------------------------------------------------------------------- the call

def test_a_plane_only_mpm_scene_builds_without_couple():
    scene = ns.Scene(dt=1e-3, integrator="euler")
    scene.add_plane()
    jelly = scene.add_deformable("mpm", nd.Box((0.1, 0.1, 0.1)), material=nd.MpmElastic(youngs_modulus=1e5),
                                 pos=(0.0, 0.0, 0.15), resolution=0.025)
    sim = scene.build(nenv=1, device="cpu")
    assert sim.entities() == ("mpm",) and sim.entity("mpm") is jelly
    assert jelly._view.topic == "mpm"
    start = jelly.get_positions()[0]
    scene.step(300)
    end = jelly.get_positions()[0]
    assert np.isfinite(end).all()
    assert end[:, 2].mean() < start[:, 2].mean() - 0.03          # it fell
    assert end[:, 2].min() > -0.05                                 # and the ground held it


def test_default_names_follow_the_kind():
    scene = ns.Scene()
    first = scene.add_deformable("FEM", nd.Box((0.2, 0.1, 0.1)), resolution=0.05)
    second = scene.add_deformable("fem", nd.Box((0.2, 0.1, 0.1)), pos=(0, 1, 0), resolution=0.05)
    assert (first.name, second.name) == ("fem", "fem_1")
    assert scene.entities() == ("fem", "fem_1")


def test_names_are_shared_with_the_rest_of_the_scene():
    scene = ns.Scene()
    scene.add_box((0.1, 0.1, 0.1), name="crate")
    with pytest.raises(SceneError, match="already used"):
        scene.add_deformable("fem", nd.Box((0.2, 0.1, 0.1)), name="crate", resolution=0.05)


def test_a_failed_call_frees_its_name():
    scene = ns.Scene()
    with pytest.raises(SceneError, match="cannot be pinned"):
        scene.add_deformable("mpm", nd.Box((0.1, 0.1, 0.1)), name="jelly", resolution=0.025, pin=[0])
    jelly = scene.add_deformable("mpm", nd.Box((0.1, 0.1, 0.1)), name="jelly", resolution=0.025)
    assert scene.entities() == ("jelly",) and jelly.name == "jelly"


@pytest.mark.parametrize("sources", [{}, {"shape": nd.Box((0.1, 0.1, 0.1)), "file": "beam.msh"}])
def test_exactly_one_source(sources):
    with pytest.raises(SceneError, match="exactly one of shape=, mesh=, file=, tets= and points="):
        ns.Scene().add_deformable("fem", resolution=0.05, **sources)


def test_mesh_arrays_are_a_source():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float) * 0.2
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    jelly = ns.Scene().add_deformable("mpm", mesh=(vertices, faces), pos=(0.0, 0.0, 0.1), resolution=0.02)
    assert jelly.count > 0
    assert np.all(jelly.rest_positions[:, 2] >= 0.1 - 1e-12)


def test_a_tetrahedral_file_is_a_source(tmp_path):
    path = tmp_path / "two.msh"
    path.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n5\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n"
                    "5 1 1 1\n$EndNodes\n$Elements\n2\n1 4 2 0 1 1 2 3 4\n2 4 2 0 1 2 3 4 5\n$EndElements\n")
    beam = ns.Scene().add_deformable("fem", file=path, scale=0.1, pos=(0.0, 0.0, 1.0))
    assert beam.count == 5 and beam.tets.shape == (2, 4)
    assert_allclose(beam.rest_positions.max(axis=0), (0.1, 0.1, 1.1))


def test_a_tetrahedral_file_given_as_mesh_points_to_file(tmp_path):
    path = tmp_path / "beam.msh"
    path.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
    scene = ns.Scene()
    with pytest.raises(SceneError, match="tetrahedral mesh file.*file="):
        scene.add_deformable("fem", mesh=path)
    assert scene.entities() == ()


def test_the_handle_describes_the_body_before_build():
    scene = ns.Scene()
    beam = scene.add_deformable("fem", nd.Box((0.2, 0.1, 0.1)), resolution=0.05, pin=_min_x)
    assert not beam.bound and beam.count == len(beam.rest_positions)
    assert beam.tets is not None and beam.pinned.sum() > 0
    assert scene.entity("fem") is beam
    with pytest.raises(NotBuiltError):
        beam.get_positions()


def test_adding_after_build_is_refused():
    scene = ns.Scene()
    scene.add_deformable("fem", nd.Box((0.2, 0.1, 0.1)), resolution=0.05)
    scene.build()
    with pytest.raises(SceneError, match="already built"):
        scene.add_deformable("fem", nd.Box((0.2, 0.1, 0.1)), resolution=0.05)


def test_a_scene_without_deformables_is_unchanged():
    scene = ns.Scene()
    scene.add_plane()
    box = scene.add_box((0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5))
    sim = scene.build()
    assert scene._deformables is None
    assert sim.entities() == ("box",)
    scene.step(3)
    assert box.get_qpos().shape == (1, 7)


def test_package_names():
    assert ns.DeformableEntity is handles.DeformableEntity
    assert ns.deformables is nd
    assert "deformables" in ns.__all__ and "DeformableEntity" in ns.__all__


# --------------------------------------------------------------------------------------------- cable

def _cable_scene():
    scene = ns.Scene(dt=1e-3)
    scene.add_plane()
    rope = scene.add_deformable("cable", nd.Polyline.line((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)), name="rope",
                                material=nd.Cable(stiffness=50.0, damping=0.5, bending_stiffness=1e-4,
                                                  linear_density=0.1),
                                resolution=0.1, pin=[0])
    return scene, rope


def test_a_cable_on_the_cpu_is_refused():
    scene, rope = _cable_scene()
    with pytest.raises(SceneError, match="simulator"):
        scene.build(device="cpu")
    with pytest.raises(SceneError, match="simulator"):          # a second try meets the same refusal
        scene.build(device="cpu")
    assert not scene.built and not rope.bound


@pytest.mark.simulator
def test_a_cable_scene_hangs_on_the_simulator():
    scene, rope = _cable_scene()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)     # the warm-up runs: sim.step binds the cable frame
        sim = scene.build(nenv=NENV, device="simulator", warmup=True)
    assert sim.entity("rope") is rope and rope.count == 6
    start = rope.get_positions()
    assert_allclose(start, np.broadcast_to(rope.rest_positions, start.shape), atol=1e-6)
    scene.step(20)
    end = rope.get_positions()
    assert np.isfinite(end).all()
    assert_array_equal(end[:, 0], start[:, 0])                     # the pinned node stays
    assert np.all(end[:, -1, 2] < start[:, -1, 2] - 5e-4)          # the free end falls
    assert_allclose(end[0], end[1], atol=1e-6)
    rope.advance(5)
    assert np.all(rope.get_positions()[:, -1, 2] < end[:, -1, 2])
    with pytest.raises(NotImplementedError):
        rope.set_positions(rope.rest_positions)


def stepped_cable(device, warmup, bind_after_each_step, steps=8):
    """The rope positions and the cable commit after ``steps`` steps of ``_cable_scene`` built on ``device``:
    ``scene.step`` one step at a time, or, with ``bind_after_each_step``, ``sim.step(1)`` and
    ``sim.solver('cable').write()`` after each step (what ``Scene.step`` did before it became one ``sim.step``)."""
    scene, rope = _cable_scene()
    sim = scene.build(nenv=NENV, device=device, warmup=warmup)
    start = rope.get_positions()
    if bind_after_each_step:
        for _ in range(steps):
            sim.step(1)
            sim.solver("cable").write()
    else:
        scene.step(steps)
    return start, rope.get_positions(), sim.solver("cable").committed()


def assert_same_cable(actual, expected):
    for got, want in zip(actual[:2], expected[:2], strict=True):
        assert_array_equal(got, want)
    for name, value in expected[2].items():
        assert_array_equal(actual[2][name], value, err_msg=name)


@pytest.mark.simulator
def test_a_free_cable_steps_alike_with_the_warm_up_and_without_a_bind_after_each_step():
    """``Scene.step(n)`` is one ``sim.step(n)``, which binds every cable frame itself: it gives the cable of a bind
    after each step bit for bit, and so does a build with the warm-up step, which runs for a free cable."""
    expected = stepped_cable("simulator", False, True)
    assert_same_cable(stepped_cable("simulator", False, False), expected)
    assert_same_cable(stepped_cable("simulator", True, False), expected)
    assert np.all(expected[1][:, -1, 2] < expected[0][:, -1, 2])


@pytest.mark.simulator
def test_a_free_cable_steps_alike_with_the_warm_up_on_trainium():
    """On trainium (launches in the NKI simulator), where ``scene.build`` warms up by default, the warm-up leaves
    nothing behind and ``Scene.step(n)`` (one resident ``sim.step(n)``, no host bind) gives a bind after each step,
    bit for bit."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        expected = stepped_cable("trainium", False, True, steps=4)
        assert_same_cable(stepped_cable("trainium", None, False, steps=4), expected)
