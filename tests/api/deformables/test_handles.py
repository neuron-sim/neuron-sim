"""Deformable handles: description before the build, binding, per-environment reads and writes, advance."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.deformables.bodies import DeformableBody, View
from neuron_sim.deformables.handles import DeformableEntity
from neuron_sim.errors import (
    InvalidArgumentError,
    InvalidTypeError,
    NotBuiltError,
    OutOfRangeError,
    ShapeError,
)

NENV = 3
POINTS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
TETS = np.array([[0, 1, 2, 3]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])


class _View(View):
    """A view on whole-batch float64 arrays that records every call."""

    def __init__(self, events, label="view"):
        super().__init__("fem", len(POINTS))
        self.position = np.broadcast_to(POINTS, (NENV, len(POINTS), 3)).copy()
        self.velocity = np.zeros((NENV, len(POINTS), 3))
        self.events = events
        self.label = label

    def positions(self, sim, env_ids):
        self.events.append(("positions", tuple(env_ids)))
        return self.position[env_ids]

    def velocities(self, sim, env_ids):
        return self.velocity[env_ids]

    def set_positions(self, sim, values, env_ids):
        self.events.append(("set_positions", tuple(env_ids), values.dtype, values.shape))
        self.position[env_ids] = values

    def set_velocities(self, sim, values, env_ids):
        self.velocity[env_ids] = values

    needs_after_step = True

    def after_step(self, sim):
        self.events.append(("after_step", self.label))


class _Sim:
    def __init__(self, events):
        self.nenv = NENV
        self.dtype = np.dtype(np.float32)
        self.events = events

    def step(self, n=1):
        self.events.append(("step", n))


def _body(**change):
    geometry = SimpleNamespace(points=POINTS.copy(), edges=EDGES.copy(), faces=FACES.copy(), tets=TETS.copy())
    arguments = {"kind": "fem", "name": "beam", "index": 0, "geometry": geometry, "material": "steel",
                 "pin": np.array([True, False, False, False]), **change}
    return DeformableBody(**arguments)


@pytest.fixture
def events():
    return []


@pytest.fixture
def handle(events):
    entity = DeformableEntity(_body())
    entity._view = _View(events)
    entity._after = [entity._view]
    entity._bind(_Sim(events))
    return entity


# ------------------------------------------------------------------------------------------------ unbound

def test_description_works_before_the_build():
    entity = DeformableEntity(_body())
    assert entity.name == "beam" and entity.kind == "fem" and entity.material == "steel"
    assert entity.count == 4 and not entity.bound
    np.testing.assert_array_equal(entity.rest_positions, POINTS)
    np.testing.assert_array_equal(entity.edges, EDGES)
    np.testing.assert_array_equal(entity.faces, FACES)
    np.testing.assert_array_equal(entity.tets, TETS)
    assert entity.pinned.tolist() == [True, False, False, False]
    assert repr(entity) == "DeformableEntity('beam', kind='fem', count=4, not built)"


def test_description_arrays_are_copies():
    entity = DeformableEntity(_body())
    entity.rest_positions[:] = 9.0
    entity.edges[:] = 0
    entity.pinned[:] = True
    np.testing.assert_array_equal(entity.rest_positions, POINTS)
    np.testing.assert_array_equal(entity.edges, EDGES)
    assert entity.pinned.tolist() == [True, False, False, False]


def test_missing_topology_is_none():
    geometry = SimpleNamespace(points=POINTS.copy(), edges=None, faces=None, tets=None)
    entity = DeformableEntity(_body(kind="mpm", geometry=geometry, pin=None))
    assert entity.edges is None and entity.faces is None and entity.tets is None
    assert not entity.pinned.any()


@pytest.mark.parametrize("call", [
    lambda entity: entity.sim,
    lambda entity: entity.get_positions(),
    lambda entity: entity.get_velocities(),
    lambda entity: entity.set_positions(POINTS),
    lambda entity: entity.set_velocities((0, 0, 1)),
    lambda entity: entity.get_pos(),
    lambda entity: entity.get_vel(),
    lambda entity: entity.advance(),
])
def test_state_needs_the_build(call):
    entity = DeformableEntity(_body())
    with pytest.raises(NotBuiltError, match="'beam' is not built"):
        call(entity)


def test_bind_needs_a_view(events):
    entity = DeformableEntity(_body())
    with pytest.raises(RuntimeError, match="no view"):
        entity._bind(_Sim(events))
    assert not entity.bound


def test_handle_needs_a_body():
    with pytest.raises(InvalidTypeError, match="DeformableBody"):
        DeformableEntity(SimpleNamespace(name="beam"))


# ------------------------------------------------------------------------------------------------ bound

def test_bound_handle(handle):
    assert handle.bound and isinstance(handle.sim, _Sim)
    assert repr(handle) == "DeformableEntity('beam', kind='fem', count=4, built)"


def test_get_positions_every_environment(handle, events):
    positions = handle.get_positions()
    assert positions.shape == (NENV, 4, 3) and positions.dtype == np.float32
    np.testing.assert_array_equal(positions, np.broadcast_to(POINTS, (NENV, 4, 3)))
    assert events[-1] == ("positions", (0, 1, 2))


def test_get_positions_selected_environments_in_order(handle, events):
    handle._view.position[2] += 1.0
    positions = handle.get_positions(env_ids=[2, 0])
    assert positions.shape == (2, 4, 3)
    np.testing.assert_array_equal(positions[0], POINTS + 1.0)
    np.testing.assert_array_equal(positions[1], POINTS)
    assert events[-1] == ("positions", (2, 0))


def test_get_positions_is_a_copy(handle):
    positions = handle.get_positions()
    positions[:] = 5.0
    np.testing.assert_array_equal(handle._view.position[0], POINTS)


@pytest.mark.parametrize("env_ids, error", [
    ([3], OutOfRangeError),
    ([-1], OutOfRangeError),
    ([[0, 1]], InvalidTypeError),
    ([0.5], InvalidTypeError),
])
def test_bad_env_ids(handle, env_ids, error):
    with pytest.raises(error):
        handle.get_positions(env_ids=env_ids)


def test_set_positions_broadcasts_over_environments(handle, events):
    moved = POINTS + np.array([0.0, 0.0, 2.0])
    handle.set_positions(moved.tolist(), env_ids=[1, 2])
    assert events[-1] == ("set_positions", (1, 2), np.dtype(np.float32), (2, 4, 3))
    np.testing.assert_allclose(handle._view.position[1:], np.broadcast_to(moved, (2, 4, 3)))
    np.testing.assert_array_equal(handle._view.position[0], POINTS)


def test_set_positions_per_environment(handle):
    values = np.arange(NENV * 12, dtype=np.float64).reshape(NENV, 4, 3)
    handle.set_positions(values)
    np.testing.assert_allclose(handle.get_positions(), values.astype(np.float32))


@pytest.mark.parametrize("value", [np.zeros((4, 2)), np.zeros((2, 4, 3)), np.zeros((5, 3))])
def test_set_positions_wrong_shape(handle, value):
    with pytest.raises(ShapeError, match=r"\(3, 4, 3\)"):
        handle.set_positions(value)


def test_set_velocities_one_vector_for_every_point(handle):
    handle.set_velocities((0.0, 0.0, -1.0), env_ids=[0])
    velocities = handle.get_velocities()
    assert velocities.dtype == np.float32
    np.testing.assert_array_equal(velocities[0], np.tile([0.0, 0.0, -1.0], (4, 1)))
    assert not velocities[1:].any()


def test_mean_position_and_velocity(handle):
    handle.set_velocities(np.array([[1.0, 0, 0], [3.0, 0, 0], [0, 2.0, 0], [0, 2.0, 0]]))
    np.testing.assert_allclose(handle.get_pos(), np.tile(POINTS.mean(axis=0), (NENV, 1)))
    np.testing.assert_allclose(handle.get_vel(env_ids=[1]), [[1.0, 1.0, 0.0]])


def test_view_with_a_wrong_shape_is_a_bug(handle):
    handle._view.position = np.zeros((NENV, 5, 3))
    with pytest.raises(RuntimeError, match="expected"):
        handle.get_positions()


def test_writes_the_view_cannot_take_pass_through(events):
    entity = DeformableEntity(_body())
    entity._view = View("cable", 4)
    entity._bind(_Sim(events))
    with pytest.raises(NotImplementedError, match="cable"):
        entity.set_positions(POINTS)


# ------------------------------------------------------------------------------------------------ advance

def test_advance_is_one_step_call_also_when_a_view_needs_work_after_a_step(events):
    """``advance(n)`` is one ``sim.step(n)``: a free cable binds its next frame in ``sim.step`` itself
    (``Solver.before_step``), so no view's ``after_step`` runs here, whichever handle of the scene is advanced."""
    shared = []
    first, second = DeformableEntity(_body()), DeformableEntity(_body(name="sheet"))
    for entity, label in ((first, "first"), (second, "second")):
        entity._view = _View(events, label=label)
        entity._after = shared
        shared.append(entity._view)
        entity._bind(_Sim(events))
    assert all(view.needs_after_step for view in shared)
    second.advance(2)
    first.advance()
    assert events == [("step", 2), ("step", 1)]


def test_advance_zero_does_nothing(handle, events):
    events.clear()
    handle.advance(0)
    assert events == []


def test_advance_without_after_step_work_is_one_step_call(handle, events):
    handle._view.needs_after_step = False
    events.clear()
    handle.advance(3)
    assert events == [("step", 3)]


@pytest.mark.parametrize("n, error", [(-1, InvalidArgumentError), (1.5, InvalidTypeError), (True, InvalidTypeError)])
def test_advance_checks_n(handle, n, error):
    with pytest.raises(error):
        handle.advance(n)
