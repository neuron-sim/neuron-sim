"""Deformable entity handles: one deformable body of a scene, read and written per environment.

``Scene.add_deformable`` returns a :class:`DeformableEntity`; after ``Scene.build`` the same handle is
bound and ``sim.entity(name)`` returns it. Its description (name, kind, material, rest shape, topology,
pinned points, attachments) works at once; reads and writes need the built simulation.

Shapes
    Every getter returns a new NumPy array in the simulation dtype with the environment axis first,
    ``(n, ...)``, where ``n`` is ``len(env_ids)`` or ``sim.nenv``. Setters accept array-likes, cast them to
    the simulation dtype and broadcast a value without the environment axis over the selected environments.

Stepping
    Some bodies need host work after each step (a cable binds its next frame);
    :meth:`DeformableEntity.advance` and ``Scene.step`` do it for every deformable body of the scene.
    ``sim.step`` gives the same result: it binds the next cable frame from the last commit before a step that
    no bind preceded.

Example::

    jelly = scene.add_deformable("mpm", nd.Box((0.2, 0.2, 0.2)), pos=(0, 0, 0.3))
    sim = scene.build(nenv=4)
    jelly.advance(100)
    x = jelly.get_positions()            # (4, jelly.count, 3)
    jelly.set_velocities((0.0, 0.0, 1.0), env_ids=[0])
"""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from neuron_sim.deformables.bodies import DeformableBody, View
from neuron_sim.ops.operator import Operator

if TYPE_CHECKING:
    from collections.abc import Sequence

    from neuron_sim.sim import Sim

OPERATOR = Operator(
    name="handles",
    summary="Handle on one deformable body: rest shape, topology and per-environment positions and velocities.",
    reference=(),
    kernel=(),
    static=(),
    host=("DeformableEntity",),
    device_entry=None,
    status="reference",
    internal=False,
)


def _copy(array: Any) -> np.ndarray | None:
    return None if array is None else np.array(array, copy=True)


class DeformableEntity:
    """Handle on one deformable body of a scene; reads and writes work after ``Scene.build``.

    Parameters
    ----------
    body : DeformableBody
        The body record made by ``Scene.add_deformable``.

    Attributes
    ----------
    _view : View or None
        How the handle reaches its slice of the solver state. The scene assembly sets it before
        ``Scene.build`` binds the handle.
    _after : list of View
        The views of every deformable body of the scene, shared by all their handles; :meth:`advance` runs
        their ``after_step`` after each step. The scene assembly sets it; it is empty otherwise.

    Notes
    -----
    Only the description (``name``, ``kind``, ``material``, ``count``, ``rest_positions``, ``edges``,
    ``faces``, ``tets``, ``pinned``, ``attachments``, ``bound``) works on an unbound handle; everything else
    raises ``NotBuiltError``.
    """

    def __init__(self, body: DeformableBody) -> None:
        if not isinstance(body, DeformableBody):
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError(f"a deformable handle needs a DeformableBody, got {type(body).__name__}")
        self._body = body
        self._sim: Sim | None = None
        self._view: View | None = None
        self._after: list[View] = []
        self._ties: tuple[tuple[int, np.ndarray], ...] | None = None
        self._ties_sim: Sim | None = None

    # ------------------------------------------------------------------ binding

    def _bind(self, sim: Sim) -> None:
        """Keep ``sim``; called by ``Scene.build`` once the assembly has set the view.

        Raises
        ------
        RuntimeError
            No view was set (a scene assembly bug).
        """
        if self._view is None:
            raise RuntimeError(f"deformable {self.name!r}: no view was set before the handle was bound")
        self._sim = sim

    def _need(self) -> Sim:
        """The bound simulation; ``NotBuiltError`` when the handle is not bound yet."""
        if self._sim is None:
            from neuron_sim.errors import NotBuiltError

            raise NotBuiltError(f"deformable {self.name!r} is not built yet; call scene.build() first")
        return self._sim

    # ------------------------------------------------------------------ description

    @property
    def name(self) -> str:
        """The entity name of the body."""
        return self._body.name

    @property
    def kind(self) -> str:
        """``'mpm'``, ``'sph'``, ``'pbd'``, ``'fem'``, ``'cloth'`` or ``'cable'``."""
        return self._body.kind

    @property
    def material(self) -> object:
        """The material the body was built with."""
        return self._body.material

    @property
    def bound(self) -> bool:
        """Whether the handle is bound to a simulation (``True`` after ``Scene.build``)."""
        return self._sim is not None

    @property
    def sim(self) -> Sim:
        """The simulation this handle reads and writes.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        """
        return self._need()

    @property
    def count(self) -> int:
        """Number of points: particles (mpm, sph, pbd particles), nodes (fem, pbd, cable) or vertices (cloth)."""
        return self._body.count

    @property
    def rest_positions(self) -> np.ndarray:
        """``(count, 3)`` float64 world positions of the points as built (a copy)."""
        return np.array(self._body.geometry.points, dtype=np.float64)

    @property
    def edges(self) -> np.ndarray | None:
        """``(e, 2)`` point index pairs, or ``None`` (a copy)."""
        return _copy(getattr(self._body.geometry, "edges", None))

    @property
    def faces(self) -> np.ndarray | None:
        """``(m, 3)`` triangles (for a tetrahedral body: its boundary, oriented outward), or ``None`` (a copy)."""
        return _copy(getattr(self._body.geometry, "faces", None))

    @property
    def tets(self) -> np.ndarray | None:
        """``(t, 4)`` tetrahedra, or ``None`` (a copy)."""
        return _copy(getattr(self._body.geometry, "tets", None))

    @property
    def pinned(self) -> np.ndarray:
        """Bool ``(count,)``: the points fixed by ``pin=`` (a copy)."""
        return np.array(self._body.pin, dtype=bool)

    @property
    def attachments(self) -> tuple[tuple[np.ndarray, str], ...]:
        """The ``attach=`` entries of the body, in the order given: ``(bool mask (count,), name)`` each.

        ``name`` is the entity or model body name the selected points are tied to. The masks are copies.
        Empty for a body without ``attach=``. Works on an unbound handle.
        """
        return tuple((np.array(mask, dtype=bool), str(name)) for mask, name in self._body.attach)

    # ------------------------------------------------------------------ state

    def get_positions(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the positions of every point.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read, in the order given; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, count, 3)``, m, world frame.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        InvalidTypeError, OutOfRangeError
            Bad ``env_ids`` (also a TypeError or an IndexError).
        """
        sim = self._need()
        ids = _env_ids(sim, env_ids)
        return self._checked(sim, self._view.positions(sim, ids), ids, "positions")

    def get_velocities(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the velocities of every point.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read, in the order given; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, count, 3)``, m/s, world frame.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        InvalidTypeError, OutOfRangeError
            Bad ``env_ids`` (also a TypeError or an IndexError).
        """
        sim = self._need()
        ids = _env_ids(sim, env_ids)
        return self._checked(sim, self._view.velocities(sim, ids), ids, "velocities")

    def set_positions(self, positions: Any, env_ids: Sequence[int] | None = None) -> None:
        """Write the positions of every point for the following steps.

        Parameters
        ----------
        positions : array-like
            ``(n, count, 3)``, or ``(count, 3)`` for the same positions in every selected environment, m.
        env_ids : sequence of int, optional
            Environments to write, in the order of the value rows; all by default.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        ShapeError
            ``positions`` does not broadcast to ``(n, count, 3)`` (also a ValueError).
        NotImplementedError
            The body's solver cannot take new positions; the message says what to do instead.
        """
        sim = self._need()
        ids = _env_ids(sim, env_ids)
        self._view.set_positions(sim, _values(sim, positions, ids.shape[0], self.count, "positions"), ids)

    def set_velocities(self, velocities: Any, env_ids: Sequence[int] | None = None) -> None:
        """Write the velocities of every point for the following steps.

        Parameters
        ----------
        velocities : array-like
            ``(n, count, 3)``, ``(count, 3)`` or ``(3,)`` (one velocity for every point), m/s.
        env_ids : sequence of int, optional
            Environments to write, in the order of the value rows; all by default.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        ShapeError
            ``velocities`` does not broadcast to ``(n, count, 3)`` (also a ValueError).
        NotImplementedError
            The body's solver cannot take new velocities; the message says what to do instead.
        """
        sim = self._need()
        ids = _env_ids(sim, env_ids)
        self._view.set_velocities(sim, _values(sim, velocities, ids.shape[0], self.count, "velocities"), ids)

    def get_pos(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the mean position of the points (their centroid, not mass weighted).

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read, in the order given; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, 3)``, m, world frame: the mean over the points of :meth:`get_positions`.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        InvalidTypeError, OutOfRangeError
            Bad ``env_ids`` (also a TypeError or an IndexError).
        """
        return self.get_positions(env_ids).mean(axis=1)

    def get_vel(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the mean velocity of the points (not mass weighted).

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read, in the order given; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, 3)``, m/s, world frame: the mean over the points of :meth:`get_velocities`.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        InvalidTypeError, OutOfRangeError
            Bad ``env_ids`` (also a TypeError or an IndexError).
        """
        return self.get_velocities(env_ids).mean(axis=1)

    def attachment_gaps(self, env_ids: Sequence[int] | None = None, *, refresh: bool = False,
                        ) -> tuple[np.ndarray, ...]:
        """Return the distance from each attached point to the point of the rigid body it is tied to.

        Each point selected by an ``attach=`` entry is tied to the point of its rigid body where it sat at
        build: its rest position, fixed in the body frame at the scene's initial pose. That tie point is now
        at ``xpos + R(xquat) @ local`` of the body, and the gap is its distance to the attached point. A
        gap near zero means the link holds the point; a growing gap means the link stretches.

        The body is the one the builder of the body's kind ties to, chosen by the builder's own function:
        for an entity name, its single root body (fem and pbd), its first body (cable) or the moving body of
        its subtree whose centre of mass is nearest to the selected points (cloth); otherwise the model body
        of that name.

        Body poses are those of the last kinematics pass: the last ``sim.forward()``, or the start of the
        last step (a step computes kinematics, then integrates). Pass ``refresh=True`` to run
        ``sim.forward()`` first, after writing a rigid state.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read, in the order given; all by default.
        refresh : bool, optional
            Run ``sim.forward()`` before reading the body poses; default False.

        Returns
        -------
        tuple of numpy.ndarray
            One ``(n, k)`` array per ``attach=`` entry, in the order of :attr:`attachments`: ``k`` is the
            number of points of that entry, in point order; metres, in the simulation dtype. An empty tuple
            when the body has no attachments.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        InvalidTypeError
            ``refresh`` is not a bool (also a TypeError), or bad ``env_ids``.
        OutOfRangeError
            Bad ``env_ids`` (also an IndexError).
        """
        sim = self._need()
        if not isinstance(refresh, (bool, np.bool_)):
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError(f"refresh must be True or False, got {refresh!r}")
        ids = _env_ids(sim, env_ids)
        attach = self._body.attach
        if not attach:
            return ()
        ties = self._tie_points(sim)
        if refresh:
            sim.forward()
        points = np.asarray(self.get_positions(ids), dtype=np.float64)
        poses = sim.read("xpos", "xquat", env_ids=ids)
        xpos = np.asarray(poses["xpos"], dtype=np.float64)
        xquat = np.asarray(poses["xquat"], dtype=np.float64)
        gaps = []
        for (mask, _), (index, local) in zip(attach, ties, strict=True):
            rotation = _rotations(xquat[:, index])                        # (n, 3, 3)
            anchors = xpos[:, index, None, :] + np.einsum("nij,kj->nki", rotation, local)
            gap = np.linalg.norm(points[:, np.asarray(mask, dtype=bool)] - anchors, axis=-1)
            gaps.append(np.asarray(gap, dtype=sim.dtype))
        return tuple(gaps)

    # ------------------------------------------------------------------ stepping

    def advance(self, n: int = 1) -> None:
        """Advance the simulation ``n`` steps, with the host work every deformable body needs after a step.

        When a deformable body of the scene needs work after each step (``View.needs_after_step``: a cable
        binds its next frame), each step is ``sim.step(1)`` followed by that work; otherwise it is one
        ``sim.step(n)``. ``Scene.step`` does the same.

        Parameters
        ----------
        n : int, optional
            Number of steps, at least 0; default 1.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        InvalidTypeError
            ``n`` is not an integer (also a TypeError).
        InvalidArgumentError
            ``n`` is negative (also a ValueError).
        """
        sim = self._need()
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral):
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError("n must be a nonnegative integer")
        if n < 0:
            from neuron_sim.errors import InvalidArgumentError

            raise InvalidArgumentError("n must be a nonnegative integer")
        after = [view for view in self._after if view.needs_after_step]
        if not after:
            if n:
                sim.step(int(n))
            return
        for _ in range(int(n)):
            sim.step(1)
            for view in after:
                view.after_step(sim)

    def __repr__(self) -> str:
        state = "built" if self._sim is not None else "not built"
        return f"DeformableEntity({self.name!r}, kind={self.kind!r}, count={self.count}, {state})"

    # ------------------------------------------------------------------ helpers

    def _tie_points(self, sim: Sim) -> tuple[tuple[int, np.ndarray], ...]:
        """``(body index, local (k, 3) float64)`` per ``attach=`` entry, computed once per bound simulation.

        The initial pose of every body comes from ``rigid_surfaces.scan`` of the scene's compiled model, the
        same record the builders tie the points with; ``local`` is the rest position of each selected point
        in the frame of its body at that pose.

        Raises
        ------
        SceneError
            The simulation keeps no compiled model, or an attachment names no entity or body of the model;
            ``Scene.build`` refuses both, so either is a scene assembly bug (also a ValueError).
        """
        if self._ties is not None and self._ties_sim is sim:
            return self._ties
        from neuron_sim.deformables import rigid_surfaces

        mjmodel = sim.mjmodel
        if mjmodel is None:
            from neuron_sim.errors import SceneError

            raise SceneError(f"deformable {self.name!r}: the simulation keeps no compiled model to place the "
                             "attachments in")
        roots = {name: tuple(spec[1]) for name, spec in sim._entity_specs.items() if spec[1]}
        rigid = rigid_surfaces.scan(mjmodel, roots)
        parents = np.asarray(mjmodel.body_parentid, dtype=np.int64)
        rest = self.rest_positions
        ties = []
        for mask, name in self._body.attach:
            selected = rest[np.asarray(mask, dtype=bool)]
            body = _tie_body(self._body, name, rigid, parents, selected)
            local = rigid_surfaces.to_body_frame(body, selected) if len(selected) else np.zeros((0, 3))
            ties.append((int(body.body), np.asarray(local, dtype=np.float64)))
        self._ties, self._ties_sim = tuple(ties), sim
        return self._ties

    def _checked(self, sim: Sim, values: Any, ids: np.ndarray, what: str) -> np.ndarray:
        """A view's result as a new ``(n, count, 3)`` array in the simulation dtype."""
        array = np.array(values, dtype=sim.dtype)
        expected = (ids.shape[0], self.count, 3)
        if array.shape != expected:
            raise RuntimeError(f"deformable {self.name!r}: the view returned {what} of shape {array.shape}, "
                               f"expected {expected}")
        return array


def _env_ids(sim: Sim, env_ids: Sequence[int] | None) -> np.ndarray:
    """``env_ids`` as an integer array, checked as ``Sim.read`` checks it; every environment for ``None``."""
    nenv = int(sim.nenv)
    if env_ids is None:
        return np.arange(nenv, dtype=np.intp)
    ids = np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError("env_ids must be a one-dimensional integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        from neuron_sim.errors import OutOfRangeError

        raise OutOfRangeError(f"env_ids out of range; nenv is {nenv}")
    return ids.astype(np.intp)


def _tie_body(body: Any, name: str, rigid: Any, parents: np.ndarray, selected: np.ndarray) -> Any:
    """The ``RigidBody`` of ``rigid`` that an ``attach=`` entry of the deformable ``body`` ties its points to.

    The choice is made by the builder of the body's kind, with the same function it uses at build, so the
    two cannot disagree: fem ``build_fem._target``, pbd ``build_pbd._attachment_body``, cloth
    ``build_cloth._rigid_body`` (with the ``selected`` rest points) and cable ``build_cable._rigid_body``.
    """
    if body.kind == "fem":
        from neuron_sim.deformables.build_fem import _target

        return _target(body, name, rigid, parents)
    if body.kind == "pbd":
        from neuron_sim.deformables.build_pbd import _attachment_body

        return _attachment_body(body, name, rigid)
    if body.kind == "cloth":
        from neuron_sim.deformables.build_cloth import _rigid_body

        return _rigid_body(rigid, name, selected, body)
    if body.kind == "cable":
        from neuron_sim.deformables.build_cable import _rigid_body

        return _rigid_body(rigid, name, body)
    from neuron_sim.errors import SceneError

    raise SceneError(f"deformable {body.name!r}: {body.kind} bodies take no attach= entries")


def _rotations(quat: np.ndarray) -> np.ndarray:
    """``(..., 3, 3)`` rotation matrices of ``(..., 4)`` quaternions ``(w, x, y, z)``, normalised first."""
    q = np.asarray(quat, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], axis=-1),
        np.stack([2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], axis=-1),
        np.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def _values(sim: Sim, value: Any, n: int, count: int, what: str) -> np.ndarray:
    """``value`` cast to the simulation dtype and broadcast to ``(n, count, 3)``; ``ShapeError`` otherwise."""
    array = np.asarray(value, dtype=sim.dtype)
    try:
        return np.array(np.broadcast_to(array, (n, count, 3)))
    except ValueError:
        from neuron_sim.errors import ShapeError

        raise ShapeError(f"{what} must have shape ({n}, {count}, 3) or ({count}, 3), got {array.shape}") from None
