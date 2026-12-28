"""Records shared by the deformable builders: the body record, the build context, views and deferred Options.

``Scene.add_deformable`` turns each call into one :class:`DeformableBody` (all in world coordinates). At
``Scene.build`` the assembly hands the bodies of one kind, with a :class:`BuildContext` read from the
compiled model, to that kind's builder module; the builder returns a :class:`Built`: the objects for
``Sim(options=...)`` and one :class:`View` per body, through which the body's handle reads and writes its
slice of the solver state.

Selectors
    :func:`select` turns the ``pin=`` and ``attach=`` selectors of ``add_deformable`` into a boolean mask
    over the body's points: ``None`` (nothing), a boolean mask, point indices, a function of the points or
    a world box ``((lower x, y, z), (upper x, y, z))``.

Builder modules
    Every ``build_<kind>.py`` module of this package defines::

        KIND: str                                   # 'mpm', 'sph', 'pbd', 'fem', 'cloth' or 'cable'
        MATERIALS: tuple[type, ...]                 # accepted material classes (the first is the default)
        OPTIONS: Mapping[str, object]               # kind-specific add_deformable keywords -> default
        SOURCES: tuple[str, ...]                    # accepted sources: 'shape', 'mesh', 'file', 'tets', 'points'

        def make_geometry(source, material, placement, *, resolution, sampler, seed, options) -> record
            # source is ('shape', shape), ('mesh', Mesh), ('file', path), ('tets', (nodes, tets)) or
            # ('points', (points, spacing)); returns a placed samplers record. A resolution of None
            # means a default derived from the shape size (documented per kind).
        def numerics(bodies, context) -> dict[str, tuple[float, ...]]
            # MJCF custom numerics the scene must declare before its final compile ({} when none);
            # context is built from a probe compile of the same scene.
        def build(bodies, context) -> Built
            # bodies of this kind in index order. Every refusal is a SceneError whose message names the
            # body, says what is not possible and what to do instead.

    A builder fills one Options for all bodies of its kind; each body owns a contiguous slice of the node
    or particle axis, which its :class:`SliceView` indexes.

Views
    A view reads and writes the rows of one body for the environments asked for. ``env_ids`` passed to a
    view is always a one-dimensional integer array (the handle resolves ``None`` to every environment).
    Positions and velocities have the shape ``(len(env_ids), count, 3)``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import attach

if TYPE_CHECKING:
    from neuron_sim.deformables.rigid_surfaces import RigidScene
    from neuron_sim.sim import Sim

OPERATOR = Operator(
    name="bodies",
    summary="Deformable body records, point selectors, solver views and Options built when the simulation attaches.",
    reference=(),
    kernel=(),
    static=(),
    host=("KINDS", "select", "DeformableBody", "BuildContext", "check_devices", "View", "SliceView", "Built",
          "DeferredOptions"),
    device_entry=None,
    status="reference",
    internal=False,
)

KINDS = ("mpm", "sph", "pbd", "fem", "cloth", "cable")
"""Deformable kinds accepted by ``Scene.add_deformable``, in builder order."""

_WRITES = ("solver", "state", None)


# --------------------------------------------------------------------------------------------- selectors

def select(selector: Any, points: Any, what: str) -> np.ndarray:
    """Return the boolean mask of the points a selector picks.

    Parameters
    ----------
    selector : None, array-like, callable or box
        - ``None``: no point;
        - a boolean array of length ``n``: those points;
        - an integer or a one-dimensional integer array: point indices (negative indices count from the
          end; repeats are allowed);
        - a callable ``f(points) -> bool array (n,)``, called with a ``(n, 3)`` float64 copy of the points;
        - ``((lower x, y, z), (upper x, y, z))``: a world box, boundary included.
    points : array-like
        ``(n, 3)`` world positions of the body's points.
    what : str
        What the selector is for (``"pin"``, ``"attach to 'arm'"``); it starts every error message.

    Returns
    -------
    numpy.ndarray
        Bool ``(n,)``, a new array.

    Raises
    ------
    SceneError
        The selector has none of these forms, has the wrong length, an index is out of range, a box is not
        finite or has a lower corner above its upper corner, or a selector other than ``None`` picks no
        point (also a ValueError).
    """
    from neuron_sim.errors import SceneError

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise SceneError(f"{what}: the points must have shape (n, 3), got {points.shape}")
    n = points.shape[0]
    forms = ("None, a boolean mask of length n, point indices, a function of the (n, 3) points "
             "or a box ((lower x, y, z), (upper x, y, z))")
    if selector is None:
        return np.zeros(n, dtype=bool)
    if callable(selector):
        result = np.asarray(selector(points.copy()))
        if result.dtype != np.bool_ or result.shape != (n,):
            raise SceneError(f"{what}: the selector function must return a boolean array of shape ({n},), "
                             f"got dtype {result.dtype} and shape {result.shape}")
        mask = result.copy()
    else:
        if isinstance(selector, (str, bytes)):
            raise SceneError(f"{what}: expected {forms}; got the string {selector!r}")
        try:
            array = np.asarray(selector)
        except (TypeError, ValueError):
            raise SceneError(f"{what}: expected {forms}; got {type(selector).__name__}") from None
        if array.dtype == np.bool_:
            if array.shape != (n,):
                raise SceneError(f"{what}: a boolean mask must have shape ({n},), got {array.shape}")
            mask = array.copy()
        elif array.ndim == 2 and array.shape == (2, 3) and array.dtype.kind in "iuf":
            lower, upper = array.astype(np.float64)
            if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
                raise SceneError(f"{what}: the box corners must be finite, got {array.tolist()}")
            if np.any(lower > upper):
                raise SceneError(f"{what}: the box lower corner {lower.tolist()} is above its upper corner "
                                 f"{upper.tolist()} on some axis")
            mask = np.all((points >= lower) & (points <= upper), axis=1)
        elif array.ndim <= 1 and (array.dtype.kind in "iu" or array.size == 0):
            indices = np.atleast_1d(array).astype(np.int64)
            outside = indices[(indices < -n) | (indices >= n)]
            if outside.size:
                raise SceneError(f"{what}: point index {int(outside[0])} is out of range for {n} points")
            mask = np.zeros(n, dtype=bool)
            mask[indices] = True
        else:
            raise SceneError(f"{what}: expected {forms}; got an array of dtype {array.dtype} and shape "
                             f"{array.shape}")
    if not mask.any():
        raise SceneError(f"{what}: the selector picks no point of the {n}; check it against the body's "
                         "points (handle.rest_positions)")
    return mask


# --------------------------------------------------------------------------------------------- records

def _frozen(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class DeformableBody:
    """One ``Scene.add_deformable`` call, sampled and placed, in world coordinates.

    Attributes
    ----------
    kind : str
        One of :data:`KINDS`.
    name : str
        The entity name of the body in the scene.
    index : int
        Position among the bodies of the same kind, in the order they were added.
    geometry : object
        A placed samplers record (``Particles``, ``TetMesh``, ``Surface`` or ``CablePath``): it has
        ``points`` ``(n, 3)`` and ``edges``, ``faces``, ``tets`` (``None`` when absent).
    material : object
        A materials instance of this kind.
    velocity : numpy.ndarray
        ``(3,)`` float64, m/s: the initial velocity of every point in every environment.
    pin : numpy.ndarray
        Bool ``(n,)``: the fixed points; all False when none (``None`` is accepted and means none).
    attach : tuple of (numpy.ndarray, str)
        ``(bool mask (n,), entity or body name)`` per attachment to a rigid body.
    couple : None, str or tuple of str
        ``None``, ``'all'`` or the names of the entities the body meets. ``Scene.add_deformable`` accepts it
        for SPH bodies only.
    domain : tuple of numpy.ndarray or None
        ``(lower (3,), upper (3,))`` world box of the MPM grid or SPH container, or ``None``.
    options : Mapping[str, object]
        Kind-specific keywords, already checked against the builder's ``OPTIONS``.

    Arrays are copied and made read-only when the record is made.
    """

    kind: str
    name: str
    index: int
    geometry: object
    material: object
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pin: np.ndarray | None = None
    attach: tuple = ()
    couple: object = None
    domain: tuple | None = None
    options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from neuron_sim.errors import SceneError

        set_ = object.__setattr__
        if self.kind not in KINDS:
            raise SceneError(f"unknown deformable kind {self.kind!r}; kinds: {', '.join(KINDS)}")
        if not isinstance(self.name, str) or not self.name:
            raise SceneError(f"a deformable body needs a non-empty name, got {self.name!r}")
        if isinstance(self.index, bool) or not isinstance(self.index, Integral) or self.index < 0:
            raise SceneError(f"deformable {self.name!r}: index must be a nonnegative integer, got {self.index!r}")
        set_(self, "index", int(self.index))
        points = getattr(self.geometry, "points", None)
        points = None if points is None else np.asarray(points)
        if points is None or points.ndim != 2 or points.shape[1] != 3:
            shape = None if points is None else points.shape
            raise SceneError(f"deformable {self.name!r}: the geometry must have points of shape (n, 3), "
                             f"got {shape}")
        n = points.shape[0]
        velocity = np.asarray(self.velocity, dtype=np.float64)
        if velocity.shape != (3,) or not np.all(np.isfinite(velocity)):
            raise SceneError(f"deformable {self.name!r}: velocity must be three finite numbers, "
                             f"got {np.asarray(self.velocity).tolist()}")
        set_(self, "velocity", _frozen(velocity.copy()))
        pin = np.zeros(n, dtype=bool) if self.pin is None else np.asarray(self.pin)
        if pin.dtype != np.bool_ or pin.shape != (n,):
            raise SceneError(f"deformable {self.name!r}: pin must be a boolean mask of shape ({n},), "
                             f"got dtype {pin.dtype} and shape {pin.shape}")
        set_(self, "pin", _frozen(pin.copy()))
        attached = []
        for item in tuple(self.attach or ()):
            try:
                mask, target = item
            except (TypeError, ValueError):
                raise SceneError(f"deformable {self.name!r}: each attachment must be (mask, name), "
                                 f"got {item!r}") from None
            mask = np.asarray(mask)
            if mask.dtype != np.bool_ or mask.shape != (n,) or not isinstance(target, str) or not target:
                raise SceneError(f"deformable {self.name!r}: each attachment must be (bool mask ({n},), "
                                 f"entity or body name)")
            attached.append((_frozen(mask.copy()), target))
        set_(self, "attach", tuple(attached))
        couple = self.couple
        if isinstance(couple, (list, tuple)):
            if not all(isinstance(name, str) and name for name in couple):
                raise SceneError(f"deformable {self.name!r}: couple must name entities, got {couple!r}")
            couple = tuple(couple)
        elif couple is not None and couple != "all":
            raise SceneError(f"deformable {self.name!r}: couple must be None, 'all' or entity names, "
                             f"got {couple!r}")
        set_(self, "couple", couple)
        if self.domain is not None:
            try:
                lower, upper = (np.asarray(corner, dtype=np.float64) for corner in self.domain)
            except (TypeError, ValueError):
                raise SceneError(f"deformable {self.name!r}: domain must be ((lower x, y, z), "
                                 f"(upper x, y, z)), got {self.domain!r}") from None
            if (lower.shape != (3,) or upper.shape != (3,) or not np.all(np.isfinite(lower))
                    or not np.all(np.isfinite(upper)) or np.any(lower >= upper)):
                raise SceneError(f"deformable {self.name!r}: domain must be two finite corners with "
                                 f"lower < upper on every axis, got {self.domain!r}")
            set_(self, "domain", (_frozen(lower.copy()), _frozen(upper.copy())))
        set_(self, "options", MappingProxyType(dict(self.options or {})))

    @property
    def count(self) -> int:
        """Number of points (particles, nodes or vertices) of the body."""
        return int(np.asarray(self.geometry.points).shape[0])


@dataclass(frozen=True, eq=False)
class BuildContext:
    """What a builder knows about the compiled scene.

    Attributes
    ----------
    mjmodel : mujoco.MjModel
        The compiled model (the probe compile when used by ``numerics``).
    rigid : RigidScene
        The rigid geoms and bodies of the model (``rigid_surfaces.scan``).
    nenv : int
        Number of environments.
    device : str
        Internal device code: ``'reference'`` (cpu), ``'sim'`` (simulator) or ``'trn'`` (trainium).
    dtype : numpy.dtype
        Real dtype of the simulation.
    timestep : float
        Model timestep, s.
    gravity : numpy.ndarray
        ``(3,)`` model gravity, m/s^2.
    integrator : str
        ``'euler'``, ``'rk4'``, ``'implicit'`` or ``'implicitfast'``.
    """

    mjmodel: object
    rigid: RigidScene
    nenv: int
    device: str
    dtype: np.dtype
    timestep: float
    gravity: np.ndarray
    integrator: str


def check_devices(bodies: Sequence[DeformableBody], context: BuildContext, *, devices: str = "devices",
                  hint: str | Callable[[DeformableBody], str] = "") -> None:
    """Refuse the first body whose material does not run on the scene's device.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The bodies to check.
    context : BuildContext
        The compiled scene; ``context.device`` is an internal device code.
    devices : str, optional
        The material attribute that lists the public device names the body needs: ``'devices'``, or a
        narrower list such as ``Cloth.weight_devices``.
    hint : str or callable, optional
        A sentence added to the message (what to do instead), or a function of the body that returns one.

    Raises
    ------
    SceneError
        ``"<kind> body '<name>': <Class> (<model>) does not run on device '<device>'; it runs on <devices>."``
        followed by the hint.
    """
    from neuron_sim.errors import SceneError
    from neuron_sim.runtime.device_names import LONG_NAMES

    device = LONG_NAMES.get(context.device, context.device)
    for body in bodies:
        material = body.material
        allowed = tuple(getattr(material, devices, ()))
        if device in allowed:
            continue
        works = ", ".join(repr(name) for name in allowed) or "no device"
        model = getattr(material, "model", "")
        label = f"{type(material).__name__} ({model})" if model else type(material).__name__
        extra = hint(body) if callable(hint) else hint
        raise SceneError(f"{body.kind} body {body.name!r}: {label} does not run on device {device!r}; it runs on "
                         f"{works}." + (f" {extra}" if extra else ""))


# --------------------------------------------------------------------------------------------- views

class View:
    """How a deformable handle reaches its slice of a solver; builders subclass it.

    Parameters
    ----------
    kind : str
        The deformable kind, used in messages.
    count : int
        Number of points of the body.

    Notes
    -----
    Readers return ``(len(env_ids), count, 3)`` copies in the simulation dtype. Writers take values of that
    shape. The base class reads nothing and writes nothing: its ``set_*`` raise ``NotImplementedError``.
    """

    def __init__(self, kind: str, count: int) -> None:
        self.kind = str(kind)
        self.count = int(count)

    def positions(self, sim: Sim, env_ids: np.ndarray) -> np.ndarray:
        """Read the point positions.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Returns
        -------
        numpy.ndarray
            ``(len(env_ids), count, 3)``, m, a copy in the simulation dtype.

        Raises
        ------
        NotImplementedError
            The body cannot be read this way (always, on the base class).
        """
        raise NotImplementedError(f"{self.kind}: reading positions is not available for this body")

    def velocities(self, sim: Sim, env_ids: np.ndarray) -> np.ndarray:
        """Read the point velocities.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Returns
        -------
        numpy.ndarray
            ``(len(env_ids), count, 3)``, m/s, a copy in the simulation dtype.

        Raises
        ------
        NotImplementedError
            The body cannot be read this way (always, on the base class).
        """
        raise NotImplementedError(f"{self.kind}: reading velocities is not available for this body")

    def set_positions(self, sim: Sim, values: np.ndarray, env_ids: np.ndarray) -> None:
        """Write point positions for the following steps.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        values : numpy.ndarray
            ``(len(env_ids), count, 3)``, m, world frame.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Raises
        ------
        NotImplementedError
            The body cannot be written this way (always, on the base class); the message says what to do.
        """
        raise NotImplementedError(f"{self.kind}: setting positions is not available; "
                                  "rebuild the scene with the new initial shape instead")

    def set_velocities(self, sim: Sim, values: np.ndarray, env_ids: np.ndarray) -> None:
        """Write point velocities for the following steps.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        values : numpy.ndarray
            ``(len(env_ids), count, 3)``, m/s, world frame.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Raises
        ------
        NotImplementedError
            The body cannot be written this way (always, on the base class); the message says what to do.
        """
        raise NotImplementedError(f"{self.kind}: setting velocities is not available; "
                                  "pass velocity= to add_deformable instead")

    @property
    def needs_after_step(self) -> bool:
        """True when :meth:`after_step` does work after every step (a cable binds its next frame); False here."""
        return False

    def after_step(self, sim: Sim) -> None:
        """Do the host work this body needs after every step (a cable binds its next frame); nothing here.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.kind!r}, count={self.count})"


class SliceView(View):
    """A view on rows of two solver fields, picked by an index array along the node axis.

    Parameters
    ----------
    kind : str
        The deformable kind, used in messages.
    topic : str
        The solver read through ``sim.solver(topic)`` (``'mpm'``, ``'coupling'``, ...).
    position_field, velocity_field : str or None
        The solver field names; ``None`` makes that reader and writer unavailable.
    index : array-like of int
        ``(count,)``: positions along the node axis ``axis``; or ``(count, axis)``: coordinates along axes
        ``1 .. axis`` (for a node axis behind another per-environment axis, such as a cable axis). With a
        ``(count,)`` index every axis between the environment axis and ``axis`` must have length 1.
    axis : int, optional
        The node axis of the field (the environment axis is 0); default 1.
    write : {'solver', 'state', None}, optional
        How writes reach the simulation. Every write reads the whole field, replaces the rows of
        ``env_ids`` at ``index`` and writes the whole field back:

        - ``'solver'``: ``sim.solver(topic).write(**{field: whole})``;
        - ``'state'``: ``attach.write_state`` on the stored name of the field (``stored``), qualified for
          ``topic`` as ``Sim.attach`` stored it;
        - ``None``: writes raise ``NotImplementedError(reason)``.
    stored : Mapping[str, str], optional
        For ``write='state'``: solver field name -> stored state name (``'position'`` -> ``'pbd_position'``).
        A field not listed is stored under its own name.
    reason : str, optional
        For ``write=None``: why the body cannot be written and what to do instead.
    """

    def __init__(self, kind: str, topic: str, position_field: str | None, velocity_field: str | None,
                 index: Any, axis: int = 1, write: str | None = "solver", stored: Mapping[str, str] | None = None,
                 reason: str | None = None) -> None:
        index = np.asarray(index)
        if isinstance(axis, bool) or not isinstance(axis, Integral) or axis < 1:
            raise ValueError(f"{kind} view: axis must be an integer of at least 1, got {axis!r}")
        axis = int(axis)
        if index.size and index.dtype.kind not in "iu":
            raise ValueError(f"{kind} view: index must hold integers, got dtype {index.dtype}")
        index = index.astype(np.int64)
        if index.ndim == 1:
            coordinates = np.zeros((index.shape[0], axis), dtype=np.int64)
            coordinates[:, -1] = index
        elif index.ndim == 2 and index.shape[1] == axis:
            coordinates = index.copy()
        else:
            raise ValueError(f"{kind} view: index must have shape (count,) or (count, {axis}), got {index.shape}")
        if np.any(coordinates < 0):
            raise ValueError(f"{kind} view: index must be nonnegative")
        if write not in _WRITES:
            raise ValueError(f"{kind} view: write must be 'solver', 'state' or None, got {write!r}")
        super().__init__(kind, coordinates.shape[0])
        self.topic = str(topic)
        self.position_field = position_field
        self.velocity_field = velocity_field
        self.axis = axis
        self.write = write
        self.stored = MappingProxyType(dict(stored or {}))
        self.reason = reason or "this body cannot be written on this solver"
        self._flat = index.ndim == 1
        self._coordinates = _frozen(coordinates)

    @property
    def index(self) -> np.ndarray:
        """The ``(count, axis)`` coordinates of the body's points along axes ``1 .. axis`` (read-only)."""
        return self._coordinates

    def positions(self, sim: Sim, env_ids: np.ndarray) -> np.ndarray:
        """Read the body's rows of ``position_field`` from ``sim.solver(topic)``.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Returns
        -------
        numpy.ndarray
            ``(len(env_ids), count, ...)``, a copy in the simulation dtype (``(len(env_ids), count, 3)``, m, for
            a position field).

        Raises
        ------
        NotImplementedError
            The view has no position field.
        RuntimeError
            The field's shape does not fit the index.
        """
        return self._read(sim, self.position_field, "positions", env_ids)

    def velocities(self, sim: Sim, env_ids: np.ndarray) -> np.ndarray:
        """Read the body's rows of ``velocity_field`` from ``sim.solver(topic)``.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Returns
        -------
        numpy.ndarray
            ``(len(env_ids), count, ...)``, a copy in the simulation dtype (``(len(env_ids), count, 3)``, m/s,
            for a velocity field).

        Raises
        ------
        NotImplementedError
            The view has no velocity field.
        RuntimeError
            The field's shape does not fit the index.
        """
        return self._read(sim, self.velocity_field, "velocities", env_ids)

    def set_positions(self, sim: Sim, values: np.ndarray, env_ids: np.ndarray) -> None:
        """Replace the body's rows of ``position_field`` and write the whole field back, as ``write`` says.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        values : numpy.ndarray
            ``(len(env_ids), count, ...)``: the trailing axes of the field (``3`` for positions in m).
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Raises
        ------
        NotImplementedError
            The view has no position field, or it was made with ``write=None`` (the message gives ``reason``).
        ShapeError
            ``values`` does not have the shape above.
        RuntimeError
            The field's shape does not fit the index.
        """
        self._write(sim, self.position_field, "positions", values, env_ids)

    def set_velocities(self, sim: Sim, values: np.ndarray, env_ids: np.ndarray) -> None:
        """Replace the body's rows of ``velocity_field`` and write the whole field back, as ``write`` says.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        values : numpy.ndarray
            ``(len(env_ids), count, ...)``: the trailing axes of the field (``3`` for velocities in m/s).
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Raises
        ------
        NotImplementedError
            The view has no velocity field, or it was made with ``write=None`` (the message gives ``reason``).
        ShapeError
            ``values`` does not have the shape above.
        RuntimeError
            The field's shape does not fit the index.
        """
        self._write(sim, self.velocity_field, "velocities", values, env_ids)

    def __repr__(self) -> str:
        return (f"SliceView({self.kind!r}, topic={self.topic!r}, fields=({self.position_field!r}, "
                f"{self.velocity_field!r}), count={self.count}, axis={self.axis}, write={self.write!r})")

    # ------------------------------------------------------------------ helpers

    def _rows(self, array: np.ndarray, name: str) -> tuple:
        """The index tuple that picks the body's points of every row of ``array`` (field ``name``)."""
        if array.ndim < self.axis + 1:
            raise RuntimeError(f"{self.kind} view: field {name!r} has shape {array.shape}, no node axis {self.axis}")
        if self._flat:
            middle = array.shape[1:self.axis]
            if any(size != 1 for size in middle):
                raise RuntimeError(f"{self.kind} view: field {name!r} has shape {array.shape}; a (count,) index "
                                   f"needs length 1 on the axes before the node axis {self.axis}")
        extent = np.asarray(array.shape[1:self.axis + 1])
        if self.count and np.any(self._coordinates.max(axis=0) >= extent):
            raise RuntimeError(f"{self.kind} view: index out of range for field {name!r} of shape {array.shape}")
        return tuple(self._coordinates[:, j] for j in range(self.axis))

    def _read(self, sim, name, what, env_ids):
        if name is None:
            raise NotImplementedError(f"{self.kind}: reading {what} is not available for this body")
        array = np.asarray(sim.solver(self.topic).read(name, env_ids=env_ids)[name])
        picked = array[(slice(None), *self._rows(array, name))]
        return np.array(picked, dtype=sim.dtype)

    def _write(self, sim, name, what, values, env_ids):
        if name is None:
            raise NotImplementedError(f"{self.kind}: setting {what} is not available for this body")
        if self.write is None:
            raise NotImplementedError(f"{self.kind}: setting {what} is not available; {self.reason}")
        solver = sim.solver(self.topic)
        whole = np.array(solver.read(name)[name], copy=True)
        rows = self._rows(whole, name)
        ids = np.asarray(env_ids, dtype=np.intp).reshape(-1)
        values = np.asarray(values)
        expected = (ids.shape[0], self.count, *whole.shape[self.axis + 1:])
        if values.shape != expected:
            from neuron_sim.errors import ShapeError

            raise ShapeError(f"{self.kind}: {what} must have shape {expected}, got {values.shape}")
        whole[(ids[:, None], *(row[None, :] for row in rows))] = values
        if self.write == "solver":
            solver.write(**{name: whole})
        else:
            stored = self.stored.get(name, name)
            attach.write_state(sim, **attach.qualified(sim, self.topic, {stored: whole}))


# --------------------------------------------------------------------------------------------- results

@dataclass(frozen=True, eq=False)
class Built:
    """What a builder returns for all bodies of its kind.

    Attributes
    ----------
    options : tuple
        Objects for ``Sim(options=...)``: topic Options or :class:`DeferredOptions`.
    views : Mapping[str, View]
        Body name -> its view.
    coupled : bool
        True when ``options`` hold a coupling link with its own step.
    warmup : bool
        False when ``Scene.build`` must not run its warm-up step. Every builder sets True: a cable, whose
        frame is bound between steps, takes the warm-up like any body, since ``sim.step`` binds it.
    """

    options: tuple
    views: Mapping[str, View]
    coupled: bool = False
    warmup: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", tuple(self.options))
        object.__setattr__(self, "views", MappingProxyType(dict(self.views)))


def _term(term: Any) -> tuple[Any, tuple]:
    """A term as ``(name, parameters)``: a name string or an ``ops.Use``."""
    if isinstance(term, str):
        return term, ()
    return getattr(term, "name", term), tuple(getattr(term, "parameters", ()))


def _same_value(first: Any, second: Any) -> bool:
    if first is second:
        return True
    try:
        return bool(np.array_equal(np.asarray(first), np.asarray(second)))
    except (TypeError, ValueError):
        return False


def _same_terms(first: tuple, second: tuple) -> bool:
    if len(first) != len(second):
        return False
    for a, b in zip(first, second, strict=True):
        (name_a, params_a), (name_b, params_b) = _term(a), _term(b)
        if name_a != name_b or [key for key, _ in params_a] != [key for key, _ in params_b]:
            return False
        if not all(_same_value(x, y) for (_, x), (_, y) in zip(params_a, params_b, strict=True)):
            return False
    return True


def _link_keys(links: tuple) -> list[tuple]:
    """The pairs Sim.attach reads from links: sorted topics and whether the link joins attached topics."""
    return sorted((tuple(sorted(link.topics)), bool(getattr(link, "joined", False))) for link in links)


class DeferredOptions:
    """Options-like object whose arrays are built from the live Sim at attach time.

    ``Sim.attach`` reads ``topic``, ``terms`` and, for ``'coupling'``, ``links`` from this object before it
    calls :meth:`attach`; so they must be announced here and the real Options must agree.

    Parameters
    ----------
    topic : str
        The topic of the real Options.
    make : callable
        ``make(sim) -> Options`` of ``topic``, called once per attach.
    terms : tuple, optional
        The terms the real Options will carry (names or ``ops.Use``), in order.
    links : tuple, optional
        For ``'coupling'``: the links the real Options will carry (``ns.coupling.Link``; arrays not needed).

    Attributes
    ----------
    real : object or None
        The Options built by the last :meth:`attach`; ``None`` before.
    """

    def __init__(self, topic: str, make: Callable[[Any], Any], *, terms: tuple = (), links: tuple = ()) -> None:
        if not callable(make):
            raise TypeError(f"deferred {topic} options: make must be callable, got {type(make).__name__}")
        links = tuple(links or ())
        if links and topic != "coupling":
            raise ValueError(f"deferred {topic} options: only 'coupling' options carry links")
        self.topic = str(topic)
        self.make = make
        self.terms = tuple(terms or ())
        self.links = links
        self.real = None

    def attach(self, sim: Sim) -> Any:
        """Build the real Options from ``sim``, check them against what was announced and attach them.

        Parameters
        ----------
        sim : Sim
            The simulation being built; ``Sim(options=...)`` calls this once.

        Raises
        ------
        RuntimeError
            The real Options differ from the announced topic, terms or link pairs (a builder bug).
        """
        real = self.make(sim)
        topic = getattr(real, "topic", None)
        if topic != self.topic:
            raise RuntimeError(f"deferred {self.topic} options: make returned options of topic {topic!r}")
        terms = tuple(getattr(real, "terms", ()) or ())
        if not _same_terms(terms, self.terms):
            raise RuntimeError(f"deferred {self.topic} options: the built terms {[_term(t)[0] for t in terms]} "
                               f"differ from the announced {[_term(t)[0] for t in self.terms]}")
        if self.topic == "coupling":
            built, announced = _link_keys(tuple(getattr(real, "links", ()) or ())), _link_keys(self.links)
            if built != announced:
                raise RuntimeError(f"deferred coupling options: the built links {built} differ from the "
                                   f"announced {announced}")
        self.real = real
        return real.attach(sim)

    def __repr__(self) -> str:
        state = "built" if self.real is not None else "not built"
        return f"DeferredOptions({self.topic!r}, terms={len(self.terms)}, links={len(self.links)}, {state})"
