"""Cable builder: polylines become the grid, material bindings and controls of the cable step.

``Scene.add_deformable("cable", nd.Polyline(points), material=nd.Cable(...), resolution=0.05)`` lands here.
Every cable body of a scene is one row of one cable grid (``ns.cable.Options(target, materials, controls)``):

- the polyline is placed in the world and resampled at equal arc length, about ``resolution`` metres per
  segment (default: the placed length / 20); both end points are kept;
- the model numerics ``cable_ncable`` (number of cable bodies) and ``cable_capacity`` (node slots per cable:
  the largest node count) size the grid; a shorter cable leaves its last slots vacant;
- the target holds the nodes in material order: identities ``0 .. n - 1``, the material coordinate ``arc``
  (cumulative rest length from the first node), rest positions, the initial velocity, ``fixed`` from
  ``pin=``, per-segment rest length, mass and momentum;
- one material binding per cable, keyed by its cable identity (its slot), from :meth:`Cable.binding`;
- controls: ``inv_mass`` (``1 / node mass``, 0 on pinned nodes), ``external_force`` (node mass x model
  gravity: the step itself has no gravity), ``rest_position`` (the rest pose, for bending), the per-segment
  ``stiffness`` and ``damping`` and the per-node ``bending_stiffness`` from :meth:`Cable.controls`, ``speed``
  0 and ``min_length`` = ``max_length`` = the segment payout.

Node mass is ``linear_density`` times half of each adjacent segment, so the node masses of a cable add up to
``linear_density x length``. Rest lengths are the straight distances between the resampled nodes, so the
built cable starts unstressed and unbent.

Payout
    The cable step keeps every segment within its payout length (a unilateral projection after the
    spring-damper predictor). By default the payout is the rest length: the cable does not stretch past its
    rest length and the axial spring acts in compression only. ``max_stretch=s`` (an ``add_deformable``
    keyword) sets the payout to ``(1 + s) x`` the rest length, so the axial spring governs stretching up to
    that strain.

Devices
    The cable step runs on the simulator and on Trainium; ``device="cpu"`` is refused. The step computes in
    float32.

Stepping
    The cable advance binds one frame per step: after every step the next frame must be bound with
    ``sim.solver('cable').write()``. The view of each body does this in ``after_step``, which
    ``DeformableEntity.advance`` and ``Scene.step`` call. ``sim.step`` gives the same cable on every device: it
    binds the next frame from the last commit before a step that no bind preceded (on Trainium the resident
    program goes on from its last commit by itself). The
    scene's warm-up step is skipped (``Built.warmup`` is False). A cable tied to rigid bodies (below) needs
    none of this: its view has ``needs_after_step`` False, ``Scene.step(n)`` is one ``sim.step(n)`` and the
    warm-up runs as for other bodies. Handles read the last committed snapshot
    (``sim.solver('cable').committed()``), which before the first step is the built target.

Attachments
    ``attach=[(selector, name)]`` ties the selected nodes to a rigid body through the cable-rigid link
    (``ns.coupling.Link("cable", "rigid", ...)``), which then advances every cable of the scene (the cable
    topic is not attached on its own). Each selected node gets one tension-only link to an anchor fixed in
    the body at the node's rest position (``anchor`` is the offset from the body's centre of mass in the
    body frame). The link has the axial stiffness and damping of one segment of that cable (``EA / l``,
    ``damping / l``, ``l`` the cable's mean rest segment length) and a rest length of ``1e-3 x l``: it
    pulls the node back to the anchor and pulls the body by the same force. An entity name selects the
    entity's first (root) body; name another body of the entity to tie to it. The world body is refused (use
    ``pin=``). A mocap body, and a body fixed to one with no joint between them, are refused too, also when
    it is an entity's first body: the rigid state carries no velocity for them, so the tether damping would
    resist their motion (tie to a body with joints, or use ``pin=``). The cable-rigid link carries its grid inside its own step, so no frame binding is needed
    after a step. Node positions and velocities are read with ``sim.solver('coupling').read(...)``.

Writes
    A cable takes new node positions and velocities only as a new frame target (``write(target=...)`` of
    its solver), not node by node: the handle's ``set_positions`` and ``set_velocities`` raise
    ``NotImplementedError`` saying so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from neuron_sim.deformables import materials, samplers, shapes
from neuron_sim.deformables.bodies import Built, View, check_devices
from neuron_sim.ops.operator import Operator

if TYPE_CHECKING:
    from neuron_sim.deformables.bodies import BuildContext, DeformableBody
    from neuron_sim.deformables.rigid_surfaces import RigidBody, RigidScene
    from neuron_sim.sim import Sim

OPERATOR = Operator(
    name="build_cable",
    summary="Cable builder: polylines to the cable grid, material bindings and controls, with rigid attachments.",
    reference=(),
    kernel=(),
    static=(),
    host=("KIND", "MATERIALS", "OPTIONS", "SOURCES", "CableView", "make_geometry", "numerics", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)

KIND = "cable"
"""The deformable kind this module builds."""

MATERIALS = (materials.Cable,)
"""Accepted material classes; the first is the default."""

OPTIONS = MappingProxyType({"max_stretch": 0.0})
"""Cable keywords of ``add_deformable``: ``max_stretch`` (strain the payout allows beyond the rest length)."""

SOURCES = ("shape",)
"""A cable is made from a :class:`~shapes.Polyline` given as ``shape``."""

_DEFAULT_SEGMENTS = 20          # segments of a cable when no resolution is given
_TETHER = 1e-3                  # rest length of an attachment link, in mean segment lengths
_ADVANCED = "has not advanced"  # the cable frame owner's message when no step ran since the last bind


def _error(message: str) -> Exception:
    """A SceneError with ``message``, for the caller to raise."""
    from neuron_sim.errors import SceneError

    return SceneError(message)


# --------------------------------------------------------------------------------------------- views

class _FrameBinder:
    """Binds the next cable frame once per step, shared by the views of every cable body of a scene.

    ``bind`` may be called by every view after a step: the first call binds the frame, the others find no
    new commit and do nothing.
    """

    def bind(self, sim: Sim) -> None:
        try:
            sim.solver("cable").write()
        except RuntimeError as error:
            if _ADVANCED not in str(error):
                raise

    def __repr__(self) -> str:
        return "_FrameBinder()"


class CableView(View):
    """The nodes of one cable body: row ``cable`` of the cable grid, node slots ``0 .. count - 1``.

    Parameters
    ----------
    count : int
        Number of nodes of the body.
    cable : int
        The body's row (cable slot) in the grid.
    topic : {'cable', 'coupling'}, optional
        ``'cable'`` reads the committed snapshot of the cable solver; ``'coupling'`` reads the grid of the
        cable-rigid link.
    reason : str, optional
        What the writers say instead of writing.
    binder : optional
        The object that binds the next frame once per step, shared by the views of every cable body of a
        scene; by default a new one on the cable topic and none on the coupling topic.

    Notes
    -----
    On the cable topic, :meth:`after_step` binds the next frame (``sim.solver('cable').write()``) once per
    step for all cable bodies of the scene; on the coupling topic the link carries its grid itself and
    :meth:`after_step` does nothing.
    """

    def __init__(self, count: int, cable: int, *, topic: str = "cable", reason: str | None = None,
                 binder: _FrameBinder | None = None) -> None:
        if topic not in ("cable", "coupling"):
            raise ValueError(f"cable view: topic must be 'cable' or 'coupling', got {topic!r}")
        super().__init__(KIND, count)
        self.topic = topic
        self.cable = int(cable)
        self.reason = reason or (f"a cable takes new node positions and velocities as a new frame target: "
                                 f"sim.solver({topic!r}).write(target=...)")
        self._binder = binder if binder is not None else (_FrameBinder() if topic == "cable" else None)

    def positions(self, sim: Sim, env_ids: np.ndarray) -> np.ndarray:
        """Read the node positions from the last committed snapshot.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Returns
        -------
        numpy.ndarray
            ``(len(env_ids), count, 3)``, m, in the simulation dtype.

        Raises
        ------
        RuntimeError
            The solver's grid has no row ``cable`` with ``count`` node slots.
        """
        return self._read(sim, "position", env_ids)

    def velocities(self, sim: Sim, env_ids: np.ndarray) -> np.ndarray:
        """Read the node velocities from the last committed snapshot.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Returns
        -------
        numpy.ndarray
            ``(len(env_ids), count, 3)``, m/s, in the simulation dtype.

        Raises
        ------
        RuntimeError
            The solver's grid has no row ``cable`` with ``count`` node slots.
        """
        return self._read(sim, "velocity", env_ids)

    def set_positions(self, sim: Sim, values: np.ndarray, env_ids: np.ndarray) -> None:
        """Not available: a cable takes new node positions as a new frame target of its solver.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        values : numpy.ndarray
            ``(len(env_ids), count, 3)``, m; not used.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Raises
        ------
        NotImplementedError
            Always; the message gives ``reason``.
        """
        raise NotImplementedError(f"cable: setting positions is not available; {self.reason}")

    def set_velocities(self, sim: Sim, values: np.ndarray, env_ids: np.ndarray) -> None:
        """Not available: a cable takes new node velocities as a new frame target of its solver.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        values : numpy.ndarray
            ``(len(env_ids), count, 3)``, m/s; not used.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Raises
        ------
        NotImplementedError
            Always; the message gives ``reason``.
        """
        raise NotImplementedError(f"cable: setting velocities is not available; {self.reason}")

    @property
    def needs_after_step(self) -> bool:
        """True on the cable topic (the next frame is bound after every step); False on the coupling topic."""
        return self._binder is not None

    def after_step(self, sim: Sim) -> None:
        """Bind the next cable frame (cable topic only; once per step for every cable of the scene).

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        """
        if self._binder is not None:
            self._binder.bind(sim)

    def _read(self, sim: Sim, name: str, env_ids: np.ndarray) -> np.ndarray:
        solver = sim.solver(self.topic)
        snapshot = solver.committed(name) if self.topic == "cable" else solver.read(name)
        whole = np.asarray(snapshot[name])
        ids = np.asarray(env_ids, dtype=np.intp).reshape(-1)
        if whole.ndim != 4 or self.cable >= whole.shape[1] or self.count > whole.shape[2]:
            raise RuntimeError(f"cable view: field {name!r} of shape {whole.shape} has no row {self.cable} with "
                               f"{self.count} node slots")
        return np.array(whole[ids, self.cable, :self.count], dtype=sim.dtype)

    def __repr__(self) -> str:
        return f"CableView(count={self.count}, cable={self.cable}, topic={self.topic!r})"


# --------------------------------------------------------------------------------------------- geometry

def make_geometry(source: tuple, material: Any, placement: shapes.Placement | None, *, resolution: float | None,
                  sampler: str = "grid", seed: int = 0, options: Mapping[str, Any] | None = None
                  ) -> samplers.CablePath:
    """Place a polyline in the world and resample it into cable nodes.

    Parameters
    ----------
    source : tuple
        ``('shape', Polyline)``; any other source is refused.
    material : Cable
        Not used by the geometry.
    placement : Placement or None
        Moves the polyline into the world before it is resampled (``None``: as given).
    resolution : float or None
        Segment length in metres, in the world; ``None`` cuts the placed polyline into 20 segments.
    sampler, seed, options
        Not used by cables (the nodes sit at equal arc length).

    Returns
    -------
    CablePath
        World nodes from the first polyline point to the last, about ``resolution`` apart.

    Raises
    ------
    SceneError
        The source is not a polyline, or the resolution is not a positive number of metres.
    """
    try:
        what, value = source
    except (TypeError, ValueError):
        raise _error(f"cable: the source must be ('shape', Polyline), got {source!r}") from None
    if what != "shape" or not isinstance(value, shapes.Polyline):
        given = type(value).__name__ if what == "shape" else f"a {what}"
        raise _error(f"cable: a cable is made from a Polyline given as shape=, got {given}; "
                     "use nd.Polyline(points) or nd.Polyline.line(start, end)")
    placement = shapes.Placement() if placement is None else placement
    world = shapes.Polyline(placement.apply(value.points))
    spacing = world.length() / _DEFAULT_SEGMENTS if resolution is None else resolution
    return samplers.cable_path(world, spacing)


# --------------------------------------------------------------------------------------------- numerics

def _ordered(bodies: Sequence[DeformableBody]) -> tuple:
    """The cable bodies in index order, checked: kind, geometry, material, no couple or domain."""
    bodies = tuple(sorted(bodies, key=lambda body: body.index))
    for body in bodies:
        if body.kind != KIND:
            raise _error(f"cable builder: body {body.name!r} is of kind {body.kind!r}")
        if not isinstance(body.geometry, samplers.CablePath):
            raise _error(f"cable {body.name!r}: the geometry must be a CablePath, got {type(body.geometry).__name__}")
        if body.count < 2:
            raise _error(f"cable {body.name!r}: a cable needs at least two nodes, got {body.count}")
        if not isinstance(body.material, MATERIALS):
            raise _error(f"cable {body.name!r}: the material must be a Cable, got {type(body.material).__name__}")
        if body.couple is not None:
            raise _error(f"cable {body.name!r}: fem, cloth, pbd and cable meet rigid bodies through attachments only; "
                         "use attach=")
        if body.domain is not None:
            raise _error(f"cable {body.name!r}: domain= is for mpm and sph bodies only")
    return bodies


def numerics(bodies: Sequence[DeformableBody], context: BuildContext | None = None) -> dict[str, tuple[float, ...]]:
    """The model numerics the cable grid needs.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The cable bodies of the scene.
    context : BuildContext, optional
        The probe compile of the scene; not used by cables.

    Returns
    -------
    dict
        ``{'cable_ncable': (number of cable bodies,), 'cable_capacity': (largest node count,)}``; empty when
        there is no cable body.
    """
    bodies = _ordered(bodies)
    if not bodies:
        return {}
    return {"cable_ncable": (float(len(bodies)),), "cable_capacity": (float(max(body.count for body in bodies)),)}


def _declared(mjmodel: Any, wanted: Mapping[str, tuple[float, ...]]) -> None:
    """Check that the compiled model declares the cable numerics with the values the bodies need."""
    for name, value in wanted.items():
        try:
            data = np.asarray(mjmodel.numeric(name).data, dtype=np.float64).reshape(-1)
        except (KeyError, IndexError, ValueError, AttributeError):
            raise _error(f"cable: the model does not declare the numeric {name!r}; build the scene with "
                         "Scene.build, which declares it") from None
        if data.tolist() != list(value):
            raise _error(f"cable: the model declares {name} = {data.tolist()}, but the cable bodies need "
                         f"{list(value)}; do not declare the cable numerics by hand")


# --------------------------------------------------------------------------------------------- build

def _stretch(body: DeformableBody) -> float:
    value = body.options.get("max_stretch", OPTIONS["max_stretch"])
    try:
        stretch = float(value)
    except (TypeError, ValueError):
        raise _error(f"cable {body.name!r}: max_stretch must be a number >= 0, got {value!r}") from None
    if not np.isfinite(stretch) or stretch < 0:
        raise _error(f"cable {body.name!r}: max_stretch must be finite and >= 0, got {value!r}")
    return stretch


def _grid(bodies: tuple, context: BuildContext) -> tuple[dict, dict, dict, list]:
    """The target, material bindings, controls and the mean segment length of every cable."""
    from neuron_sim.cable.core import cable_step_state as schema
    from neuron_sim.cable.core.cable_batch_state import reference as batch

    nenv, ncable = int(context.nenv), len(bodies)
    capacity = max(body.count for body in bodies)
    real = np.float32
    gravity = np.asarray(context.gravity, dtype=np.float64).reshape(3)
    state = batch.empty(nenv, ncable, capacity, real)
    nodes, segments = (nenv, ncable, capacity), (nenv, ncable, capacity - 1)
    inv_mass = np.zeros(nodes, real)
    bending = np.zeros(nodes, real)
    external_force = np.zeros((*nodes, 3), real)
    rest_position = np.zeros((*nodes, 3), real)
    stiffness, damping, payout = (np.zeros(segments, real) for _ in range(3))
    bindings, spans = {}, []
    for slot, body in enumerate(bodies):
        material, n = body.material, body.count
        points = np.asarray(body.geometry.points, dtype=np.float64)
        chords = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if not np.all(np.isfinite(chords)) or np.any(chords <= 0):
            raise _error(f"cable {body.name!r}: two consecutive nodes coincide; use a coarser resolution")
        arc = np.concatenate(([0.0], np.cumsum(chords)))
        node_length = np.zeros(n)
        node_length[:-1] += chords / 2
        node_length[1:] += chords / 2
        hinge = node_length.copy()
        hinge[0], hinge[-1] = chords[0], chords[-1]
        node_mass = np.asarray(material.node_mass(node_length), dtype=np.float64)
        segment_mass = np.asarray(material.node_mass(chords), dtype=np.float64)
        pin = np.asarray(body.pin, dtype=bool)
        velocity = np.where(pin[:, None], 0.0, np.asarray(body.velocity, dtype=np.float64))
        per_segment = [material.controls(float(length)) for length in chords]
        mean = float(arc[-1]) / (n - 1)

        state.cable_id[:, slot] = slot
        state.node_id[:, slot, :n] = np.arange(n)
        state.arc[:, slot, :n] = arc
        state.fixed[:, slot, :n] = pin
        state.position[:, slot, :n] = points
        state.velocity[:, slot, :n] = velocity
        state.reference_length[:, slot, :n - 1] = chords
        state.mass[:, slot, :n - 1] = segment_mass
        state.momentum[:, slot, :n - 1] = segment_mass[:, None] * (velocity[:-1] + velocity[1:]) / 2

        inv_mass[:, slot, :n] = np.where(pin, 0.0, 1.0 / node_mass)
        external_force[:, slot, :n] = node_mass[:, None] * gravity
        rest_position[:, slot, :n] = points
        bending[:, slot, :n] = [material.controls(float(length))["bending_stiffness"] for length in hinge]
        stiffness[:, slot, :n - 1] = [item["stiffness"] for item in per_segment]
        damping[:, slot, :n - 1] = [item["damping"] for item in per_segment]
        payout[:, slot, :n - 1] = chords * (1.0 + _stretch(body))
        bindings[slot] = batch.Binding(**material.binding(mean))
        spans.append(mean)

    target = schema.pack(schema.Dimensions(ncable, capacity), state, length=payout.copy())
    controls = dict(inv_mass=inv_mass, external_force=external_force, rest_position=rest_position,
                    stiffness=stiffness, damping=damping, bending_stiffness=bending,
                    speed=np.zeros(segments, real), min_length=payout.copy(), max_length=payout.copy())
    return target, bindings, controls, spans


def _rigid_body(rigid: RigidScene, name: str, body: DeformableBody) -> RigidBody:
    """The rigid body an attachment names: an entity's first body, or a body by its model name."""
    if name in rigid.entities and rigid.entities[name]:
        chosen = int(rigid.entities[name][0])
    else:
        by_name = {item.name: item.body for item in rigid.bodies if item.name}
        if name not in by_name:
            raise _error(f"cable {body.name!r}: attach names {name!r}, which is neither an entity nor a body of "
                         f"the scene; entities: {sorted(rigid.entities)}; bodies: {sorted(by_name)}")
        chosen = by_name[name]
    if chosen == 0:
        raise _error(f"cable {body.name!r}: attach to the world body is not a link; use pin= to fix nodes in place")
    target = rigid.bodies[chosen]
    if target.mocap or target.mocap_driven:
        named = f"body {target.name!r}" if target.name else f"body {chosen}"
        through = f" (the first body of entity {name!r})" if name in rigid.entities else ""
        what = "a mocap body" if target.mocap else "fixed to a mocap body with no joint between them"
        raise _error(f"cable {body.name!r}: attach names {named}{through}, which is {what}; the rigid state "
                     "carries no velocity for it, so the tether damping would resist its motion. Attach to a "
                     "body with joints, or use pin=")
    return target


def _attachments(bodies: tuple, context: BuildContext, spans: list) -> tuple[tuple, dict]:
    """The link endpoints of every attached node and the per-link rest length, stiffness and damping.

    The arc coordinate of a node comes from the body's own geometry, in the float32 the cable state stores, so
    a scene with no environments (``nenv=0``) builds as well.
    """
    from neuron_sim.coupling.cable_rigid.cable_endpoint_binding import EndpointBinding
    from neuron_sim.deformables.rigid_surfaces import to_body_frame

    endpoints, rest, stiffness, damping = [], [], [], []
    for slot, body in enumerate(bodies):
        if not body.attach:
            continue
        if body.material.stiffness <= 0:
            raise _error(f"cable {body.name!r}: the attachment links take the cable's axial stiffness, which is 0; "
                         "give the Cable a positive stiffness or use pin=")
        link = body.material.controls(spans[slot])
        points = np.asarray(body.geometry.points, dtype=np.float64)
        arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        arc = arc.astype(np.float32)
        for mask, name in body.attach:
            rigid = _rigid_body(context.rigid, name, body)
            for node in np.flatnonzero(mask):
                anchor = to_body_frame(rigid, points[node])[0] - np.asarray(rigid.ipos, dtype=np.float64)
                endpoints.append(EndpointBinding(len(endpoints), slot, int(rigid.body),
                                                 tuple(float(item) for item in anchor),
                                                 coordinate=float(arc[node])))
                rest.append(_TETHER * spans[slot])
                stiffness.append(link["stiffness"])
                damping.append(link["damping"])
    shape = (int(context.nenv), len(endpoints))

    def table(values):
        return np.ascontiguousarray(np.broadcast_to(np.asarray(values, dtype=np.float32), shape))

    return tuple(endpoints), dict(link_rest_length=table(rest), link_stiffness=table(stiffness),
                                  link_damping=table(damping))


def build(bodies: Sequence[DeformableBody], context: BuildContext) -> Built:
    """Build the cable Options (or the cable-rigid link) and one view per body.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The cable bodies of the scene; they become the grid rows in index order.
    context : BuildContext
        The compiled scene; it must declare the numerics :func:`numerics` gives.

    Returns
    -------
    Built
        ``ns.cable.Options(target, materials, controls)``, or, when a body has ``attach=``,
        ``ns.coupling.Options(Link("cable", "rigid", ...))`` with ``coupled=True``; one :class:`CableView`
        per body; ``warmup=False`` for the cable topic (its frame is bound after every step), ``warmup=True``
        for the cable-rigid link (it needs no work after a step).

    Raises
    ------
    SceneError
        The device is not the simulator or Trainium, the simulation is not float32, the model numerics do not
        match the bodies, a ``max_stretch`` is not a number >= 0, or an attachment names an unknown body or the
        world body.
    """
    bodies = _ordered(bodies)
    if not bodies:
        return Built(options=(), views={}, warmup=True)
    check_devices(bodies, context, hint="A cable runs on the simulator and on trainium: build the scene with "
                                        "device='simulator' or device='trainium'.")
    if np.dtype(context.dtype) != np.dtype(np.float32):
        raise _error(f"cable: the cable step computes in float32; build the scene with dtype float32, "
                     f"got {np.dtype(context.dtype)}")
    wanted = numerics(bodies, context)
    _declared(context.mjmodel, wanted)
    target, bindings, controls, spans = _grid(bodies, context)

    if any(body.attach for body in bodies):
        from neuron_sim.coupling.solver import Link
        from neuron_sim.coupling.solver import Options as CouplingOptions

        endpoints, links = _attachments(bodies, context, spans)
        options = CouplingOptions(Link("cable", "rigid", target=target, bindings=bindings, endpoints=endpoints,
                                       **controls, **links))
        reason = ("a cable tied to rigid bodies takes new node positions and velocities as a new grid: "
                  "sim.solver('coupling').write(target=...)")
        views = {body.name: CableView(body.count, slot, topic="coupling", reason=reason)
                 for slot, body in enumerate(bodies)}
        return Built(options=(options,), views=views, coupled=True, warmup=True)

    from neuron_sim.cable.solver import Options as CableOptions

    options = CableOptions(target=target, materials=bindings, controls=controls)
    binder = _FrameBinder()
    reason = ("a cable takes new node positions and velocities as a new frame target: "
              "sim.solver('cable').write(target=...) with a grid from sim.solver('cable').committed()")
    views = {body.name: CableView(body.count, slot, topic="cable", reason=reason, binder=binder)
             for slot, body in enumerate(bodies)}
    return Built(options=(options,), views=views, coupled=False, warmup=False)
