"""Cloth bodies: triangle surfaces advanced by the cloth step, alone or tied to rigid bodies.

This module is the builder of ``Scene.add_deformable("cloth", ...)``. It turns every cloth body of a scene
into one cloth model (``ns.cloth.Options``), or into the cloth-rigid coupling link when a body is attached
to a rigid body. No step is changed: the arrays are exactly what the cloth step and the link take.

Geometry (``make_geometry``)
    A :class:`~shapes.Sheet` gives a regular grid of triangles; a solid primitive (box, sphere, ...) its
    closed surface (a closed cloth shell); a :class:`~shapes.Mesh` its own triangles. ``resolution`` is the
    edge length in metres; ``None`` means the largest extent of the shape's bounds divided by 20. A mesh is
    used as given (``resolution`` does not apply). The surface must be a manifold with every triangle wound
    the same way and every vertex joined to its triangles through edges; otherwise ``SceneError``.

Model (``build``)
    - All cloth bodies of a scene form one cloth model; each body owns a contiguous run of material vertices
      and triangles, in the order the bodies were added. The node capacity equals the vertex count, so the
      cloth cannot tear.
    - Node mass: a third of ``areal_density x area`` of each triangle goes to each of its corners, so the
      masses of a body add up to ``areal_density x`` its area.
    - Membrane: the plane-stress Lamé values of ``Cloth.membrane_lame`` (from ``youngs_modulus`` in N/m and
      ``poisson_ratio``); bending, node drag and air drag from the material (``Cloth.step_keywords``). The
      cloth step takes one value of each for the whole model, so all cloth bodies of a scene must share
      them; ``areal_density`` may differ between bodies.
    - The rest shape is the shape as built: the rest angle of every hinge is its initial dihedral angle, so a
      curved surface (a sphere shell, a draped mesh) keeps its shape until a load moves it.
    - ``pin=`` marks fixed nodes; they hold their initial position and have zero velocity.
    - ``dt`` is the scene timestep. The step is explicit: a stiff or finely sampled cloth needs a small
      timestep (about ``edge length / sqrt(youngs_modulus / areal_density)`` or less).

Weight (option ``weight``, default True)
    The base cloth step has no gravity. With ``weight=True`` and a nonzero scene gravity the body force of
    the cloth is the ``cloth_mass_load`` term (``density`` = the body's ``areal_density`` on its triangles,
    ``acceleration`` = the scene gravity, ``traction`` = 0). That term runs on the Sim's device (its NumPy
    reference on ``cpu``, its kernel on the simulator). ``weight=True`` is accepted on ``cpu`` and the
    simulator only (``Cloth.weight_devices``); on trainium it is refused (pass ``weight=False`` for a
    weightless cloth).

Rigid bodies (``attach=``)
    ``attach=[(selector, name), ...]`` ties the selected vertices to a rigid body through the cloth-rigid
    coupling link (``ns.coupling.Link("cloth", "rigid", ...)``), with the attachment tables of
    ``cloth_attachment_binding``. ``name`` is an entity of the scene (the body of its subtree whose centre of
    mass is nearest to the selected vertices is used) or a model body name. Each selected vertex gets one
    spring-damper between the vertex and a point fixed in the body, placed where the vertex is at the
    initial pose. The link has no stiffness input of its own, so the spring is set from the masses and the
    timestep: the spring of a vertex of mass ``m`` on a body that carries ``n`` such springs oscillates with a
    period of :data:`ATTACHMENT_PERIOD` steps against the reduced mass of ``m`` and the body's share
    (translation and the slowest rotation counted), and is critically damped. When any cloth body attaches,
    the whole cloth model is advanced by the link, which has no weight term: every cloth body of the scene
    then needs ``weight=False`` (or a zero gravity). Bodies fixed to the world, mocap bodies and bodies fixed
    to a mocap body with no joint between them are refused (use ``pin=`` to fix points). The cloth does not collide with anything.

Reads and writes (``ClothView``)
    Positions and velocities are read from the cloth solver (or the coupling solver) and picked per
    environment by the node keys of the step (``node_id``), so the order of the step's node slots does not
    matter. The cloth solver writes positions on trainium only (between steps, history kept), so positions
    can be set there; velocities cannot be set, and nothing can be set on a cloth advanced by the cloth-rigid
    link. Use ``velocity=`` of ``add_deformable`` for initial velocities.

Float32 only: the cloth step and the link run in float32; a float64 scene is refused.
"""

from dataclasses import fields
from math import pi
from os import PathLike
from types import MappingProxyType

import numpy as np

from neuron_sim.deformables import materials, rigid_surfaces, samplers, shapes
from neuron_sim.deformables.bodies import Built, View, check_devices
from neuron_sim.ops.operator import Operator, Use

OPERATOR = Operator(
    name="build_cloth",
    summary="Builds the cloth model, its weight term and cloth-rigid attachments for the deformable cloth bodies.",
    reference=(),
    kernel=(),
    static=(),
    host=("KIND", "MATERIALS", "OPTIONS", "SOURCES", "ATTACHMENT_PERIOD", "ClothView", "make_geometry",
          "numerics", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)

KIND = "cloth"
"""The deformable kind this module builds."""

MATERIALS = (materials.Cloth,)
"""Accepted material classes (the first is the default)."""

OPTIONS = MappingProxyType({"weight": True})
"""Keywords of ``add_deformable`` for cloth and their defaults: ``weight`` turns the cloth's weight on."""

SOURCES = ("shape", "mesh")
"""Accepted sources: a shape (a Sheet or a solid primitive) or a surface mesh."""

ATTACHMENT_PERIOD = 20
"""Oscillation period, in steps, of the spring that ties an attached vertex to its rigid body."""

_DEFAULT_DIVISIONS = 20                 # default resolution: largest extent / 20
_SHARED = tuple(item.name for item in fields(materials.Cloth) if item.name != "areal_density")
_TOPOLOGY = {
    "expected consistently oriented manifold edges":
        "two neighbouring triangles are wound the same way along their shared edge; wind every triangle the "
        "same way (counter-clockwise seen from one side)",
    "disconnected initial vertex fan":
        "a vertex joins triangles that share no edge around it (two surfaces touching at one point); split "
        "that vertex",
}


def _scene_error(message):
    from neuron_sim.errors import SceneError

    return SceneError(message)


def _names(bodies):
    return ", ".join(repr(body.name) for body in bodies)


# --------------------------------------------------------------------------------------------- views

class ClothView(View):
    """Positions and velocities of one cloth body, picked from the cloth step state by node key.

    Parameters
    ----------
    topic : str
        ``'cloth'`` for a cloth advanced alone, ``'coupling'`` for one advanced by the cloth-rigid link.
    vertices : array-like of int
        ``(count,)`` material vertices of the body in the cloth model (a contiguous run).
    nvertex : int
        Number of material vertices of the whole cloth model.

    Notes
    -----
    Every read takes the node keys (``node_id``) and live node counts (``count``) of the step state, finds
    the node slot of each material vertex in each environment and picks those rows. On the ``'coupling'``
    topic the fields carry the ``cloth_`` prefix of the link. Writes: see :meth:`set_positions` and
    :meth:`set_velocities`.
    """

    def __init__(self, topic, vertices, nvertex):
        vertices = np.asarray(vertices, dtype=np.int64).reshape(-1)
        nvertex = int(nvertex)
        if topic not in ("cloth", "coupling"):
            raise ValueError(f"cloth view: topic must be 'cloth' or 'coupling', got {topic!r}")
        if vertices.size and (vertices.min() < 0 or vertices.max() >= nvertex):
            raise ValueError(f"cloth view: vertices must lie in 0..{nvertex - 1}")
        super().__init__(KIND, len(vertices))
        self.topic = topic
        self.nvertex = nvertex
        self._prefix = "cloth_" if topic == "coupling" else ""
        vertices.setflags(write=False)
        self._vertices = vertices

    @property
    def vertices(self):
        """The ``(count,)`` material vertices of the body (read-only)."""
        return self._vertices

    def positions(self, sim, env_ids):
        """Read the vertex positions.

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
        """
        return self._pick(sim, "position", env_ids)[0]

    def velocities(self, sim, env_ids):
        """Read the vertex velocities.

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
        """
        return self._pick(sim, "velocity", env_ids)[0]

    def set_positions(self, sim, values, env_ids):
        """Prescribe vertex positions for the following steps.

        Available on trainium for a cloth advanced alone: the cloth solver writes positions there and keeps
        the history of the step. Elsewhere ``NotImplementedError`` says why.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        values : array_like
            ``(len(env_ids), count, 3)``, m, world frame.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Raises
        ------
        NotImplementedError
            The cloth is attached to rigid bodies, or the device is not trainium.
        ShapeError
            ``values`` does not have the shape above.
        """
        if self.topic == "coupling":
            raise NotImplementedError("cloth: setting positions is not available on a cloth attached to rigid "
                                      "bodies; the cloth-rigid link takes no position writes. Rebuild the scene "
                                      "with the new initial shape instead")
        if getattr(sim, "_device", None) != "trn":
            raise NotImplementedError("cloth: setting positions is available on trainium only, where the cloth "
                                      "solver writes them between steps; on cpu and the simulator rebuild the "
                                      "scene with the new initial shape instead")
        ids = np.asarray(env_ids, dtype=np.intp).reshape(-1)
        values = np.asarray(values)
        if values.shape != (len(ids), self.count, 3):
            from neuron_sim.errors import ShapeError

            raise ShapeError(f"cloth: positions must have shape {(len(ids), self.count, 3)}, got {values.shape}")
        _, state, slots = self._pick(sim, "position", ids)
        whole = np.array(state, dtype=np.float32, copy=True)
        whole[np.arange(len(ids))[:, None], slots] = values
        sim.solver("cloth").write(env_ids=ids, position=whole)

    def set_velocities(self, sim, values, env_ids):
        """Not available: the cloth solver and the cloth-rigid link take no velocity writes.

        Parameters
        ----------
        sim : Sim
            The simulation the handle is bound to.
        values : array_like
            ``(len(env_ids), count, 3)``, m/s; not used.
        env_ids : numpy.ndarray of int
            Environments, in the order of the result; already checked by the handle.

        Raises
        ------
        NotImplementedError
            Always; the message points to ``velocity=`` of ``Scene.add_deformable``.
        """
        raise NotImplementedError("cloth: setting velocities is not available; the cloth step takes no velocity "
                                  "writes. Pass velocity= to add_deformable for an initial velocity")

    def __repr__(self):
        return f"ClothView(topic={self.topic!r}, count={self.count}, nvertex={self.nvertex})"

    def _pick(self, sim, name, env_ids):
        """``(picked (n, count, 3) in sim dtype, whole field rows (n, slots, 3), slots (n, count))``."""
        position, node_id, count = (self._prefix + key for key in (name, "node_id", "count"))
        state = sim.solver(self.topic).read(position, node_id, count, env_ids=env_ids)
        values = np.asarray(state[position])
        keys = np.asarray(state[node_id])[..., 0]
        live = np.arange(keys.shape[1])[None, :] < np.asarray(state[count]).reshape(-1, 1)
        live &= (keys >= 0) & (keys < self.nvertex)
        rows, columns = np.nonzero(live)
        lookup = np.full((keys.shape[0], self.nvertex), -1, dtype=np.int64)
        lookup[rows, keys[rows, columns]] = columns
        slots = lookup[:, self._vertices]
        if np.any(slots < 0):
            raise RuntimeError("cloth view: a vertex of the body has no live node slot in the cloth state")
        picked = values[np.arange(len(values))[:, None], slots]
        return np.array(picked, dtype=sim.dtype), values, slots


# --------------------------------------------------------------------------------------------- geometry

def _spacing(shape, resolution):
    """The edge length in metres: ``resolution``, or the largest extent of the shape / 20."""
    if resolution is None:
        lower, upper = (np.asarray(bound, dtype=np.float64).reshape(3) for bound in shape.bounds())
        extent = float(np.max(upper - lower))
        if not np.isfinite(extent) or extent <= 0:
            raise _scene_error(f"cloth: cannot derive a resolution from a {type(shape).__name__} of extent "
                               f"{extent!r}; pass resolution= in metres")
        return extent / _DEFAULT_DIVISIONS
    try:
        spacing = float(resolution)
    except (TypeError, ValueError):
        raise _scene_error(f"cloth: resolution must be an edge length in metres, got {resolution!r}") from None
    if not np.isfinite(spacing) or spacing <= 0:
        raise _scene_error(f"cloth: resolution must be finite and positive, got {resolution!r}")
    return spacing


def _topology_problem(faces, nvertex):
    """None when the cloth step accepts the triangles; otherwise what is wrong, in plain words."""
    from neuron_sim.cloth.core.cloth_batch_state import reference as cloth_batch

    zeros = np.zeros((nvertex, 3), dtype=np.float32)
    try:
        cloth_batch.bind(zeros, zeros, np.asarray(faces, dtype=np.int64), 1.0, 1.0, nvertex)
    except (ValueError, IndexError) as error:
        return _TOPOLOGY.get(str(error), str(error))
    return None


def make_geometry(source, material, placement, *, resolution=None, sampler="grid", seed=0, options=None):
    """The placed triangle surface of one cloth body.

    Parameters
    ----------
    source : tuple
        ``('shape', Sheet or solid shape)`` or ``('mesh', Mesh, (vertices, faces) or a mesh file path)``.
    material : Cloth
        The body's material (not used for the geometry).
    placement : Placement
        Where the surface goes in the world.
    resolution : float, optional
        Edge length in metres in the world for sheets and primitives (a scaled placement does not stretch it);
        ``None`` is the largest extent of the shape / 20. Not used for a mesh.
    sampler, seed, options
        Not used: a cloth has no particle sampler (``sampler`` must be ``'grid'`` or ``None``).

    Returns
    -------
    samplers.Surface
        Vertices in the world, triangles and edges.

    Raises
    ------
    SceneError
        An unsupported source (a tetrahedral file, a Polyline), a bad resolution, or triangles the cloth step
        cannot take (see the module notes).
    """
    try:
        what, value = source
    except (TypeError, ValueError):
        raise _scene_error(f"cloth: source must be ('shape', shape) or ('mesh', mesh), got {source!r}") from None
    if what not in SOURCES:
        raise _scene_error(f"cloth: a cloth comes from a shape (a Sheet or a solid primitive) or a surface mesh, "
                           f"not from {what!r}; tetrahedral files (file=) are for fem and pbd")
    if sampler not in (None, "grid"):
        raise _scene_error(f"cloth: sampler={sampler!r} applies to particle kinds only; leave it out for cloth")
    if not isinstance(placement, shapes.Placement):
        raise _scene_error(f"cloth: placement must be a Placement, got {type(placement).__name__}")
    if isinstance(value, shapes.Polyline):
        raise _scene_error("cloth: a Polyline is a path, not a surface; use add_deformable('cable', ...)")
    if what == "mesh" and isinstance(value, (str, PathLike)):
        value = shapes.Mesh.load(value)
    if what == "mesh" or isinstance(value, (shapes.Mesh, tuple, list)):
        surface = samplers.surface_mesh(value)
    elif callable(getattr(value, "surface", None)) and callable(getattr(value, "bounds", None)):
        spacing = _spacing(value, resolution)
        if resolution is not None:
            # resolution is a world edge length, as for mpm, sph and fem: undo the stretch that place() applies.
            spacing /= float(np.max(np.abs(np.asarray(placement.scale, dtype=np.float64))))
        surface = samplers.surface_mesh(value, spacing)
    else:
        raise _scene_error(f"cloth: the shape must be a Sheet, a solid primitive or a Mesh, got "
                           f"{type(value).__name__}")
    problem = _topology_problem(surface.faces, len(surface.points))
    if problem is not None:
        raise _scene_error(f"cloth: the surface cannot be used: {problem}")
    return samplers.place(surface, placement)


def numerics(bodies, context):
    """Custom numerics of the model: none (the cloth model is sized by its arrays).

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The cloth bodies of the scene.
    context : BuildContext
        The probe compile of the scene; not used here.

    Returns
    -------
    dict
        Numeric name -> values; empty: the model needs no custom numeric for these bodies.
    """
    return {}


# --------------------------------------------------------------------------------------------- build

def _check(bodies, context):
    """Refusals that need no array work: material, options, dtype, device and shared step values."""
    for body in bodies:
        if body.kind != KIND:
            raise _scene_error(f"deformable {body.name!r}: the cloth builder got a {body.kind!r} body")
        if not isinstance(body.material, MATERIALS):
            raise _scene_error(f"cloth {body.name!r}: the material must be a Cloth, got "
                               f"{type(body.material).__name__}")
        unknown = sorted(set(body.options) - set(OPTIONS))
        if unknown:
            raise _scene_error(f"cloth {body.name!r}: unknown option(s) {unknown}; cloth takes "
                               f"{', '.join(OPTIONS)}")
        weight = body.options.get("weight", OPTIONS["weight"])
        if not isinstance(weight, (bool, np.bool_)):
            raise _scene_error(f"cloth {body.name!r}: weight must be True or False, got {weight!r}")
    if np.dtype(context.dtype) != np.dtype(np.float32):
        raise _scene_error(f"cloth {_names(bodies)}: the cloth step runs in float32 only; build the scene with "
                           f"dtype=np.float32 (got {np.dtype(context.dtype)})")
    check_devices(bodies, context, hint="Build the scene on a device the material runs on.")
    first = bodies[0]
    for body in bodies[1:]:
        differ = [name for name in _SHARED if getattr(body.material, name) != getattr(first.material, name)]
        if differ:
            raise _scene_error(f"cloth {body.name!r} and {first.name!r}: all cloth bodies of a scene form one "
                               f"cloth model with one set of step values, but {', '.join(differ)} differ; give "
                               "them the same Cloth material (areal_density may differ)")


def _loaded(bodies, context):
    """The bodies that get weight: ``weight=True`` and a nonzero scene gravity."""
    gravity = np.asarray(context.gravity, dtype=np.float64).reshape(3)
    if not np.any(gravity != 0):
        return []
    return [body for body in bodies if bool(body.options.get("weight", OPTIONS["weight"]))]


def _rest_angles(binding, position):
    """The initial dihedral angle of every hinge of ``binding`` (zero for a hinge the step finds invalid)."""
    from neuron_sim.cloth.core.cloth_hinge_bending.reference import cloth_hinge_bending

    hinges = np.asarray(binding.initial.hinges)
    if not len(hinges):
        return np.zeros(0, dtype=position.dtype)
    bend = cloth_hinge_bending(position[None], hinges.astype(np.int64))
    return np.where(bend.valid[0], bend.angle[0], 0).astype(position.dtype)


def _panel(bodies, context):
    """The cloth model and its snapshot for all bodies, with per-body vertex and face runs and node masses."""
    from neuron_sim.cloth.core import cloth_step_state
    from neuron_sim.cloth.core.cloth_batch_state import reference as cloth_batch

    points, faces, areas, masses, fixed, velocity, runs, face_runs = [], [], [], [], [], [], [], []
    vertex, face = 0, 0
    for body in bodies:
        geometry = body.geometry
        local = np.asarray(geometry.faces, dtype=np.int64)
        world = np.asarray(geometry.points, dtype=np.float64)
        corners = world[local]
        area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        mass = np.zeros(len(world))
        np.add.at(mass, local, (np.asarray(body.material.node_mass(area)) / 3.0)[:, None])
        pinned = np.asarray(body.pin, dtype=bool)
        moving = np.where(pinned[:, None], 0.0, np.asarray(body.velocity, dtype=np.float64)[None, :])
        points.append(world)
        faces.append(local + vertex)
        areas.append(area)
        masses.append(mass)
        fixed.append(pinned)
        velocity.append(moving)
        runs.append(np.arange(vertex, vertex + len(world)))
        face_runs.append(np.arange(face, face + len(local)))
        vertex += len(world)
        face += len(local)
    position = np.concatenate(points).astype(np.float32)
    faces = np.concatenate(faces)
    area32 = np.concatenate(areas).astype(np.float32)
    mass32 = np.concatenate(masses).astype(np.float32)
    fixed = np.concatenate(fixed)
    velocity = np.concatenate(velocity).astype(np.float32)
    if np.any(area32 <= 0) or np.any(mass32 <= 0):
        raise _scene_error(f"cloth {_names(bodies)}: a triangle has no area in float32; use a coarser "
                           "resolution or a mesh without slivers")
    try:
        binding = cloth_batch.bind(position, velocity, faces, area32, mass32, vertex, fixed=fixed)
        rest = _rest_angles(binding, position)
        if np.any(rest != 0):
            binding = cloth_batch.bind(position, velocity, faces, area32, mass32, vertex, fixed=fixed,
                                       rest_angle=rest)
        model = cloth_step_state.bind(binding)
        snapshot = cloth_step_state.pack(model, cloth_batch.create(binding, np.arange(context.nenv)))
    except (ValueError, IndexError) as error:
        reason = _TOPOLOGY.get(str(error), str(error))
        raise _scene_error(f"cloth {_names(bodies)}: the cloth model cannot be built: {reason}") from None
    return model, snapshot, runs, face_runs, np.concatenate(masses), np.concatenate(points)


def _weight_term(bodies, loaded, face_runs, gravity):
    """``ops.Use('cloth_mass_load', ...)``: the weight of the loaded bodies, nothing on the others."""
    weighted = {body.name for body in loaded}
    per_body = [float(body.material.areal_density) if body.name in weighted else 0.0 for body in bodies]
    if len(set(per_body)) == 1:
        density = per_body[0]
    else:
        density = tuple(value for value, run in zip(per_body, face_runs, strict=True) for _ in range(len(run)))
    return Use("cloth_mass_load", density=density,
               acceleration=tuple(float(value) for value in np.asarray(gravity, dtype=np.float64).reshape(3)),
               traction=(0.0, 0.0, 0.0))


def _rigid_body(rigid, name, points, body):
    """The rigid body an attachment of ``body`` to ``name`` (entity or body name) ties to."""
    by_name = {item.name: item.body for item in rigid.bodies if item.name}
    if name in rigid.entities:
        candidates = [rigid.bodies[index] for index in rigid.entities[name]]
        movable = [item for item in candidates
                   if not item.static and not item.mocap and not item.mocap_driven and item.mass > 0]
        if not movable:
            raise _scene_error(f"cloth {body.name!r}: entity {name!r} has no body that moves with mass; the "
                               "cloth-rigid link ties cloth to moving bodies. Use pin= to fix cloth points")
        centre = points.mean(axis=0)
        distances = [np.linalg.norm(_com(item) - centre) for item in movable]
        return movable[int(np.argmin(distances))]
    if name not in by_name:
        raise _scene_error(f"cloth {body.name!r}: attach= names {name!r}, which is neither an entity nor a body "
                           f"of the scene; entities: {sorted(rigid.entities)}; bodies: {sorted(by_name)}")
    target = rigid.bodies[by_name[name]]
    if target.static:
        raise _scene_error(f"cloth {body.name!r}: body {name!r} is fixed to the world; the cloth-rigid link "
                           "ties cloth to moving bodies. Use pin= to fix cloth points")
    if target.mocap or target.mocap_driven:
        what = "a mocap body" if target.mocap else "fixed to a mocap body with no joint between them"
        raise _scene_error(f"cloth {body.name!r}: body {name!r} is {what}; the rigid state carries no "
                           "velocity for it, so the attachment damping would resist its motion. Attach to a "
                           "body with joints, or use pin=")
    if not target.mass > 0:
        raise _scene_error(f"cloth {body.name!r}: body {name!r} has no mass; attach to a body with mass")
    return target


def _rotation(quat):
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _com(body):
    """World centre of mass of a rigid body at the initial pose."""
    return np.asarray(body.xpos) + _rotation(body.xquat) @ np.asarray(body.ipos)


def _attachments(bodies, runs, faces, masses, points, context):
    """``(anchors, attachments)`` records of ``cloth_attachment_binding`` for every attached vertex."""
    from neuron_sim.coupling.cloth_rigid import cloth_attachment_binding as tables

    first_face = np.full(len(points), len(faces), dtype=np.int64)
    np.minimum.at(first_face, faces.reshape(-1), np.repeat(np.arange(len(faces)), 3))
    ties = []                                           # (vertex, rigid body)
    for body, run in zip(bodies, runs, strict=True):
        for mask, name in body.attach:
            vertices = run[np.flatnonzero(mask)]
            target = _rigid_body(context.rigid, name, points[vertices], body)
            ties.extend((int(vertex), target) for vertex in vertices)
    load = {}
    for _, target in ties:
        load[target.body] = load.get(target.body, 0) + 1
    omega = 2 * pi / (ATTACHMENT_PERIOD * float(context.timestep))
    anchors, attachments = [], []
    for slot, (vertex, target) in enumerate(ties):
        point = points[vertex]
        offset = rigid_surfaces.to_body_frame(target, point)[0] - np.asarray(target.ipos)
        inertia = float(np.min(target.inertia))
        arm = float(np.dot(point - _com(target), point - _com(target)))
        inverse = 1.0 / target.mass + (arm / inertia if inertia > 0 else 0.0)
        reduced = 1.0 / (1.0 / masses[vertex] + load[target.body] * inverse)
        face = int(first_face[vertex])
        corner = int(np.flatnonzero(faces[face] == vertex)[0])
        weights = tuple(1.0 if index == corner else 0.0 for index in range(3))
        anchors.append(tables.Anchor(tables.AnchorId(slot), tables.BodySlot(int(target.body)),
                                     tuple(float(value) for value in offset)))
        attachments.append(tables.Attachment(tables.AttachmentId(slot), tables.FaceId(face), tables.AnchorId(slot),
                                             weights, float(reduced * omega * omega), float(2 * reduced * omega)))
    return anchors, attachments


def build(bodies, context):
    """The cloth Options (or the cloth-rigid link) and one :class:`ClothView` per body.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The cloth bodies of the scene, in the order they were added.
    context : BuildContext
        The compiled scene.

    Returns
    -------
    Built
        ``options``: one ``ns.cloth.Options`` (the bodies advanced alone) or one ``ns.coupling.Options`` with
        ``Link("cloth", "rigid", ...)`` (when a body attaches; ``coupled`` is then True); ``views``: body
        name -> :class:`ClothView`.

    Raises
    ------
    SceneError
        A float64 scene; a device the material or the weight term does not run on; bodies with different
        step values; triangles the cloth step cannot take; ``attach=`` with weight, to an unknown name, to a
        body fixed to the world, to a mocap body (or a body fixed to one) or to a body without mass.
    """
    bodies = tuple(bodies)
    if not bodies:
        return Built((), {})
    _check(bodies, context)
    loaded = _loaded(bodies, context)
    check_devices(loaded, context, devices="weight_devices",
                  hint="The weight of a cloth is the cloth_mass_load term, which add_deformable accepts on cpu "
                       "and the simulator only; pass weight=False for a weightless cloth on trainium.")
    attached = [body for body in bodies if body.attach]
    if attached and loaded:
        raise _scene_error(f"cloth {_names(attached)}: attach= puts every cloth body of the scene on the "
                           f"cloth-rigid link, which has no weight term, so cloth {_names(loaded)} would lose its "
                           "weight. Pass weight=False to every cloth body (a weightless cloth), or use pin= "
                           "instead of attach=")
    model, snapshot, runs, face_runs, masses, points = _panel(bodies, context)
    keywords = bodies[0].material.step_keywords()
    topic = "coupling" if attached else "cloth"
    views = {body.name: ClothView(topic, run, model.nnode) for body, run in zip(bodies, runs, strict=True)}
    if attached:
        from neuron_sim.coupling.cloth_rigid import cloth_attachment_binding as tables
        from neuron_sim.coupling.solver import Link
        from neuron_sim.coupling.solver import Options as CouplingOptions

        anchors, ties = _attachments(bodies, runs, np.asarray(model.binding.initial.faces, dtype=np.int64),
                                     masses, points, context)
        table = tables.bind(model, int(context.mjmodel.nbody), anchors, ties)
        link = Link("cloth", "rigid", mesh=model, snapshot=snapshot, attachments=table.links(np.arange(context.nenv)),
                    **keywords)
        return Built((CouplingOptions(link),), views, coupled=True)
    from neuron_sim.cloth.solver import Options as ClothOptions

    terms = (_weight_term(bodies, loaded, face_runs, context.gravity),) if loaded else ()
    return Built((ClothOptions(model, snapshot, terms=terms, **keywords),), views)
