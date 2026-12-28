"""Compose a scene from robot files and simple shapes, then build one Sim from it.

A :class:`Scene` records everything in a MuJoCo model specification. ``build`` compiles it once into a
model, makes the :class:`~ns.Sim` with the topic Options given to the scene, binds every handle the
``add_*`` methods returned, and on trainium compiles the step program up front::

    import neuron_sim as ns

    scene = ns.Scene(dt=0.002)
    scene.add_plane()
    robot = scene.add_robot("humanoid", pos=(0, 0, 0.1), kp=50.0, kv=5.0)
    box = scene.add_box((0.2, 0.2, 0.2), pos=(1.0, 0.0, 0.5))
    eye = scene.add_camera(pos=(3.0, -3.0, 2.0), lookat=(0, 0, 1), resolution=(320, 240))
    sim = scene.build(nenv=16, device="cpu")

    robot.control_dofs_position(robot.get_dofs_position())   # hold the start pose
    sim.step(100)
    images = eye.render(refresh=True)["rgb"]        # uint8, (16, 240, 320, 3)

Names
    Every name given to or made by ``add_*`` is unique in the scene: entities, cameras, lights, planes and
    terrains share one namespace. A name is a non-empty string without ``/``. Left out, a name defaults to
    the file stem for a robot, to ``"drone"`` for the shipped drone and to ``"box"``, ``"sphere"``,
    ``"capsule"``, ``"cylinder"``, ``"ground"``, ``"terrain"``, ``"camera"`` or ``"light"`` otherwise; a
    default that is taken gets ``_1``, ``_2``, ... . The elements of a robot keep their own names behind the
    robot's name: body ``torso`` of robot ``"humanoid"`` is ``"humanoid/torso"`` in the model.

Plain ``ns.Sim(path)`` keeps working; a Scene is the way to put several files and shapes together.
"""

from __future__ import annotations

import math
import os
import pathlib
import re
import warnings
from collections.abc import Mapping
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from neuron_sim import assets
from neuron_sim.runtime import loader
from neuron_sim.sim import Sim, _built_model, _integrator_override, _real_dtype, device_code

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, DTypeLike

    from neuron_sim.camera import Camera
    from neuron_sim.deformables.handles import DeformableEntity
    from neuron_sim.entity import Entity
    from neuron_sim.robotics.quadrotor import Drone, RotorModel
    from neuron_sim.terrain.terrain_grid import Terrain

__all__ = ["Scene"]

_INTEGRATORS = {"euler": "mjINT_EULER", "rk4": "mjINT_RK4", "implicitfast": "mjINT_IMPLICITFAST"}
_LIGHT_TYPES = {"directional": "mjLIGHT_DIRECTIONAL", "point": "mjLIGHT_POINT", "spot": "mjLIGHT_SPOT"}
_CONTROL_KINDS = ("position", "velocity", "force")
_MESH_SUFFIXES = (".obj", ".stl")
_UNSET_RESOLUTION = (1, 1)            # what MuJoCo gives a camera without a resolution
_DEFAULT_RESOLUTION = (320, 240)
_DEFAULT_MODEL_NAME = "MuJoCo Model"  # the model name MuJoCo uses when a file gives none
_ADDERS = {"mjGEOM_BOX": "add_box", "mjGEOM_SPHERE": "add_sphere", "mjGEOM_CAPSULE": "add_capsule",
           "mjGEOM_CYLINDER": "add_cylinder", "mjGEOM_MESH": "add_mesh"}
_CONTACT_CAP = "max_contact_points"   # the numeric the contact layout reads (runtime.layout_contact)
_ELEMENT_LISTS = ("bodies", "joints", "geoms", "sites", "cameras", "lights", "meshes", "frames", "actuators")


# ---------------------------------------------------------------------------------------------------------
# Small helpers

def _fail(message: str) -> Exception:
    """A ``SceneError`` with ``message`` (the errors module is imported here, not at module level)."""
    from neuron_sim.errors import SceneError

    return SceneError(message)


def _enum(group: str, member: str) -> Any:
    """A MuJoCo enum value, ``mujoco.<group>.<member>``, reached through the loader module."""
    return getattr(getattr(loader.mujoco, group), member)


def _same(a: Any, b: Any) -> bool:
    """Whether two specification elements are the same element.

    Wrappers usually compare by the element. When they do not, two elements of one type with the same
    non-empty name are the same element, because a specification refuses repeated names of one kind.
    """
    if a is b:
        return True
    try:
        if a == b:
            return True
    except Exception:
        pass
    name = getattr(a, "name", None)
    return type(a) is type(b) and isinstance(name, str) and bool(name) and name == getattr(b, "name", None)


def _vector(value: Any, size: int, what: str, *, positive: bool = False, nonnegative: bool = False) -> list[float]:
    """``value`` as a list of ``size`` finite floats; ``SceneError`` naming ``what`` otherwise."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise _fail(f"{what} must be {size} numbers, got {value!r}") from None
    if array.shape != (size,):
        raise _fail(f"{what} must be {size} numbers, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise _fail(f"{what} must be finite, got {array.tolist()}")
    if positive and not np.all(array > 0):
        raise _fail(f"{what} must be positive, got {array.tolist()}")
    if nonnegative and not np.all(array >= 0):
        raise _fail(f"{what} must not be negative, got {array.tolist()}")
    return [float(item) for item in array]


def _scalar(value: Any, what: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    """``value`` as a finite float; ``SceneError`` naming ``what`` otherwise."""
    if isinstance(value, (bool, np.bool_)):
        raise _fail(f"{what} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise _fail(f"{what} must be a number, got {value!r}") from None
    if not math.isfinite(number):
        raise _fail(f"{what} must be finite, got {number}")
    if positive and number <= 0:
        raise _fail(f"{what} must be positive, got {number:g}")
    if nonnegative and number < 0:
        raise _fail(f"{what} must not be negative, got {number:g}")
    return number


def _unit(quat: Any) -> list[float]:
    """``quat`` ``(w, x, y, z)`` normalised to unit length; a zero quaternion is a ``SceneError``."""
    values = np.asarray(_vector(quat, 4, "quat"))
    norm = float(np.linalg.norm(values))
    if norm < 1e-12:
        raise _fail("quat must not be zero")
    return [float(item) for item in values / norm]


def _quat_matrix(quat: Sequence[float]) -> np.ndarray:
    """The 3x3 rotation matrix of a unit quaternion ``(w, x, y, z)``."""
    w, x, y, z = (float(item) for item in quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _quat_multiply(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """The Hamilton product ``a * b`` of two quaternions ``(w, x, y, z)``: rotation ``b``, then ``a``."""
    aw, ax, ay, az = (float(item) for item in a)
    bw, bx, by, bz = (float(item) for item in b)
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def _rgba(value: Any) -> list[float]:
    """An RGBA colour: four numbers in [0, 1]."""
    rgba = _vector(value, 4, "rgba", nonnegative=True)
    if any(item > 1 for item in rgba):
        raise _fail(f"rgba values must be between 0 and 1, got {rgba}")
    return rgba


def _friction(current: Any, value: Any) -> list[float]:
    """Geom friction from a sliding coefficient (the other two kept) or a full 3-vector."""
    if np.ndim(value) == 0:
        return [_scalar(value, "friction", nonnegative=True)] + [float(item) for item in list(current)[1:3]]
    return _vector(value, 3, "friction", nonnegative=True)


def _slug(text: str, fallback: str) -> str:
    """A default name made from ``text``: letters, digits, ``_``, ``.`` and ``-`` only."""
    slug = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(text)).strip("_")
    return slug or fallback


def _names_of(spec: Any) -> set[str]:
    """Every element name already used in ``spec`` (bodies, joints, geoms, cameras, meshes, ...)."""
    names = set()
    for kind in _ELEMENT_LISTS:
        for element in getattr(spec, kind, ()):
            name = getattr(element, "name", "")
            if name:
                names.add(str(name))
    return names


def _contact_cap(spec: Any) -> int | None:
    """The ``max_contact_points`` numeric of a robot file, None without one (the last one counts, as in the
    contact layout)."""
    cap = None
    for numeric in getattr(spec, "numerics", ()):
        if str(numeric.name) == _CONTACT_CAP and len(numeric.data):
            cap = int(numeric.data[0])
    return cap if cap is not None and cap >= 0 else None


def _top_bodies(spec: Any) -> list[Any]:
    """The bodies of ``spec`` whose parent is the world body, in specification order."""
    world = spec.worldbody
    return [body for body in spec.bodies if not _same(body, world) and _same(body.parent, world)]


def _load_spec(source: Any) -> tuple[Any, pathlib.Path | None, str]:
    """Load a scene or robot source as a model specification.

    Parameters
    ----------
    source : str, path-like or mujoco.MjSpec
        An MJCF or URDF path, MJCF text (a string starting with ``<``), a shipped model name (see
        ``ns.assets.names()``) or a specification, which is copied.

    Returns
    -------
    spec : mujoco.MjSpec
        A specification nothing else holds.
    folder : pathlib.Path or None
        The folder of the file the specification came from, or ``None`` for text and specifications.
    stem : str
        A default name: the file stem, or the model name for text and specifications.

    Raises
    ------
    SceneError
        No such file or shipped model, or MuJoCo could not parse it.
    InvalidTypeError
        ``source`` is of another type.
    """
    mujoco = loader.mujoco
    if isinstance(source, mujoco.MjSpec):
        return source.copy(), None, _model_name(source)
    if isinstance(source, str) and source.lstrip().startswith("<"):
        try:
            spec = mujoco.MjSpec.from_string(source)
        except ValueError as error:
            raise _fail(f"could not load the MJCF text: {error}") from None
        return spec, None, _model_name(spec)
    if not isinstance(source, (str, os.PathLike)):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError("a source must be an MJCF or URDF path, MJCF text, a shipped model name or a "
                               f"mujoco.MjSpec; got {type(source).__name__}")
    text = os.fspath(source)
    path = pathlib.Path(text).expanduser()
    if not path.is_file():
        shipped = assets.names()
        if isinstance(source, str) and not path.suffix and text in shipped:
            path = pathlib.Path(assets.path(text))
        else:
            raise _fail(f"no file or shipped model named {text!r}; shipped models: {', '.join(shipped)}")
    path = path.resolve()
    try:
        spec = mujoco.MjSpec.from_file(str(path))
    except ValueError as error:
        raise _fail(f"could not load {text}: {error}") from None
    return spec, path.parent, path.stem


def _model_name(spec: Any) -> str:
    """The default entity name of a specification without a file: its model name, or ``"robot"``."""
    name = str(getattr(spec, "modelname", "") or "")
    if not name or name == _DEFAULT_MODEL_NAME:
        return "robot"
    return _slug(name, "robot")


def _absolute_assets(spec: Any, folder: pathlib.Path) -> None:
    """Make the relative mesh, height field and texture file names of ``spec`` absolute.

    A file name is joined to ``folder`` and the specification's mesh or texture directory, which is how
    MuJoCo resolves it when the file is compiled on its own. After this the files are found wherever the
    specification is attached.
    """
    compiler = getattr(spec, "compiler", None)
    for kind, field in (("meshes", "meshdir"), ("hfields", "meshdir"), ("textures", "texturedir")):
        directory = getattr(compiler, field, None) if compiler is not None else None
        if directory is None:
            directory = getattr(spec, field, "")
        directory = str(directory or "")
        for element in getattr(spec, kind, ()):
            name = str(getattr(element, "file", "") or "")
            if name and not os.path.isabs(name):
                element.file = os.path.normpath(os.path.join(os.fspath(folder), directory, name))


_WORLD_KINDS = (("geoms", "geom", "mjOBJ_GEOM"), ("sites", "site", "mjOBJ_SITE"),
                ("cameras", "camera", "mjOBJ_CAMERA"), ("lights", "light", "mjOBJ_LIGHT"))


def _tuple_entries(item: Any) -> list[tuple[int | None, str]]:
    """The ``(object type, object name)`` entries of a custom ``<tuple>`` of a specification.

    A type that is not an integer becomes ``None``. A tuple whose lists cannot be read gives no entries.
    """
    try:
        types, names = list(item.objtype), [str(name or "") for name in item.objname]
    except (AttributeError, TypeError):
        return []
    entries = []
    for kind, name in zip(types, names, strict=False):
        try:
            entries.append((int(kind), name))
        except (TypeError, ValueError):
            entries.append((None, name))
    return entries


def _world_references(child: Any, named: dict[tuple[str, str], Any]) -> dict[tuple[str, str], list[str]]:
    """Which sensors, tendons, actuators, equalities and custom tuples of ``child`` name an element of ``named``.

    ``named`` maps ``(kind, name)`` (kind ``"geom"``, ``"site"``, ``"camera"`` or ``"light"``) to the element.
    The result maps each element that is named somewhere to the users, each like ``"sensor 'range'"``.
    Contact pairs are not checked: they are deleted with their geom. Cameras and lights target bodies, and
    the world body stays.
    """
    kinds = {int(_enum("mjtObj", member)): kind for _, kind, member in _WORLD_KINDS}
    found: dict[tuple[str, str], list[str]] = {}

    def check(owner, label, kind, name):
        name = str(name or "")
        if name and (kind, name) in named:
            found.setdefault((kind, name), []).append(f"{owner} {label!r}")

    for sensor in getattr(child, "sensors", ()):
        label = str(sensor.name or "unnamed")
        check("sensor", label, kinds.get(int(sensor.objtype)), sensor.objname)
        check("sensor", label, kinds.get(int(sensor.reftype)), sensor.refname)
    site_trn = {int(_enum("mjtTrn", "mjTRN_SITE")), int(_enum("mjtTrn", "mjTRN_SLIDERCRANK"))}
    for actuator in getattr(child, "actuators", ()):
        label = str(actuator.name or "unnamed")
        if int(actuator.trntype) in site_trn:
            check("actuator", label, "site", actuator.target)
        check("actuator", label, "site", getattr(actuator, "refsite", ""))
        check("actuator", label, "site", getattr(actuator, "slidersite", ""))
    for equality in getattr(child, "equalities", ()):
        kind = kinds.get(int(equality.objtype))
        check("equality", str(equality.name or "unnamed"), kind, equality.name1)
        check("equality", str(equality.name or "unnamed"), kind, equality.name2)
    for item in getattr(child, "tuples", ()):
        label = str(item.name or "unnamed")
        for objtype, objname in _tuple_entries(item):
            check("tuple", label, kinds.get(objtype), objname)
    elements = list(named.items())
    for tendon in getattr(child, "tendons", ()):
        label = str(tendon.name or "unnamed")
        for wrap in getattr(tendon, "path", ()):
            for target in (getattr(wrap, "target", None), getattr(wrap, "sidesite", None)):
                if target is None:
                    continue
                for key, element in elements:
                    if _same(target, element):
                        found.setdefault(key, []).append(f"tendon {label!r}")
    return found


def _drop_world_elements(child: Any) -> None:
    """Delete the geoms, sites, cameras and lights ``child`` puts directly in its world body.

    Elements inside a ``<frame>`` of the world body count as in the world body; the bodies and what they
    hold stay. Contact pairs that name a deleted geom are deleted too. Contact excludes name bodies, and the
    world body stays, so they are kept. A site, camera or light that a sensor, tendon, actuator, equality or
    custom tuple of the file names is kept (it adds no contact), so those elements still compile. A geom
    named that way would keep a collider the caller asked to leave out, so it raises a ``SceneError``
    naming the geom and its users, and nothing is deleted.
    """
    world = child.worldbody
    doomed, named = [], {}
    for kinds, kind, _ in _WORLD_KINDS:
        for element in list(getattr(child, kinds, ())):
            if _same(getattr(element, "parent", None), world):
                doomed.append((kind, element))
                if element.name:
                    named[kind, str(element.name)] = element
    used = _world_references(child, named)
    geoms = sorted((name, users) for (kind, name), users in used.items() if kind == "geom")
    if geoms:
        listed = "; ".join(f"geom {name!r} is used by {', '.join(sorted(set(users)))}" for name, users in geoms)
        raise _fail(f"world=False cannot leave out a geom of the file's world body that other elements use: "
                    f"{listed}; add the robot with world=True, or move the geom into a body of the file")
    dropped = set()
    for kind, element in doomed:
        if element.name and (kind, str(element.name)) in used:
            continue
        if kind == "geom" and element.name:
            dropped.add(str(element.name))
        child.delete(element)
    if dropped:
        for pair in list(getattr(child, "pairs", ())):
            if str(pair.geomname1) in dropped or str(pair.geomname2) in dropped:
                child.delete(pair)


def _capture_keyframes(child: Any, pos: Sequence[float], quat: Sequence[float]) -> dict[str, dict[str, dict]]:
    """The keyframes of a robot file, per joint, with its free bodies moved by the frame ``pos``, ``quat``.

    ``child`` is compiled on its own (a copy, so ``child`` is not changed). For every keyframe (its name, or
    ``"key<k>"`` when unnamed) the result holds ``{"qpos": {joint key: values}, "qvel": {joint key:
    values}}``. A joint key is the joint name, or ``(body name, rank of the joint among the joints of that
    body)`` for an unnamed joint; unnamed joints of unnamed bodies are left out. A free joint's position
    becomes ``pos + R(quat) p`` and its orientation ``quat * q``; its linear velocity is rotated by
    ``R(quat)``, its angular velocity (body frame) is kept. A file that does not compile on its own keeps no
    keyframes, with a warning.
    """
    mujoco = loader.mujoco
    try:
        model = child.copy().compile()
    except ValueError as error:
        warnings.warn(f"the keyframes of the robot file were dropped: it does not compile on its own (MuJoCo "
                      f"said: {error}); set a start pose after build with entity.set_qpos", stacklevel=3)
        return {}
    sizes = {int(mujoco.mjtJoint.mjJNT_FREE): (7, 6), int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
             int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1), int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1)}
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    rotation = _quat_matrix(quat)
    offset = np.asarray(pos, dtype=np.float64)
    joints, rank = [], {}
    for j in range(int(model.njnt)):
        body = int(model.jnt_bodyid[j])
        order = rank.get(body, 0)
        rank[body] = order + 1
        name = str(model.joint(j).name or "")
        if name:
            key = name
        else:
            body_name = str(model.body(body).name or "")
            if not body_name:
                continue
            key = (body_name, order)
        joints.append((key, int(model.jnt_type[j]), int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])))
    poses: dict[str, dict[str, dict]] = {}
    for k in range(int(model.nkey)):
        label = str(model.key(k).name or "") or f"key{k}"
        key_qpos = np.asarray(model.key_qpos[k], dtype=np.float64)
        key_qvel = np.asarray(model.key_qvel[k], dtype=np.float64)
        qpos, qvel = {}, {}
        for key, kind, start, first in joints:
            nq, nv = sizes[kind]
            q = key_qpos[start:start + nq].copy()
            v = key_qvel[first:first + nv].copy()
            if kind == free:
                q[:3] = offset + rotation @ q[:3]
                q[3:7] = _quat_multiply(quat, q[3:7])
                v[:3] = rotation @ v[:3]
            qpos[key] = tuple(float(item) for item in q)
            qvel[key] = tuple(float(item) for item in v)
        poses.setdefault(label, {"qpos": qpos, "qvel": qvel})
    return poses


def _prefixed_keyframes(poses: Mapping[str, Mapping[str, Mapping]], prefix: str) -> dict[str, dict[str, dict]]:
    """``poses`` of :func:`_capture_keyframes` with ``prefix`` in front of every joint and body name."""

    def key(item: Any) -> Any:
        return f"{prefix}{item}" if isinstance(item, str) else (f"{prefix}{item[0]}", item[1])

    return {label: {part: {key(item): values for item, values in table.items()} for part, table in pose.items()}
            for label, pose in poses.items()}


def _coordinates(value: Any, what: str) -> np.ndarray:
    """``value`` as a float64 ``(n, 3)`` array; ``SceneError`` naming ``what`` otherwise."""
    try:
        array = np.array(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise _fail(f"{what} must be an (n, 3) array of numbers, got {type(value).__name__}") from None
    if array.ndim != 2 or array.shape[1] != 3:
        raise _fail(f"{what} must have shape (n, 3), got {array.shape}")
    return array


def _tet_source(value: Any) -> tuple[np.ndarray, np.ndarray]:
    """``tets=`` of ``add_deformable`` as ``(nodes float64 (n, 3), tets int64 (m, 4))``.

    ``value`` is an object with ``points`` and ``tets`` (``ns.usd.tet_meshes``) or a ``(nodes, tets)`` pair.
    """
    if hasattr(value, "points") and hasattr(value, "tets"):
        nodes, tets = value.points, value.tets
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        nodes, tets = value
    else:
        raise _fail(f"tets must be a tetrahedral layout of ns.usd.tet_meshes (points and tets) or (nodes, tets) "
                    f"arrays, got {type(value).__name__}")
    nodes = _coordinates(nodes, "the nodes of tets=")
    try:
        corners = np.asarray(tets)
    except (TypeError, ValueError):
        raise _fail(f"the tetrahedra of tets= must be an (m, 4) array of node indices, got "
                    f"{type(tets).__name__}") from None
    if corners.ndim != 2 or corners.shape[1] != 4 or corners.dtype.kind not in "iu":
        raise _fail(f"the tetrahedra of tets= must be integer node indices with shape (m, 4), got "
                    f"{corners.dtype} {corners.shape}")
    return nodes, corners.astype(np.int64)


def _point_source(value: Any, resolution: Any) -> tuple[np.ndarray, float | None]:
    """``points=`` of ``add_deformable`` as ``(points float64 (n, 3), spacing in metres or None)``.

    ``value`` is an object with ``position`` and optional ``widths`` (``ns.usd.particles``), a list or tuple
    of them (joined in order), or an ``(n, 3)`` array. Without ``resolution`` the spacing is the median of
    the positive widths when there are any; otherwise ``None`` (the builder measures it).
    """
    if hasattr(value, "position"):
        records = [value]
    elif (isinstance(value, (tuple, list)) and value
          and all(hasattr(item, "position") for item in value)):
        records = list(value)
    elif isinstance(value, (tuple, list)) and value and any(hasattr(item, "position") for item in value):
        raise _fail("points: a list mixes particle sets of ns.usd.particles with other values; give the sets "
                    "only, or one (n, 3) array")
    else:
        return _coordinates(value, "points"), None
    points = np.concatenate([_coordinates(item.position, f"the positions of points[{index}]")
                             for index, item in enumerate(records)])
    if resolution is not None:
        return points, None
    widths = [np.asarray(item.widths, dtype=np.float64).reshape(-1) for item in records
              if getattr(item, "widths", None) is not None]
    widths = np.concatenate(widths) if widths else np.zeros(0)
    widths = widths[np.isfinite(widths) & (widths > 0)]
    return points, (float(np.median(widths)) if len(widths) else None)


def _per_joint(value: Any, joints: list[str], what: str) -> list[float | None]:
    """One gain per controlled joint from a scalar, a sequence or a mapping joint -> value."""
    if value is None:
        return [None] * len(joints)
    if isinstance(value, Mapping):
        _check_keys(value, joints, what)
        return [None if value.get(joint) is None else _scalar(value[joint], f"{what} of joint {joint!r}")
                for joint in joints]
    if isinstance(value, str):
        raise _fail(f"{what} must be a number, a sequence or a mapping joint -> value, got {value!r}")
    if np.ndim(value) == 0:
        number = _scalar(value, what)
        return [number] * len(joints)
    values = list(value)
    if len(values) != len(joints):
        raise _fail(f"{what} has {len(values)} values for {len(joints)} controlled joints ({', '.join(joints)})")
    return [_scalar(item, f"{what} of joint {joint!r}") for item, joint in zip(values, joints, strict=True)]


def _per_joint_range(value: Any, joints: list[str]) -> list[list[float] | None]:
    """One ``(low, high)`` force range per controlled joint, or ``None`` where none is given."""
    if value is None:
        return [None] * len(joints)
    if isinstance(value, Mapping):
        _check_keys(value, joints, "force_range")
        return [None if value.get(joint) is None else _range(value[joint], f"force_range of joint {joint!r}")
                for joint in joints]
    shape = np.shape(value)
    if shape == (len(joints), 2):
        return [_range(item, f"force_range of joint {joint!r}") for item, joint in zip(value, joints, strict=True)]
    pair = _range(value, "force_range")
    return [list(pair) for _ in joints]


def _range(value: Any, what: str) -> list[float]:
    """A ``(low, high)`` pair with ``low <= high``."""
    low, high = _vector(value, 2, what)
    if low > high:
        raise _fail(f"{what} must be (low, high) with low <= high, got ({low:g}, {high:g})")
    return [low, high]


def _check_keys(mapping: Mapping, joints: list[str], what: str) -> None:
    """Every key of a per-joint mapping must be a controlled joint."""
    for key in mapping:
        if key not in joints:
            from neuron_sim.errors import unknown

            raise _fail(f"{what}: " + unknown("controlled joint", key, joints))


def _per_joint_kind(control: Any, joints: list[str], default: str) -> list[str]:
    """The control kind of every controlled joint from a str, a mapping joint -> kind, or ``default``."""
    if control is None:
        return [default] * len(joints)
    if isinstance(control, str):
        kinds = [control.lower()] * len(joints)
    elif isinstance(control, Mapping):
        _check_keys(control, joints, "control")
        kinds = [str(control.get(joint, default)).lower() for joint in joints]
    else:
        raise _fail(f"control must be 'position', 'velocity', 'force' or a mapping joint -> kind, got {control!r}")
    for kind, joint in zip(kinds, joints, strict=True):
        if kind not in _CONTROL_KINDS:
            raise _fail(f"unknown control {kind!r} for joint {joint!r}; use 'position', 'velocity' or 'force'")
    return kinds


def _take_tuples(spec: Any) -> list[dict[str, Any]]:
    """Copy the custom ``<tuple>`` elements of ``spec`` and remove them from it, in order.

    MuJoCo deletes a whole tuple when an element it names is deleted, so a tuple that names an actuator
    about to be replaced would be lost. Call this before deleting actuators and hand the copies to
    :func:`_retarget_actuator_sensors`, which points them at the replacements and adds them back.
    """
    saved = []
    for item in list(getattr(spec, "tuples", ())):
        saved.append({"name": str(item.name or ""), "objtype": [int(kind) for kind in item.objtype],
                      "objname": [str(name or "") for name in item.objname],
                      "objprm": [float(value) for value in item.objprm], "info": str(item.info or "")})
        spec.delete(item)
    return saved


def _retarget_actuator_sensors(spec: Any, deleted: dict[str, str], replacement: dict[str, str],
                               tuples: list[dict[str, Any]] | None = None) -> None:
    """Point the sensors and custom tuples of ``spec`` that name a deleted actuator at its replacement.

    Deleting an actuator from a specification leaves the sensors that name it in place, and the model then
    fails to compile; MuJoCo deletes the ``<custom><tuple>`` elements that name it. ``deleted`` maps each
    deleted actuator's name to its target (a joint or a site); ``replacement`` maps a target to the name of
    the actuator added on it. ``tuples`` are the tuples of ``spec`` as :func:`_take_tuples` copied them before
    the actuators were deleted; they are added back in their order (``None``: the tuples still in ``spec``
    are retargeted in place). A sensor or tuple entry that names a deleted actuator moves to the new actuator
    on the same target. When the file had several actuators on that target, which of them was meant cannot
    be kept, so this raises instead, naming the sensor or tuple.

    Raises
    ------
    SceneError
        A sensor or tuple names a deleted actuator that shared its target with another deleted actuator,
        or whose target got no new actuator.
    """
    actuator = int(_enum("mjtObj", "mjOBJ_ACTUATOR"))
    per_target: dict[str, list[str]] = {}
    for name, target in deleted.items():
        per_target.setdefault(target, []).append(name)

    def new_name(what: str, label: str, verb: str, name: str) -> str:
        target = deleted[name]
        shared = per_target[target]
        if len(shared) > 1:
            raise _fail(f"{label} {verb} actuator {name!r}, which is replaced together with "
                        f"{', '.join(repr(other) for other in shared if other != name)} by one actuator on "
                        f"{target!r}; remove the {what} or keep one actuator on {target!r} in the file")
        if target not in replacement:
            raise _fail(f"{label} {verb} actuator {name!r}, which is removed and not replaced")
        return replacement[target]

    for sensor in getattr(spec, "sensors", ()):
        for kind_field, name_field in (("objtype", "objname"), ("reftype", "refname")):
            try:
                kind = int(getattr(sensor, kind_field))
            except (AttributeError, TypeError, ValueError):
                continue
            name = str(getattr(sensor, name_field, "") or "")
            if kind != actuator or name not in deleted:
                continue
            label = f"sensor {str(sensor.name)!r}" if sensor.name else "an unnamed sensor"
            setattr(sensor, name_field, new_name("sensor", label, "reads", name))
    if tuples is None:
        for item in getattr(spec, "tuples", ()):
            entries = _tuple_entries(item)
            if not any(kind == actuator and name in deleted for kind, name in entries):
                continue
            label = f"tuple {str(item.name)!r}" if item.name else "an unnamed tuple"
            names = [str(name or "") for name in item.objname]
            for index, (kind, name) in enumerate(entries):
                if kind == actuator and name in deleted:
                    names[index] = new_name("tuple", label, "names", name)
            item.objname = names
        return
    for saved in tuples:
        label = f"tuple {saved['name']!r}" if saved["name"] else "an unnamed tuple"
        names = [new_name("tuple", label, "names", name) if kind == actuator and name in deleted else name
                 for kind, name in zip(saved["objtype"], saved["objname"], strict=True)]
        spec.add_tuple(name=saved["name"] or None, objtype=saved["objtype"], objname=names,
                       objprm=saved["objprm"], info=saved["info"] or None)


def _add_actuators(child: Any, *, kp: Any, kv: Any, control: Any, force_range: Any, joints: Any) -> bool:
    """Replace the joint actuators of ``child`` by one PD (or motor) actuator per controlled joint.

    Returns whether an added actuator has a velocity gain (a position servo with ``kv > 0`` or a velocity
    servo): a force that depends on the joint velocity, which only an implicit integrator steps stably.
    """
    mujoco = loader.mujoco
    hinge, slide = _enum("mjtJoint", "mjJNT_HINGE"), _enum("mjtJoint", "mjJNT_SLIDE")
    all_joints = list(child.joints)
    taken = {str(joint.name) for joint in all_joints if joint.name}
    if joints is None:
        controlled = [joint for joint in all_joints if joint.type in (hinge, slide)]
        for index, joint in enumerate(all_joints):
            if any(_same(joint, item) for item in controlled) and not joint.name:
                name, k = f"joint{index}", 1
                while name in taken:
                    name, k = f"joint{index}_{k}", k + 1
                joint.name = name
                taken.add(name)
        if not controlled:
            raise _fail("the file has no hinge or slide joints to put actuators on")
    else:
        wanted = [joints] if isinstance(joints, str) else list(joints)
        by_name = {str(joint.name): joint for joint in all_joints if joint.name}
        controlled = []
        for name in wanted:
            if name not in by_name:
                from neuron_sim.errors import unknown

                raise _fail("joints: " + unknown("joint", name, by_name))
            if by_name[name].type not in (hinge, slide):
                raise _fail(f"joint {name!r} is not a hinge or slide joint; actuators are added to hinge and "
                            "slide joints only")
            if any(_same(by_name[name], item) for item in controlled):
                raise _fail(f"joint {name!r} is listed twice in joints")
            controlled.append(by_name[name])
        if not controlled:
            raise _fail("joints is empty; leave it out to control every hinge and slide joint")
    names = [str(joint.name) for joint in controlled]

    default = "position" if kp is not None else "velocity" if kv is not None else "force"
    kinds = _per_joint_kind(control, names, default)
    gains_p = _per_joint(kp, names, "kp")
    gains_v = _per_joint(kv, names, "kv")
    ranges = _per_joint_range(force_range, names)
    for name, kind, p, v in zip(names, kinds, gains_p, gains_v, strict=True):
        if kind == "position":
            if p is None or p <= 0:
                raise _fail(f"joint {name!r}: position control needs kp > 0, got {p}")
            if v is not None and v < 0:
                raise _fail(f"joint {name!r}: kv must not be negative, got {v:g}")
        elif kind == "velocity" and (v is None or v <= 0):
            raise _fail(f"joint {name!r}: velocity control needs kv > 0, got {v}")

    on_joint = (_enum("mjtTrn", "mjTRN_JOINT"), _enum("mjtTrn", "mjTRN_JOINTINPARENT"))
    deleted: dict[str, str] = {}             # name of a removed file actuator -> its joint
    tuples = _take_tuples(child)             # MuJoCo would delete a tuple that names a removed actuator
    for actuator in list(child.actuators):
        if actuator.trntype in on_joint and str(actuator.target) in names:
            if actuator.name:
                deleted[str(actuator.name)] = str(actuator.target)
            child.delete(actuator)
    replacement: dict[str, str] = {}         # joint -> name of the actuator added on it
    used = {str(actuator.name) for actuator in child.actuators if actuator.name}
    limited, unlimited = _enum("mjtLimited", "mjLIMITED_TRUE"), _enum("mjtLimited", "mjLIMITED_FALSE")
    for name, kind, p, v, pair in zip(names, kinds, gains_p, gains_v, ranges, strict=True):
        label, k = name, 1
        while label in used:
            label, k = f"{name}_{kind}{'' if k == 1 else k}", k + 1
        used.add(label)
        replacement[name] = label
        actuator = child.add_actuator(name=label, trntype=mujoco.mjtTrn.mjTRN_JOINT, target=name)
        if kind == "position":
            if v:
                actuator.set_to_position(kp=p, kv=v)
            else:
                actuator.set_to_position(kp=p)
        elif kind == "velocity":
            actuator.set_to_velocity(kv=v)
        else:
            actuator.set_to_motor()
        # Defaults of the file's main class may have set these; PD actuators added here start from plain values.
        actuator.dyntype = _enum("mjtDyn", "mjDYN_NONE")
        actuator.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        actuator.ctrllimited = unlimited
        actuator.forcelimited = unlimited
        if pair is not None:
            if kind == "force":
                actuator.ctrlrange = pair
                actuator.ctrllimited = limited
            else:
                actuator.forcerange = pair
                actuator.forcelimited = limited
    # Sensors of the file that read a removed actuator now read the new actuator on the same joint.
    _retarget_actuator_sensors(child, deleted, replacement, tuples)
    return any(kind == "velocity" or (kind == "position" and bool(v)) for kind, v in zip(kinds, gains_v, strict=True))


# ---------------------------------------------------------------------------------------------------------
# The scene

class Scene:
    """Compose a simulation from robot files and simple shapes, then build one ns.Sim.

    Everything is recorded in a ``mujoco.MjSpec``; :meth:`build` compiles it once into a model, makes the
    Sim with the Options given here, and on trainium compiles the step program. The Scene holds no
    simulation state: after build, ``scene.sim`` is the Sim and the handles returned by ``add_*`` work on it.

    Parameters
    ----------
    source : str, path-like or mujoco.MjSpec, optional
        What to start from: ``None`` for an empty world (the default), an MJCF or URDF path, MJCF text (a
        string starting with ``<``), a shipped model name (``ns.assets.names()``) or a ``mujoco.MjSpec``,
        which is copied. The source keeps its own names; its named top-level bodies are entities of the
        scene, and its ``<option>`` settings are the scene's unless ``dt``, ``gravity`` or ``integrator``
        override them.
    dt : float, optional
        Time step in seconds (``<option timestep>``).
    gravity : sequence of 3 floats, optional
        Gravity in m/s^2 (``<option gravity>``).
    integrator : str, optional
        ``"euler"``, ``"rk4"`` or ``"implicitfast"`` (any case). Without it the source's integrator is used;
        an empty world uses MuJoCo's default, Euler, unless :meth:`add_robot` gives it velocity gains: such a
        scene is built with ``"implicitfast"`` (see :meth:`add_robot`). ``integrator="euler"`` keeps Euler.
    options : sequence of Options, optional
        Topic Options (``ns.render.Options(...)``, ``ns.fem.Options(...)``, ...) to attach when the Sim is
        built; :meth:`add_options` adds more.

    Raises
    ------
    SceneError
        The source cannot be loaded, or ``dt``, ``gravity`` or ``integrator`` is not valid (also a
        ValueError).
    InvalidTypeError
        ``source`` is of an unsupported type (also a TypeError).

    Examples
    --------
    >>> scene = ns.Scene(gravity=(0, 0, -9.81))
    >>> scene.add_plane()
    'ground'
    >>> box = scene.add_box((0.2, 0.2, 0.2), pos=(0, 0, 0.5))
    >>> sim = scene.build(nenv=4)
    >>> sim.step(100)
    >>> box.get_pos().shape
    (4, 3)
    """

    def __init__(self, source: Any = None, *, dt: float | None = None, gravity: ArrayLike | None = None,
                 integrator: str | None = None, options: Sequence[Any] = ()) -> None:
        if source is None:
            spec = loader.mujoco.MjSpec()
        else:
            spec, folder, _ = _load_spec(source)
            if folder is not None:
                _absolute_assets(spec, folder)   # as add_robot does: to_xml text then finds the files anywhere
        compiler = getattr(spec, "compiler", None)
        if compiler is not None and hasattr(compiler, "fusestatic"):
            compiler.fusestatic = 0          # keep static bodies (fixed shapes, robot bases): handles look them up
        self._spec = spec
        self._sim: Sim | None = None
        self._entities: dict[str, Entity] = {}
        self._records: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._cameras: dict[str, Camera] = {}
        self._names: set[str] = set()
        self._reserved = _names_of(spec)
        self._resolution: tuple[int, int] | None = None
        self._resized = False
        self._deformables = None              # a deformables.assembly.DeformableSet, made by add_deformable
        self._keyframes: dict[str, dict] = {}  # robot name -> the keyframes of its file (Entity.keyframe)
        # robot name -> the max_contact_points numeric of its file, None without one (_lift_contact_cap)
        self._contact_caps: dict[str, int | None] = {}
        self._lifted_cap: Any = None          # the numeric _lift_contact_cap added, None when it added none
        # An empty world whose integrator nobody chose, and whether add_robot gave it velocity gains: build
        # then steps it with implicitfast (see _servo_integrator).
        self._integrator_free = source is None and integrator is None
        self._velocity_gains = False
        if options is None:
            self._options: list[Any] = []
        elif isinstance(options, (list, tuple)):
            self._options = list(options)
        else:
            self._options = [options]
        if dt is not None:
            spec.option.timestep = _scalar(dt, "dt", positive=True)
        if gravity is not None:
            spec.option.gravity = _vector(gravity, 3, "gravity")
        if integrator is not None:
            key = integrator.lower() if isinstance(integrator, str) else None
            if key not in _INTEGRATORS:
                raise _fail(f"unknown integrator {integrator!r}; use 'euler', 'rk4' or 'implicitfast'")
            spec.option.integrator = _enum("mjtIntegrator", _INTEGRATORS[key])
        if source is not None:
            from neuron_sim.entity import Entity

            for body in _top_bodies(spec):
                name = str(body.name or "")
                if name and name not in self._names:
                    self._names.add(name)
                    self._record(Entity(name), "", (name,))

    # ------------------------------------------------------------------------------------------ state

    @property
    def spec(self) -> Any:
        """The ``mujoco.MjSpec`` the scene is recorded in, for edits the ``add_*`` methods do not cover.

        Raises
        ------
        SceneError
            The scene is already built; edits after build would not reach the Sim.
        """
        if self._sim is not None:
            raise _fail("the scene is already built; edit scene.spec before build()")
        return self._spec

    @property
    def built(self) -> bool:
        """Whether :meth:`build` has run."""
        return self._sim is not None

    @property
    def sim(self) -> Sim:
        """The Sim made by :meth:`build`.

        Raises
        ------
        NotBuiltError
            The scene is not built yet (also a RuntimeError).
        """
        if self._sim is None:
            from neuron_sim.errors import NotBuiltError

            raise NotBuiltError("the scene is not built yet; call scene.build() first")
        return self._sim

    def _check_open(self, what: str) -> None:
        """``SceneError`` when the scene is built: ``what`` changes the model, which is fixed by then."""
        if self._sim is not None:
            raise _fail(f"the scene is already built; call {what} before build(), or make a new Scene")

    def _claim(self, name: Any, default: str) -> str:
        """Check ``name`` (or make one from ``default``) and keep it for this scene."""
        if name is None:
            candidate, k = default, 1
            while candidate in self._names or candidate in self._reserved:
                candidate, k = f"{default}_{k}", k + 1
            name = candidate
        else:
            if not isinstance(name, str) or not name:
                raise _fail(f"a name must be a non-empty string, got {name!r}")
            if "/" in name:
                raise _fail(f"name {name!r} contains '/'; the scene puts '/' between a robot's name and the names "
                            "of its parts")
            if name in self._names or name in self._reserved:
                raise _fail(f"the name {name!r} is already used in this scene; pick another one")
        self._names.add(name)
        return name

    def _record(self, entity: Entity, prefix: str, roots: tuple[str, ...]) -> Entity:
        """Keep an entity handle and what ``build`` needs to find it in the model."""
        self._entities[entity.name] = entity
        self._records[entity.name] = (prefix, roots)
        return entity

    # ------------------------------------------------------------------------------------------ robots

    def add_robot(self, file: Any, *, name: str | None = None, pos: ArrayLike = (0, 0, 0),
                  quat: ArrayLike = (1, 0, 0, 0), fixed_base: bool | None = None, kp: Any = None,
                  kv: Any = None, control: Any = None, force_range: Any = None,
                  joints: Any = None, world: bool = True) -> Entity:
        """Add a robot or object from an MJCF or URDF file.

        By default everything in the file's world body comes along, its floor, lights, sites and cameras
        included, and ``pos`` and ``quat`` move all of it (a floor in the file is moved with the robot).
        ``world=False`` leaves out the geoms, sites, cameras and lights the file puts directly in its world
        body, so the scene's own ground is used; the file's bodies all stay. Names in the file get the
        prefix ``"<name>/"`` in the model; the entity handle accepts them with or without it. Mesh, height
        field and texture files are found relative to the robot file, as when the file is loaded on its
        own. The file's ``<option>`` and ``<visual>`` settings are not used: the scene's are.

        Contact slots: a ``max_contact_points`` numeric in the file (it caps the contact slots of each condim,
        see docs/known-limits.md) is attached with the prefix and would not be read, so the scene takes it
        over at build: when every robot added this way has the numeric and the scene has none of its own,
        the scene gets one whose value is the sum of the robots' values. A robot without the numeric leaves
        the scene uncapped; a numeric of the scene's own (its source, or ``scene.spec.add_numeric``) wins.

        Keyframes: the scene's state has another size than the file's, so the file's ``<key>`` elements are
        not in the scene model (``sim.mjmodel.nkey`` does not count them), but they are kept on the entity:
        ``entity.keyframe(name)`` returns a pose in the entity's ``qpos`` and ``qvel`` order, with a free
        base moved by ``pos`` and ``quat``, ready for ``entity.set_qpos`` and ``entity.set_qvel``. A joint a
        keyframe does not cover (a free joint added by ``fixed_base=False``) takes its start value. A file
        that MuJoCo cannot compile on its own keeps no keyframes (a warning says so).

        PD control: when ``kp``, ``kv`` or ``control`` is given, every controlled joint gets one actuator
        named like the joint, and the file's own joint actuators on those joints are removed. A sensor of
        the file that reads a removed actuator reads the new actuator on the same joint, and a custom
        ``<tuple>`` entry that names one names the new actuator. A position
        actuator applies ``kp * (target - q) - kv * qdot``, a velocity actuator ``kv * (target - qdot)``, a
        motor the force asked for. Gains are fixed when the scene is built and are the same in every
        environment; changing them per environment while running is not available.

        Velocity gains and the integrator: ``-kv * qdot`` is a damping force. MuJoCo's Euler step integrates it
        explicitly, which diverges once ``kv * dt`` exceeds about twice a joint's inertia (the fingers of
        ``ns.asset("arm")``, about 2e-4 kg m^2, with ``kv=5`` and ``dt=0.002``); ``implicitfast`` integrates it
        implicitly, as MuJoCo recommends for actuator damping. So a scene made without a source and without
        ``integrator=`` is built with ``implicitfast`` when an ``add_robot`` call gave a position servo
        ``kv > 0`` or a velocity servo, unless ``ns.rigid.Options(integrator=...)`` replaces the integrator,
        the scene has a deformable body (their links to rigid bodies need Euler), or ``scene.spec`` was set to
        another integrator. When the implicitfast step cannot run the model (fluid forces, a delayed
        actuator, ...), build keeps Euler and warns.

        Parameters
        ----------
        file : str, path-like or mujoco.MjSpec
            An MJCF or URDF path, MJCF text, a shipped model name (``"humanoid"``) or a specification
            (copied).
        name : str, optional
            The entity name; default the file stem (the model name for text).
        pos : sequence of 3 floats, optional
            Position of the file's world frame in the scene.
        quat : sequence of 4 floats, optional
            Orientation ``(w, x, y, z)`` of the file's world frame; normalised here.
        fixed_base : bool, optional
            ``True`` removes the free joints of the file's top-level bodies, so the robot is fixed where it
            is placed. ``False`` gives every top-level body without a joint a free joint. ``None`` (the
            default) keeps the file as it is.
        kp : float, sequence or mapping, optional
            Position gain: one value for every controlled joint, one per controlled joint, or a mapping
            joint name -> value. Needed (> 0) for position control.
        kv : float, sequence or mapping, optional
            Damping gain of position actuators (>= 0, default 0) and gain of velocity actuators (> 0).
        control : str or mapping, optional
            ``"position"`` (the default when ``kp`` is given), ``"velocity"`` (the default when only ``kv``
            is given) or ``"force"`` (a motor; ``kp`` and ``kv`` are not used); or a mapping joint name ->
            kind, the other joints taking the default.
        force_range : (low, high) or mapping, optional
            Limits of the actuator force (position and velocity) or of the control (force), for every
            controlled joint or per joint.
        joints : str or sequence of str, optional
            Names (as in the file) of the hinge and slide joints to control; default every hinge and slide
            joint, in file order. Unnamed controlled joints are named ``"joint<k>"``.
        world : bool, optional
            ``True`` (the default) adds what the file puts directly in its world body (floor, lights, sites,
            cameras); ``False`` leaves those out, along with the contact pairs that name a left-out geom.
            With ``False``, a world site, camera or light that a sensor, tendon, actuator, equality or
            custom ``<tuple>`` of the file names is kept; a world geom named that way raises a
            ``SceneError`` that names both.

        Returns
        -------
        Entity
            An unbound handle; it works once :meth:`build` has run, and ``sim.entity(name)`` returns it.

        Raises
        ------
        SceneError
            The file cannot be loaded, the name is taken or not valid, an argument is not valid, the file
            has nothing to add, ``world=False`` would leave out a world geom that another element of the
            file uses, a sensor or custom tuple names one of several file actuators that the PD actuators
            replace on one joint, or the scene is already built (also a ValueError).

        Examples
        --------
        >>> scene = ns.Scene()
        >>> scene.add_plane()
        'ground'
        >>> robot = scene.add_robot("robot.xml", pos=(0, 0, 0.1), world=False)   # the file's floor stays out
        >>> sim = scene.build()
        >>> robot.set_qpos(robot.keyframe("home")["qpos"], zero_velocity=True)
        """
        from neuron_sim.entity import Entity

        self._check_open("add_robot")
        if fixed_base is not None and not isinstance(fixed_base, (bool, np.bool_)):
            raise _fail(f"fixed_base must be True, False or None, got {fixed_base!r}")
        if not isinstance(world, (bool, np.bool_)):
            raise _fail(f"world must be True or False, got {world!r}")
        if kp is None and kv is None and control is None and (joints is not None or force_range is not None):
            raise _fail("joints and force_range choose and limit the PD actuators; give kp, kv or control too")
        frame_pos = _vector(pos, 3, "pos")
        frame_quat = _unit(quat)
        child, folder, stem = _load_spec(file)
        if folder is not None:
            _absolute_assets(child, folder)
        compiler = getattr(child, "compiler", None)
        if compiler is not None and hasattr(compiler, "fusestatic"):
            compiler.fusestatic = 0          # keep the robot's bodies: the entity handle looks them up by name
        if not world:
            _drop_world_elements(child)

        top = _top_bodies(child)
        if not top:
            raise _fail(f"{stem!r} has no bodies to add")
        body_names = {str(body.name) for body in child.bodies if body.name}
        for index, body in enumerate(top):
            if not body.name:
                label, k = f"body{index}", 1
                while label in body_names:
                    label, k = f"body{index}_{k}", k + 1
                body.name = label
                body_names.add(label)

        # The file's keyframes are read here, from the file as it is (before fixed_base and the PD actuators
        # change it), and kept for Entity.keyframe; the keys themselves cannot stay: the scene state is larger.
        keys = list(getattr(child, "keys", ()))
        poses = _capture_keyframes(child, frame_pos, frame_quat) if keys else {}
        for key in keys:
            child.delete(key)

        free = _enum("mjtJoint", "mjJNT_FREE")
        if fixed_base is None:
            pass
        elif fixed_base:
            for joint in list(child.joints):
                if joint.type == free and any(_same(joint.parent, body) for body in top):
                    child.delete(joint)
        else:
            for body in top:
                if not list(body.joints):
                    body.add_freejoint()

        damped = False
        if kp is not None or kv is not None or control is not None:
            damped = _add_actuators(child, kp=kp, kv=kv, control=control, force_range=force_range, joints=joints)

        roots = tuple(str(body.name) for body in top)
        cap = _contact_cap(child)
        name = self._claim(name, _slug(stem, "robot"))
        prefix = f"{name}/"
        frame = self._spec.worldbody.add_frame(pos=frame_pos, quat=frame_quat)
        try:
            self._spec.attach(child, frame=frame, prefix=prefix)
        except ValueError as error:
            self._spec.delete(frame)
            self._names.discard(name)
            raise _fail(f"could not add robot {name!r}: {error}") from None
        self._resized = True
        self._velocity_gains = self._velocity_gains or damped
        self._keyframes[name] = _prefixed_keyframes(poses, prefix)
        self._contact_caps[name] = cap
        full = tuple(f"{prefix}{root}" for root in roots)
        return self._record(Entity(name, roots=full, prefix=prefix), prefix, full)

    # ------------------------------------------------------------------------------------------ shapes

    def add_plane(self, *, name: str | None = None, pos: ArrayLike = (0, 0, 0), quat: ArrayLike = (1, 0, 0, 0),
                  size: ArrayLike = (0, 0, 0.05), friction: Any = None,
                  rgba: ArrayLike = (0.8, 0.8, 0.8, 1)) -> str:
        """Add a fixed plane (a ground) on the world body.

        Parameters
        ----------
        name : str, optional
            Default ``"ground"``.
        pos, quat : optional
            Placement; the plane's normal is its local +Z axis.
        size : sequence of 3 floats, optional
            Half sizes along X and Y (0 means infinite) and the spacing of the drawn grid.
        friction : float or sequence of 3 floats, optional
            Sliding friction, or sliding, torsional and rolling friction.
        rgba : sequence of 4 floats, optional
            Colour.

        Returns
        -------
        str
            The plane's name (its geom name in the model).

        Raises
        ------
        SceneError
            An argument is not valid, the name is taken, or the scene is already built.
        """
        self._check_open("add_plane")
        half = _vector(size, 3, "size", nonnegative=True)
        if half[2] <= 0:
            raise _fail(f"the grid spacing size[2] must be positive, got {half[2]:g}")
        place, turn, colour = _vector(pos, 3, "pos"), _unit(quat), _rgba(rgba)
        name = self._claim(name, "ground")
        geom = self._spec.worldbody.add_geom(name=name, type=_enum("mjtGeom", "mjGEOM_PLANE"), size=half,
                                             pos=place, quat=turn, rgba=colour)
        if friction is not None:
            geom.friction = _friction(geom.friction, friction)
        return name

    def _add_shape(self, kind: str, size: list[float], name: Any, default: str, *, pos: ArrayLike,
                   quat: ArrayLike, fixed: bool, mass: Any, density: Any, rgba: Any, friction: Any,
                   mesh: tuple[str, list[float]] | None = None) -> Entity:
        """One body named ``name`` with a free joint (unless ``fixed``) and one geom, all named ``name``."""
        from neuron_sim.entity import Entity

        self._check_open(_ADDERS[kind])
        place, turn = _vector(pos, 3, "pos"), _unit(quat)
        if mass is not None and density is not None:
            raise _fail("give mass or density, not both")
        weight = None if mass is None else _scalar(mass, "mass", positive=True)
        rho = None if density is None else _scalar(density, "density", positive=True)
        colour = None if rgba is None else _rgba(rgba)
        if not isinstance(fixed, (bool, np.bool_)):
            raise _fail(f"fixed must be True or False, got {fixed!r}")
        name = self._claim(name, default)
        if mesh is not None:
            self._spec.add_mesh(name=name, file=mesh[0], scale=mesh[1])
        body = self._spec.worldbody.add_body(name=name, pos=place, quat=turn)
        if not fixed:
            body.add_freejoint(name=name)
        geom = body.add_geom(name=name, type=_enum("mjtGeom", kind), size=size)
        if mesh is not None:
            geom.meshname = name
        if weight is not None:
            geom.mass = weight
        elif rho is not None:
            geom.density = rho
        if colour is not None:
            geom.rgba = colour
        if friction is not None:
            geom.friction = _friction(geom.friction, friction)
        if not fixed:
            self._resized = True
        return self._record(Entity(name), "", (name,))

    def add_box(self, size: ArrayLike, *, name: str | None = None, pos: ArrayLike = (0, 0, 0),
                quat: ArrayLike = (1, 0, 0, 0), fixed: bool = False, mass: float | None = None,
                density: float | None = None, rgba: ArrayLike | None = None, friction: Any = None) -> Entity:
        """Add a box: one body with a free joint (unless ``fixed``) and one box geom.

        Parameters
        ----------
        size : sequence of 3 floats
            Full edge lengths along X, Y and Z.
        name : str, optional
            Default ``"box"``. The body, its free joint and its geom all get this name.
        pos, quat : optional
            Placement of the body's centre; ``quat`` is ``(w, x, y, z)``.
        fixed : bool, optional
            ``True`` for a static box without a joint.
        mass : float, optional
            Total mass in kg.
        density : float, optional
            Density in kg/m^3, used when ``mass`` is not given; MuJoCo's default (1000) otherwise.
        rgba : sequence of 4 floats, optional
            Colour.
        friction : float or sequence of 3 floats, optional
            Sliding friction, or sliding, torsional and rolling friction.

        Returns
        -------
        Entity
            An unbound handle; it works once :meth:`build` has run.

        Raises
        ------
        SceneError
            An argument is not valid, the name is taken, or the scene is already built.
        """
        half = [item / 2 for item in _vector(size, 3, "size", positive=True)]
        return self._add_shape("mjGEOM_BOX", half, name, "box", pos=pos, quat=quat, fixed=fixed, mass=mass,
                               density=density, rgba=rgba, friction=friction)

    def add_sphere(self, radius: float, *, name: str | None = None, pos: ArrayLike = (0, 0, 0),
                   quat: ArrayLike = (1, 0, 0, 0), fixed: bool = False, mass: float | None = None,
                   density: float | None = None, rgba: ArrayLike | None = None, friction: Any = None) -> Entity:
        """Add a sphere: one body with a free joint (unless ``fixed``) and one sphere geom.

        Parameters
        ----------
        radius : float
            Radius in metres.
        name : str, optional
            Default ``"sphere"``.
        pos, quat, fixed, mass, density, rgba, friction : optional
            As in :meth:`add_box`.

        Returns
        -------
        Entity
            An unbound handle; it works once :meth:`build` has run.

        Raises
        ------
        SceneError
            An argument is not valid, the name is taken, or the scene is already built.
        """
        size = [_scalar(radius, "radius", positive=True), 0.0, 0.0]
        return self._add_shape("mjGEOM_SPHERE", size, name, "sphere", pos=pos, quat=quat, fixed=fixed, mass=mass,
                               density=density, rgba=rgba, friction=friction)

    def add_capsule(self, radius: float, length: float, *, name: str | None = None, pos: ArrayLike = (0, 0, 0),
                    quat: ArrayLike = (1, 0, 0, 0), fixed: bool = False, mass: float | None = None,
                    density: float | None = None, rgba: ArrayLike | None = None, friction: Any = None) -> Entity:
        """Add a capsule along the body's Z axis: one body with a free joint (unless ``fixed``) and one geom.

        Parameters
        ----------
        radius : float
            Radius of the cylinder and of the two half spheres.
        length : float
            Length of the straight part (without the two caps).
        name : str, optional
            Default ``"capsule"``.
        pos, quat, fixed, mass, density, rgba, friction : optional
            As in :meth:`add_box`.

        Returns
        -------
        Entity
            An unbound handle; it works once :meth:`build` has run.

        Raises
        ------
        SceneError
            An argument is not valid, the name is taken, or the scene is already built.
        """
        size = [_scalar(radius, "radius", positive=True), _scalar(length, "length", positive=True) / 2, 0.0]
        return self._add_shape("mjGEOM_CAPSULE", size, name, "capsule", pos=pos, quat=quat, fixed=fixed,
                               mass=mass, density=density, rgba=rgba, friction=friction)

    def add_cylinder(self, radius: float, length: float, *, name: str | None = None, pos: ArrayLike = (0, 0, 0),
                     quat: ArrayLike = (1, 0, 0, 0), fixed: bool = False, mass: float | None = None,
                     density: float | None = None, rgba: ArrayLike | None = None, friction: Any = None) -> Entity:
        """Add a cylinder along the body's Z axis: one body with a free joint (unless ``fixed``) and one geom.

        Parameters
        ----------
        radius : float
            Radius in metres.
        length : float
            Full length along Z.
        name : str, optional
            Default ``"cylinder"``.
        pos, quat, fixed, mass, density, rgba, friction : optional
            As in :meth:`add_box`.

        Returns
        -------
        Entity
            An unbound handle; it works once :meth:`build` has run.

        Raises
        ------
        SceneError
            An argument is not valid, the name is taken, or the scene is already built.
        """
        size = [_scalar(radius, "radius", positive=True), _scalar(length, "length", positive=True) / 2, 0.0]
        return self._add_shape("mjGEOM_CYLINDER", size, name, "cylinder", pos=pos, quat=quat, fixed=fixed,
                               mass=mass, density=density, rgba=rgba, friction=friction)

    def add_mesh(self, file: Any, *, scale: Any = 1.0, name: str | None = None, pos: ArrayLike = (0, 0, 0),
                 quat: ArrayLike = (1, 0, 0, 0), fixed: bool = False, mass: float | None = None,
                 density: float | None = None, rgba: ArrayLike | None = None, friction: Any = None) -> Entity:
        """Add a body with one mesh geom read from an OBJ or STL file.

        The mesh collides through its convex hull, as MuJoCo meshes do. With contact
        ``Options(nonconvex=True)`` given to the scene, build splits it into convex pieces instead.

        Parameters
        ----------
        file : str or path-like
            A ``.obj`` or ``.stl`` file.
        scale : float or sequence of 3 floats, optional
            Scale of the mesh vertices, the same on every axis or per axis.
        name : str, optional
            Default the file stem. The body, its free joint, its geom and the mesh get this name.
        pos, quat, fixed, mass, density, rgba, friction : optional
            As in :meth:`add_box`.

        Returns
        -------
        Entity
            An unbound handle; it works once :meth:`build` has run.

        Raises
        ------
        SceneError
            The file is missing or not OBJ or STL, an argument is not valid, the name is taken, or the
            scene is already built.
        """
        self._check_open("add_mesh")
        if not isinstance(file, (str, os.PathLike)):
            raise _fail(f"file must be a path to an .obj or .stl file, got {type(file).__name__}")
        path = pathlib.Path(os.fspath(file)).expanduser()
        if path.suffix.lower() not in _MESH_SUFFIXES:
            raise _fail(f"add_mesh reads .obj and .stl files, got {path.name!r}")
        if not path.is_file():
            raise _fail(f"no mesh file {os.fspath(file)!r}")
        if np.ndim(scale) == 0:
            factor = _scalar(scale, "scale", positive=True)
            scales = [factor, factor, factor]
        else:
            scales = _vector(scale, 3, "scale", positive=True)
        return self._add_shape("mjGEOM_MESH", [0.0, 0.0, 0.0], name, _slug(path.stem, "mesh"), pos=pos,
                               quat=quat, fixed=fixed, mass=mass, density=density, rgba=rgba,
                               friction=friction, mesh=(str(path.resolve()), scales))

    # ------------------------------------------------------------------------------------------ cameras, lights

    def add_camera(self, name: str | None = None, *, pos: ArrayLike = (2.0, 0.0, 1.0), lookat: ArrayLike = (0, 0, 0),
                   up: ArrayLike = (0, 0, 1), fov: float = 45.0,
                   resolution: tuple[int, int] | None = None) -> Camera:
        """Add a camera that can be moved while the simulation runs.

        The camera sits at the origin of a mocap body named ``"<name>/mount"``, so ``Camera.set_pose`` can
        move it in every environment. All cameras of a scene share one resolution; cameras that come with a
        robot file and have none take it at build.

        Parameters
        ----------
        name : str, optional
            Default ``"camera"``.
        pos : sequence of 3 floats, optional
            Camera position.
        lookat : sequence of 3 floats, optional
            The point the camera looks at.
        up : sequence of 3 floats, optional
            The world direction that appears up in the image.
        fov : float, optional
            Vertical field of view in degrees, between 0 and 180.
        resolution : (int, int), optional
            ``(width, height)`` in pixels. Default: the resolution of the scene's earlier cameras, or
            320 x 240 for the first one.

        Returns
        -------
        Camera
            An unbound handle; it works once :meth:`build` has run, and ``sim.camera(name)`` returns it.

        Raises
        ------
        SceneError
            The resolution differs from an earlier camera's, the pose is degenerate, an argument is not
            valid, the name is taken, or the scene is already built.
        """
        from neuron_sim.camera import Camera, look_at
        from neuron_sim.errors import CameraError, ShapeError

        self._check_open("add_camera")
        place = _vector(pos, 3, "pos")
        target = _vector(lookat, 3, "lookat")
        upward = _vector(up, 3, "up")
        angle = _scalar(fov, "fov", positive=True)
        if angle >= 180:
            raise _fail(f"fov must be between 0 and 180 degrees, got {angle:g}")
        if resolution is None:
            size = self._resolution or _DEFAULT_RESOLUTION
        else:
            values = list(resolution) if not isinstance(resolution, str) else []
            if len(values) != 2 or not all(isinstance(item, (int, np.integer)) and not isinstance(item, bool)
                                           and item > 0 for item in values):
                raise _fail(f"resolution must be (width, height) with two positive integers, got {resolution!r}")
            size = (int(values[0]), int(values[1]))
        if self._resolution is not None and size != self._resolution:
            width, height = self._resolution
            raise _fail(f"every camera of a scene has one resolution ({width}x{height} so far); give "
                        f"resolution=({width}, {height}) or leave it out")
        try:
            orientation = look_at(place, target, upward)
        except (CameraError, ShapeError) as error:
            raise _fail(f"camera pose: {error}") from None
        name = self._claim(name, "camera")
        mount = self._spec.worldbody.add_body(name=f"{name}/mount", pos=place,
                                              quat=[float(item) for item in orientation], mocap=True)
        mount.add_camera(name=name, fovy=angle, resolution=list(size))
        self._resolution = size
        self._resized = True
        camera = Camera(name, resolution=size, fov=angle)
        self._cameras[name] = camera
        return camera

    def add_light(self, name: str | None = None, *, pos: ArrayLike = (0, 0, 3), direction: ArrayLike = (0, 0, -1),
                  type: str = "directional", diffuse: ArrayLike = (0.7, 0.7, 0.7),
                  specular: ArrayLike = (0.3, 0.3, 0.3), castshadow: bool = True) -> str:
        """Add a light on the world body.

        Parameters
        ----------
        name : str, optional
            Default ``"light"``.
        pos : sequence of 3 floats, optional
            Position (point and spot lights).
        direction : sequence of 3 floats, optional
            Direction the light shines in (directional and spot lights); normalised here.
        type : str, optional
            ``"directional"``, ``"point"`` or ``"spot"``.
        diffuse, specular : sequence of 3 floats, optional
            Colours.
        castshadow : bool, optional
            Whether the light casts shadows.

        Returns
        -------
        str
            The light's name.

        Raises
        ------
        SceneError
            Unknown type, zero direction, an argument that is not valid, a taken name, or a built scene.
        """
        self._check_open("add_light")
        kind = type.lower() if isinstance(type, str) else None
        if kind not in _LIGHT_TYPES:
            raise _fail(f"unknown light type {type!r}; use 'directional', 'point' or 'spot'")
        place = _vector(pos, 3, "pos")
        heading = np.asarray(_vector(direction, 3, "direction"))
        length = float(np.linalg.norm(heading))
        if length < 1e-12:
            raise _fail("direction must not be zero")
        colours = _vector(diffuse, 3, "diffuse", nonnegative=True), _vector(specular, 3, "specular", nonnegative=True)
        name = self._claim(name, "light")
        light = self._spec.worldbody.add_light(name=name)
        light.pos = place
        light.dir = [float(item) for item in heading / length]
        light.type = _enum("mjtLightType", _LIGHT_TYPES[kind])
        light.diffuse = colours[0]
        light.specular = colours[1]
        light.castshadow = int(bool(castshadow))
        return name

    # ------------------------------------------------------------------------------------------ deformables

    def add_deformable(self, kind: str, shape: Any = None, *, mesh: Any = None, file: Any = None,
                       tets: Any = None, points: Any = None, material: Any = None, name: str | None = None,
                       pos: ArrayLike = (0, 0, 0), quat: ArrayLike = (1, 0, 0, 0), scale: Any = 1.0,
                       resolution: float | None = None, sampler: str = "grid", seed: int = 0,
                       velocity: ArrayLike = (0, 0, 0), pin: Any = None, attach: Any = None, couple: Any = None,
                       domain: Any = None, **options: Any) -> DeformableEntity:
        """Add a deformable body: particles, a tetrahedral solid, a cloth or a cable, in one call.

        The source is sampled at once (errors appear here); :meth:`build` fills every array and Options of
        the body's solver, and the returned handle reads and writes the body per environment. Shapes and
        materials live in ``ns.deformables``::

            from neuron_sim import deformables as nd

            jelly = scene.add_deformable("mpm", nd.Box((0.2, 0.2, 0.2)), material=nd.MpmElastic(),
                                         pos=(0, 0, 0.3), resolution=0.02,
                                         domain=((-0.5, -0.5, 0), (0.5, 0.5, 1)))

        The tetrahedral meshes and particle sets of a USD stage go in as they are read::

            beam = scene.add_deformable("fem", tets=ns.usd.tet_meshes("beam.usda"), material=nd.FemElastic())
            water = scene.add_deformable("sph", points=ns.usd.particles("water.usda"), material=nd.SphLiquid())

        Parameters
        ----------
        kind : str
            ``"mpm"`` (material point method: elastic, liquid, plastic, sand), ``"sph"`` (particle liquid),
            ``"pbd"`` (position-based solids, cloth and particles), ``"fem"`` (tetrahedral finite
            elements), ``"cloth"`` or ``"cable"``; any case.
        shape : shape, optional
            A shape of ``ns.deformables``: ``Box``, ``Sphere``, ``Ellipsoid``, ``Cylinder``, ``Capsule``,
            ``Mesh``, ``Sheet`` (cloth) or ``Polyline`` (cable), in its own frame.
        mesh : str, path-like, Mesh or (vertices, faces), optional
            A surface mesh: a file (OBJ and STL built in; other formats with the optional ``trimesh``
            package), an ``ns.deformables.Mesh`` or ``(vertices (n, 3), faces (m, 3))`` arrays.
        file : str or path-like, optional
            A tetrahedral mesh file (``.msh``, ``.vtk``, ``.node`` / ``.ele``), for fem bodies and PBD
            solids.
        tets : UsdTetLayout or (nodes, tets), optional
            A tetrahedral mesh given as arrays, for fem bodies and pbd bodies with ``PbdElastic``: the layout
            ``ns.usd.tet_meshes`` reads from a stage (any object with ``points`` (n, 3) and ``tets`` (m, 4)),
            or ``(nodes (n, 3), tets (m, 4))`` with zero-based node indices. It is used as given: every
            node must be a corner of a tetrahedron (a node no tetrahedron uses is refused), so node rows and
            index selectors follow the arrays. As with ``file``, ``resolution`` is refused. The body has one
            material, so the per-tetrahedron material ids of a stage are not used.
        points : UsdParticlePoints, list of them, or (n, 3) array, optional
            Particle positions, for mpm and sph bodies and pbd bodies with ``PbdParticles``: a particle set
            ``ns.usd.particles`` reads from a stage (any object with ``position`` (n, 3) and optional
            ``widths``), a list of them (joined in order) or an ``(n, 3)`` array. The points are used as
            given; ``sampler`` and ``seed`` do not apply. Each particle stands for ``spacing**3`` m^3 with
            the spacing from ``resolution`` when given, else the median of the positive ``widths``, else the
            median distance from each point to its nearest neighbour. The stage's per-point velocities are
            not used: give ``velocity=`` or call ``set_velocities`` after :meth:`build`. Give exactly one of
            ``shape``, ``mesh``, ``file``, ``tets`` and ``points``.
        material : material, optional
            An instance of a material of this kind (``nd.MpmElastic()``, ``nd.Cloth()``, ...); ``None`` means
            the kind's default material.
        name : str, optional
            The entity name; default the kind (``"mpm"``, then ``"mpm_1"``, ...).
        pos, quat, scale : optional
            Placement of the source in the world: position (m), unit quaternion ``w x y z`` and a scale (a
            number or three numbers; a negative factor mirrors).
        resolution : float, optional
            Sampling spacing in metres: particle spacing (mpm, sph, pbd particles), voxel (cube) edge (fem,
            pbd solids: each cube is split into six tetrahedra, whose edges run from ``resolution`` up to
            ``sqrt(3) * resolution``), edge length (cloth, pbd cloth) or segment length (cable). ``None`` means
            a default from the size of the source. Mass comes from the material's density, not from the
            resolution. With ``points`` it is the spacing each particle stands for (see ``points``); with
            ``file`` and ``tets`` it must be ``None``.
        sampler : {"grid", "poisson"}, optional
            Particle sampler of particle bodies; ``"poisson"`` is a Poisson-disk sampler seeded by ``seed``.
        seed : int, optional
            Seed of the ``"poisson"`` sampler; the same inputs and seed give the same particles.
        velocity : sequence of 3 floats, optional
            Initial velocity of every point in every environment, m/s.
        pin : selector, optional
            Points held fixed (fem, pbd, cloth, cable): a boolean mask, point indices, a function of the
            ``(n, 3)`` world points returning a boolean mask, or a world box ``((lower x, y, z), (upper x,
            y, z))``. MPM and SPH particles cannot be pinned.
        attach : sequence of (selector, str), optional
            Points tied to rigid bodies, each ``(selector, entity or body name)`` (fem, pbd, cloth, cable).
            The attachment is fixed in the body at the scene's initial pose.
        couple : None, True, "all", str or sequence of str, optional
            SPH bodies only: the rigid bodies the liquid pushes and is pushed by (``True`` or ``"all"``: every
            rigid body). Without it a liquid meets the scene's static geoms and its container only.
        domain : ((3,), (3,)), optional
            MPM and SPH bodies: the world box of the MPM grid or the SPH container; default a box around the
            body.
        **options
            Keywords of the kind: mpm ``grid_spacing``, ``wall_friction``; sph ``walls``
            (``"box"`` or ``"none"``), ``smoothing``; fem and pbd ``tetrahedralizer`` (``"voxel"``,
            ``"tetgen"``, ``"tetwild"``); cloth ``weight``; cable ``max_stretch``.

        Returns
        -------
        DeformableEntity
            The body's handle (``ns.DeformableEntity``): ``count``, ``rest_positions`` and topology at once;
            after :meth:`build` ``get_positions``, ``set_positions``, ``get_velocities``,
            ``set_velocities`` and ``advance``. ``sim.entity(name)`` returns the same object.

        Raises
        ------
        SceneError
            An unknown kind, source, material or keyword; not exactly one of ``shape``, ``mesh``, ``file``,
            ``tets``, ``points``; a source the kind or material does not take (``tets`` on mpm, sph, cloth and
            cable bodies; ``points`` on fem, cloth and cable bodies); ``resolution`` with ``tets``; ``tets`` or
            ``points`` that are not arrays of the stated shapes; ``pin`` or ``attach`` on MPM or SPH particles;
            ``couple`` on a kind other than sph; ``domain`` on a kind other than mpm and sph; a second kind that
            meets rigid bodies through a coupling link; a name that is taken; the scene is already built; or
            the source cannot be sampled (also a ValueError).
            The message says what to do instead.
        DependencyError
            A mesh format or tetrahedralizer that needs an optional package which is not installed.

        Notes
        -----
        One scene steps one coupling link: only one deformable kind may couple or attach to rigid bodies.
        Bodies of one kind share one solver (one MPM grid, one SPH liquid, ...), so some values must agree
        between them; the build says which. ``sim.step`` advances the solvers only: a scene with a cable that
        is not tied to rigid bodies is stepped with :meth:`step` or ``handle.advance``, which bind the cable's
        next frame after each step.
        """
        from neuron_sim.deformables import assembly, shapes
        from neuron_sim.deformables.bodies import KINDS

        self._check_open("add_deformable")
        given = [(what, value) for what, value in (("shape", shape), ("mesh", mesh), ("file", file),
                                                   ("tets", tets), ("points", points))
                 if value is not None]
        if len(given) != 1:
            listed = ", ".join(f"{what}=" for what, _ in given) or "none"
            raise _fail(f"add_deformable needs exactly one of shape=, mesh=, file=, tets= and points=; got {listed}")
        what, value = given[0]
        if what == "mesh":
            if isinstance(value, shapes.Mesh):
                pass
            elif isinstance(value, (str, os.PathLike)):
                value = shapes.Mesh.load(value)
            elif isinstance(value, (tuple, list)) and len(value) == 2:
                value = shapes.Mesh(*value)
            else:
                raise _fail(f"mesh must be a surface mesh file, an ns.deformables.Mesh or (vertices, faces), got "
                            f"{type(value).__name__}")
        elif what == "file":
            if not isinstance(value, (str, os.PathLike)):
                raise _fail(f"file must be the path of a tetrahedral mesh file, got {type(value).__name__}")
            value = os.fspath(value)
        elif what == "tets":
            value = _tet_source(value)
        elif what == "points":
            value = _point_source(value, resolution)
        placement = shapes.Placement(pos=pos, quat=quat, scale=scale)
        key = kind.lower() if isinstance(kind, str) else None
        name = self._claim(name, key if key in KINDS else "deformable")
        if self._deformables is None:
            self._deformables = assembly.DeformableSet()
        try:
            handle = self._deformables.add(kind, (what, value), material, placement, name=name,
                                           resolution=resolution, sampler=sampler, seed=seed, velocity=velocity,
                                           pin=pin, attach=attach, couple=couple, domain=domain, options=options)
        except BaseException:
            self._names.discard(name)
            raise
        self._record(handle, "", ())
        return handle

    def add_options(self, *options: Any) -> None:
        """Add topic Options to attach when the Sim is built.

        Parameters
        ----------
        *options : Options
            ``ns.render.Options(...)``, ``ns.fem.Options(...)``, ... .

        Raises
        ------
        SceneError
            The scene is already built (attach to ``scene.sim`` instead).
        """
        self._check_open("add_options")
        self._options.extend(options)

    # ------------------------------------------------------------------------------------------ terrain and drones

    def add_terrain(self, terrain: str | Terrain | ArrayLike = "flat", *, name: str | None = None,
                    pos: ArrayLike = (0, 0, 0), horizontal_scale: float | None = None,
                    size: ArrayLike | None = None, difficulty: float | None = None, seed: int | None = 0,
                    base: float = 1.0, friction: Any = None, rgba: ArrayLike | None = (0.45, 0.5, 0.45, 1),
                    **params: Any) -> str:
        """Add a fixed terrain: one height field and one height-field geom on the world body.

        The terrain's grid is centred on ``pos``: sample ``[i, j]`` of an ``(rows, cols)`` grid with spacing
        ``h`` sits at ``x = pos_x - size_x / 2 + j * h`` and ``y = pos_y - size_y / 2 + i * h``, with
        ``size_x = (cols - 1) * h`` and ``size_y = (rows - 1) * h``, and its surface is at ``pos_z`` plus the
        height there. Heights are in metres. See :mod:`neuron_sim.terrain` for the conventions and the kinds.

        Contact uses the engine's height-field contact. Spheres, capsules, boxes and meshes collide with a
        terrain on every device; ``ns.terrain.contact_shapes()`` lists the devices on which each routine is
        verified. Ellipsoids and cylinders that can touch it make the build fail (set their ``contype`` and
        ``conaffinity`` to 0); planes never touch it.

        Parameters
        ----------
        terrain : str, Terrain or array_like, optional
            A kind name from ``ns.terrain.KINDS`` (``"flat"``, ``"random_uniform"``, ``"slope"``,
            ``"pyramid_slope"``, ``"stairs"``, ``"pyramid_stairs"``, ``"stepping_stones"``,
            ``"discrete_obstacles"``, ``"wave"``), made with ``ns.terrain.generate``; a
            :class:`neuron_sim.terrain.Terrain` (``ns.terrain.generate``, ``ns.terrain.grid``, ...); or a 2-D
            array of heights in metres, row ``i`` along +Y and column ``j`` along +X, at least 2 by 2.
        name : str, optional
            Default ``"terrain"``. The height-field asset and its geom get this name.
        pos : sequence of 3 floats, optional
            Placement of the terrain's centre; heights are relative to ``pos[2]``.
        horizontal_scale : float, optional
            Spacing of the samples in metres. For a kind name, default 0.1; for an array, required; not
            given with a Terrain, which has its own.
        size : sequence of 2 floats, optional
            Extent ``(size_x, size_y)`` in metres of a kind, rounded to whole samples; default ``(8, 8)``.
            Kind names only.
        difficulty : float, optional
            In ``[0, 1]``: sets the kind's parameters through ``ns.terrain.difficulty_params``. Kind names
            only.
        seed : int or None, optional
            Seed of the kind's random choices (default 0, so the same arguments give the same terrain);
            ``None`` takes fresh entropy. Used only with a kind name.
        base : float, optional
            Thickness in metres of the solid below the lowest point, positive.
        friction : float or sequence of 3 floats, optional
            Sliding friction, or sliding, torsional and rolling friction.
        rgba : sequence of 4 floats or None, optional
            Colour, each value in ``[0, 1]``; ``None`` keeps the model default.
        **params
            Keyword arguments of the kind's function (``step_height=0.1``, ``grade=0.3``, ...); they override
            the difficulty's. Kind names only.

        Returns
        -------
        str
            The terrain's name (its geom name in the model). A terrain is fixed, like a plane, so there is
            no entity handle.

        Raises
        ------
        SceneError
            Unknown kind, ``size``, ``difficulty`` or kind parameters given with a Terrain or an array, an
            array without ``horizontal_scale``, a Terrain with ``horizontal_scale``, a height array that is not
            2-D and finite, an argument that is not valid, a taken name, or a built scene (also a ValueError).

        Notes
        -----
        To place robots on the terrain, make the Terrain first and use its tile centres or heights:
        ``terrain.origins[r, c]`` is the centre of tile ``(r, c)`` with the height there, and
        ``terrain.height_at(x, y)`` the height at terrain-centred ``(x, y)``; add ``pos`` and a clearance.
        A robot file that brings its own floor (the shipped quadruped brings a height field) needs
        ``world=False``, or that floor lies over the terrain; start it from a keyframe such as
        ``dog.keyframe("standing")`` after the build.

        Examples
        --------
        >>> terrain = ns.terrain.grid(("slope", "stairs"), levels=3, seed=1)
        >>> scene = ns.Scene()
        >>> scene.add_terrain(terrain)
        'terrain'
        >>> dog = scene.add_robot("quadruped", name="dog", pos=terrain.origins[2, 1] + (0, 0, 0.05), world=False)
        >>> scene.add_terrain("wave", name="waves", pos=(20, 0, 0), size=(6, 6), amplitude=0.05)
        'waves'
        """
        from neuron_sim.errors import InvalidArgumentError, SceneError
        from neuron_sim.terrain import terrain_grid, terrain_heights, terrain_hfield

        self._check_open("add_terrain")
        place = _vector(pos, 3, "pos")
        thickness = _scalar(base, "base", positive=True)
        colour = None if rgba is None else _rgba(rgba)
        options = [label for label, value in (("size", size), ("difficulty", difficulty)) if value is not None]
        options += sorted(params)
        try:
            if isinstance(terrain, str):
                if terrain not in terrain_heights.KINDS:
                    raise _fail(f"unknown terrain kind {terrain!r}; kinds: {', '.join(terrain_heights.KINDS)}")
                grid = terrain_grid.generate(terrain, size=(8.0, 8.0) if size is None else size,
                                             horizontal_scale=0.1 if horizontal_scale is None else horizontal_scale,
                                             difficulty=difficulty, seed=seed, **params)
            elif isinstance(terrain, terrain_grid.Terrain):
                if options:
                    raise _fail(f"{', '.join(options)} shape a terrain made from a kind name; a Terrain is "
                                "already made, so give them to ns.terrain.generate instead")
                if horizontal_scale is not None:
                    raise _fail("horizontal_scale is taken from the Terrain; give it only with a kind name or a "
                                "height array")
                grid = terrain
            else:
                if options:
                    raise _fail(f"{', '.join(options)} shape a terrain made from a kind name, not a height array")
                if horizontal_scale is None:
                    raise _fail("a height array needs horizontal_scale, the spacing of its samples in metres")
                grid = terrain_grid.from_heights(terrain, horizontal_scale)
        except SceneError:
            raise
        except (InvalidArgumentError, ValueError) as error:
            raise _fail(f"could not make the terrain: {error}") from None

        name = self._claim(name, "terrain")
        if any(str(field.name) == name for field in getattr(self._spec, "hfields", ())):
            self._names.discard(name)
            raise _fail(f"the scene already has a height field named {name!r}; pick another name")
        try:
            terrain_hfield.add_to_spec(self._spec, grid, name=name, pos=place, base=thickness, friction=friction,
                                       rgba=colour)
        except (InvalidArgumentError, ValueError) as error:
            self._names.discard(name)
            raise _fail(f"could not add terrain {name!r}: {error}") from None
        return name

    def add_drone(self, *, name: str | None = None, pos: ArrayLike = (0, 0, 0.5), quat: ArrayLike = (1, 0, 0, 0),
                  rotor: RotorModel | None = None, file: Any = None) -> Drone:
        """Add a quadrotor drone whose rotors are commanded by speed or thrust in every environment.

        The model is ``ns.robotics.drone_spec(rotor, file=file)``: the drone file with one site actuator
        per rotor site, whose control is the rotor thrust in newtons. A rotor turning at ``w`` rad/s pushes
        along its site's +z axis with ``kf * w**2`` newtons and twists the body with the drag torque
        ``km * w**2`` newton metres (``kf``, ``km`` from ``rotor``). The existing actuation step applies them
        on every device. The drone is added like :meth:`add_robot`, with its free joint kept.

        Parameters
        ----------
        name : str, optional
            The entity name; default the model name, ``"drone"`` for the shipped model.
        pos : sequence of 3 floats, optional
            Start position of the drone's frame in metres.
        quat : sequence of 4 floats, optional
            Start orientation ``(w, x, y, z)``; normalised here.
        rotor : RotorModel, optional
            Rotor constants, speed limit, rotor site names and spins, and an optional motor time constant;
            default ``ns.robotics.RotorModel()`` (a 27 g quadrotor).
        file : str, path-like or mujoco.MjSpec, optional
            A drone that has the rotor sites of ``rotor``, in any form :meth:`add_robot` takes: an MJCF or
            URDF path, MJCF text, a shipped model name or a specification (copied); default the shipped model
            ``"drone"`` (``ns.asset("drone")``).

        Returns
        -------
        neuron_sim.robotics.Drone
            A handle wrapping the drone's entity: ``set_rotor_speeds``, ``set_thrusts``, ``hover_speed``,
            ... and every Entity method (``get_pos``, ``get_quat``, ...). It works once :meth:`build` has
            run. ``scene.entity(name)`` and ``sim.entity(name)`` return the plain Entity;
            ``ns.robotics.Drone(sim.entity(name), rotor)`` wraps one again.

        Raises
        ------
        SceneError
            No such file or shipped model, the source cannot be parsed, a rotor site is missing, a rotor
            constant is not valid, an argument is not valid, the name is taken, or the scene is already built
            (also a ValueError).
        InvalidTypeError
            ``rotor`` is not a RotorModel, or ``file`` is of an unsupported type (also a TypeError).

        Examples
        --------
        >>> scene = ns.Scene()
        >>> scene.add_plane()
        'ground'
        >>> drone = scene.add_drone(pos=(0, 0, 0.5))
        >>> sim = scene.build(nenv=8)
        >>> drone.set_rotor_speeds([drone.hover_speed()] * drone.n_rotors)
        >>> sim.step(100)
        >>> drone.get_pos().shape
        (8, 3)
        """
        from neuron_sim.errors import InvalidArgumentError, SceneError
        from neuron_sim.robotics import quadrotor

        self._check_open("add_drone")
        _vector(pos, 3, "pos")                          # checked before the drone file is read
        _unit(quat)
        try:
            spec = quadrotor.drone_spec(rotor, file=file)
        except SceneError:
            raise
        except (InvalidArgumentError, ValueError) as error:
            raise _fail(f"could not make the drone model: {error}") from None
        entity = self.add_robot(spec, name=name, pos=pos, quat=quat)
        return quadrotor.Drone(entity, rotor)

    # ------------------------------------------------------------------------------------------ lookups

    def entity(self, name: str) -> Entity | DeformableEntity:
        """Return the handle of an entity of the scene.

        Parameters
        ----------
        name : str
            One of :meth:`entities`; after build also any name ``sim.entity`` accepts.

        Returns
        -------
        Entity or DeformableEntity
            The handle ``add_*`` returned (the same object ``sim.entity(name)`` returns after build): an
            ``Entity`` for robots, objects and named bodies, the ``DeformableEntity`` for a body added with
            :meth:`add_deformable`.

        Raises
        ------
        InvalidTypeError
            ``name`` is not a string (also a TypeError).
        UnknownNameError
            No entity has that name; the message lists the names (also a KeyError).
        """
        if not isinstance(name, str):
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError(f"entity name must be a string; got {type(name).__name__}")
        if name in self._entities:
            return self._entities[name]
        if self._sim is not None:
            return self._sim.entity(name)
        from neuron_sim.errors import UnknownNameError, unknown

        raise UnknownNameError(unknown("entity", name, self._entities))

    def camera(self, name: str) -> Camera:
        """Return the handle of a camera of the scene.

        Parameters
        ----------
        name : str
            A camera added with :meth:`add_camera`; after build also any camera of the model, such as
            ``"humanoid/side"`` from a robot file.

        Returns
        -------
        Camera
            The handle :meth:`add_camera` returned (the same object ``sim.camera(name)`` returns after build).

        Raises
        ------
        InvalidTypeError
            ``name`` is not a string (also a TypeError).
        UnknownNameError
            No camera has that name; the message lists the names (also a KeyError).
        """
        if not isinstance(name, str):
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError(f"camera name must be a string; got {type(name).__name__}")
        if name in self._cameras:
            return self._cameras[name]
        if self._sim is not None:
            return self._sim.camera(name)
        from neuron_sim.errors import UnknownNameError, unknown

        raise UnknownNameError(unknown("camera", name, self._cameras))

    def entities(self) -> tuple[str, ...]:
        """Return the entity names: the source's named top-level bodies, then every ``add_*`` entity in order."""
        return tuple(self._entities)

    def cameras(self) -> tuple[str, ...]:
        """Return the camera names: those added with :meth:`add_camera` before build; every named camera of
        the model after build."""
        if self._sim is not None:
            return tuple(name for name in self._sim.cameras() if name)
        return tuple(self._cameras)

    def to_xml(self) -> str:
        """Return the scene as MJCF text.

        MuJoCo compiles the specification to write it, so errors that :meth:`build` would report show here
        too. Mesh, height field and texture files of the scene source and of robots added from a file are
        referred to by absolute path. Those of MJCF text and of specifications keep their names as given,
        since they have no folder to resolve against.

        Raises
        ------
        SceneError
            MuJoCo could not compile or write the scene (also a ValueError).
        """
        try:
            return self._spec.to_xml()
        except ValueError as error:
            raise _fail(f"MuJoCo could not write the scene: {error}") from None

    # ------------------------------------------------------------------------------------------ build

    def _harmonise_cameras(self) -> None:
        """Give cameras without a resolution the scene's, then check that all cameras share one."""
        cameras = list(getattr(self._spec, "cameras", ()))
        if self._resolution is not None:
            for camera in cameras:
                if tuple(int(item) for item in camera.resolution) == _UNSET_RESOLUTION:
                    camera.resolution = list(self._resolution)
        sizes = {}
        for index, camera in enumerate(cameras):
            label = str(camera.name or f"camera {index}")
            sizes[label] = tuple(int(item) for item in camera.resolution)
        if len(set(sizes.values())) > 1:
            listed = ", ".join(f"{label}: {width}x{height}" for label, (width, height) in sizes.items())
            raise _fail("every camera of a scene must have one resolution; the cameras have " + listed +
                        ". Set them through scene.spec, or add a camera with the resolution the others should "
                        "take (cameras without a resolution take it)")

    def _lift_contact_cap(self) -> None:
        """Give the scene the ``max_contact_points`` numeric of its robots' files.

        Attaching prefixes a file's numeric (``arm/max_contact_points``), and the contact layout reads only the
        unprefixed name. So when every robot added with :meth:`add_robot` has the numeric in its file and the
        scene has none of its own, the scene gets one: the sum of the robots' values, so each robot keeps the
        slots its file asks for. A robot without the numeric is uncapped, and so then is the scene. A numeric
        the scene sets itself (its source, or ``scene.spec.add_numeric``) is kept as it is. A build that failed
        leaves the numeric it added; the next build replaces it, so robots added in between count.
        """
        if self._lifted_cap is not None:
            self._spec.delete(self._lifted_cap)
            self._lifted_cap = None
        caps = list(self._contact_caps.values())
        if not caps or any(cap is None for cap in caps):
            return
        if any(str(numeric.name) == _CONTACT_CAP for numeric in getattr(self._spec, "numerics", ())):
            return
        self._lifted_cap = self._spec.add_numeric(name=_CONTACT_CAP, data=[float(sum(caps))], size=1)

    def _compile(self) -> Any:
        """Compile the specification; keyframes of the source are dropped only when they keep it from compiling.

        MuJoCo 4.1 pads a keyframe shorter than the state with the default values of the rest (``qpos0`` for
        the added bodies), so a source keyframe usually survives added entities. When the first compile fails
        and entities were added to a source with keyframes, the specification is compiled once more without
        its keyframes. Only when that compiles do the keyframes stay deleted (with a warning); otherwise the
        failure had another cause, the keyframes are put back, and the ``SceneError`` carries MuJoCo's message
        for the specification without keyframes. (The probe is not a ``spec.copy()``: MuJoCo leaves out of a
        copy the sensors whose object it cannot find, so a copy can compile where the scene does not.)
        """
        try:
            return self._spec.compile()
        except ValueError as error:
            keys = list(getattr(self._spec, "keys", ()))
            if not (self._resized and keys):
                raise _fail(f"MuJoCo could not compile the scene: {error}") from None
            first = error
        fields = ("time", "qpos", "qvel", "act", "mpos", "mquat", "ctrl", "plastic")
        saved = []
        for key in keys:
            values = {field: getattr(key, field) for field in fields if hasattr(key, field)}
            values = {field: (float(value) if field == "time" else [float(item) for item in value])
                      for field, value in values.items()}
            saved.append((str(key.name or "") or None, str(key.info or "") or None, values))
            self._spec.delete(key)
        try:
            model = self._spec.compile()
        except ValueError as error:
            for name, info, values in saved:
                self._spec.add_key(name=name, info=info, **values)
            raise _fail(f"MuJoCo could not compile the scene: {error}") from None
        warnings.warn(f"the {len(keys)} keyframe(s) of the scene source were dropped: the added entities change "
                      f"the size of the state (MuJoCo said: {first})", stacklevel=3)
        return model

    def build(self, nenv: int = 1, device: str = "cpu", dtype: DTypeLike = np.float32, *,
              warmup: bool | None = None) -> Sim:
        """Compile the scene and make its Sim.

        Build is where the model is compiled and, on trainium, where the step program is compiled (about a
        minute for a humanoid); without it the first ``step()`` pays that time. The Sim gets the scene's
        Options; every handle returned by ``add_*`` is bound to it, and ``sim.entity(name)`` and
        ``sim.camera(name)`` return those same objects. Kinematics are computed once (``forward``), so
        positions and camera images can be read at once. A scene is built once. A scene whose robots have
        velocity gains and whose integrator nobody chose is built with ``implicitfast`` (see :meth:`add_robot`).

        A physics-only scene builds inside ``ns.envs_per_partition`` (or ``ns.shards``) as it does outside
        it, and on trainium the Sim keeps the setting in force at the build. On trainium, a scene whose
        Options or deformable bodies add topic extensions or renders to the step is refused inside
        ``ns.envs_per_partition`` above 1, and inside ``ns.shards`` when the batch is split across more than
        one core (``ns.shards()`` with no count uses every core of one chip). On trainium state packed
        several environments per partition, the build forward and the warm-up copy the state through the
        host once each.

        Parameters
        ----------
        nenv : int, optional
            Number of environments.
        device : str, optional
            ``"cpu"`` (the default; also ``"reference"``), ``"simulator"`` or ``"trainium"`` (also
            ``"trn"``).
        dtype : dtype, optional
            ``np.float32`` (default) or ``np.float64`` (cpu only); ``None`` means the default, float32.
        warmup : bool, optional
            Run one step and put the state back, so the step program is compiled here. ``None`` (the
            default) means ``True`` on trainium and ``False`` elsewhere. The state after build is the same
            either way. A model with MuJoCo history or userdata (sensor delays, ``<size nuserdata>``) has a
            state that cannot be saved; build then skips the warm-up with a warning. ``sim.warmup()`` does
            the same later.

        Returns
        -------
        Sim
            The Sim, also kept as :attr:`sim`.

        Raises
        ------
        SceneError
            The scene is already built, the time step (``dt=`` or the source's ``<option timestep>``) is
            zero, negative or not finite (also once rounded to ``dtype``), the cameras do not share one
            resolution, MuJoCo could not compile the scene, an entity or camera is not in the compiled model,
            or a deformable body cannot be built on this device or next to the scene's Options (also a
            ValueError).
        DeviceError
            Unknown device, or ``device="trainium"`` on a machine without a Trainium device (``/dev/neuron0``;
            also a ValueError).
        ToolchainMissing
            ``device="simulator"`` without ``nki``, or ``device="trainium"`` without ``nki`` or ``nrtpy``
            (``ns.ops.ToolchainMissing``, also a ModuleNotFoundError); the message gives the install command.
        InvalidTypeError
            Wrong dtype, ``nenv`` or ``warmup`` (also a TypeError).
        InvalidArgumentError
            ``nenv`` is negative (also a ValueError).
        UnsupportedModelError
            The model uses a MuJoCo feature the engine does not support (also a NotImplementedError); the
            message says what to use instead.
        UnsupportedSettingError
            On trainium inside ``ns.envs_per_partition`` above 1, or inside ``ns.shards`` with the batch split
            across more than one core, the scene's Options or deformable bodies add topic extensions or
            renders to the step, which packed or split state does not run (also a NotImplementedError).
        """
        from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, UnknownNameError

        if self._sim is not None:
            raise _fail("the scene is already built; build() runs once per Scene. Use scene.sim, or make a new "
                        "Scene")
        code = device_code(device)
        dtype = _real_dtype(dtype)
        if isinstance(nenv, (bool, np.bool_)) or not isinstance(nenv, Integral):
            raise InvalidTypeError(f"nenv must be a nonnegative integer, got {nenv!r}")
        if nenv < 0:
            raise InvalidArgumentError(f"nenv must be a nonnegative integer, got {nenv!r}")
        timestep = float(self._spec.option.timestep)
        if not math.isfinite(timestep) or timestep <= 0:
            raise _fail(f"the time step (<option timestep> of the source, or scene.spec.option.timestep) must "
                        f"be a positive finite number of seconds, got {timestep!r}")
        with np.errstate(over="ignore", under="ignore"):
            narrowed = float(np.dtype(dtype).type(timestep))
        if not math.isfinite(narrowed) or narrowed <= 0:
            raise _fail(f"the time step (dt=, <option timestep> of the source, or scene.spec.option.timestep) "
                        f"{timestep!r} is {narrowed!r} in {np.dtype(dtype).name}; it must be a positive finite "
                        f"number of seconds in the build dtype")
        if warmup is None:
            warmup = code == "trn"
        elif not isinstance(warmup, (bool, np.bool_)):
            raise InvalidTypeError(f"warmup must be True, False or None, got {warmup!r}")
        deformables = self._deformables if self._deformables else None
        entity_roots = {name: roots for name, (_, roots) in self._records.items() if roots}
        if deformables is not None:
            deformables.prepare(self._spec, entity_roots, nenv, code, dtype)
        self._harmonise_cameras()
        self._lift_contact_cap()

        def make() -> tuple[Any, Any, Sim]:
            model = self._compile()
            options = tuple(self._options)
            if deformables is not None:
                options = (*options, *deformables.options(model, entity_roots, nenv, code, dtype, self._options))
            engine = None
            if any(callable(getattr(option, "build_model", None)) for option in options):
                spec = self._spec.copy()
                override = _integrator_override(options)
                if override is not None:
                    spec.option.integrator = int(override)
                try:
                    engine = _built_model(spec, options)
                except ValueError as error:
                    # A plain ValueError from building the engine model (a mesh the contact Options cannot
                    # split, ...) becomes the documented SceneError; the engine's own errors keep their type.
                    from neuron_sim.errors import Error

                    if isinstance(error, Error):
                        raise
                    raise _fail(str(error)) from error
            return model, engine, Sim(model if engine is None else engine, nenv, device, dtype, options=options)

        implicit = self._servo_integrator()
        euler = _enum("mjtIntegrator", "mjINT_EULER")
        try:
            model, engine, sim = make()
        except NotImplementedError as error:
            if not implicit:
                raise
            # The implicitfast step cannot run this model (a delayed actuator, polynomial damping, ...): build
            # it with Euler, as the scene asked for nothing else, and say that the velocity gains may not hold.
            self._spec.option.integrator = euler
            model, engine, sim = make()
            warnings.warn(f"the scene is built with the Euler integrator, not implicitfast ({error}); the velocity "
                          f"gains (kv) of add_robot are then stepped explicitly and a large kv on a light joint "
                          f"can make the simulation diverge. Lower kv or choose Scene(integrator=...)",
                          stacklevel=2)
        except BaseException:
            if implicit:                 # a failed build leaves the scene's integrator as it found it
                self._spec.option.integrator = euler
            raise
        if engine is not None:
            sim._mj_model = model
        sim._keyframes = dict(self._keyframes)
        for name, (prefix, roots) in self._records.items():
            sim._entity_specs[name] = (prefix, roots)
        try:
            for name, entity in self._entities.items():
                try:
                    entity._bind(sim)
                except UnknownNameError as error:
                    raise _fail(f"entity {name!r} is not in the compiled model: {error}") from None
                sim._handles[("entity", name)] = entity
            for name, camera in self._cameras.items():
                try:
                    camera._bind(sim)
                except UnknownNameError as error:
                    raise _fail(f"camera {name!r} is not in the compiled model: {error}") from None
                sim._handles[("camera", name)] = camera
            sim.forward()
            if warmup and deformables is not None and not deformables.warmup:
                warnings.warn("build skipped the warm-up: a deformable body of the scene needs host work after "
                              "every step (a cable binds its next frame), which a warm-up step would leave behind; "
                              "the first step() compiles the step program", stacklevel=2)
                warmup = False
            if warmup:
                sim._warmup(stacklevel=3)        # a skip warning points at the caller of build
        except BaseException:
            # The Sim is thrown away: handles bound to it go back to unbound, so their next use raises
            # NotBuiltError and a later build binds them again.
            self._unbind(sim)
            raise
        self._sim = sim
        return sim

    def _servo_integrator(self) -> bool:
        """Give an empty world with add_robot velocity gains the implicitfast integrator; return whether it did.

        A position servo with ``kv > 0`` or a velocity servo applies a force ``-kv * qdot``. MuJoCo's Euler
        step integrates joint damping implicitly but this actuator force explicitly, which diverges once ``kv
        * dt`` exceeds about twice the joint's inertia: the fingers of ``ns.asset("arm")`` (inertia about 2e-4)
        with ``kv=5`` and ``dt=0.002``. MuJoCo recommends implicitfast for actuator damping; it is used when
        the scene started from no source and without ``integrator=``, the integrator is still Euler, no
        ``ns.rigid.Options(integrator=...)`` replaces it, and the scene has no deformable body (their rigid
        links need Euler).
        """
        euler = _enum("mjtIntegrator", "mjINT_EULER")
        if not (self._integrator_free and self._velocity_gains) or self._deformables is not None:
            return False
        if int(self._spec.option.integrator) != int(euler) or _integrator_override(tuple(self._options)) is not None:
            return False
        self._spec.option.integrator = _enum("mjtIntegrator", "mjINT_IMPLICITFAST")
        return True

    def _unbind(self, sim: Sim) -> None:
        """Put every entity, deformable and camera handle bound to ``sim`` back to unbound."""
        for handle in (*self._entities.values(), *self._cameras.values()):
            if getattr(handle, "_sim", None) is not sim:
                continue
            handle._sim = None
            if hasattr(handle, "_index"):
                handle._index = -1
            if getattr(handle, "_ties_sim", None) is sim:
                handle._ties, handle._ties_sim = None, None

    def step(self, n: int = 1) -> None:
        """Advance every environment by ``n`` steps: ``scene.sim.step(n)``.

        When a deformable body needs host work after each step (a cable binds its next frame), the steps run
        one at a time with that work after each. ``sim.step(n)`` gives the same cable: it binds the next frame
        from the last commit before every step that no bind preceded.

        Parameters
        ----------
        n : int, optional
            Number of steps, at least 0; default 1.

        Raises
        ------
        NotBuiltError
            The scene is not built yet.
        InvalidTypeError
            ``n`` is not an integer (also a TypeError).
        InvalidArgumentError
            ``n`` is negative (also a ValueError).
        """
        sim = self.sim
        if not self._deformables or not self._deformables.stepwise:
            sim.step(n)
            return
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError("n must be a nonnegative integer")
        if n < 0:
            from neuron_sim.errors import InvalidArgumentError

            raise InvalidArgumentError("n must be a nonnegative integer")
        for _ in range(int(n)):
            sim.step(1)
            self._deformables.after_step(sim)

    def reset(self, env_ids: Sequence[int] | None = None, **overrides: Any) -> None:
        """Reset environments: ``scene.sim.reset(env_ids, **overrides)``.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; default all.
        **overrides
            The keyword arguments of ``Sim.reset``: ``qpos``, ``qvel``, ``keyframe`` and ``policy``.

        Raises
        ------
        NotBuiltError
            The scene is not built yet.
        InvalidTypeError, OutOfRangeError, ShapeError, FieldError, DeviceError
            As ``Sim.reset``.
        """
        self.sim.reset(env_ids, **overrides)

    def __repr__(self) -> str:
        """Entities, cameras, Options and whether the scene is built."""
        state = f"built: {self._sim!r}" if self._sim is not None else "not built"
        return (f"Scene(entities={list(self._entities)!r}, cameras={list(self._cameras)!r}, "
                f"options={len(self._options)}, {state})")
