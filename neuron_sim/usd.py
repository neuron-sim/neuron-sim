"""Read USDA stages: rigid scenes for a Sim, and plain arrays for the deformable inputs.

A stage is given as a path to a ``.usda`` file (a str or any path-like) or as USDA text, a string that starts
with ``#usda``. Only the text form of USD is read: ``.usd``, ``.usdc`` and ``.usdz`` files raise
:class:`~neuron_sim.errors.UnsupportedModelError`; export the stage as ``.usda`` text first. No other files
are opened, except the ``.usda`` sublayers of a rigid stage, which resolve next to the stage file.

Rigid scenes (Cube, Sphere and Cylinder bodies with joints and limits) become a model or a Sim::

    import neuron_sim as ns

    sim = ns.usd.load("robot.usda", nenv=16, device="cpu")
    sim.step(100)
    model = ns.usd.compile("robot.usda")          # the mujoco.MjModel only

Deformable inputs come back as plain arrays, ready for the FEM, particle, cloth and cable inputs::

    layout = ns.usd.tet_meshes("block.usda")      # FEM tetrahedra
    points = ns.usd.particles("sand.usda")        # SPH or MPM particles
    sheet = ns.usd.cloth_layout("flag.usda", fixed_nodes=[0, 1])
    cables = ns.usd.cable_materials("rope.usda")

Every reader returns the dataclasses of the readers under ``neuron_sim.io``; arrays are not copied again.

One stage may hold rigid bodies, ``TetMesh``, ``Points``, ``BasisCurves`` and plain ``Mesh`` prims together:
:func:`compile` skips the ``TetMesh``, ``Points``, ``BasisCurves`` and plain ``Mesh`` prims, and :func:`tet_meshes`,
:func:`particles`, :func:`meshes` and :func:`curves` each read their own prims and skip every other one. A
prim of a deformable reader must sit at the root or under plain ``Scope`` / ``Xform`` prims (no metadata, no
properties); under a transformed or physics prim it raises UnsupportedModelError, since its transform would be
lost. These readers accept the layer metadata of a rigid stage (``upAxis``, ``metersPerUnit``,
``kilogramsPerUnit``, ``defaultPrim``, ``framesPerSecond``, ``timeCodesPerSecond``); ``upAxis`` must be
``"Z"`` (they do not turn a Y-up stage, as :func:`compile` does). In a combined stage author
``upAxis = "Z"`` and ``metersPerUnit = 1``: :func:`compile` reads a stage without them as Y-up centimetres.

Every entry raises the same errors for the same stage, and so does ``ns.Sim`` on a stage: a USD feature that
is not read raises :class:`~neuron_sim.errors.UnsupportedModelError` (also a NotImplementedError), and a
malformed stage or input raises :class:`~neuron_sim.errors.InvalidArgumentError` (also a ValueError). A
missing file raises FileNotFoundError.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from neuron_sim.runtime.device_names import canonical

if TYPE_CHECKING:
    from neuron_sim.io.usd.usd_cable_materials import CableMaterials
    from neuron_sim.io.usd.usd_cloth_layout import UsdClothLayout
    from neuron_sim.io.usd.usd_cloth_materials import ClothMaterials
    from neuron_sim.io.usd_geometry.usd_linear_curves import UsdLinearCurves
    from neuron_sim.io.usd_geometry.usd_particle_points import UsdParticlePoints
    from neuron_sim.io.usd_geometry.usd_tet_layout import UsdTetLayout
    from neuron_sim.io.usd_geometry.usda_mesh import UsdaMesh
    from neuron_sim.io.usd_physics.usd_limit_provenance import UsdLimitProvenance
    from neuron_sim.runtime import loader
    from neuron_sim.sim import Sim

__all__ = [
    "compile",
    "load",
    "tet_meshes",
    "particles",
    "meshes",
    "cloth_materials",
    "cloth_layout",
    "curves",
    "cable_materials",
    "limit_sources",
]

Source = str | os.PathLike

_BINARY_SUFFIXES = (".usd", ".usdc", ".usdz")
_BINARY_MAGIC = b"PXR-USDC"
_BINARY = "binary USD is not supported; export the stage as .usda text"
_EXPECTED = "expected a .usda path or USDA text starting with '#usda'"


def _stage(source: Source) -> str | Path:
    """Return USDA text as it is, or the resolved path of a ``.usda`` file.

    Binary suffixes raise UnsupportedModelError. Anything else that is neither USDA text nor a ``.usda`` path
    raises InvalidArgumentError. A missing file raises FileNotFoundError.
    """
    from neuron_sim.errors import InvalidArgumentError, UnsupportedModelError
    if isinstance(source, str) and source.lstrip().startswith("#usda"):
        return source
    if not isinstance(source, (str, os.PathLike)):
        raise InvalidArgumentError(f"{_EXPECTED}, got {type(source).__name__}")
    name = os.fspath(source)
    if not isinstance(name, str):
        raise InvalidArgumentError(f"{_EXPECTED}, got a bytes path")
    path = Path(name)
    suffix = path.suffix.lower()
    if suffix in _BINARY_SUFFIXES:
        raise UnsupportedModelError(_BINARY)
    if suffix != ".usda":
        raise InvalidArgumentError(_EXPECTED)
    path = path.resolve()
    with path.open("rb") as stream:
        if stream.read(len(_BINARY_MAGIC)) == _BINARY_MAGIC:
            raise UnsupportedModelError(_BINARY)
    return path


def _read(call, *args, **kwargs):
    """Call a USD reader and give its errors the package classes every USD entry raises.

    Package errors pass unchanged. A ``NotImplementedError`` (a USD feature that is not read) becomes
    :class:`~neuron_sim.errors.UnsupportedModelError` and a ``ValueError`` (a malformed stage or input)
    becomes :class:`~neuron_sim.errors.InvalidArgumentError`; the original is the ``__cause__``. Both new
    classes are still a NotImplementedError and a ValueError. ``ns.Sim`` on a stage uses the same mapping.
    """
    from neuron_sim.errors import Error, InvalidArgumentError, UnsupportedModelError
    try:
        return call(*args, **kwargs)
    except Error:
        raise
    except NotImplementedError as error:
        raise UnsupportedModelError(f"the stage uses a USD feature that is not read: {error}") from error
    except ValueError as error:
        raise InvalidArgumentError(f"the USD input cannot be read: {error}") from error


def _text(source: Source) -> str:
    """Return the USDA text of a stage given as text or as a ``.usda`` path (see :func:`_stage`)."""
    stage = _stage(source)
    if isinstance(stage, Path):
        return stage.read_text(encoding="utf-8")
    return stage


# ------------------------------------------------------------------------------------------------ rigid


def compile(source: Source) -> loader.mujoco.MjModel:
    """Compile a rigid USDA stage into a ``mujoco.MjModel``.

    The stage holds Cube, Sphere and Cylinder prims with rigid body, mass and collision schemas, physics
    joints (fixed, revolute, prismatic and generic six-axis joints with limits and force drives), collision
    groups and at most one physics scene. Body poses define joint zero; a body without a joint is free. Each
    force drive becomes an actuator ``<joint>:<axis>:drive`` (``ctrl = 0`` holds the authored targets), and
    two bodies whose collider pairs a collision group filters get a contact exclude. Prim paths become the
    model names, and joint names carry an axis suffix such as ``/Arm/Hinge:rotY``. Missing limit sides stay
    infinite.
    ``TetMesh``, ``Points`` and ``BasisCurves`` prims (the deformable inputs) are skipped, so one stage can
    also feed :func:`tet_meshes`, :func:`particles` and :func:`curves`.

    This is the rigid input of a Sim. Use :func:`load` for a Sim that is ready to step.

    Parameters
    ----------
    source : str or os.PathLike
        A ``.usda`` file, or USDA text starting with ``#usda``. Its ``.usda`` sublayers resolve next to the file.

    Returns
    -------
    mujoco.MjModel
        The compiled model.

    Raises
    ------
    UnsupportedModelError
        A binary USD file, or a stage that uses a USD feature that is not read (also a NotImplementedError).
    InvalidArgumentError
        A source that is neither USDA text nor a ``.usda`` path, or a malformed stage (also a ValueError).
    FileNotFoundError
        The file does not exist.
    """
    from neuron_sim.io.usd.usd_step_extension import compile_usd

    return _read(compile_usd, _stage(source))


def load(source: Source, nenv: int = 1, device: str = "cpu", dtype=np.float32) -> Sim:
    """Build a reset Sim of ``nenv`` environments from a rigid USDA stage.

    The model is the one of :func:`compile`, with missing limit sides set to the largest value of ``dtype``
    so that the step never multiplies an infinity by zero. ``device`` is ``"cpu"``, ``"simulator"`` or
    ``"trainium"`` (the short names also work). The simulator and trainium need at least one moving degree
    of freedom.

    Parameters
    ----------
    source : str or os.PathLike
        A ``.usda`` file, or USDA text starting with ``#usda``. Its ``.usda`` sublayers resolve next to the file.
    nenv : int, optional
        Number of environments.
    device : str, optional
        ``"cpu"`` (default), ``"simulator"`` or ``"trainium"``.
    dtype : numpy dtype, optional
        float32 (default; None is the same) or float64.

    Returns
    -------
    Sim
        The simulation, reset and ready to step.

    Raises
    ------
    UnsupportedModelError
        A binary USD file, a USD feature that is not read, or a stage with no moving degree of freedom on
        the simulator or trainium (also a NotImplementedError).
    InvalidArgumentError
        A source that is neither USDA text nor a ``.usda`` path, a malformed stage, or a joint range that
        cannot be represented at ``dtype`` (also a ValueError).
    InvalidTypeError
        ``dtype`` is not float32 or float64 (None means float32) (also a TypeError).
    FileNotFoundError
        The file does not exist.
    """
    from neuron_sim.io.usd.usd_step_extension import load_usd

    return _read(load_usd, _stage(source), nenv=nenv, device=canonical(device), dtype=dtype)


def limit_sources(sim: Sim, env: int = 0) -> UsdLimitProvenance:
    """Name the USD joint and side behind every active joint limit row of one environment.

    ``sim`` is a Sim built from a USDA stage, for example by :func:`load`. The result maps each active limit row
    to ``(joint name, 'lower' or 'upper')`` (``by_row``) and back (``row_for``), and groups the model joints
    by USD prim path (``by_path``). Row numbers are valid for the current step only. This reads the rigid
    solver state of row ``env`` through ``sim.read``, so it works on every device; it feeds no deformable input.

    Parameters
    ----------
    sim : Sim
        A Sim built from a USDA stage.
    env : int, optional
        The environment (row) to read; default 0.

    Returns
    -------
    UsdLimitProvenance
        ``by_row``, ``row_for`` and ``by_path`` as described above.

    Raises
    ------
    InvalidTypeError
        ``env`` is not an integer (also a TypeError).
    OutOfRangeError
        ``env`` is not a row of ``sim`` (also an IndexError).
    InvalidArgumentError
        The model's joints or limit rows do not come from a USD stage (also a ValueError).
    """
    from numbers import Integral
    from types import SimpleNamespace

    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError
    from neuron_sim.io.usd_physics.usd_limit_provenance import usd_limit_provenance
    if isinstance(env, (bool, np.bool_)) or not isinstance(env, Integral):
        raise InvalidTypeError(f"env must be an integer row index, got {type(env).__name__}")
    rows = sim._env_ids(np.array([int(env)]), explain=True)
    values = sim.read("efc_type", "efc_id", "efc_active", "efc_J", env_ids=rows)
    nv = int(sim._model.nv)
    # Explicit sizes: with no degree of freedom (every body fixed) efc_J is empty and -1 cannot be inferred.
    count = int(np.asarray(values["efc_type"]).size)
    view = SimpleNamespace(
        nenv=1,
        efc_type=np.asarray(values["efc_type"]).reshape(1, count),
        efc_id=np.asarray(values["efc_id"]).reshape(1, count),
        efc_active=np.asarray(values["efc_active"]).astype(bool).reshape(1, count),
        efc_J=np.asarray(values["efc_J"]).reshape(1, count, nv))
    try:
        return usd_limit_provenance(sim._model, view, env=0)
    except ValueError as error:
        raise InvalidArgumentError(f"limit_sources: {error}") from error


# ------------------------------------------------------------------------------------------- deformable


def tet_meshes(source: Source) -> UsdTetLayout:
    """Read every ``TetMesh`` prim of a stage into one tetrahedral layout: the FEM input.

    ``points`` (N, 3) float32 are the rest positions, ``tets`` (T, 4) int32 the tetrahedra (positively
    oriented), ``material_ids`` (T,) int32 one material per tetrahedron and ``partitions`` the tetrahedra of
    each material. ``faces``, ``owner`` and ``opposite`` give the outward boundary triangles for contact and
    rendering. ``node_map`` and ``tet_sources`` map the rows back to the authored prims. Points no
    tetrahedron uses are kept (``Scene.add_deformable(tets=...)`` refuses them).

    The values are as authored: ``metersPerUnit``, when the stage gives it, must be 1. Other prims (rigid
    bodies, ``Points``, ``Mesh``, curves) are skipped; a ``TetMesh`` under a transformed or physics prim raises.

    Parameters
    ----------
    source : str or os.PathLike
        A ``.usda`` file, or USDA text starting with ``#usda``.

    Returns
    -------
    UsdTetLayout
        The layout described above.

    Raises
    ------
    UnsupportedModelError
        A binary USD file, or a stage that uses a USD feature that is not read (also a NotImplementedError).
    InvalidArgumentError
        A source that is neither USDA text nor a ``.usda`` path, or a malformed stage (also a ValueError).
    FileNotFoundError
        The file does not exist.
    """
    from neuron_sim.io.usd_geometry.usd_tet_layout import parse_usd_tet_layout
    return _read(parse_usd_tet_layout, _text(source))


def particles(source: Source) -> list[UsdParticlePoints]:
    """Read every ``Points`` prim of a stage as particles: the SPH and MPM input.

    One entry per prim, in declaration order. ``position`` (N, 3) in metres and ``velocity`` (N, 3) in metres
    per second are float32; ``ids`` (N,) int64 are the sorted particle ids and ``source_index`` the authored
    rows; ``widths`` (N,) are visual diameters in metres, or None. The stage's ``metersPerUnit`` converts to
    metres (default 0.01). Other prims are skipped; a ``Points`` prim under a transformed or physics prim raises.

    Parameters
    ----------
    source : str or os.PathLike
        A ``.usda`` file, or USDA text starting with ``#usda``.

    Returns
    -------
    list of UsdParticlePoints
        One entry per ``Points`` prim.

    Raises
    ------
    UnsupportedModelError
        A binary USD file, or a stage that uses a USD feature that is not read (also a NotImplementedError).
    InvalidArgumentError
        A source that is neither USDA text nor a ``.usda`` path, or a malformed stage (also a ValueError).
    FileNotFoundError
        The file does not exist.
    """
    from neuron_sim.io.usd_geometry.usd_particle_points import parse_usd_particle_points
    return _read(parse_usd_particle_points, _text(source))


def meshes(source: Source) -> list[UsdaMesh]:
    """Read every plain triangle ``Mesh`` prim of a stage: the cloth geometry input.

    One entry per prim, in declaration order, with ``points`` (N, 3) float32 in authored units and
    ``triangles`` (F, 3) int32. :func:`cloth_layout` builds the cloth tables of the first one. A stage whose
    meshes carry ``cloth:`` properties is read with :func:`cloth_materials` instead. ``metersPerUnit``, when
    the stage gives it, must be 1. Other prims are skipped; a ``Mesh`` under a transformed or physics prim raises.

    Parameters
    ----------
    source : str or os.PathLike
        A ``.usda`` file, or USDA text starting with ``#usda``.

    Returns
    -------
    list of UsdaMesh
        One entry per plain triangle ``Mesh`` prim.

    Raises
    ------
    UnsupportedModelError
        A binary USD file, or a stage that uses a USD feature that is not read (also a NotImplementedError).
    InvalidArgumentError
        A source that is neither USDA text nor a ``.usda`` path, or a malformed stage (also a ValueError).
    FileNotFoundError
        The file does not exist.
    """
    from neuron_sim.io.usd_geometry.usda_mesh import parse_usda_meshes
    return _read(parse_usda_meshes, _text(source))


def cloth_materials(source: Source) -> list[ClothMaterials]:
    """Read the cloth properties of every annotated ``Mesh`` prim: the cloth material input.

    One entry per mesh that has ``cloth:`` properties. ``reference`` (F, 3, 2) float32 holds each face in its
    material axes, with warp, weft and shear stiffness per face; ``hinges``, ``stiffness``, ``damping`` and
    the crease arrays (``rest_angle``, ``yield_min``, ``yield_max``, ``active``) feed the bending terms.
    ``mesh`` is the triangle geometry of the same prim.

    Parameters
    ----------
    source : str or os.PathLike
        A ``.usda`` file, or USDA text starting with ``#usda``.

    Returns
    -------
    list of ClothMaterials
        One entry per ``Mesh`` prim with ``cloth:`` properties.

    Raises
    ------
    UnsupportedModelError
        A binary USD file, or a stage that uses a USD feature that is not read (also a NotImplementedError).
    InvalidArgumentError
        A source that is neither USDA text nor a ``.usda`` path, or a malformed stage (also a ValueError).
    FileNotFoundError
        The file does not exist.
    """
    from neuron_sim.io.usd.usd_cloth_materials import parse_usd_cloth_materials
    return _read(parse_usd_cloth_materials, _text(source))


def cloth_layout(source: Source, *, material=None, fixed_nodes=()) -> UsdClothLayout:
    """Build the static cloth tables of one mesh: the cloth input.

    With ``material=None`` the mesh is the first ``Mesh`` with cloth properties, and its material is that
    mesh's ``reference`` from :func:`cloth_materials`. With ``material`` given, the mesh is the first plain
    ``Mesh`` of the stage, and ``material`` holds its material coordinates, (N, 2) per vertex or (F, 3, 2) per
    face corner. ``fixed_nodes`` is an index vector or a per-vertex mask of pinned nodes.

    The result holds rest triangles and areas, material inverses, hinges with rest angles, boundary edges
    and the pinned nodes.

    Parameters
    ----------
    source : str or os.PathLike
        A ``.usda`` file, or USDA text starting with ``#usda``.
    material : array_like, optional
        Material coordinates of the first plain ``Mesh``: ``(N, 2)`` per vertex or ``(F, 3, 2)`` per face
        corner. ``None`` (default) takes the first ``Mesh`` with cloth properties and its own material.
    fixed_nodes : array_like, optional
        Pinned nodes: an index vector or a per-vertex boolean mask; none by default.

    Returns
    -------
    UsdClothLayout
        The static cloth tables described above.

    Raises
    ------
    UnsupportedModelError
        A binary USD file, or a stage that uses a USD feature that is not read (also a NotImplementedError).
    InvalidArgumentError
        A source that is neither USDA text nor a ``.usda`` path, a malformed stage or input, or a stage
        without the mesh asked for (also a ValueError).
    FileNotFoundError
        The file does not exist.
    """
    from neuron_sim.errors import InvalidArgumentError
    from neuron_sim.io.usd.usd_cloth_layout import build_usd_cloth_layout
    from neuron_sim.io.usd.usd_cloth_materials import parse_usd_cloth_materials
    from neuron_sim.io.usd_geometry.usda_mesh import parse_usda_meshes
    text = _text(source)
    if material is None:
        annotated = _read(parse_usd_cloth_materials, text)
        if not annotated:
            raise InvalidArgumentError("the stage has no Mesh with cloth properties; pass material=")
        mesh, material = annotated[0].mesh, annotated[0].reference
    else:
        plain = _read(parse_usda_meshes, text)
        if not plain:
            raise InvalidArgumentError("the stage has no Mesh")
        mesh = plain[0]
    return _read(build_usd_cloth_layout, mesh, material, fixed_nodes)


def curves(source: Source) -> list[UsdLinearCurves]:
    """Read every linear ``BasisCurves`` prim as a graph of nodes and edges: the cable geometry input.

    One entry per prim, in declaration order. ``points`` (N, 3), node ``radius`` (N,) and ``edge_length``
    (E,) are float32 in authored units; ``edges`` (E, 2) int32 are directed node pairs, closed per curve
    when ``wrap`` is ``"periodic"``. ``metersPerUnit``, when the stage gives it, must be 1. Other prims are
    skipped; a ``BasisCurves`` prim under a transformed or physics prim raises.

    Parameters
    ----------
    source : str or os.PathLike
        A ``.usda`` file, or USDA text starting with ``#usda``.

    Returns
    -------
    list of UsdLinearCurves
        One entry per linear ``BasisCurves`` prim.

    Raises
    ------
    UnsupportedModelError
        A binary USD file, or a stage that uses a USD feature that is not read (also a NotImplementedError).
    InvalidArgumentError
        A source that is neither USDA text nor a ``.usda`` path, or a malformed stage (also a ValueError).
    FileNotFoundError
        The file does not exist.
    """
    from neuron_sim.io.usd_geometry.usd_linear_curves import parse_usda_linear_curves
    return _read(parse_usda_linear_curves, _text(source))


def cable_materials(source: Source) -> list[CableMaterials]:
    """Read every linear ``BasisCurves`` prim with its ``cable:`` properties: the cable input.

    One entry per prim, in metres. ``position`` (N, 3), ``edges``, ``initial`` and ``spin`` seed the frame
    transport; ``frame``, ``stiffness`` and ``twist_stiffness`` are the node-indexed bending and twisting
    coefficients. ``bending_stiffness``, ``torsion_stiffness`` and ``initial_twist`` keep the per-edge inputs.

    Parameters
    ----------
    source : str or os.PathLike
        A ``.usda`` file, or USDA text starting with ``#usda``.

    Returns
    -------
    list of CableMaterials
        One entry per linear ``BasisCurves`` prim.

    Raises
    ------
    UnsupportedModelError
        A binary USD file, or a stage that uses a USD feature that is not read (also a NotImplementedError).
    InvalidArgumentError
        A source that is neither USDA text nor a ``.usda`` path, or a malformed stage (also a ValueError).
    FileNotFoundError
        The file does not exist.
    """
    from neuron_sim.io.usd.usd_cable_materials import parse_usd_cable_materials
    return _read(parse_usd_cable_materials, _text(source))
