"""MPM builder: the frame and Options of every ``add_deformable("mpm", ...)`` body of a scene.

The bodies of a scene share one MPM grid and one Options. Each body owns a contiguous run of particle slots,
in the order the bodies were added; its handle reads and writes that run through a ``SliceView`` on the
``"mpm"`` solver.

Particles
    A body is a solid shape (``Box``, ``Sphere``, ``Ellipsoid``, ``Cylinder``, ``Capsule``) or a closed
    surface ``Mesh``, filled with particles by ``samplers.sample_particles`` and placed in the world. The
    resolution is the particle spacing in metres; without one it is the smallest extent of the placed shape
    divided by 8. A body can also start from given points (``Scene.add_deformable(points=...)``, such as the
    particle sets of ``ns.usd.particles``), used as they are with ``samplers.point_particles``. Each particle
    stands for a volume; its mass is the material's density times that volume.

The grid
    The node spacing is the ``grid_spacing`` option or, by default, twice the smallest particle spacing, so
    about two particles per cell and axis. The domain is the union of the bodies' ``domain=`` boxes; a body
    without one adds its own bounds grown on every side by half its extent or four grid spacings, whichever
    is larger. A body's bounds are those of the volume its particles stand for: the particle centres grown by
    half a particle spacing. With the default grid spacing the nodes then lie on the body's surface and its
    outer particles a quarter cell inside it, never on a node: a particle on a node that moves outward by
    any amount enters a cell whose outer node gets a vanishing mass but the full weight gradient, and the
    stress on that node gives it an unbounded velocity (the step blows up on the first contact). A given
    ``domain=`` can still put particles on nodes, so the grid update gives a node at or below a mass floor no force
    (its velocity is its momentum over its mass, plus gravity): ``mpm_mass_floor``, which :func:`numerics`
    declares as ``(dt / h)**2 max(V_p M_p)``, ``M`` the P-wave modulus (``lambda + 2 mu``, or the bulk modulus of
    a liquid); as a fraction of the particle mass it is the square of the particle's CFL number ``c dt / h``
    (``mpm_grid_update.static``). The domain is rounded up to a whole number of cells, and the grid reaches one
    cell beyond it on every side, so particles stopped at a wall never leave the grid.

Boundaries
    The six faces of the domain are walls with Coulomb friction ``wall_friction`` (default 0.3). Every plane
    geom of a fixed body (a ground added with ``scene.add_plane``) that crosses the domain is a boundary
    too, with its own friction. The MPM step blocks a grid node that lies on or behind a boundary and moves
    into it; particles can sink at most about one cell into a boundary. The step meets planes only: other
    rigid geoms in the domain are not felt (``build`` warns), and the domain walls stop bodies even where no
    ground lies under them (``build`` warns when the ground lies below the domain).

Materials
    ``MpmElastic`` (the default; StVK, the fused MPM step), ``MpmLiquid``, ``MpmPlastic`` and ``MpmSand`` (the
    host MPM advance with their stress model, whose stages launch their kernels on the simulator and trainium).
    Every material runs on every device. All MPM bodies of a scene share one material class, because one
    Options carries one stress model; their values may differ per body.

Size on the simulator and trainium
    The elastic MPM step there is an NKI kernel, and the build picks one of four paths by the scene's size
    (:func:`_device_path`), the first that fits in this order:

    - Today's step keeps one environment in one SBUF partition of 212,984 bytes, 128 environments per launch.
      It loads each field when a stage needs it and copies it out when it is final, so what must fit is the
      largest working set of one stage: about 490 bytes per particle when the particles set it, about 132 per
      grid node when the grid does (64 without boundary planes). :func:`_step_bytes` replays the kernel's tiles
      and gives the exact bytes its build counts: 125 particles on a 7 x 7 x 9 node grid take 85,820 bytes; at
      most 434 particles fit on the smallest grid (4 x 4 x 4 nodes), and 125 particles fit on grids of up to
      about 1,350 nodes. A scene that fits keeps this step, with the same numerics and numbers as before.
    - A larger scene runs the wide step (``mpm_wide_step``): one environment spread over the 128 partitions of
      a NeuronCore, one environment per launch, with the particle-grid exchange on the matrix engine.
      :func:`numerics` declares it as ``mpm_partitions`` = 128. :func:`_wide_bytes` replays that kernel's tiles
      (about 1,060 bytes per row of 128 particles, about 131 per row of 128 grid nodes) and
      :func:`_wide_instructions` counts its exchange, about 48 instructions for every pair of a particle row
      and a node row, refused above 1,000,000 per step. At most 25,600 particles fit on the smallest grid, 125
      to 1,000 particles fit on grids of up to 59 x 59 x 59 nodes, and in between the instructions bind
      (10,000 particles fit on up to 32 x 32 x 32 nodes). Its results agree with today's step to float32
      rounding, not bit for bit.
    - A scene whose wide step does not fit (bytes or instructions) runs the same step with several bricks when a
      plan fits: the node rows are cut into bricks, each particle row meets only the node rows of its brick's
      window, and the step keeps the particles in the bucket of their brick (``mpm_wide_step.static``,
      re-bucketing on the device). :func:`numerics` declares ``mpm_brick_rows`` and ``mpm_rebucket`` = 1 beside
      ``mpm_partitions``, and ``mpm_nparticle`` becomes the slots of whole buckets, the spare ones invalid
      particles after the bodies' (:func:`_brick_plans` plans the bricks from the bodies' particles). The frame
      starts in bucket order and ``particle_id`` says which particle a slot holds; the solver reads and writes
      the particle fields in particle order, so the bodies' handles keep their runs of particles.
      Its size is that of the step with re-bucketing (:func:`_bricked_fits`): ``mpm_spatial_step.static``'s
      ``rebucket_bytes``, a bound on the bytes per partition, not a replay, and ``rebucket_instructions``, the
      exchange the program holds (each brick loop once) and what a step runs. Among the plans that fit, the
      fewest instructions per step win, then the fewest bytes (as ``plan_rebucket`` picks them).
    - A scene too large for those runs the streamed step (``mpm_stream_step``): the wide step with the
      particles left in HBM, always with one brick (the builder declares no bricks for it). The grid stays in
      SBUF; the particles pass through it a block of rows at a time, in runtime loops, on two sets of block tiles
      when they fit. :func:`numerics` declares it as ``mpm_partitions`` = 128 with ``mpm_stream_rows`` (particle
      rows per block) and ``mpm_stream_buffers`` (:func:`_stream_choice`).
      :func:`_stream_bytes` replays that kernel's tiles: the grid and one or two blocks must fit one partition,
      so the grid is bounded about as in the wide step while the particles are not. :func:`_stream_instructions`
      counts its exchange: what the program holds (refused above 1,000,000) and what a step runs (refused above
      100,000,000, still about 48 instructions for every pair of a particle row and a node row). The particles
      are bounded by the HBM of a NeuronCore, about 1.2 kB per particle and environment (est.,
      :func:`_stream_hbm_bytes`): up to about ten million particles in one environment (est.). Its results agree
      with the wide step to float32 rounding (the node sums add block after block).

    :func:`numerics` and :func:`build` refuse a scene beyond the streamed step with the sizes and how to shrink
    them (a coarser resolution, a larger ``grid_spacing``, a tighter ``domain=``, fewer environments). cpu has no
    such limit, and the liquid, plastic and sand materials run the host MPM advance (one environment per
    partition) on the simulator and on trainium.

Coupling with rigid bodies
    ``couple=`` is refused. The mpm-rigid coupling step of ``ns.coupling`` moves the particles force-free:
    its quadratic PIC exchange applies neither gravity nor any stress model to them, so a coupled body would
    neither fall nor keep its shape. :func:`link_numerics` and :func:`build_linked` still build that
    force-free link (one contact slot per grid node near a rigid surface) for a Sim made by hand, for scenes
    where only momentum exchange matters.

Builder contract
    ``KIND``, ``MATERIALS``, ``OPTIONS``, ``SOURCES``, :func:`make_geometry`, :func:`numerics` and
    :func:`build`, as ``bodies`` describes. :func:`grid_of`, :func:`boundary_planes` and
    :func:`contact_slots` expose the derived grid, boundary planes and contact slots.
"""

import math
import numbers
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from neuron_sim.deformables import materials, rigid_surfaces, samplers, shapes
from neuron_sim.deformables.bodies import Built, DeferredOptions, SliceView, check_devices
from neuron_sim.ops.operator import Operator, Use

OPERATOR = Operator(
    name="build_mpm",
    summary="MPM builder: particles, grid, boundary planes and Options for the deformable bodies of a scene.",
    reference=(),
    kernel=(),
    static=(),
    host=("KIND", "MATERIALS", "OPTIONS", "CONTACT_BAND", "SOURCES", "Grid", "Planes", "Slots", "make_geometry",
          "grid_of", "boundary_planes", "contact_slots", "numerics", "build", "link_numerics", "build_linked"),
    device_entry=None,
    status="reference",
    internal=False,
)

KIND = "mpm"
"""The deformable kind this module builds."""

MATERIALS = (materials.MpmElastic, materials.MpmLiquid, materials.MpmPlastic, materials.MpmSand)
"""Accepted material classes; the first is the default."""

OPTIONS = MappingProxyType({"grid_spacing": None, "wall_friction": 0.3})
"""Keywords of ``add_deformable("mpm", ...)`` and their defaults.

grid_spacing    node spacing of the MPM grid, m; ``None`` means twice the smallest particle spacing.
wall_friction   Coulomb friction coefficient of the six domain walls.
"""

CONTACT_BAND = 1.5
"""Default ``contact_band`` of :func:`contact_slots`, :func:`link_numerics` and :func:`build_linked`: a grid
node within this many grid spacings of a rigid surface gets a contact slot of the mpm-rigid link."""

SOURCES = ("shape", "mesh", "points")
"""Accepted sources: a solid shape, a closed surface mesh, or particle positions (``('points', (points,
spacing))``, from ``Scene.add_deformable(points=...)``)."""

_DEFAULT_DIVISIONS = 8          # default resolution: smallest placed extent / 8
_GRID_FACTOR = 2.0              # default grid spacing: 2 x the smallest particle spacing
_MARGIN_FRACTION = 0.5          # default domain: bounds grown by max(0.5 x extent, 4 x grid spacing) per side
_MARGIN_CELLS = 4
_MAX_NODES = 1 << 24            # largest grid this builder lays out
_PARTITION_BYTES = 212984       # bytes of one SBUF partition (runtime.conv.CAPACITY): one environment on device
_KERNEL_DEVICES = ("sim", "trn")    # devices whose MPM step is the NKI kernel, one environment per partition
_ROLL_NODES = 64                # mpm_step_entry.ROLL_NODES: larger grids run the node reductions as runtime loops
_ROLL_LIMIT = 1 << 24           # mpm_stress_scatter.ROLL_LIMIT: no runtime loop over this many nodes
_BLOCK = 128                    # runtime.exchange_ops.static.BLOCK: the partitions of a core, one exchange block
_IDENTITY_BYTES = 512           # exchange_ops.kernel.IDENTITY_BYTES: the nc_transpose identity of the wide step
_WIDE_PARTITIONS = (2, 4, 8, 16, 32, 64, 128)   # partitions per environment the wide step can take (builder: 128)
_INSTRUCTION_LIMIT = 1_000_000  # exchange instructions per step of the wide step (build_sph's step limit)
_PARTITIONS = "mpm_partitions"  # mpm_wide_step.static.PARTITIONS: the numeric that selects the wide step
_STREAM_ROWS = "mpm_stream_rows"         # mpm_stream_step.static.ROWS: streams the particles from HBM
_STREAM_BUFFERS = "mpm_stream_buffers"   # mpm_stream_step.static.BUFFERS: sets of block tiles of the streamed step
_STREAM_TRIES = (64, 32, 16, 8, 4, 2, 1)  # particle rows per block the builder tries for the streamed step, most first
_STREAM_STEP_LIMIT = 100_000_000         # exchange instructions one step with runtime loops runs (bricks, streamed;
                                         # no chip timing backs it yet)
_BRICK_ROWS = "mpm_brick_rows"           # mpm_wide_step.static.ROWS: node rows per brick of the bricked paths
_REBUCKET = "mpm_rebucket"               # mpm_wide_step.static.REBUCKET: the step keeps the bucket order itself
_MASS_FLOOR = "mpm_mass_floor"           # mpm_grid_update.static.MASS_FLOOR: nodes at or below it take no force
_HBM_BYTES = 12 * 1024 ** 3              # HBM of one NeuronCore (est.: 96 GiB per trn2 chip over 8 cores)
_REFUSED_GEOMS = ("mesh", "hfield", "sdf")
_WALLS = ("-x", "+x", "-y", "+y", "-z", "+z")


def _scene_error(message):
    from neuron_sim.errors import SceneError

    return SceneError(message)


def _frozen(array, dtype=np.float64):
    array = np.array(array, dtype=dtype)
    array.setflags(write=False)
    return array


# --------------------------------------------------------------------------------------------- records

@dataclass(frozen=True, eq=False)
class Grid:
    """The MPM grid shared by the MPM bodies of a scene.

    Attributes
    ----------
    origin : ndarray (3,)
        World position of node 0, m (one cell below ``lower`` on every axis).
    spacing : float
        Node spacing, m (the same on every axis).
    shape : tuple of 3 int
        Nodes per axis; nodes are numbered with z fastest (``mpm_grid_shape``).
    lower, upper : ndarray (3,)
        The domain: the box whose faces are the walls, m. ``upper - lower`` is a whole number of cells.
    """

    origin: np.ndarray
    spacing: float
    shape: tuple
    lower: np.ndarray
    upper: np.ndarray

    @property
    def nnode(self):
        """Number of grid nodes."""
        return int(np.prod(self.shape))

    def positions(self):
        """World positions of the nodes ``(nnode, 3)`` float64, z fastest."""
        index = np.indices(self.shape, dtype=np.float64).reshape(3, -1).T
        return self.origin + index * self.spacing

    def corners(self):
        """The eight corners of the domain ``(8, 3)`` float64."""
        pick = np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1).T
        return np.where(pick == 1, self.upper, self.lower)


@dataclass(frozen=True, eq=False)
class Planes:
    """Boundary planes of the standalone MPM step: the six domain walls, then the ground planes.

    Attributes
    ----------
    point : ndarray (k, 3)
        A world point of each plane, m.
    normal : ndarray (k, 3)
        Unit normal pointing into the domain (out of the solid).
    distance : ndarray (k,)
        Contact distance, m: a node with ``(x - point) . normal <= distance`` that moves inward is blocked.
    friction : ndarray (k,)
        Coulomb friction coefficient.
    names : tuple of str
        What each plane is (``"domain wall -z"``, ``"geom 'ground'"``).
    """

    point: np.ndarray
    normal: np.ndarray
    distance: np.ndarray
    friction: np.ndarray
    names: tuple

    @property
    def count(self):
        """Number of planes (``mpm_nplane``)."""
        return len(self.names)


@dataclass(frozen=True, eq=False)
class Slots:
    """Contact slots of the mpm-rigid link: one grid node bound to one rigid surface each.

    Attributes
    ----------
    node : ndarray (k,) int64
        Grid node of each slot (unique), in increasing order.
    body : ndarray (k,) int64
        Model body of each slot (0, the world body, for the domain walls).
    point : ndarray (k, 3)
        Closest surface point to the node at the initial pose, world, m.
    normal : ndarray (k, 3)
        Outward surface normal there, world (fixed in the world while the body moves).
    distance : ndarray (k,)
        Contact distance, m (zero).
    friction : ndarray (k,)
        Coulomb friction coefficient of the surface.
    local_anchor : ndarray (k, 3)
        ``point`` in the frame of ``body`` at the initial pose: the slot point follows the body.
    names : tuple of str
        The surface of each slot (``"domain wall -z"``, ``"geom 'crate'"``).
    """

    node: np.ndarray
    body: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    distance: np.ndarray
    friction: np.ndarray
    local_anchor: np.ndarray
    names: tuple

    @property
    def count(self):
        """Number of slots (``mpm_nplane`` of the link)."""
        return len(self.names)


@dataclass(frozen=True, eq=False)
class _Plan:
    """Everything the Options are made of, concatenated over the bodies (not public)."""

    bodies: tuple
    material: type
    points: np.ndarray          # (n, 3)
    volume: np.ndarray          # (n,)
    mass: np.ndarray            # (n,)
    velocity: np.ndarray        # (n, 3)
    moduli: dict                # frame field -> (n,)
    offsets: np.ndarray         # (len(bodies) + 1,)
    grid: Grid
    boundary: object            # Planes (standalone) or Slots (link)
    neighbors: int


# --------------------------------------------------------------------------------------------- geometry

def _mesh(value):
    """A ``shapes.Mesh`` from a Mesh, a path or ``(vertices, faces)``."""
    if isinstance(value, shapes.Mesh):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return shapes.Mesh(*value)
    try:
        return shapes.Mesh.load(value)
    except TypeError:
        raise _scene_error(f"mpm: a mesh source is a Mesh, a surface mesh file or (vertices, faces); got "
                           f"{type(value).__name__}") from None


def make_geometry(source, material, placement, *, resolution, sampler, seed, options):
    """Fill a solid with particles and place them in the world.

    Parameters
    ----------
    source : tuple
        ``("shape", shape)`` with a solid shape, ``("mesh", mesh)`` with a closed ``Mesh`` (a mesh file
        path or ``(vertices, faces)`` is also accepted), or ``("points", (points (n, 3), spacing or None))``
        with particle positions in the body's own frame, used as they are.
    material : object
        The body's material (not used for sampling; mass comes from it later).
    placement : shapes.Placement
        Where the shape sits in the world.
    resolution : float or None
        World particle spacing, m. ``None`` means the smallest extent of the placed shape divided by 8.
        Under a non-uniform scale the spacing is ``resolution`` along the most stretched axis and smaller
        along the others. With given points it sets the volume each particle stands for; ``None`` there
        means the source's spacing, else the median nearest distance between the points.
    sampler : {'grid', 'poisson'}
        The particle sampler (``samplers.sample_particles``); given points take only ``'grid'``.
    seed : int
        Seed of the ``'poisson'`` sampler.
    options : Mapping
        The body's MPM options (not used for sampling).

    Returns
    -------
    samplers.Particles
        World positions, volumes (m^3) and the world spacing.

    Raises
    ------
    SceneError
        A source other than a solid shape, a closed mesh or points; an invalid resolution; no particle inside;
        or points that are not an ``(n, 3)`` array of finite numbers.
    """
    kind, value = source
    if kind not in SOURCES:
        raise _scene_error(f"mpm bodies are filled from a solid shape or a closed surface mesh, or start from given "
                           f"points, not from a {kind} source; pass shape=, mesh= or points=")
    if kind == "points":
        return _given_points(value, placement, resolution, sampler)
    shape = value if kind == "shape" else _mesh(value)
    if not (callable(getattr(shape, "bounds", None)) and callable(getattr(shape, "contains", None))):
        names = ", ".join(cls.__name__ for cls in shapes.SOLIDS)
        raise _scene_error(f"mpm bodies fill a solid shape ({names}); a {type(shape).__name__} has no inside")
    if not isinstance(placement, shapes.Placement):
        raise _scene_error(f"mpm: placement must be a Placement, got {type(placement).__name__}")
    scale = np.abs(np.asarray(placement.scale, dtype=np.float64))
    lower, upper = (np.asarray(bound, dtype=np.float64).reshape(3) for bound in shape.bounds())
    if resolution is None:
        resolution = float(np.min((upper - lower) * scale)) / _DEFAULT_DIVISIONS
        if not resolution > 0:
            raise _scene_error(f"mpm: the {type(shape).__name__} is flat (extent {(upper - lower) * scale} m); "
                               "give a solid with a nonzero extent on every axis")
    else:
        resolution = _positive("resolution", resolution)
    record = samplers.sample_particles(shape, resolution / float(scale.max()), sampler=sampler, seed=seed)
    return samplers.place(record, placement)


def _given_points(value, placement, resolution, sampler):
    """Particles at given points (``('points', (points, spacing))``), placed in the world."""
    if not isinstance(placement, shapes.Placement):
        raise _scene_error(f"mpm: placement must be a Placement, got {type(placement).__name__}")
    if sampler not in (None, "grid"):
        raise _scene_error(f"mpm: sampler={sampler!r} picks how a shape is filled; given points are used as they are")
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise _scene_error(f"mpm: a points source is (points (n, 3), spacing or None), got {type(value).__name__}")
    points, spacing = value
    if resolution is not None:
        stretch = float(np.max(np.abs(np.asarray(placement.scale, dtype=np.float64))))
        spacing = _positive("resolution", resolution) / stretch
    return samplers.place(samplers.point_particles(points, spacing), placement)


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise _scene_error(f"mpm: {name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise _scene_error(f"mpm: {name} must be finite and positive, got {value!r}")
    return number


# --------------------------------------------------------------------------------------------- checks

def _label(body):
    return f"mpm body {body.name!r}"


def _geom_label(geom):
    return f"geom {geom.name!r}" if geom.name else f"geom {geom.geom}"


def _checked_bodies(bodies):
    """The bodies as a tuple; refuses an empty list, another kind, a non-particle geometry, pins and attachments."""
    bodies = tuple(bodies)
    if not bodies:
        raise _scene_error("build_mpm: no MPM body to build")
    for body in bodies:
        if getattr(body, "kind", None) != KIND:
            raise _scene_error(f"build_mpm: body {getattr(body, 'name', body)!r} is a {getattr(body, 'kind', '?')} "
                               "body, not an mpm body")
        if not isinstance(body.geometry, samplers.Particles):
            raise _scene_error(f"{_label(body)}: the geometry must be particles (samplers.Particles), got "
                               f"{type(body.geometry).__name__}")
        if not isinstance(body.material, MATERIALS):
            names = ", ".join(cls.__name__ for cls in MATERIALS)
            raise _scene_error(f"{_label(body)}: {type(body.material).__name__} is not an MPM material; use one "
                               f"of {names}")
        if np.any(body.pin):
            raise _scene_error(f"{_label(body)}: particles cannot be pinned; hold the body with a wall of the "
                               "domain or a ground plane instead")
        if body.attach:
            raise _scene_error(f"{_label(body)}: attach= is not available for mpm bodies; MPM particles meet "
                               "rigid geometry only as boundaries")
        unknown = sorted(set(body.options) - set(OPTIONS))
        if unknown:
            raise _scene_error(f"{_label(body)}: unknown option(s) {unknown}; mpm options: {', '.join(OPTIONS)}")
    return bodies


def _material_class(bodies):
    """The one material class of the bodies; SceneError when they differ."""
    classes = {}
    for body in bodies:
        classes.setdefault(type(body.material), []).append(body.name)
    if len(classes) > 1:
        listed = "; ".join(f"{cls.__name__}: {names}" for cls, names in classes.items())
        raise _scene_error(f"the MPM bodies of a scene share one stress model, so one material class; got {listed}. "
                           "Use one class for every MPM body (their values may differ)")
    return next(iter(classes))


def _band(contact_band):
    """``contact_band`` checked: a finite number > 0 of grid spacings."""
    if (isinstance(contact_band, bool) or not isinstance(contact_band, numbers.Real)
            or not math.isfinite(float(contact_band)) or float(contact_band) <= 0):
        raise _scene_error(f"mpm: contact_band must be a finite number > 0 of grid spacings, got {contact_band!r}")
    return float(contact_band)


def _option(bodies, name):
    """The one value of an option over the bodies: the default unless given; given values must agree."""
    given = {}
    for body in bodies:
        value = body.options.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
            raise _scene_error(f"{_label(body)}: {name} must be a finite number, got {value!r}")
        value = float(value)
        if value < 0 or (value == 0 and name != "wall_friction"):
            bound = ">= 0" if name == "wall_friction" else "> 0"
            raise _scene_error(f"{_label(body)}: {name} must be {bound}, got {value!r}")
        given.setdefault(value, []).append(body.name)
    if len(given) > 1:
        listed = "; ".join(f"{value:g} for {names}" for value, names in given.items())
        raise _scene_error(f"the MPM bodies share one grid and its walls but give different {name} values ({listed}); "
                           f"give every MPM body the same {name}")
    if given:
        return next(iter(given))
    return OPTIONS[name]


# --------------------------------------------------------------------------------------------- grid

def grid_of(bodies):
    """The MPM grid shared by the bodies.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The MPM bodies of the scene (particle geometry, world coordinates).

    Returns
    -------
    Grid
        Spacing: ``grid_spacing`` or twice the smallest particle spacing. Domain: the union of the bodies'
        ``domain`` boxes, or of their bounds (particle centres grown by half the body's particle spacing)
        grown by ``max(0.5 x extent, 4 x spacing)`` per side for bodies without one, rounded up to whole
        cells. The nodes reach one cell beyond the domain on every side.

    Raises
    ------
    SceneError
        A particle lies outside the domain, or the grid would have more than 2**24 nodes.
    """
    bodies = _checked_bodies(bodies)
    spacing = _option(bodies, "grid_spacing")
    if spacing is None:
        spacing = _GRID_FACTOR * min(float(body.geometry.spacing) for body in bodies)
    lowers, uppers = [], []
    for body in bodies:
        if body.domain is not None:
            lower, upper = (np.asarray(corner, dtype=np.float64) for corner in body.domain)
        else:
            points = np.asarray(body.geometry.points, dtype=np.float64)
            # The volume the particles stand for, not their centres: the outer particles then sit a quarter
            # cell inside the grid's cells instead of on its nodes (see the module docstring, "The grid").
            half = 0.5 * float(body.geometry.spacing)
            low, high = points.min(axis=0) - half, points.max(axis=0) + half
            margin = np.maximum(_MARGIN_FRACTION * (high - low), _MARGIN_CELLS * spacing)
            lower, upper = low - margin, high + margin
        lowers.append(lower)
        uppers.append(upper)
    lower, requested = np.min(lowers, axis=0), np.max(uppers, axis=0)
    cells = np.maximum(np.ceil((requested - lower) / spacing - 1e-9), 1).astype(np.int64)
    shape = tuple(int(count) + 3 for count in cells)
    nnode = int(np.prod(shape, dtype=np.float64))
    if nnode > _MAX_NODES:
        raise _scene_error(f"the MPM grid would have {shape} = {nnode} nodes (domain {lower.tolist()} to "
                           f"{requested.tolist()} m at {spacing:g} m), more than {_MAX_NODES}; pass a larger "
                           "grid_spacing, a coarser resolution or a smaller domain=")
    upper = lower + cells * spacing
    grid = Grid(_frozen(lower - spacing), float(spacing), shape, _frozen(lower), _frozen(upper))
    for body in bodies:
        points = np.asarray(body.geometry.points)
        outside = np.any((points < grid.lower) | (points > grid.upper), axis=1)
        if outside.any():
            raise _scene_error(f"{_label(body)}: {int(outside.sum())} of its {len(points)} particles lie outside the "
                               f"MPM domain {grid.lower.tolist()} to {grid.upper.tolist()} m; pass a domain= that "
                               "contains the body")
    return grid


# --------------------------------------------------------------------------------------------- boundaries

def _walls(grid, friction):
    """The six domain walls as (name, point, inward normal, friction) rows."""
    rows = []
    for axis in range(3):
        normal = np.zeros(3)
        normal[axis] = 1.0
        rows.append((f"domain wall {_WALLS[2 * axis]}", grid.lower.copy(), normal, friction))
        rows.append((f"domain wall {_WALLS[2 * axis + 1]}", grid.upper.copy(), -normal, friction))
    return rows


def boundary_planes(bodies, context, grid):
    """The boundary planes of the standalone MPM step.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The MPM bodies.
    context : BuildContext
        The compiled scene (its rigid geoms).
    grid : Grid
        The grid from :func:`grid_of`.

    Returns
    -------
    Planes
        The six domain walls (friction ``wall_friction``), then every colliding plane geom of a fixed body that
        crosses the domain, in geom order (its own friction). Contact distances are zero.

    Raises
    ------
    SceneError
        The domain lies wholly behind a ground plane, or a body starts below one.
    """
    bodies = _checked_bodies(bodies)
    rows = _walls(grid, _option(bodies, "wall_friction"))
    corners = grid.corners()
    for geom in context.rigid.static_geoms():
        if geom.type != "plane":
            continue
        point, normal = np.asarray(geom.pos, dtype=np.float64), np.asarray(geom.rot, dtype=np.float64)[:, 2]
        height = (corners - point) @ normal
        if height.min() > 0:
            continue
        if height.max() <= 0:
            raise _scene_error(f"the MPM domain {grid.lower.tolist()} to {grid.upper.tolist()} m lies wholly behind "
                               f"the plane {_geom_label(geom)}; move the bodies and domain= above it")
        for body in bodies:
            depth = float(((np.asarray(body.geometry.points) - point) @ normal).min())
            if depth < 0:
                raise _scene_error(f"{_label(body)}: starts {-depth:.3g} m below the plane {_geom_label(geom)}; "
                                   "place it above the plane (pos=)")
        rows.append((f"plane {_geom_label(geom)}", point, normal, float(geom.friction)))
    names, points, normals, frictions = zip(*rows, strict=True)
    return Planes(point=_frozen(points), normal=_frozen(normals), distance=_frozen(np.zeros(len(rows))),
                  friction=_frozen(frictions), names=tuple(names))


def _reach(geom):
    """A radius about the geom centre that holds the whole geom (generous for elongated shapes)."""
    size = np.asarray(geom.size, dtype=np.float64)
    if geom.type == "sphere":
        return float(size[0])
    if geom.type == "capsule":
        return float(size[0] + size[1])
    if geom.type == "cylinder":
        return float(math.hypot(size[0], size[1]))
    if geom.type == "ellipsoid":
        return float(size.max())
    return float(np.linalg.norm(size))


def _meets(geom, lower, upper):
    """True when the geom may reach into the box [lower, upper]."""
    if geom.type == "plane":
        corners = np.where(np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1).T == 1,
                           upper, lower)
        return bool(((corners - geom.pos) @ np.asarray(geom.rot)[:, 2]).min() <= 0)
    gap = np.maximum(0.0, np.maximum(lower - geom.pos, geom.pos - upper))
    return bool(np.linalg.norm(gap) <= _reach(geom))


def _warn_unfelt(context, grid):
    """Warn about rigid geometry the standalone MPM step does not feel, and a ground under the domain."""
    unfelt = [geom for geom in context.rigid.geoms
              if geom.collides and not (geom.type == "plane" and geom.static) and _meets(geom, grid.lower, grid.upper)]
    if unfelt:
        listed = ", ".join(_geom_label(geom) for geom in unfelt[:5]) + (" ..." if len(unfelt) > 5 else "")
        warnings.warn(f"mpm: {listed} reach into the MPM domain, but the MPM step meets only the domain walls and "
                      "fixed planes; the particles pass through these geoms and do not push them", stacklevel=3)
    gravity = np.asarray(context.gravity, dtype=np.float64)
    if not np.any(gravity):
        return
    corners = grid.corners()
    for geom in context.rigid.static_geoms():
        if geom.type != "plane":
            continue
        normal = np.asarray(geom.rot, dtype=np.float64)[:, 2]
        gap = float(((corners - geom.pos) @ normal).min())
        if gap > 0 and float(normal @ gravity) < 0:
            warnings.warn(f"mpm: the plane {_geom_label(geom)} lies {gap:.3g} m below the MPM domain; the bodies will "
                          "land on the domain wall, not on the plane. Pass a domain= that reaches the plane",
                          stacklevel=3)


# --------------------------------------------------------------------------------------------- contact slots

def _selection(couple):
    if couple is True:
        return "all"
    if couple is None or couple is False:
        return None
    return couple


def _link_checks(bodies, context, couple):
    """Refuse what the mpm-rigid link cannot do; return the selected geoms."""
    rigid = context.rigid
    names = ", ".join(repr(body.name) for body in bodies)
    if context.integrator != "euler":
        raise _scene_error(f"mpm bodies {names}: the mpm-rigid link commits one Euler step; the scene uses the "
                           f"{context.integrator!r} integrator. Make the scene with integrator='euler'")
    if rigid.na:
        raise _scene_error(f"mpm bodies {names}: the mpm-rigid link takes no actuator activation state; the model "
                           f"has {rigid.na} activation variables (remove the stateful actuators)")
    if not rigid.nv:
        raise _scene_error(f"mpm bodies {names}: the mpm-rigid link needs at least one degree of freedom; the scene "
                           "has none (add a body with a joint, or do not couple)")
    for body in bodies:
        if type(body.material) is not materials.MpmElastic:
            raise _scene_error(f"{_label(body)}: the mpm-rigid link applies no stress model, so it cannot carry "
                               f"{type(body.material).__name__} ({body.material.model}); it takes MpmElastic bodies "
                               "only")
    selected = rigid.geoms_of(_selection(couple))
    for geom in selected:
        if geom.type in _REFUSED_GEOMS:
            raise _scene_error(f"mpm bodies {names}: {_geom_label(geom)} of body {geom.body} is a {geom.type} geom; "
                               f"{geom.type} geoms are not used for deformable contact; give the body a primitive "
                               "collision geom")
    return selected


def contact_slots(bodies, context, grid, couple="all", *, contact_band=CONTACT_BAND):
    """The contact slots of the mpm-rigid link for the bodies' grid.

    Every grid node within ``contact_band`` grid spacings of a surface (on either side) gets one slot on the
    closest surface: the six domain walls (on the world body, friction ``wall_friction``), every colliding geom
    of a fixed body (ground planes included) and every colliding geom of the bodies ``couple`` selects. The
    slot keeps the closest surface point (as an anchor in the body frame), the outward normal and the friction
    of that surface at the initial pose. A body that moves far from where it was built keeps acting on the
    same nodes: the link binds fixed node slots.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The MPM bodies.
    context : BuildContext
        The compiled scene.
    grid : Grid
        The grid from :func:`grid_of`.
    couple : 'all', True, None or sequence of str
        The rigid bodies the particles meet besides fixed geometry: every body (``'all'`` or True), none
        (``None``) or those of the named entities or bodies.
    contact_band : float, optional
        Width of the band, in grid spacings (default :data:`CONTACT_BAND`).

    Returns
    -------
    Slots

    Raises
    ------
    SceneError
        An unknown name, a ``contact_band`` that is not a number > 0, or a mesh, height-field or SDF geom among
        the selected geoms or among the fixed geoms that reach the domain.
    """
    from neuron_sim.errors import SceneError

    bodies = _checked_bodies(bodies)
    rigid = context.rigid
    band = _band(contact_band) * grid.spacing
    nodes = grid.positions()
    nnode = len(nodes)
    best = np.full(nnode, np.inf)
    source = np.full(nnode, -1, dtype=np.int64)
    point = np.zeros((nnode, 3))
    normal = np.zeros((nnode, 3))
    surfaces = []                       # (name, body id, friction)

    def take(distance, closest, outward, name, body, friction):
        chosen = (np.abs(distance) <= band) & (np.abs(distance) < best)
        if not chosen.any():
            return
        best[chosen] = np.abs(distance[chosen])
        source[chosen] = len(surfaces)
        point[chosen] = closest[chosen]
        normal[chosen] = outward[chosen]
        surfaces.append((name, body, friction))

    for name, origin, inward, friction in _walls(grid, _option(bodies, "wall_friction")):
        distance = (nodes - origin) @ inward
        take(distance, nodes - distance[:, None] * inward, np.broadcast_to(inward, nodes.shape), name, 0, friction)
    geoms = {geom.geom: geom for geom in rigid.static_geoms()}
    geoms.update((geom.geom, geom) for geom in rigid.geoms_of(_selection(couple)))
    reach = (grid.origin, grid.origin + (np.asarray(grid.shape) - 1) * grid.spacing)
    for key in sorted(geoms):
        geom = geoms[key]
        if not _meets(geom, reach[0] - band, reach[1] + band):
            continue
        try:
            distance, closest, outward = rigid_surfaces.signed_distance(geom, nodes)
        except SceneError as error:
            names = ", ".join(repr(body.name) for body in bodies)
            raise _scene_error(f"mpm bodies {names}: {error}") from None
        take(distance, closest, outward, f"geom {geom.name!r}" if geom.name else f"geom {geom.geom}", geom.body,
             float(geom.friction))

    node = np.flatnonzero(source >= 0)
    owner = source[node]
    body = np.array([surfaces[index][1] for index in owner], dtype=np.int64)
    anchor = np.zeros((len(node), 3))
    for body_id in np.unique(body):
        rows = body == body_id
        anchor[rows] = rigid_surfaces.to_body_frame(rigid.bodies[int(body_id)], point[node[rows]])
    return Slots(node=_frozen(node, np.int64), body=_frozen(body, np.int64), point=_frozen(point[node]),
                 normal=_frozen(normal[node]), distance=_frozen(np.zeros(len(node))),
                 friction=_frozen([surfaces[index][2] for index in owner]), local_anchor=_frozen(anchor),
                 names=tuple(surfaces[index][0] for index in owner))


# --------------------------------------------------------------------------------------------- plan

def _refuse_couple(bodies):
    for body in bodies:
        if body.couple is not None:
            raise _scene_error(
                f"{_label(body)}: couple= is not available for mpm bodies. The mpm-rigid coupling step moves the "
                "particles force-free: its exchange applies neither gravity nor the material's stress to them, so a "
                "coupled body would neither fall nor keep its shape. Leave couple=None: the body then meets the "
                "domain walls and the scene's ground planes. build_mpm.link_numerics and build_mpm.build_linked "
                "build that force-free link for a Sim made by hand")


def _plan(bodies, context, *, couple=None, linked=False, contact_band=CONTACT_BAND):
    """Check the bodies and gather their arrays, the grid and the boundary (planes, or link slots)."""
    bodies = _checked_bodies(bodies)
    material = _material_class(bodies)
    check_devices(bodies, context, hint="Build on one of those devices, or use MpmElastic, which runs everywhere.")
    if linked:
        _link_checks(bodies, context, couple)
    grid = grid_of(bodies)
    boundary = (contact_slots(bodies, context, grid, couple, contact_band=contact_band) if linked
                else boundary_planes(bodies, context, grid))
    counts = [body.count for body in bodies]
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    points = np.concatenate([np.asarray(body.geometry.points, dtype=np.float64) for body in bodies])
    volume = np.concatenate([np.asarray(body.geometry.volume, dtype=np.float64) for body in bodies])
    mass = np.concatenate([np.atleast_1d(np.asarray(body.material.particle_mass(body.geometry.volume),
                                                    dtype=np.float64)) for body in bodies])
    velocity = np.concatenate([np.broadcast_to(np.asarray(body.velocity, dtype=np.float64), (count, 3))
                               for body, count in zip(bodies, counts, strict=True)])
    moduli = {}
    for body, count in zip(bodies, counts, strict=True):
        for name, value in body.material.particle_moduli().items():
            moduli.setdefault(name, []).append(np.full(count, float(value)))
    moduli = {name: np.concatenate(parts) for name, parts in moduli.items()}
    return _Plan(bodies=bodies, material=material, points=points, volume=volume, mass=mass, velocity=velocity,
                 moduli=moduli, offsets=offsets, grid=grid, boundary=boundary, neighbors=27 if linked else 8)


def _numerics(plan):
    return {
        "mpm_nparticle": (float(len(plan.points)),),
        "mpm_grid_shape": tuple(float(size) for size in plan.grid.shape),
        "mpm_nneighbor": (float(plan.neighbors),),
        "mpm_nplane": (float(plan.boundary.count),),
    }


def _frame_units(nneighbor):
    """Bytes of the MPM step frame of one environment, per particle, grid node and boundary plane.

    Every field of ``mpm_step_state`` (identities, inputs, history and scratch) counts one 4-byte word per
    value. The elastic step kernel never holds them all at once (:func:`_step_bytes` gives what it holds);
    the frame is the estimate the force-free link warns on (:func:`_warn_memory`). Returns ``{"particle": ...,
    "node": ..., "plane": ..., "": ...}``, ``""`` for the fields with no leading particle, node or plane axis.
    """
    from neuron_sim.mpm.core import mpm_step_state

    sizes = {"particle": 1, "node": 1, "plane": 1, "neighbor": nneighbor}
    units = {"particle": 0, "node": 0, "plane": 0, "": 0}
    for spec in mpm_step_state.FIELDS:
        axes = mpm_step_state.AXES[spec.name]
        lead = axes[0] if axes and axes[0] in ("particle", "node", "plane") else ""
        units[lead] += 4 * math.prod(sizes.get(axis, 3) for axis in axes)
    return units


def _frame_bytes(plan):
    """``(bytes, units)``: the MPM step frame of one environment of the plan, and :func:`_frame_units`."""
    units = _frame_units(plan.neighbors)
    total = (units["particle"] * len(plan.points) + units["node"] * plan.grid.nnode
             + units["plane"] * plan.boundary.count + units[""])
    return total, units


class _Placed:
    """Host replay of the first-fit SBUF placement of ``mpm_step_entry._Placed`` for one environment (G = 1).

    Sizes are 4-byte words. ``temp`` takes the lowest address where the tile fits between the live tiles, as
    the kernel does; ``release`` frees the range for the next tile of any shape. ``peak`` is the highest
    address in use, which is the ``sbuf_estimate`` (and ``live_peak``) of the kernel build, and the kernel
    refuses its own build when it passes one partition.
    """

    def __init__(self):
        self.occupied, self.peak, self.count = {}, 0, 0

    def temp(self, words):
        address = 0
        for begin, end in sorted(self.occupied.values()):
            if address + words <= begin:
                break
            address = end
        self.count += 1
        self.occupied[self.count] = address, address + words
        self.peak = max(self.peak, address + words)
        return self.count

    def release(self, *tiles):
        for tile in tiles:
            del self.occupied[tile]

    def transient(self, words):
        self.release(self.temp(words))

    def product(self, rows, width):             # vector_math: a result of rows x width, then one term at a time
        result = self.temp(rows * width)
        self.transient(rows)
        return result

    def refined(self, rows, mask):              # prim_recip._refined with a seed and no Newton step
        safe = self.temp(rows)
        value = self.temp(rows)
        self.release(safe)
        result = self.temp(rows)
        self.release(value, mask)
        return result

    def recip(self, rows):                      # prim_recip.emit_recip(seed=recip_exact, steps=0)
        magnitude, mask = self.temp(rows), self.temp(rows)
        self.transient(rows)                    # the upper bound of the table domain
        self.release(magnitude)
        return self.refined(rows, mask)

    def inverse_length(self, rows):             # mpm_grid_boundary._inverse_length: emit_rsqrt behind a select
        safe, mask = self.temp(rows), self.temp(rows)
        self.transient(rows)
        inverse = self.refined(rows, mask)
        self.release(safe)
        return inverse

    def dot(self, rows):                        # mpm_grid_boundary._dot
        product = self.temp(3 * rows)
        total = self.temp(rows)
        self.release(product)
        return total

    def node_sums(self, n, rolled):             # mpm_stress_scatter.node_sums: other, selected, zeros
        tiles = self.temp(8 * n), self.temp(8 * n), self.temp(8 * n)
        if rolled:
            self.transient(1)                   # the node counter of the runtime loop
        self.release(*tiles)

    def clean(self, rows, width):               # exchange_ops.emit_clean: (clean, bad), the finite mask released
        clean, bad = self.temp(rows * width), self.temp(rows)
        self.transient(rows * width)
        return clean, bad

    def exchange(self, shift, gather):          # emit_gather / emit_scatter scratch: iota, one-hot (, stationary)
        tiles = [self.temp(_BLOCK) for _ in range(3 if gather else 2)]
        if shift:
            self.transient(1)                   # the environment base column, P < 128
        self.release(*tiles)

    def poison(self, rows):                     # mpm_wide_step._poison: the hit mask and the NaN column
        hit = self.temp(rows)
        self.transient(rows)
        self.release(hit)


def _mpm_plane(a, N):
    """``mpm_grid_boundary._plane`` for one boundary plane; every tile it makes is released at its end."""
    square = a.dot(1)
    inverse = a.inverse_length(1)
    a.release(square)
    unit = a.temp(3)
    a.release(inverse)
    direction = a.temp(3 * N)
    a.release(unit)
    offset = a.temp(3 * N)
    gap = a.dot(N)
    a.release(offset)
    a.transient(N)                              # limit
    hit = a.temp(N)
    a.release(gap)
    a.transient(1)                              # allowed
    frame, tangent = a.temp(3 * N), a.temp(3 * N)
    inward = a.dot(N)
    a.transient(N)                              # incoming
    a.release(direction)
    square = a.dot(N)
    zero, moving = a.temp(N), a.temp(N)
    inverse = a.inverse_length(N)
    remaining = a.temp(N)
    a.release(square, inward)
    a.transient(N)                              # stuck
    a.release(zero, inverse)
    scale = a.temp(N)
    a.release(moving, remaining)
    change = a.temp(3 * N)
    a.transient(N)                              # delta, one axis at a time
    a.release(frame, tangent, scale, hit, change)


def _step_bytes(nparticle, grid_shape, nplane, roll=None):
    """SBUF bytes of one environment of the elastic MPM step kernel, as its build counts them.

    Replays, in order, every tile ``mpm_step_entry._build`` acquires and releases (the simulator kernel;
    trainium's ``mpm_resident`` builds the same kernel), with the kernel's first-fit placement
    (:class:`_Placed`). The result is the kernel's ``sbuf_estimate``: the highest SBUF address it uses. The
    kernel loads an input when it is first needed, stores an output as soon as it is final and releases both
    after their last use, so the peak is the largest working set of one stage: about 490 bytes per particle
    when the particles set it (the stress and force stage, with the stencil live), about 132 bytes per grid
    node when the grid does (the plane boundary on the rebuilt node table; 64 without boundary planes). The
    stages, in order:

    - the stencil (``mpm_step_entry._stencil`` and ``elastic._stencil``) from the particle positions and the
      three lattice lines of ``grid_position``;
    - the deposit (``elastic._deposit``: four ``(n, 8)`` corner amounts and the ``node_sums`` tiles);
    - the stress and slot forces (``mpm_stress_scatter._material``, ``_slot_forces``, ``node_forces``);
    - the grid update (``mpm_grid_update``) and, with planes, ``mpm_grid_boundary`` on the node table that
      ``_table`` rebuilds from the lines;
    - ``mpm_grid_to_particle``, ``mpm_particle_advection`` and ``mpm_deformation_update``.

    ``affine`` and ``plastic_ratio`` go HBM to HBM and the unread ports are not loaded, so they cost no SBUF.

    Parameters
    ----------
    nparticle : int
        Particles of one environment.
    grid_shape : tuple of int
        Nodes per grid axis (more than two each; the builder lays out at least four).
    nplane : int
        Boundary planes.
    roll : bool, optional
        Whether the node reductions run as runtime loops (a one-word counter); by default for grids of more
        than ``mpm_step_entry.ROLL_NODES`` nodes, as the kernel build does.

    Returns
    -------
    int
        Bytes per environment.
    """
    n, P = int(nparticle), int(nplane)
    nx, ny, nz = (int(size) for size in grid_shape)
    N = nx * ny * nz
    rolled = (N > _ROLL_NODES if roll is None else bool(roll)) and 0 < N < _ROLL_LIMIT
    if not n:                                   # grid_position stays loaded; the cleared outputs pass one at a time
        return 4 * (3 * N + max(3 * N, 3 * P))
    a = _Placed()
    valid = a.temp(n)                           # particle_valid, grid_position, particle_position: loaded first
    table = a.temp(3 * N)
    position = a.temp(3 * n)
    for words in (9 * n, n, n):                 # stress, pressure, abnormal: cleared and stored
        a.transient(words)
    dt, gravity = a.temp(1), a.temp(3)
    lines = [a.temp(size) for size in (nx, ny, nz)]
    a.release(table)
    # mpm_step_entry._stencil
    local, ones, active = a.temp(3 * n), a.temp(n), a.temp(n)
    a.release(valid)
    scales = []
    for _ in range(3):
        step = a.temp(1)
        scales.append(a.recip(1))
        a.release(step)
        a.transient(n)                          # lower
        gap = a.temp(n)
        a.transient(n)                          # inside
        endpoint, last = a.temp(n), a.temp(n)
        a.release(gap, endpoint, last)
    a.release(ones)
    a.transient(n)                              # safe, one axis at a time
    # elastic._stencil
    kept = a.temp(n)                            # its particle_valid, live to the end of the step
    a.transient(n)                              # inside, one bound at a time
    base = a.temp(n)
    factors = []
    for size in (nx, ny, nz):
        fraction, cell = a.temp(n), a.temp(n)
        if size > 2:
            a.transient(n)                      # crossed
        a.release(cell)
        end, one = a.temp(n), a.temp(n)
        a.release(end)
        factors += [one, fraction]
    node_index, neighbor_valid, weight, weight_gradient = a.temp(8 * n), a.temp(8 * n), a.temp(8 * n), a.temp(24 * n)
    a.release(base, *factors)
    a.release(active, local, position, *scales)
    # elastic._deposit
    mass, velocity = a.temp(n), a.temp(3 * n)
    grid_mass, grid_momentum = a.temp(N), a.temp(3 * N)
    selections = [a.temp(n) for _ in range(4)]
    amounts = [a.temp(8 * n) for _ in range(4)]
    a.release(*selections)
    a.node_sums(n, rolled)
    a.release(*amounts, mass, velocity)
    # mpm_stress_scatter._material
    gradient, lame, shear, volume = a.temp(9 * n), a.temp(n), a.temp(n), a.temp(n)
    piola, tau, grid_force, material_valid = a.temp(9 * n), a.temp(9 * n), a.temp(3 * N), a.temp(n)
    area = a.product(n, 3)
    determinant = a.product(n, 1)
    a.release(area)
    finite, negative, positive = a.temp(n), a.temp(n), a.temp(n)
    a.release(negative, determinant, finite)
    usable = a.temp(n)
    a.release(positive)
    masked, transpose = a.temp(9 * n), a.temp(9 * n)
    strain = a.product(n, 9)
    trace, lame_valid, shear_valid = a.temp(n), a.temp(n), a.temp(n)
    a.release(lame_valid, trace, shear_valid)
    first = a.product(n, 9)
    a.release(masked, strain)
    second = a.product(n, 9)
    a.release(first, transpose, second, piola, material_valid, gradient, lame, shear)
    # mpm_stress_scatter._slot_forces, node_forces
    slot_force = a.temp(24 * n)
    scaled = a.temp(n)
    components = [a.temp(8 * n) for _ in range(3)]
    enabled, direction, magnitude, slot_active = a.temp(n), a.temp(3 * n), a.temp(3 * n), a.temp(n)
    a.release(enabled, magnitude)
    a.release(a.product(n, 3), direction, slot_active)
    a.release(scaled, usable, tau, slot_force, volume)
    a.node_sums(n, rolled)
    a.release(*components)
    # mpm_grid_update
    external = a.temp(3 * N)
    force = a.temp(3 * N)
    a.release(external, grid_force)
    free = a.temp(3 * N)
    zero, node_active = a.temp(N), a.temp(N)
    a.release(zero)
    safe = a.temp(N)
    inverse = a.recip(N)
    a.release(safe)
    updated, gravity_step, offset = a.temp(N), a.temp(1), a.temp(N)
    a.release(gravity_step, offset, updated, inverse, node_active, force, grid_momentum)
    grid_velocity, impulse = a.temp(3 * N), a.temp(3 * N)
    if P:                                       # mpm_grid_boundary on the node table rebuilt from the lines
        reaction = a.temp(3 * P)
        planes = [a.temp(3 * P) for _ in range(3)] + [a.temp(P) for _ in range(3)]
        momentum = a.temp(3 * N)
        a.release(free)
        nodes = a.temp(3 * N)
        a.transient(ny * nz)                    # the ones of one block of the table
        zero, occupied = a.temp(N), a.temp(N)
        a.release(zero)
        safe = a.temp(N)
        inner = a.recip(N)
        a.release(safe)
        inverse = a.temp(N)
        a.release(inner)
        a.transient(N)                          # value, one axis at a time
        a.release(inverse)
        ones = a.temp(3 * N)
        _mpm_plane(a, N)
        a.release(ones, occupied, momentum, nodes, *planes, reaction)
    else:
        a.release(free)
    a.release(*lines, impulse, grid_mass)
    # mpm_grid_to_particle, mpm_particle_advection
    recovered, position, advanced = a.temp(3 * n), a.temp(3 * n), a.temp(3 * n)
    effective, masked = a.temp(8 * n), a.temp(8 * n)
    a.release(effective)
    magnitude, safe = a.temp(8 * n), a.temp(8 * n)
    a.release(magnitude)
    nodes, values = a.temp(N + 1), a.temp(8 * n)
    a.release(values, nodes, safe, masked)
    a.transient(n)                              # update, one axis at a time
    a.release(position, advanced)
    a.release(a.temp(3 * n), recovered, weight)  # the reloaded particle velocity
    # mpm_deformation_update
    previous, updated = a.temp(9 * n), a.temp(9 * n)
    velocity_gradient, ratio, deformation_valid, flipped = a.temp(9 * n), a.temp(n), a.temp(n), a.temp(n)
    enabled, safe = a.temp(8 * n), a.temp(8 * n)
    components = []
    for _ in range(3):
        components.append(a.temp(8 * n))
        a.transient(8 * n)                      # magnitude
    a.release(enabled)
    nodes, values = a.temp(N + 1), a.temp(8 * n)
    a.transient(8 * n)                          # products
    a.release(nodes, values, safe, *components)
    increment = a.temp(9 * n)
    candidate = a.product(n, 9)
    a.release(increment)
    elapsed, magnitude, moving = a.temp(n), a.temp(n), a.temp(n)
    a.release(magnitude, elapsed, moving, candidate)
    area = a.product(n, 3)
    a.release(a.product(n, 1), area, previous, updated, velocity_gradient, deformation_valid, flipped)
    a.release(node_index, neighbor_valid, weight_gradient, grid_velocity, kept, dt, gravity)
    volume = a.temp(n)
    a.release(a.temp(n), volume, ratio)         # the reloaded reference volume beside the volume
    return 4 * a.peak


def _wide_rows(nparticle, grid_shape, partitions):
    """``(particle rows, node rows, shift)`` of one environment over ``partitions`` partitions; ``shift`` is
    whether the exchange ops add an environment base (P < 128)."""
    if isinstance(partitions, bool) or partitions not in _WIDE_PARTITIONS:
        raise ValueError(f"partitions must be one of {_WIDE_PARTITIONS}, got {partitions!r}")
    partitions = int(partitions)
    n = int(nparticle)
    if n < 1:
        raise ValueError(f"the wide step needs at least one particle, got {nparticle!r}")
    nodes = math.prod(int(size) for size in grid_shape)
    return -(-n // partitions), -(-nodes // partitions), partitions < _BLOCK


def _wide_bytes(nparticle, grid_shape, nplane, partitions=_BLOCK):
    """SBUF bytes per partition of the wide elastic MPM step (``mpm_wide_step``), as its build counts them.

    The wide step spreads one environment over ``partitions`` partitions (2, 4, ..., 128): particle ``k`` and
    grid node ``f`` sit in partition ``k % P`` and ``f % P`` of the environment, so a partition holds
    ``ceil(n / P)`` particle rows and ``ceil(N / P)`` node rows, and the boundary planes are copied into each.
    This is the step with one brick: every particle row meets every node row in the matrix-engine exchange, and
    any particle order is correct. The bricked path (several bricks, the step keeps its own bucket order) is
    sized by ``mpm_spatial_step.static.rebucket_bytes`` instead (:func:`_bricked_fits`).

    Replays, in order, every tile ``mpm_wide_step.kernel._build`` acquires and releases, with the first-fit
    placement of :class:`_Placed`, and adds the ``nc_transpose`` identity of the exchange gathers. The result is
    the kernel's ``sbuf_estimate``, the count its build refuses above one partition. The stages, in order: the
    five lattice nodes read by one-hot gathers, the stencil, the window slots, the per-node items (mass, momentum,
    slot force and a flag per stencil node, ``(rows, 64)``) beside the stress, the scatter of the items into the
    node sums, the grid update and plane boundary with the reactions summed over the partitions, the gather of
    the node velocities (``(rows, 32)``), and the particle update.

    Raises ValueError unless ``partitions`` is one of 2, 4, ..., 128 and there is at least one particle.
    """
    R, M, shift = _wide_rows(nparticle, grid_shape, partitions)
    planes = int(nplane)
    a = _Placed()
    valid, table, position = a.temp(R), a.temp(3 * M), a.temp(3 * R)     # loaded first
    for words in (9 * R, R):                    # stress, pressure: cleared and stored
        a.transient(words)
    dt, gravity = a.temp(1), a.temp(3)
    # _corners: per lattice node its row cleaned into a (1, 4) tile, then a one-hot gather and the poison
    index, corners = a.temp(1), []
    for _ in range(5):
        row = a.temp(4)
        clean, bad = a.clean(1, 3)
        a.release(bad, clean)
        value = a.temp(4)
        a.exchange(shift, gather=True)
        a.release(row)
        a.poison(1)
        corners.append(value)
    a.release(index, table)
    # _stencil, as mpm_step_entry._stencil with the corners in place of the lattice lines
    local, ones, active = a.temp(3 * R), a.temp(R), a.temp(R)
    a.release(valid)
    scales = []
    for _ in range(3):
        step = a.temp(1)
        scales.append(a.recip(1))
        a.release(step)
        a.transient(R)                          # lower
        gap = a.temp(R)
        a.transient(R)                          # inside
        endpoint, end = a.temp(R), a.temp(R)
        a.release(gap, endpoint, end)
    a.release(ones, *corners)
    a.transient(R)                              # safe, one axis at a time
    kept = a.temp(R)                            # elastic._stencil: its particle_valid, live to the end of the step
    a.transient(R)                              # inside, one bound at a time
    base = a.temp(R)
    factors = []
    for size in grid_shape:
        fraction, cell = a.temp(R), a.temp(R)
        if int(size) > 2:
            a.transient(R)                      # crossed
        a.release(cell)
        end, one = a.temp(R), a.temp(R)
        a.release(end)
        factors += [one, fraction]
    node_index, neighbor_valid, weight, weight_gradient = a.temp(8 * R), a.temp(8 * R), a.temp(8 * R), a.temp(24 * R)
    a.release(base, *factors)
    a.release(active, local, position, *scales)
    # _local: the window slots of the stencil nodes
    slots = a.temp(8 * R)
    if shift:
        within, part = a.temp(8 * R), a.temp(8 * R)
        a.release(within, part)
    window = a.temp(8 * R)
    a.release(slots)
    abnormal = a.temp(R)
    # _items: the deposit amounts, then the stress and slot forces (mpm_stress_scatter._material, _slot_forces)
    items = a.temp(64 * R)
    mass, velocity = a.temp(R), a.temp(3 * R)
    a.release(*(a.temp(R) for _ in range(4)), mass, velocity)       # the selected mass and velocity
    gradient, lame, shear, volume = a.temp(9 * R), a.temp(R), a.temp(R), a.temp(R)
    piola, tau, material_valid = a.temp(9 * R), a.temp(9 * R), a.temp(R)
    area = a.product(R, 3)
    determinant = a.product(R, 1)
    a.release(area)
    finite, negative, positive = a.temp(R), a.temp(R), a.temp(R)
    a.release(negative, determinant, finite)
    usable = a.temp(R)
    a.release(positive)
    masked, transpose = a.temp(9 * R), a.temp(9 * R)
    strain = a.product(R, 9)
    trace, lame_valid, shear_valid = a.temp(R), a.temp(R), a.temp(R)
    a.release(lame_valid, trace, shear_valid)
    first = a.product(R, 9)
    a.release(masked, strain)
    second = a.product(R, 9)
    a.release(first, transpose, second, piola, material_valid, gradient, lame, shear)
    slot_force = a.temp(24 * R)
    scaled = a.temp(R)
    components = [a.temp(8 * R) for _ in range(3)]
    enabled, direction, magnitude, slot_active = a.temp(R), a.temp(3 * R), a.temp(3 * R), a.temp(R)
    a.release(enabled, magnitude)
    a.release(a.product(R, 3), direction, slot_active)
    a.release(scaled, usable, tau, slot_force, volume, *components)
    # _to_grid: the items cleaned and scattered into the node sums
    sums = a.temp(8 * M)
    clean, bad = a.clean(R, 64)
    a.exchange(shift, gather=False)
    a.release(bad, clean)
    a.poison(M)
    a.release(items, abnormal)
    grid_mass, grid_momentum, grid_force = a.temp(M), a.temp(3 * M), a.temp(3 * M)
    a.release(sums)
    # _grid: mpm_grid_update, then mpm_grid_boundary on the reloaded grid_position and the reactions
    external = a.temp(3 * M)
    force = a.temp(3 * M)
    a.release(external, grid_force)
    free = a.temp(3 * M)
    zero, node_active = a.temp(M), a.temp(M)
    a.release(zero)
    safe = a.temp(M)
    inverse = a.recip(M)
    a.release(safe)
    updated, gravity_step, offset = a.temp(M), a.temp(1), a.temp(M)
    a.release(gravity_step, offset, updated, inverse, node_active, force, grid_momentum)
    grid_velocity, impulse = a.temp(3 * M), a.temp(3 * M)
    if planes:
        reaction = a.temp(3 * planes)
        inputs = [a.temp(3 * planes) for _ in range(3)] + [a.temp(planes) for _ in range(3)]
        momentum = a.temp(3 * M)
        a.release(free)
        nodes = a.temp(3 * M)
        zero, occupied = a.temp(M), a.temp(M)
        a.release(zero)
        safe = a.temp(M)
        inner = a.recip(M)
        a.release(safe)
        inverse = a.temp(M)
        a.release(inner)
        a.transient(M)                          # value, one axis at a time
        a.release(inverse)
        ones = a.temp(3 * M)
        _mpm_plane(a, M)
        a.release(ones, occupied, momentum, nodes, *inputs)
        zero = a.temp(1)                        # _reaction: per plane, the sum over the partitions
        for _ in range(planes):
            clean, bad = a.clean(1, 3)
            part = a.temp(4)
            a.release(bad, clean)
            total = a.temp(4)
            a.exchange(shift, gather=False)
            a.exchange(shift, gather=True)
            a.release(total)
            a.poison(1)
            a.release(part)
        a.release(zero, reaction)
    else:
        a.release(free)
    a.release(impulse, grid_mass)
    # _from_grid: the node velocities padded, cleaned and gathered per stencil node
    padded = a.temp(4 * M)
    source, bad = a.clean(M, 4)
    a.release(padded, bad)
    nodal = a.temp(32 * R)
    for _ in range(8):
        a.exchange(shift, gather=True)
    a.release(source)
    for _ in range(8):
        a.poison(R)
    a.release(window)
    # _recover, mpm_particle_advection
    recovered, position, advanced = a.temp(3 * R), a.temp(3 * R), a.temp(3 * R)
    effective, masked = a.temp(8 * R), a.temp(8 * R)
    a.release(effective)
    magnitude, values = a.temp(8 * R), a.temp(8 * R)
    a.release(values, magnitude, masked)
    a.transient(R)                              # update, one axis at a time
    a.release(position, advanced)
    a.release(a.temp(3 * R), recovered)        # the reloaded particle velocity
    # _deform: mpm_deformation_update with the gathered velocities
    previous, updated = a.temp(9 * R), a.temp(9 * R)
    velocity_gradient, ratio, deformation_valid, flipped = a.temp(9 * R), a.temp(R), a.temp(R), a.temp(R)
    enabled, used = a.temp(8 * R), a.temp(8 * R)
    components = []
    for _ in range(3):
        components.append(a.temp(8 * R))
        a.transient(8 * R)                      # magnitude
    a.release(enabled)
    values = a.temp(8 * R)
    a.transient(8 * R)                          # products
    a.release(values, used, *components)
    increment = a.temp(9 * R)
    candidate = a.product(R, 9)
    a.release(increment)
    elapsed, magnitude, moving = a.temp(R), a.temp(R), a.temp(R)
    a.release(magnitude, elapsed, moving, candidate)
    area = a.product(R, 3)
    a.release(a.product(R, 1), area, nodal, previous, updated, velocity_gradient, deformation_valid, flipped)
    a.release(weight, node_index, neighbor_valid, weight_gradient, grid_velocity, kept, dt, gravity)
    volume = a.temp(R)
    a.release(a.temp(R), volume, ratio)         # the reloaded reference volume beside the volume
    return 4 * a.peak + _IDENTITY_BYTES


def _wide_instructions(nparticle, grid_shape, nplane, partitions=_BLOCK):
    """Instructions per step of the matrix-engine exchange ops of the wide step (``runtime.exchange_ops``).

    Counted as the emitters count them: per (target block, source block) pair of a gather a one-hot, a
    transpose, a PSUM copy and a matmul; per (target block, term, item block) of a scatter a one-hot and a
    matmul; per op an iota, per block a copy, and with P < 128 the base column. With one brick every particle
    row meets every node row, so the count is about ``48 * ceil(n / P) * ceil(N / P)``: eight scatter terms and
    eight gathers per step. The rest of the step is a few thousand instructions whatever the size.
    """
    R, M, shift = _wide_rows(nparticle, grid_shape, partitions)
    clean = 5                                   # one is_finite and four Vector instructions

    def gather(rows, pairs):
        return 1 + 4 * pairs + rows + 2 * shift

    def scatter(terms, pairs, filled):
        return 1 + 2 * terms * pairs + filled + 2 * shift

    corners = 5 * (clean + gather(1, 1))
    to_grid = clean + scatter(8, M * R, M)
    reactions = int(nplane) * (clean + scatter(1, 1, 1) + gather(1, 1))
    from_grid = clean + 8 * gather(R, R * M)
    return corners + to_grid + reactions + from_grid


def _wide_need(nparticle, grid_shape, nplane, partitions=_BLOCK):
    """:func:`_wide_bytes`, or infinity when :func:`_wide_instructions` passes ``_INSTRUCTION_LIMIT``."""
    if _wide_instructions(nparticle, grid_shape, nplane, partitions) > _INSTRUCTION_LIMIT:
        return math.inf
    return _wide_bytes(nparticle, grid_shape, nplane, partitions)


def _path_partitions(nparticle, grid_shape, nplane):
    """Partitions per environment of the elastic step on the simulator and trainium: 1 when today's step fits
    one partition (:func:`_step_bytes`), else 128 when the wide step fits there (:func:`_wide_need`), else None.

    The wide step always takes the whole core. With one brick its exchange instructions per launch fall with
    the square of P while the launches grow only with P, so 128 partitions cost the fewest instructions for any
    number of environments, and need the fewest bytes per partition. The FEM builder takes 128 for its wide
    path too, so a model with both wide steps stores one P.
    """
    if _step_bytes(nparticle, grid_shape, nplane) <= _PARTITION_BYTES:
        return 1
    return _BLOCK if _wide_need(nparticle, grid_shape, nplane) <= _PARTITION_BYTES else None


def _largest(need, start=1):
    """The largest count from ``start`` up whose ``need(count)`` fits one partition, or 0 if none does.

    A peak does not always grow with the count (in MPM another stage can take over, in FEM two tile shapes can
    meet and share slots), so this scans the counts in order and stops once the need is a quarter over the
    partition; the step down between two counts is a few percent at most.
    """
    best, count = 0, start
    while count < _MAX_NODES:
        need_bytes = need(count)
        if need_bytes <= _PARTITION_BYTES:
            best = count
        elif need_bytes > 1.25 * _PARTITION_BYTES:
            break
        count += 1
    return best


def _cubic(index):
    """The ``index``-th grid of the near-cubic series 4 x 4 x 4, 4 x 4 x 5, 4 x 5 x 5, 5 x 5 x 5, ..."""
    base, extra = 4 + index // 3, index % 3
    return (base,) * (3 - extra) + (base + 1,) * extra


def _most_particles(grid_shape, nplane):
    """Most particles whose step kernel fits one partition on a grid of ``grid_shape`` nodes (0 if none)."""
    return _largest(lambda count: _step_bytes(count, grid_shape, nplane))


def _most_nodes(nparticle, nplane):
    """The largest near-cubic grid (:func:`_cubic`) whose step kernel fits with ``nparticle`` particles, or None."""
    index = _largest(lambda index: _step_bytes(nparticle, _cubic(index - 1), nplane))
    return _cubic(index - 1) if index else None


def _most_wide_particles(grid_shape, nplane):
    """Most particles whose wide step fits at 128 partitions on a grid of ``grid_shape`` nodes, in whole rows of
    128 (0 if none)."""
    return _BLOCK * _largest(lambda rows: _wide_need(_BLOCK * rows, grid_shape, nplane))


def _most_wide_nodes(nparticle, nplane):
    """The largest near-cubic grid (:func:`_cubic`) whose wide step fits at 128 partitions with ``nparticle``
    particles, or None."""
    index = _largest(lambda index: _wide_need(nparticle, _cubic(index - 1), nplane))
    return _cubic(index - 1) if index else None


class _Floored(_Placed):
    """:class:`_Placed` with the floor of ``mpm_stream_step.kernel._Streamed``: between :meth:`begin` and :meth:`end`
    (one loop body) every tile goes at or above ``floor``, the end of the tiles live when the body began, so the
    body's tiles form one range; :meth:`end` counts ``sets`` copies of that range, one per set of block tiles."""

    def __init__(self):
        super().__init__()
        self.floor, self.top = None, 0

    def temp(self, words):
        if self.floor is None:
            return super().temp(words)
        address = self.floor
        for begin, end in sorted(self.occupied.values()):
            if end <= address:
                continue
            if address + words <= begin:
                break
            address = end
        self.count += 1
        self.occupied[self.count] = address, address + words
        self.peak = max(self.peak, address + words)
        self.top = max(self.top, address + words)
        return self.count

    def begin(self):
        self.floor = self.top = max((end for _, end in self.occupied.values()), default=0)

    def end(self, sets):
        self.peak = max(self.peak, self.floor + sets * (self.top - self.floor))
        self.floor = None


def _stream_plan(nparticle, grid_shape, partitions=_BLOCK, rows=None, buffers=2, brick_rows=None, drift=1):
    """The ``mpm_stream_step.static.Stream`` of a scene: ``nparticle`` particles on ``grid_shape`` over
    ``partitions`` partitions, blocks of ``rows`` particle rows on ``buffers`` sets of block tiles, one brick unless
    ``brick_rows`` is given. Raises ValueError as ``mpm_wide_step.static.bricks`` and ``mpm_stream_step.static.stream``
    do."""
    from neuron_sim.mpm.core.mpm_stream_step import static as stream
    from neuron_sim.mpm.core.mpm_wide_step import static as wide

    _wide_rows(nparticle, grid_shape, partitions)              # the partitions and particle checks of the wide step
    bricks = wide.bricks(tuple(int(size) for size in grid_shape), int(nparticle), int(partitions), brick_rows, drift)
    return stream.stream(bricks, rows, buffers)


def _stream_corners(a, shift):
    """``mpm_wide_step._corners``: the five lattice nodes, each a row cleaned and read by a one-hot gather."""
    index, corners = a.temp(1), []
    for _ in range(5):
        row = a.temp(4)
        clean, bad = a.clean(1, 3)
        a.release(bad, clean)
        value = a.temp(4)
        a.exchange(shift, gather=True)
        a.release(row)
        a.poison(1)
        corners.append(value)
    a.release(index)
    return corners


def _stream_stencil(a, R, grid_shape, valid, position):
    """``mpm_stream_step._stencil`` on a block of ``R`` rows: copies of the lattice nodes, then the stencil of
    ``mpm_wide_step._stencil``, which releases ``valid``, ``position`` and the copies. Returns ``(kept, stencil)``:
    the stencil's ``particle_valid`` and its four tiles."""
    copies = [a.temp(4) for _ in range(5)]
    local, ones, active = a.temp(3 * R), a.temp(R), a.temp(R)
    a.release(valid)
    scales = []
    for _ in range(3):
        step = a.temp(1)
        scales.append(a.recip(1))
        a.release(step)
        a.transient(R)                          # lower
        gap = a.temp(R)
        a.transient(R)                          # inside
        endpoint, end = a.temp(R), a.temp(R)
        a.release(gap, endpoint, end)
    a.release(ones, *copies)
    a.transient(R)                              # safe, one axis at a time
    kept = a.temp(R)                            # elastic._stencil: its particle_valid, live to the end of the block
    a.transient(R)                              # inside, one bound at a time
    base = a.temp(R)
    factors = []
    for size in grid_shape:
        fraction, cell = a.temp(R), a.temp(R)
        if int(size) > 2:
            a.transient(R)                      # crossed
        a.release(cell)
        end, one = a.temp(R), a.temp(R)
        a.release(end)
        factors += [one, fraction]
    stencil = a.temp(8 * R), a.temp(8 * R), a.temp(8 * R), a.temp(24 * R)
    a.release(base, *factors)
    a.release(active, local, position, *scales)
    return kept, stencil


def _stream_local(a, R, shift):
    """``mpm_wide_step._local``: the stencil nodes' slots in the padded node tiles."""
    slots = a.temp(8 * R)
    if shift:
        within, part = a.temp(8 * R), a.temp(8 * R)
        a.release(within, part)
    window = a.temp(8 * R)
    a.release(slots)
    return window


def _stream_to_grid(a, R, grid_shape, shift, bricked):
    """One block of ``R`` rows of the particle-to-grid loop (``mpm_stream_step._to_grid``)."""
    valid, position, mass, velocity = a.temp(R), a.temp(3 * R), a.temp(R), a.temp(3 * R)     # loaded first
    gradient, lame, shear, volume = a.temp(9 * R), a.temp(R), a.temp(R), a.temp(R)
    for words in (9 * R, R):                    # stress, pressure: cleared and stored
        a.transient(words)
    kept, stencil = _stream_stencil(a, R, grid_shape, valid, position)
    window = _stream_local(a, R, shift)
    abnormal = a.temp(R)
    # mpm_wide_step._items: the deposit amounts, then the stress and slot forces
    items = a.temp(64 * R)
    a.release(*(a.temp(R) for _ in range(4)), mass, velocity)       # the selected mass and velocity
    piola, tau, material_valid = a.temp(9 * R), a.temp(9 * R), a.temp(R)
    area = a.product(R, 3)
    determinant = a.product(R, 1)
    a.release(area)
    finite, negative, positive = a.temp(R), a.temp(R), a.temp(R)
    a.release(negative, determinant, finite)
    usable = a.temp(R)
    a.release(positive)
    masked, transpose = a.temp(9 * R), a.temp(9 * R)
    strain = a.product(R, 9)
    trace, lame_valid, shear_valid = a.temp(R), a.temp(R), a.temp(R)
    a.release(lame_valid, trace, shear_valid)
    first = a.product(R, 9)
    a.release(masked, strain)
    second = a.product(R, 9)
    a.release(first, transpose, second, piola, material_valid, gradient, lame, shear)
    slot_force = a.temp(24 * R)
    scaled = a.temp(R)
    components = [a.temp(8 * R) for _ in range(3)]
    enabled, direction, magnitude, slot_active = a.temp(R), a.temp(3 * R), a.temp(3 * R), a.temp(R)
    a.release(enabled, magnitude)
    a.release(a.product(R, 3), direction, slot_active)
    a.release(scaled, usable, tau, slot_force, volume, *components)
    if bricked:                                 # mpm_wide_step._stray
        inside, below = a.temp(8 * R), a.temp(8 * R)
        a.release(below)
        total = a.temp(R)
        a.release(inside)
        a.release(total)
    a.release(abnormal)
    clean, bad = a.clean(R, 64)
    a.release(items)
    a.exchange(shift, gather=False)
    a.release(bad, clean, window, kept, *stencil)


def _stream_grid(a, M, planes, shift, grid_mass, grid_momentum, grid_force):
    """``mpm_wide_step._grid``: the grid update, then the plane boundary and the reactions summed over the
    partitions. Returns the live ``grid_velocity``."""
    external = a.temp(3 * M)
    force = a.temp(3 * M)
    a.release(external, grid_force)
    free = a.temp(3 * M)
    zero, node_active = a.temp(M), a.temp(M)
    a.release(zero)
    safe = a.temp(M)
    inverse = a.recip(M)
    a.release(safe)
    updated, gravity_step, offset = a.temp(M), a.temp(1), a.temp(M)
    a.release(gravity_step, offset, updated, inverse, node_active, force, grid_momentum)
    grid_velocity, impulse = a.temp(3 * M), a.temp(3 * M)
    if planes:
        reaction = a.temp(3 * planes)
        inputs = [a.temp(3 * planes) for _ in range(3)] + [a.temp(planes) for _ in range(3)]
        momentum = a.temp(3 * M)
        a.release(free)
        nodes = a.temp(3 * M)
        zero, occupied = a.temp(M), a.temp(M)
        a.release(zero)
        safe = a.temp(M)
        inner = a.recip(M)
        a.release(safe)
        inverse = a.temp(M)
        a.release(inner)
        a.transient(M)                          # value, one axis at a time
        a.release(inverse)
        ones = a.temp(3 * M)
        _mpm_plane(a, M)
        a.release(ones, occupied, momentum, nodes, *inputs)
        zero = a.temp(1)                        # _reaction: per plane, the sum over the partitions
        for _ in range(planes):
            clean, bad = a.clean(1, 3)
            part = a.temp(4)
            a.release(bad, clean)
            total = a.temp(4)
            a.exchange(shift, gather=False)
            a.exchange(shift, gather=True)
            a.release(total)
            a.poison(1)
            a.release(part)
        a.release(zero, reaction)
    else:
        a.release(free)
    a.release(impulse, grid_mass)
    return grid_velocity


def _stream_from_grid(a, R, grid_shape, shift):
    """One block of ``R`` rows of the grid-to-particle loop (``mpm_stream_step._from_grid``)."""
    valid, position, velocity, previous, reference = (a.temp(R), a.temp(3 * R), a.temp(3 * R), a.temp(9 * R),
                                                      a.temp(R))                            # loaded first
    kept, stencil = _stream_stencil(a, R, grid_shape, valid, position)
    window = _stream_local(a, R, shift)
    nodal = a.temp(32 * R)
    for _ in range(8):
        a.exchange(shift, gather=True)
    a.release(window)
    for _ in range(8):
        a.poison(R)
    # _recover, mpm_particle_advection on the reloaded position
    recovered, position, advanced = a.temp(3 * R), a.temp(3 * R), a.temp(3 * R)
    effective, masked = a.temp(8 * R), a.temp(8 * R)
    a.release(effective)
    magnitude, values = a.temp(8 * R), a.temp(8 * R)
    a.release(values, magnitude, masked)
    a.transient(R)                              # update, one axis at a time
    a.release(position, advanced)
    a.release(velocity, recovered)
    # _deform: mpm_deformation_update with the gathered velocities
    updated = a.temp(9 * R)
    velocity_gradient, ratio, deformation_valid, flipped = a.temp(9 * R), a.temp(R), a.temp(R), a.temp(R)
    enabled, used = a.temp(8 * R), a.temp(8 * R)
    components = []
    for _ in range(3):
        components.append(a.temp(8 * R))
        a.transient(8 * R)                      # magnitude
    a.release(enabled)
    values = a.temp(8 * R)
    a.transient(8 * R)                          # products
    a.release(values, used, *components)
    increment = a.temp(9 * R)
    candidate = a.product(R, 9)
    a.release(increment)
    elapsed, magnitude, moving = a.temp(R), a.temp(R), a.temp(R)
    a.release(magnitude, elapsed, moving, candidate)
    area = a.product(R, 3)
    a.release(a.product(R, 1), area, nodal, previous, updated, velocity_gradient, deformation_valid, flipped)
    a.release(*stencil, kept)
    volume = a.temp(R)
    a.release(reference, volume, ratio)


def _stream_bodies(plan):
    """``(rows, sets)`` of each loop body of the streamed step: the full blocks, then the tail."""
    bodies = [(plan.rows, plan.sets)]
    if plan.tail:
        bodies.append((plan.tail, 1))
    return bodies


def _stream_bytes(nparticle, grid_shape, nplane, rows=None, buffers=2, partitions=_BLOCK, brick_rows=None, drift=1):
    """SBUF bytes per partition of the streamed elastic MPM step (``mpm_stream_step``), as its build counts them.

    The streamed step is the wide step (:func:`_wide_bytes`) with the particles left in HBM: the grid stays in SBUF
    for the whole step, and the particles pass through it a block of ``rows`` particle rows at a time (``rows``
    None: the kernel's default), in a particle-to-grid loop and a grid-to-particle loop, on ``buffers`` sets of
    block tiles. So what must fit is the node tiles, the lattice nodes and ``buffers`` copies of one block's
    working set; the particle count does not enter, except through the last block.

    Replays, in order, every tile ``mpm_stream_step.kernel._build`` acquires and releases, with the first-fit
    placement of :class:`_Placed` and the loop bodies above their floor (:class:`_Floored`), and adds the
    ``nc_transpose`` identity. The result is the kernel's ``sbuf_estimate``, the count its build refuses above one
    partition. ``brick_rows`` and ``drift`` give several bricks (``mpm_wide_step.static``), whose windows and
    offset counters the replay counts too; the builder declares none.

    Raises ValueError as :func:`_stream_plan` does.
    """
    plan = _stream_plan(nparticle, grid_shape, partitions, rows, buffers, brick_rows, drift)
    bricks = plan.bricks
    shift = bricks.partitions < _BLOCK
    M, padded, window = bricks.node_rows, bricks.padded_rows, plan.window
    bricked = plan.window_step > 0
    planes = int(nplane)
    a = _Floored()
    table = a.temp(3 * M)                       # grid_position, loaded first
    dt, gravity = a.temp(1), a.temp(3)
    corners = _stream_corners(a, shift)
    a.release(table)
    # 1. particle to grid, into the node sums
    sums = a.temp(8 * padded)
    loop = [a.temp(8 * window)] + [a.temp(1) for _ in range(plan.sets)] if bricked else []
    for rows_b, sets in _stream_bodies(plan):
        a.begin()
        _stream_to_grid(a, rows_b, bricks.grid_shape, shift, bricked)
        a.end(sets)
    a.release(*loop)
    a.poison(padded)
    grid_mass, grid_momentum, grid_force = a.temp(M), a.temp(3 * M), a.temp(3 * M)
    a.release(sums)
    # 2. the grid, then the node velocities padded and cleaned for the second loop
    grid_velocity = _stream_grid(a, M, planes, shift, grid_mass, grid_momentum, grid_force)
    padded_velocity = a.temp(4 * padded)
    source, bad = a.clean(padded, 4)
    a.release(padded_velocity, bad, grid_velocity)
    # 3. grid to particle
    loop = [a.temp(4 * window)] + [a.temp(1) for _ in range(plan.sets)] if bricked else []
    for rows_b, sets in _stream_bodies(plan):
        a.begin()
        _stream_from_grid(a, rows_b, bricks.grid_shape, shift)
        a.end(sets)
    a.release(*loop)
    a.release(source, *corners, dt, gravity)
    return 4 * a.peak + _IDENTITY_BYTES


def _stream_instructions(nparticle, grid_shape, nplane, rows=None, buffers=2, partitions=_BLOCK, brick_rows=None,
                         drift=1):
    """``(program, step)``: instructions of the matrix-engine exchange ops of the streamed step
    (``mpm_stream_step``), counted as :func:`_wide_instructions` counts them.

    ``step`` is what one step runs: every block exchanges with its window, so with one brick every particle row
    still meets every node row, about ``48 * ceil(n / P) * ceil(N / P)``, as in the wide step. ``program`` is what
    the kernel holds: the loop body once per set of block tiles, once more per block run outside the runtime loop
    and once for the tail, about ``48 * rows * ceil(N / P)`` per copy.
    """
    plan = _stream_plan(nparticle, grid_shape, partitions, rows, buffers, brick_rows, drift)
    shift = plan.partitions < _BLOCK
    clean = 5                                   # one is_finite and four Vector instructions

    def gather(rows, pairs):
        return 1 + 4 * pairs + rows + 2 * shift

    def scatter(terms, pairs, filled):
        return 1 + 2 * terms * pairs + filled + 2 * shift

    def block(rows):
        to_grid = clean + scatter(8, plan.window * rows, plan.window)
        return to_grid + 8 * gather(rows, rows * plan.window)

    outer = 5 * (clean + gather(1, 1)) + int(nplane) * (clean + scatter(1, 1, 1) + gather(1, 1)) + clean
    loops, leftover = divmod(plan.blocks, plan.sets)
    copies = (plan.sets if loops else 0) + leftover
    tail = block(plan.tail) if plan.tail else 0
    return outer + copies * block(plan.rows) + tail, outer + plan.blocks * block(plan.rows) + tail


def _stream_hbm_bytes(nparticle, grid_shape, nplane):
    """HBM bytes of one environment of the streamed step at 128 partitions (est.): the step frame of
    ``mpm_step_state`` (:func:`_frame_units`) in the wide layout, particle and node fields in rows of 128, the plane
    fields in every partition, once as the step reads it and once as it writes it."""
    units = _frame_units(8)
    R, M, _ = _wide_rows(nparticle, grid_shape, _BLOCK)
    return 2 * (_BLOCK * (units["particle"] * R + units["node"] * M + units["plane"] * int(nplane)) + units[""])


def _stream_envs(nparticle, grid_shape, nplane):
    """Most environments whose streamed frames fit the HBM of one NeuronCore (``_HBM_BYTES``, est.)."""
    return _HBM_BYTES // _stream_hbm_bytes(nparticle, grid_shape, nplane)


def _stream_need(nparticle, grid_shape, nplane):
    """Bytes per partition of the smallest streamed working set (blocks of one row on one set of tiles), or
    infinity when the streamed step runs more than ``_STREAM_STEP_LIMIT`` exchange instructions, or its program
    holds more than ``_INSTRUCTION_LIMIT`` even with blocks of one row."""
    program, step = _stream_instructions(nparticle, grid_shape, nplane, 1, 1)
    if step > _STREAM_STEP_LIMIT or program > _INSTRUCTION_LIMIT:
        return math.inf
    return _stream_bytes(nparticle, grid_shape, nplane, 1, 1)


def _stream_choice(nparticle, grid_shape, nplane):
    """``(rows, buffers)`` of the streamed step for a scene, or None when no block fits.

    Two sets of block tiles first, then one; the most particle rows per block of ``_STREAM_TRIES`` (at most every
    row) whose working set fits one partition (:func:`_stream_bytes`) and whose program stays within
    ``_INSTRUCTION_LIMIT`` exchange instructions (:func:`_stream_instructions`). None also when the step itself runs
    more than ``_STREAM_STEP_LIMIT`` exchange instructions.
    """
    R, _, _ = _wide_rows(nparticle, grid_shape, _BLOCK)
    if _stream_instructions(nparticle, grid_shape, nplane, 1, 1)[1] > _STREAM_STEP_LIMIT:
        return None
    for buffers in (2, 1):
        for rows in sorted({min(rows, R) for rows in _STREAM_TRIES}, reverse=True):
            program, _ = _stream_instructions(nparticle, grid_shape, nplane, rows, buffers)
            if program > _INSTRUCTION_LIMIT:
                continue
            if _stream_bytes(nparticle, grid_shape, nplane, rows, buffers) <= _PARTITION_BYTES:
                return rows, buffers
    return None


def _most_stream_nodes(nparticle, nplane):
    """The largest near-cubic grid (:func:`_cubic`) on which the streamed step fits with ``nparticle`` particles,
    or None."""
    index = _largest(lambda index: _stream_need(nparticle, _cubic(index - 1), nplane))
    return _cubic(index - 1) if index else None


def _most_device_nodes(nparticle, nplane):
    """The largest near-cubic grid on which the wide or the streamed step fits with ``nparticle`` particles, or
    None."""
    grids = [grid for grid in (_most_wide_nodes(nparticle, nplane), _most_stream_nodes(nparticle, nplane)) if grid]
    return max(grids, key=math.prod, default=None)


class _Path(NamedTuple):
    """The path of the elastic MPM step on the simulator and trainium (:func:`_path`).

    name        ``"one"`` (today's step, one environment per partition), ``"wide"`` (one environment over the
                partitions of a core, one brick), ``"bricked"`` (the same with several bricks and the step's
                re-bucketing, the particles in SBUF) or ``"stream"`` (the particles in HBM, one brick).
    partitions  partitions per environment: 1 for ``"one"``, 128 for the others.
    stream      ``(rows, buffers)`` of the streamed step, or None.
    bricks      the ``mpm_wide_step.static.Bricks`` of the bricked path (several bricks, ``rebucket`` set), or None.
    """

    name: str
    partitions: int
    stream: tuple | None = None
    bricks: object = None

    def slots(self, nparticle):
        """Particle slots of one environment: ``nparticle``, or the slots of all buckets on the bricked path."""
        return int(nparticle) if self.bricks is None else int(self.bricks.nparticle)


def _brick_plans(points, grid_shape, grid_positions, nplane, partitions=_BLOCK):
    """Brick plans of several bricks for particles at ``points`` on a grid, the step with re-bucketing, the fewest
    exchange instructions per step first.

    For every node-row count per brick that gives a different number of bricks, ``mpm_spatial_step.static.plan_bricks``
    sizes the buckets from the particles' stencils (the most particles any brick is home to, a quarter more, whole
    rows of ``partitions``). Each plan has ``rebucket`` set: the step keeps the bucket order itself. The plans are
    sorted as ``mpm_spatial_step.static.plan_rebucket`` ranks them: the exchange instructions of one step
    (``rebucket_instructions`` with ``nplane`` boundary planes), then the bytes per partition (``rebucket_bytes``),
    then the fewest rows; so the first plan that fits is the one ``plan_rebucket`` picks. Returns a tuple of
    ``mpm_wide_step.static.Bricks`` (empty for a grid of one node row). ``points`` and ``grid_positions`` should be
    in the simulation's dtype, so the stencils are those the step computes.
    """
    from neuron_sim.mpm.core.mpm_spatial_step import host
    from neuron_sim.mpm.core.mpm_spatial_step import static as spatial
    from neuron_sim.mpm.core.mpm_wide_step import static as wide

    shape = tuple(int(size) for size in grid_shape)
    points = np.asarray(points)
    active, node_index = host.stencil(points, np.ones(len(points), bool), np.asarray(grid_positions), shape)
    node_rows = -(-math.prod(shape) // partitions)
    ranked = []
    for rows in sorted({-(-node_rows // count) for count in range(2, node_rows + 1)}):
        sized = spatial.plan_bricks(shape, node_index, active, partitions, rows=rows)
        if sized.count > 1:
            bricks = wide.bricks(shape, sized.nparticle, partitions, sized.rows, sized.drift, rebucket=True)
            need, _, step = _bricked_need(bricks, nplane)
            ranked.append(((step, need, bricks.rows), bricks))
    ranked.sort(key=lambda item: item[0])
    return tuple(bricks for _, bricks in ranked)


def _bricked_need(bricks, nplane):
    """``(bytes, program, step)`` of the wide step with ``bricks`` and re-bucketing (``mpm_wide_step.kernel``'s
    re-bucketing step, the kernel the bricked path declares): ``mpm_spatial_step.static.rebucket_bytes``, a bound on
    the SBUF bytes per partition its build counts (not a replay: the build's ``sbuf_estimate`` is at most this), and
    ``rebucket_instructions``, the exchange instructions its program holds (each brick loop once) and one step runs
    (every brick): the pairing, the move, the transfer to the grid and back."""
    from neuron_sim.mpm.core.mpm_spatial_step import static as spatial

    program, step = spatial.rebucket_instructions(bricks, nplane)
    return spatial.rebucket_bytes(bricks, nplane), program, step


def _bricked_fits(bricks, nplane):
    """Whether the wide step with ``bricks`` and re-bucketing fits (:func:`_bricked_need`): its bytes one partition,
    its program ``_INSTRUCTION_LIMIT`` and its step ``_STREAM_STEP_LIMIT`` exchange instructions."""
    need, program, step = _bricked_need(bricks, nplane)
    return need <= _PARTITION_BYTES and program <= _INSTRUCTION_LIMIT and step <= _STREAM_STEP_LIMIT


def _path(nparticle, grid_shape, nplane, nenv=1, plans=None):
    """The elastic step's :class:`_Path` on the simulator and trainium, or None when no path fits.

    In order, the first that fits:

    1. ``"one"``: today's step fits one partition (:func:`_step_bytes`).
    2. ``"wide"``: the wide step with one brick fits the partitions of a core (:func:`_wide_need`: bytes and
       instructions).
    3. ``"bricked"``: the wide step with several bricks and re-bucketing, when ``plans`` (a callable that returns
       brick plans, :func:`_brick_plans`) gives one that fits (:func:`_bricked_fits`), the first in their order.
       Bricks cut the exchange, and the step with re-bucketing keeps less per particle than the wide step with one
       brick (it works one bucket at a time inside its brick loops), so they are tried whether or not the wide
       step's bytes fit.
    4. ``"stream"``: the streamed step with one brick (:func:`_stream_choice`). The streamed step does not keep the
       bucket order, so it streams with one brick only.

    The bricked and the streamed path also need ``nenv`` environments of the step's fields in the HBM of a core
    (:func:`_stream_hbm_bytes`, est.); a bricked plan that does not fit there gives way to the next. A scene takes
    a later path only when every earlier one does not fit, so a scene that fitted before keeps its path and its
    numbers (the wide path is checked as before, on bytes and instructions only). Without ``plans`` (no particle
    positions) the bricked path is not tried.
    """
    partitions = _path_partitions(nparticle, grid_shape, nplane)
    if partitions == 1:
        return _Path("one", 1)

    def held(path):                 # the environments of the path fit the HBM of a core
        return int(nenv) * _stream_hbm_bytes(path.slots(nparticle), grid_shape, nplane) <= _HBM_BYTES

    if partitions is not None:      # checked as before this path had a successor: bytes and instructions only
        return _Path("wide", partitions)
    if plans is not None:
        for bricks in plans():
            path = _Path("bricked", _BLOCK, None, bricks)
            if _bricked_fits(bricks, nplane) and held(path):
                return path
    choice = _stream_choice(nparticle, grid_shape, nplane)
    if choice is not None and held(_Path("stream", _BLOCK, choice)):
        return _Path("stream", _BLOCK, choice)
    return None


def _device_path(plan, context):
    """The :class:`_Path` of the scene's MPM step.

    On the simulator and trainium the elastic MPM step is an NKI kernel. A scene whose step fits one SBUF
    partition of 212,984 bytes (:func:`_step_bytes`) keeps today's kernel, one environment per partition, 128
    per launch. A larger scene takes the wide step (``mpm_wide_step``) over all 128 partitions of a core, one
    environment per launch, when its bytes per partition (:func:`_wide_bytes`) fit and its exchange instructions
    per step (:func:`_wide_instructions`) stay within ``_INSTRUCTION_LIMIT`` (:func:`_path_partitions` says why
    always 128). Otherwise the same step with several bricks of node rows and re-bucketing (:func:`_brick_plans`,
    planned once from the bodies' particles in the simulation's dtype) when one fits (:func:`_bricked_fits`). A
    scene too large for those takes the streamed step (``mpm_stream_step``): the same exchange over the 128
    partitions with the particles in HBM, when its grid and blocks fit SBUF (:func:`_stream_choice`). Every path
    past the first needs its environments in the HBM of a core (:func:`_stream_hbm_bytes`). Beyond that it raises
    SceneError with the numbers. The other materials (liquid, plastic, sand) run the host MPM advance, whose frame
    keeps one environment per partition, and cpu has no limit: ``"one"``.
    """
    if context.device not in _KERNEL_DEVICES or plan.material is not materials.MpmElastic:
        return _Path("one", 1)
    count, shape, nplane = len(plan.points), tuple(plan.grid.shape), plan.boundary.count
    dtype = np.dtype(getattr(context, "dtype", np.float32))

    found = []

    def plans():                    # planned once, when the bricked path is tried, and kept for the refusal
        if not found:
            found.append(_brick_plans(plan.points.astype(dtype), shape, plan.grid.positions().astype(dtype), nplane))
        return found[0]

    path = _path(count, shape, nplane, context.nenv, plans)
    if path is not None:
        return path
    raise _scene_error(_refusal(count, shape, nplane, plan.grid.nnode, context, plans))


def _device_partitions(plan, context):
    """Partitions per environment of the scene's MPM step: 1 for today's step, 128 for the wide, the bricked and
    the streamed step (:func:`_device_path`)."""
    return _device_path(plan, context).partitions


def _most_stream_particles(grid_shape, nplane, nenv=1):
    """Most particles, in whole rows of 128, whose streamed step fits on a grid of ``grid_shape`` nodes with
    ``nenv`` environments in the HBM of a core (:func:`_stream_choice`, :func:`_stream_hbm_bytes`); 0 if none.

    On the streamed path the particles do not enter SBUF, so they are bounded by the HBM and by the exchange one
    step runs (``_STREAM_STEP_LIMIT``); both grow with the particles, so this searches by doubling and halving.
    """
    def fits(rows):
        count = _BLOCK * rows
        return (_stream_choice(count, grid_shape, nplane) is not None
                and int(nenv) * _stream_hbm_bytes(count, grid_shape, nplane) <= _HBM_BYTES)

    if not fits(1):
        return 0
    low, high = 1, 2
    while fits(high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    return _BLOCK * low


def _refusal(count, shape, nplane, nnode, context, plans=None):
    """The SceneError text for an elastic scene that fits none of the four device paths: the wide step's numbers,
    why its bricks do not fit (with ``plans``, :func:`_brick_plans`), why the streamed step does not fit either,
    then the largest scene that fits and how to shrink this one."""
    from neuron_sim.runtime.device_names import LONG_NAMES

    need = _wide_bytes(count, shape, nplane)
    instructions = _wide_instructions(count, shape, nplane)
    particle_rows, node_rows, _ = _wide_rows(count, shape, _BLOCK)
    most = _most_wide_particles(shape, nplane)
    here = f"at most {most:,} particles fit on this grid" if most else "no particle fits on this grid"
    device = LONG_NAMES.get(context.device, context.device)
    bricked = _bricked_reason(count, shape, nplane, context.nenv, plans)
    reasons = []
    if _stream_choice(count, shape, nplane) is not None:
        hbm = _stream_hbm_bytes(count, shape, nplane)
        envs = _stream_envs(count, shape, nplane)
        reasons.append(f"the step fits SBUF, but {context.nenv:,} environments of {hbm:,} bytes each need more than "
                       f"the {_HBM_BYTES:,} bytes of HBM of one NeuronCore (est.)")
        shrink = (f"At most {envs:,} environments of this scene fit: use fewer environments, or a coarser resolution "
                  "(fewer particles)" if envs else
                  "Not even one environment of this scene fits: use a coarser resolution (fewer particles)")
    else:
        program, step = _stream_instructions(count, shape, nplane, 1, 1)
        grid = _stream_bytes(count, shape, nplane, 1, 1)
        if grid > _PARTITION_BYTES:
            reasons.append(f"the grid stays in SBUF and, with blocks of one particle row, needs {grid:,} bytes in each "
                           "partition")
        if program > _INSTRUCTION_LIMIT:
            reasons.append(f"its program would hold {program:,} exchange instructions, where the limit is "
                           f"{_INSTRUCTION_LIMIT:,}")
        if step > _STREAM_STEP_LIMIT:
            reasons.append(f"each step would run {step:,} exchange instructions (every particle row meets every node "
                           f"row), where the limit is {_STREAM_STEP_LIMIT:,}")
        room = _most_device_nodes(count, nplane)
        most_streamed = _most_stream_particles(shape, nplane, context.nenv)
        fewer = (f"; on this grid at most {most_streamed:,} particles fit, streamed" if most_streamed > most else "")
        if room is not None:
            shrink = (f"At {count:,} particles the grid may have about {math.prod(room):,} nodes at most "
                      f"({' x '.join(map(str, room))} fits){fewer}; use a larger grid_spacing or a tighter domain= "
                      "(fewer nodes), or a coarser resolution (fewer particles)")
        else:
            shrink = (f"The particles leave no room for a grid{fewer}: use a coarser resolution or a smaller body, "
                      "then a grid_spacing and domain= that keep the node count small")
    return (f"mpm: one environment of this scene does not fit device {device!r}, not even spread over all {_BLOCK} "
            f"SBUF partitions of a NeuronCore: {count:,} particles, {nnode:,} grid nodes {shape} and "
            f"{nplane} boundary planes ({particle_rows:,} particle rows and {node_rows:,} grid node rows per "
            f"partition) need {need:,} bytes in each partition of {_PARTITION_BYTES:,} bytes and {instructions:,} "
            f"exchange instructions per step, where the limit is {_INSTRUCTION_LIMIT:,} ({here}).{bricked} Streamed "
            f"from HBM, {'; '.join(reasons)}. {shrink}. Or build on 'cpu', which has no such limit")


def _bricked_reason(count, shape, nplane, nenv, plans):
    """The sentence of :func:`_refusal` on the bricked path: why the closest brick plan does not fit (the first that
    fits SBUF and the exchange limits, :func:`_bricked_fits`, else the one of the fewest bytes), or "" without
    ``plans``. The sizes are those of the step with re-bucketing (:func:`_bricked_need`)."""
    if plans is None:
        return ""
    found = plans()
    if not found:
        return " The grid has a single node row, so it cannot be cut into bricks."
    best = next((bricks for bricks in found if _bricked_fits(bricks, nplane)), None)
    if best is None:
        best = min(found, key=lambda bricks: _bricked_need(bricks, nplane)[0])
    need, program, step = _bricked_need(best, nplane)
    hbm = _stream_hbm_bytes(best.nparticle, shape, nplane)
    reasons = []
    if need > _PARTITION_BYTES:
        reasons.append(f"up to {need:,} bytes in each partition")
    if program > _INSTRUCTION_LIMIT:
        reasons.append(f"{program:,} exchange instructions in its program (limit {_INSTRUCTION_LIMIT:,})")
    if step > _STREAM_STEP_LIMIT:
        reasons.append(f"{step:,} exchange instructions per step (limit {_STREAM_STEP_LIMIT:,})")
    if int(nenv) * hbm > _HBM_BYTES:
        reasons.append(f"{int(nenv):,} environments of {hbm:,} bytes of HBM (est.; {_HBM_BYTES:,} in one NeuronCore)")
    if not reasons:                 # the plan fits; another reason would have refused the scene
        return ""
    return (f" Cut into bricks, the closest plan of the {len(found)} tried ({best.count} bricks of {best.rows:,} node "
            f"rows, buckets of {best.capacity:,} slots, {best.nparticle:,} slots in all) needs "
            f"{', '.join(reasons)}.")


def _warn_memory(plan, context):
    """On the simulator and trainium, warn when the MPM frame of one environment of the force-free link passes
    one SBUF partition.

    The link runs its own coupling kernels, so the frame is an estimate there, not a proven bound.
    """
    if context.device not in _KERNEL_DEVICES:
        return
    estimate, _ = _frame_bytes(plan)
    if estimate > _PARTITION_BYTES:
        warnings.warn(f"mpm: about {estimate:,} bytes of MPM state per environment ({len(plan.points)} particles, "
                      f"{plan.grid.nnode} grid nodes) exceed the {_PARTITION_BYTES:,} bytes one environment has "
                      "on the simulator and trainium; the build may fail. Use a coarser resolution, a larger "
                      "grid_spacing or a smaller domain=", stacklevel=3)


def _views(plan, topic):
    return {body.name: SliceView(KIND, topic, "particle_position", "particle_velocity",
                                 np.arange(plan.offsets[index], plan.offsets[index + 1]), write="solver")
            for index, body in enumerate(plan.bodies)}


# --------------------------------------------------------------------------------------------- frame

def _check_layout(layout, plan, nparticle=None):
    """Raise SceneError unless the model declares the capacities of the bodies: ``nparticle`` slots (default one
    per particle; the slots of all buckets on the bricked path), their grid, neighbors and planes."""
    dims = layout.dimensions
    slots = len(plan.points) if nparticle is None else int(nparticle)
    expected = (slots, tuple(plan.grid.shape), plan.neighbors, plan.boundary.count)
    declared = (dims.nparticle, tuple(dims.grid_shape), dims.nneighbor, dims.nplane)
    if declared != expected or layout.materials is not None:
        raise _scene_error(f"the model declares mpm_nparticle, mpm_grid_shape, mpm_nneighbor, mpm_nplane = {declared}"
                           f"{' with fibers' if layout.materials is not None else ''}, but the MPM bodies need "
                           f"{expected}; declare the numerics build_mpm returns for these bodies")


def _particle_names(layout):
    """The frame fields whose first axis after the environment is the particle."""
    return tuple(name for name, axes in layout.axes.items() if tuple(axes[1:2]) == ("particle",))


def _frame(plan, layout, bricks=None):
    """Every field of the MPM frame with its layout shape and dtype.

    With ``bricks`` (the bricked path) the frame has ``bricks.nparticle`` slots: the bodies' particles, then spare
    slots that copy particle 0 with no mass, invalid; ``particle_id`` numbers them ``0 .. nparticle - 1`` in that
    order. Every environment is then put in bucket order (``mpm_spatial_step.host.plan``, from scratch: each
    bucket takes the particles its brick is home to, then spare slots), and ``particle_id`` moves with them.
    """
    shapes_, dtypes = layout.shapes, layout.dtypes
    frame = {name: np.zeros(shape, dtypes[name]) for name, shape in shapes_.items()}
    nenv = shapes_["particle_position"][0]
    dtype = dtypes["particle_position"]
    count = len(plan.points)
    particles = set(_particle_names(layout)) if bricks is not None else set()

    def fill(name, value):
        value = np.asarray(value, dtype=dtypes[name])
        if name in particles:               # the bodies' particles, then spare copies of particle 0
            body = np.broadcast_to(value, (count, *shapes_[name][2:]))
            spare = np.broadcast_to(body[:1], (shapes_[name][1] - count, *shapes_[name][2:]))
            value = np.concatenate([body, spare])
        frame[name][...] = np.broadcast_to(value, shapes_[name])

    fill("particle_position", plan.points)
    fill("particle_velocity", plan.velocity)
    fill("deformation_gradient", np.eye(3))
    fill("volume_ratio", 1)
    fill("plastic_ratio", 1)
    fill("particle_mass", plan.mass)
    fill("reference_volume", plan.volume)
    for name in ("lame_lambda", "shear_modulus", "bulk_modulus", "viscosity"):
        fill(name, plan.moduli[name])
    fill("particle_valid", True)
    fill("grid_position", plan.grid.positions().astype(dtype))
    boundary = plan.boundary
    fill("point", boundary.point)
    fill("normal", boundary.normal)
    fill("distance", boundary.distance)
    fill("friction", boundary.friction)
    fill("enabled", True)
    fill("env_id", np.arange(nenv))
    if bricks is None:
        fill("particle_id", np.arange(count))
        return frame
    frame["particle_id"][...] = np.arange(bricks.nparticle)
    frame["particle_valid"][:, count:] = False
    frame["particle_mass"][:, count:] = 0
    return _bucket_order(frame, bricks, particles)


def _bucket_order(frame, bricks, names):
    """``frame`` with every environment's particle fields ``names`` in bucket order (``mpm_spatial_step.host``).

    Every environment starts alike, so the order is planned once, from environment 0, and applied to all.
    Raises SceneError when a brick is home to more particles than a bucket holds (the bricks do not serve these
    particles: plan them from the same particles, :func:`_brick_plans`).
    """
    from neuron_sim.mpm.core.mpm_spatial_step import host

    active, node_index = host.stencil(frame["particle_position"][0], frame["particle_valid"][0],
                                      frame["grid_position"][0], bricks.grid_shape)
    try:
        order = host.plan(bricks, node_index, active)
    except ValueError as error:
        raise _scene_error(f"the bricked MPM step cannot hold these particles in its buckets: {error}") from None
    for name in names:
        frame[name] = np.ascontiguousarray(frame[name][:, order])
    return frame


def _stress(plan, dtype, nenv):
    """The ``stress=`` and ``added=`` keywords of the material class ({} for MpmElastic)."""
    material = plan.material
    if material is materials.MpmElastic:
        return {}
    if material is materials.MpmLiquid:
        return {"stress": material.stress}
    counts = np.diff(plan.offsets)
    constants = [body.material.stress_constants() for body in plan.bodies]
    if material is materials.MpmPlastic:
        values = {}
        for name in ("yield_stress", "hardening_modulus"):
            column = [entry[name] for entry in constants]
            if len(set(column)) == 1:
                values[name] = dtype.type(column[0])
            else:
                values[name] = np.broadcast_to(np.repeat(np.asarray(column, dtype), counts),
                                               (nenv, int(counts.sum()))).copy()
        return {"stress": Use(material.stress, **values)}
    tables = {name: np.asarray([entry[name] for entry in constants], dtype) for name in ("shear_modulus", "friction")}
    material_id = np.broadcast_to(np.repeat(np.arange(len(plan.bodies), dtype=np.int32), counts),
                                  (nenv, int(counts.sum()))).copy()
    return {"stress": Use(material.stress, **tables), "added": {"material_id": material_id}}


def _brick_key(bricks):
    """What :func:`_standalone` compares of a brick plan: None for one brick without re-bucketing (the wide and the
    streamed path), else ``(count, rows, drift, rebucket)``, which set the windows, the lead, the padding and the
    kernel."""
    if bricks.count == 1 and not bricks.rebucket:
        return None
    return bricks.count, bricks.rows, bricks.drift, bool(bricks.rebucket)


def _brick_text(key):
    if key is None:
        return "one brick"
    count, rows, drift, rebucket = key
    return (f"{count} brick{'s' if count != 1 else ''} of {rows} node rows, drift {drift}, "
            f"{'re-bucketed' if rebucket else 'not re-bucketed'}")


def _standalone(plan, sim, partitions=1, stream=None, bricks=None):
    """``ns.mpm.Options`` for ``sim``: the complete frame, plus the stress model of a non-elastic material.

    ``partitions``, ``stream`` and ``bricks`` are the path :func:`build` chose (:func:`_device_path`); the model
    must declare them (``bricks``: its slots, ``mpm_brick_rows``, ``mpm_brick_drift`` and ``mpm_rebucket``; no
    brick settings that cut the grid without ``bricks``).
    """
    from neuron_sim.mpm import solver as mpm
    from neuron_sim.mpm.core.mpm_stream_step import static as streaming
    from neuron_sim.mpm.core.mpm_wide_step import static as wide

    settings = f"mpm_nparticle, {_BRICK_ROWS}, {wide.DRIFT}, {_REBUCKET}"
    try:
        layout = mpm.layout(sim)
    except ValueError as error:     # brick settings the particle capacity cannot hold (wide.bricks)
        raise _scene_error(f"the model's MPM settings ({settings}) do not make a frame: {error}; declare the "
                           "numerics build_mpm returns for these bodies on the same device") from None
    _check_layout(layout, plan, None if bricks is None else bricks.nparticle)
    declared = wide.partitions(sim._model)
    if declared != partitions:
        raise _scene_error(f"the model declares {_PARTITIONS} = {declared}, but the MPM bodies need {partitions} "
                           "partitions per environment on this device; declare the numerics build_mpm returns for "
                           "these bodies on the same device")
    chosen = None
    if streaming.streamed(sim._model):
        declared_stream = streaming.of(sim._model)
        chosen = declared_stream.rows, declared_stream.buffers
    if chosen != (None if stream is None else tuple(stream)):
        need = "no streaming" if stream is None else f"blocks of {stream[0]} rows on {stream[1]} sets of tiles"
        have = "no streaming" if chosen is None else f"blocks of {chosen[0]} rows on {chosen[1]} sets of tiles"
        raise _scene_error(f"the model declares {have} ({_STREAM_ROWS}, {_STREAM_BUFFERS}), but the MPM bodies need "
                           f"{need} on this device; declare the numerics build_mpm returns for these bodies on the "
                           "same device")
    try:
        have = _brick_key(wide.of(sim._model)) if partitions > 1 else None
    except ValueError as error:
        raise _scene_error(f"the model's MPM settings ({settings}) do not make a brick plan: {error}; declare the "
                           "numerics build_mpm returns for these bodies on the same device") from None
    need = None if bricks is None else _brick_key(bricks)
    if have != need:
        raise _scene_error(f"the model declares {_brick_text(have)} ({_BRICK_ROWS}, {wide.DRIFT}, {_REBUCKET}), but "
                           f"the MPM bodies need {_brick_text(need)} on this device; declare the numerics build_mpm "
                           "returns for these bodies on the same device")
    frame = _frame(plan, layout, bricks)
    dtype = np.dtype(layout.dtypes["particle_position"])
    return mpm.Options(state=frame, **_stress(plan, dtype, layout.shapes["particle_position"][0]))


def _rotation(quat):
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _linked(plan, context, sim):
    """``ns.coupling.Options`` with the mpm-rigid link for ``sim``: frame, exchange fields and anchors."""
    from neuron_sim.coupling import solver as coupling
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports
    from neuron_sim.mpm import solver as mpm
    from neuron_sim.runtime.layout import field_shapes

    layout = mpm.layout(sim)
    _check_layout(layout, plan)
    model = sim._model
    rigid = context.rigid
    if int(model.nbody) != len(rigid.bodies):
        raise _scene_error(f"the model has {int(model.nbody)} bodies, the build context {len(rigid.bodies)}; build "
                           "the link from the context of the same model")
    nenv = layout.shapes["particle_position"][0]
    dtype = np.dtype(layout.dtypes["particle_position"])
    kinds = {"real": dtype, "int": np.dtype(np.int32), "bool": np.dtype(np.bool_)}
    values = {spec.name: np.zeros((nenv, *field_shapes(spec, model)[0]), kinds[spec.kind])
              for spec in mpm_rigid_ports.build(model).state}
    values.update(_frame(plan, layout))
    slots, grid = plan.boundary, plan.grid

    def fill(name, value):
        values[name][...] = np.broadcast_to(np.asarray(value, dtype=values[name].dtype), values[name].shape)

    bodies = rigid.bodies
    turn = [_rotation(body.xquat) for body in bodies]
    principal = [_rotation(body.iquat) for body in bodies]
    fill("dt", model.opt.timestep)
    fill("grid_origin", grid.origin)
    fill("grid_spacing", np.full(3, grid.spacing))
    fill("contact_version", 1)
    fill("boundary_id", np.arange(slots.count))
    fill("boundary_body_id", slots.body)
    fill("boundary_node", slots.node)
    fill("rigid_id", np.arange(len(bodies)))
    fill("fixed", [body.static or body.mocap for body in bodies])
    fill("body_mass", [body.mass for body in bodies])
    fill("inertia", [axes @ np.diag(body.inertia) @ axes.T for body, axes in zip(bodies, principal, strict=True)])
    fill("rigid_xquat", [body.xquat for body in bodies])
    fill("rigid_xpos", [body.xpos + rotation @ body.ipos for body, rotation in zip(bodies, turn, strict=True)])
    anchor = np.broadcast_to(slots.local_anchor.astype(dtype), (nenv, slots.count, 3)).copy()
    link = coupling.Link("mpm", "rigid", values=values, axes=dict(layout.axes), local_anchor=anchor)
    return coupling.Options(link)


# --------------------------------------------------------------------------------------------- builder

def numerics(bodies, context):
    """The MJCF numerics the MPM bodies need: ``mpm_nparticle``, ``mpm_grid_shape``, ``mpm_nneighbor`` (8,
    the trilinear PIC step), ``mpm_nplane`` (six walls plus the ground planes that cross the domain) and
    ``mpm_mass_floor`` (the node mass floor of the grid update, :func:`_mass_floor`), and on the simulator and
    trainium ``mpm_partitions`` (128) for an elastic scene whose step does not fit one SBUF partition, which then
    runs the wide step; with ``mpm_brick_rows``, ``mpm_rebucket`` = 1 and the slots of whole
    buckets as ``mpm_nparticle`` for one whose wide step fits only in several bricks; with ``mpm_stream_rows`` and
    ``mpm_stream_buffers`` for a scene too large for SBUF, which then runs the streamed step (see the module
    docstring and :func:`_path_numerics`).

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The MPM bodies of the scene.
    context : BuildContext
        The probe compile of the scene: its device and its ground planes (which set ``mpm_nplane``).

    Returns
    -------
    dict
        Numeric name -> values, as ``Scene.build`` declares them in the model.

    Raises
    ------
    SceneError
        Any refusal of :func:`build`.
    """
    bodies = _checked_bodies(bodies)
    _refuse_couple(bodies)
    plan = _plan(bodies, context)
    declared = _numerics(plan)
    declared[_MASS_FLOOR] = (_mass_floor(plan, context.timestep),)
    declared.update(_path_numerics(_device_path(plan, context)))
    return declared


def _mass_floor(plan, timestep):
    """The node mass floor (kg) of the plan's grid update: ``mpm_grid_update.static.floor`` of its particles, the
    scene's timestep and the grid spacing (see the module docstring, "The grid")."""
    from neuron_sim.mpm.core.mpm_grid_update import static as grid_update

    return float(grid_update.floor(plan.volume, plan.moduli["lame_lambda"], plan.moduli["shear_modulus"],
                                   plan.moduli["bulk_modulus"], timestep, plan.grid.spacing))


def _path_numerics(path):
    """The numerics of a :class:`_Path` beyond the bodies' capacities: ``mpm_partitions`` past today's step, the
    block settings of the streamed step, and on the bricked path the brick rows, ``mpm_rebucket`` = 1 and the
    slots of all buckets as ``mpm_nparticle``."""
    declared = {}
    if path.partitions > 1:
        declared[_PARTITIONS] = (float(path.partitions),)
    if path.stream is not None:
        declared[_STREAM_ROWS] = (float(path.stream[0]),)
        declared[_STREAM_BUFFERS] = (float(path.stream[1]),)
    if path.bricks is not None:
        declared["mpm_nparticle"] = (float(path.bricks.nparticle),)
        declared[_BRICK_ROWS] = (float(path.bricks.rows),)
        declared[_REBUCKET] = (1.0,)
    return declared


def build(bodies, context):
    """The Options and views of the MPM bodies.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The MPM bodies of the scene.
    context : BuildContext
        The compiled scene (its model declares :func:`numerics`).

    Returns
    -------
    Built
        ``options``: one ``DeferredOptions("mpm", ...)`` that makes ``ns.mpm.Options`` with the complete frame
        from ``ns.mpm.layout(sim)`` when the Sim attaches (and ``stress=`` / ``added=`` for liquid, plastic
        and sand); ``views``: a ``SliceView`` per body over ``particle_position`` and ``particle_velocity`` of
        the ``"mpm"`` solver, readable and writable.

    Warns
    -----
    UserWarning
        Rigid geoms other than fixed planes reach into the domain (the step does not feel them); a ground
        plane lies below the domain; the grid spacing is below the particle spacing.

    Raises
    ------
    SceneError
        ``couple=`` (see the module docstring), pins or attachments, mixed material classes, a material on
        a device it does not run on, particles outside the domain or below a ground plane, a grid that is
        too large, or, on the simulator and trainium, an MpmElastic scene whose MPM step fits neither one SBUF
        partition of 212,984 bytes nor, spread over the 128 partitions of a core, the bytes per partition and
        the exchange instructions of the wide step with one brick or several, nor those of the streamed step and
        the HBM of a core (the message gives the sizes, the largest scene that fits and how to shrink it).
    """
    bodies = _checked_bodies(bodies)
    _refuse_couple(bodies)
    plan = _plan(bodies, context)
    path = _device_path(plan, context)
    _warn_unfelt(context, plan.grid)
    spacing = min(float(body.geometry.spacing) for body in bodies)
    if plan.grid.spacing < spacing:
        warnings.warn(f"mpm: the grid spacing {plan.grid.spacing:g} m is below the particle spacing {spacing:g} m; "
                      "cells without particles let the bodies tear. Use a grid_spacing of about twice the "
                      "resolution", stacklevel=2)

    def make(sim):
        return _standalone(plan, sim, path.partitions, path.stream, path.bricks)

    return Built(options=(DeferredOptions("mpm", make),), views=_views(plan, "mpm"), coupled=False)


def link_numerics(bodies, context, couple="all", *, contact_band=CONTACT_BAND):
    """The MJCF numerics of the force-free mpm-rigid link for the bodies: ``mpm_nneighbor`` 27 (quadratic
    PIC) and ``mpm_nplane`` = the number of contact slots (:func:`contact_slots`).

    The link moves the particles without gravity and without any stress model (see the module docstring);
    ``Scene.add_deformable`` refuses ``couple=`` for that reason. Bodies' own ``couple`` values are ignored:
    ``couple`` here selects the rigid bodies for every MPM body; ``contact_band`` is the band of
    :func:`contact_slots` (give :func:`build_linked` the same value).

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The MPM bodies of the scene.
    context : BuildContext
        The compiled scene (the probe compile).
    couple : 'all', True, None or sequence of str, optional
        The rigid bodies the particles meet besides fixed geometry: every body (``'all'`` or True, the
        default), none (``None``) or those of the named entities or bodies.
    contact_band : float, optional
        Width of the contact band, in grid spacings (default :data:`CONTACT_BAND`).

    Returns
    -------
    dict
        Numeric name -> values, to declare in the model.

    Raises
    ------
    SceneError
        A non-Euler integrator, actuator activation state, a model without degrees of freedom, a material
        other than MpmElastic, a mesh, height-field or SDF geom to meet, and every refusal of :func:`build`
        but ``couple=`` and the size refusal on the simulator and trainium (:func:`build_linked` warns there
        instead: the link runs its own kernels).
    """
    return _numerics(_plan(bodies, context, couple=couple, linked=True, contact_band=contact_band))


def build_linked(bodies, context, couple="all", *, contact_band=CONTACT_BAND):
    """The force-free mpm-rigid link for the bodies, for a Sim whose model declares :func:`link_numerics`.

    ``couple`` and ``contact_band`` must be the values given to :func:`link_numerics`.

    Parameters
    ----------
    bodies : sequence of DeformableBody
        The MPM bodies of the scene.
    context : BuildContext
        The compiled scene (its model declares :func:`link_numerics`).
    couple : 'all', True, None or sequence of str, optional
        The rigid bodies the particles meet besides fixed geometry: every body (``'all'`` or True, the
        default), none (``None``) or those of the named entities or bodies.
    contact_band : float, optional
        Width of the contact band, in grid spacings (default :data:`CONTACT_BAND`).

    Returns
    -------
    Built
        ``options``: one ``DeferredOptions("coupling", ..., links=(Link("mpm", "rigid"),))`` that makes
        ``ns.coupling.Options(Link("mpm", "rigid", values=..., axes=..., local_anchor=...))`` when the Sim
        attaches: the complete MPM frame, the exchange fields (versions, grid geometry, every model body as a
        rigid slot, fixed bodies and mocap bodies held) and one contact slot per :func:`contact_slots` row;
        ``views``: a writable ``SliceView`` per body on the ``"coupling"`` solver; ``coupled`` True.

    Raises
    ------
    SceneError
        As :func:`link_numerics`.
    """
    plan = _plan(bodies, context, couple=couple, linked=True, contact_band=contact_band)
    if not plan.boundary.count:
        warnings.warn("mpm: no grid node lies near a rigid surface; the link has no contact slot", stacklevel=2)
    _warn_memory(plan, context)

    def make(sim):
        return _linked(plan, context, sim)

    from neuron_sim.coupling import solver as coupling

    options = DeferredOptions("coupling", make, links=(coupling.Link("mpm", "rigid"),))
    return Built(options=(options,), views=_views(plan, "coupling"), coupled=True)
