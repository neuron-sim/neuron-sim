"""Terrains: a height grid with its spacing, its tile layout and the centre of every tile.

A :class:`Terrain` holds a grid of heights in metres. Row ``i`` runs along +Y and column ``j`` along +X,
``horizontal_scale`` metres apart, and the grid is centred on its placement point: sample ``[i, j]``
sits at ``x = -size_x / 2 + j * horizontal_scale`` and ``y = -size_y / 2 + i * horizontal_scale``.

Make one from a kind name with :func:`generate`, from an array with :func:`from_heights`, or as a
tiled grid of kinds and difficulty levels with :func:`grid`::

    from neuron_sim.terrain import terrain_grid

    terrain = terrain_grid.grid(("slope", "stairs"), levels=3, seed=1)
    terrain.shape                     # (241, 161)
    terrain.origins[2, 1]             # centre of the hardest stairs tile: x, y and the height there
    terrain.height_at(0.0, 0.0)       # bilinear height at the centre of the grid
"""

import dataclasses
import math
import numbers

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.terrain import terrain_heights

OPERATOR = Operator(
    name="terrain_grid",
    summary="Terrain grids with their spacing, tile layout and tile centres, by kind or as a tiled grid.",
    host=("Terrain", "from_heights", "generate", "grid"),
    status="reference",
    pattern="host",
)


def _fail(message, shape=False):
    from neuron_sim.errors import InvalidArgumentError, ShapeError

    return (ShapeError if shape else InvalidArgumentError)(message)


def _number(value, name, sign="any"):
    """A finite real number; ``sign`` is ``"any"``, ``"positive"`` or ``"nonnegative"``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise _fail(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise _fail(f"{name} must be finite, got {number}")
    if sign == "positive" and number <= 0:
        raise _fail(f"{name} must be positive, got {number:g}")
    if sign == "nonnegative" and number < 0:
        raise _fail(f"{name} must not be negative, got {number:g}")
    return number


def _pair(value, name):
    """Two positive finite lengths ``(x, y)``."""
    try:
        items = tuple(value)
    except TypeError:
        raise _fail(f"{name} must be two lengths (x, y), got {value!r}") from None
    if len(items) != 2:
        raise _fail(f"{name} must be two lengths (x, y), got {len(items)} values")
    return _number(items[0], f"{name}[0]", "positive"), _number(items[1], f"{name}[1]", "positive")


def _seed(seed):
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise _fail(f"seed must be a non-negative integer or None, got {seed!r}")
    return int(seed)


def _samples(length, scale, name):
    """Number of sample intervals that cover ``length`` metres, at least 1."""
    count = int(round(length / scale))
    if count < 1:
        raise _fail(f"{name} ({length:g} m) is shorter than half a sample spacing ({scale:g} m)")
    return count


def _bilinear(heights, scale, x, y):
    """Bilinear height at terrain-centred ``(x, y)``, clamped to the grid; broadcasts ``x`` and ``y``."""
    rows, cols = heights.shape
    u = np.clip((x + (cols - 1) * scale / 2) / scale, 0.0, cols - 1)
    v = np.clip((y + (rows - 1) * scale / 2) / scale, 0.0, rows - 1)
    j0 = np.minimum(np.floor(u).astype(np.int64), cols - 2)
    i0 = np.minimum(np.floor(v).astype(np.int64), rows - 2)
    fu, fv = u - j0, v - i0
    low = heights[i0, j0] * (1 - fu) + heights[i0, j0 + 1] * fu
    high = heights[i0 + 1, j0] * (1 - fu) + heights[i0 + 1, j0 + 1] * fu
    return low * (1 - fv) + high * fv


def _layout(value, name, convert):
    """A non-empty tuple of equal-length non-empty tuples, each item passed through ``convert``."""
    try:
        if isinstance(value, str) or any(isinstance(row, str) for row in value):
            raise TypeError
        rows = tuple(tuple(row) for row in value)
    except TypeError:
        raise _fail(f"{name} must be a tuple of tuples, got {value!r}", shape=True) from None
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise _fail(f"{name} must be a non-empty tuple of equal-length non-empty tuples", shape=True)
    return tuple(tuple(convert(item) for item in row) for row in rows)


def _kind_name(item):
    if not isinstance(item, str):
        raise _fail(f"a tile kind must be a string, got {type(item).__name__}")
    return item


def _difficulty(item):
    return _number(item, "a tile difficulty")


@dataclasses.dataclass(frozen=True, eq=False)
class Terrain:
    """A height grid in metres with its sample spacing, tile layout and tile centres.

    Parameters
    ----------
    heights : array_like
        Heights in metres, shape ``(rows, cols)`` with ``rows, cols >= 2``, finite. Row ``i`` runs along
        +Y and column ``j`` along +X. Stored as a read-only ``float64`` copy.
    horizontal_scale : float
        Spacing of the samples in metres, positive.
    kinds : tuple of tuple of str
        Kind of every tile, shape ``(tile_rows, tile_cols)``; ``(("custom",),)`` for an array.
    difficulties : tuple of tuple of float
        Difficulty of every tile, same layout as ``kinds``.
    origins : array_like
        Centre of every tile, shape ``(tile_rows, tile_cols, 3)``: ``x`` and ``y`` in terrain-centred
        coordinates and ``z`` the terrain height there. Stored as a read-only ``float64`` copy.

    Notes
    -----
    The grid is centred on its placement point: sample ``[i, j]`` sits at
    ``x = -size_x / 2 + j * horizontal_scale`` and ``y = -size_y / 2 + i * horizontal_scale`` with
    ``size_x = (cols - 1) * horizontal_scale`` and ``size_y = (rows - 1) * horizontal_scale``.
    Heights are relative to the placement height. A robot that should start on tile ``(r, c)`` of a
    terrain placed at ``pos`` goes to ``pos + terrain.origins[r, c]`` plus a clearance.

    Raises
    ------
    ShapeError
        ``heights`` is not 2-D with at least 2 rows and 2 columns, or the tile layouts disagree.
    InvalidArgumentError
        A value is not finite, or ``horizontal_scale`` is not positive.
    """

    heights: np.ndarray
    horizontal_scale: float
    kinds: tuple
    difficulties: tuple
    origins: np.ndarray

    def __post_init__(self):
        try:
            values = np.array(self.heights, dtype=np.float64)
        except (TypeError, ValueError):
            raise _fail("heights must be a 2-D array of numbers") from None
        if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
            raise _fail(f"heights must be 2-D with at least 2 rows and 2 columns, got shape {values.shape}",
                        shape=True)
        if not np.all(np.isfinite(values)):
            raise _fail("heights must be finite")
        values.setflags(write=False)
        scale = _number(self.horizontal_scale, "horizontal_scale", "positive")
        kinds = _layout(self.kinds, "kinds", _kind_name)
        difficulties = _layout(self.difficulties, "difficulties", _difficulty)
        layout = (len(kinds), len(kinds[0]))
        if (len(difficulties), len(difficulties[0])) != layout:
            raise _fail(f"difficulties has layout {(len(difficulties), len(difficulties[0]))}, kinds has {layout}",
                        shape=True)
        try:
            origins = np.array(self.origins, dtype=np.float64)
        except (TypeError, ValueError):
            raise _fail("origins must be an array of numbers") from None
        if origins.shape != (*layout, 3):
            raise _fail(f"origins must have shape {(*layout, 3)}, got {origins.shape}", shape=True)
        if not np.all(np.isfinite(origins)):
            raise _fail("origins must be finite")
        origins.setflags(write=False)
        for field, value in (("heights", values), ("horizontal_scale", scale), ("kinds", kinds),
                             ("difficulties", difficulties), ("origins", origins)):
            object.__setattr__(self, field, value)

    def __repr__(self):
        tiles = (len(self.kinds), len(self.kinds[0]))
        return f"Terrain(shape={self.shape}, horizontal_scale={self.horizontal_scale:g}, tiles={tiles})"

    @property
    def shape(self):
        """``(rows, cols)``: the number of samples along Y and X."""
        return self.heights.shape

    @property
    def size(self):
        """``(size_x, size_y)``: the extent of the grid in metres, ``((cols - 1) * h, (rows - 1) * h)``."""
        rows, cols = self.heights.shape
        return (cols - 1) * self.horizontal_scale, (rows - 1) * self.horizontal_scale

    @property
    def xs(self):
        """X coordinates of the columns in metres, terrain-centred, shape ``(cols,)``."""
        cols = self.heights.shape[1]
        return -(cols - 1) * self.horizontal_scale / 2 + np.arange(cols) * self.horizontal_scale

    @property
    def ys(self):
        """Y coordinates of the rows in metres, terrain-centred, shape ``(rows,)``."""
        rows = self.heights.shape[0]
        return -(rows - 1) * self.horizontal_scale / 2 + np.arange(rows) * self.horizontal_scale

    def height_at(self, x, y):
        """Terrain height at terrain-centred ``(x, y)`` by bilinear interpolation.

        Points outside the grid take the height of the nearest border point.

        Parameters
        ----------
        x, y : float or array_like
            Coordinates in metres relative to the placement point; broadcast against each other.

        Returns
        -------
        numpy.float64 or numpy.ndarray
            Heights in metres relative to the placement height, of the broadcast shape.

        Raises
        ------
        InvalidArgumentError
            A coordinate is not finite or the two cannot be broadcast.
        """
        try:
            px, py = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        except (TypeError, ValueError):
            raise _fail("x and y must be numbers or arrays of numbers that broadcast together") from None
        if not (np.all(np.isfinite(px)) and np.all(np.isfinite(py))):
            raise _fail("x and y must be finite")
        return _bilinear(self.heights, self.horizontal_scale, px, py)[()]

    def to_mjcf(self, *, name="terrain", pos=(0, 0, 0), base=1.0, friction=None, rgba=None):
        """A complete MJCF model with this terrain as a height-field geom: :func:`neuron_sim.terrain.to_mjcf`.

        Parameters
        ----------
        name : str, optional
            Name of both the height-field asset and the geom; default ``"terrain"``.
        pos : sequence of 3 floats, optional
            Placement point of the terrain's centre; heights are relative to ``pos[2]``.
        base : float, optional
            Thickness of the solid below the lowest point in metres, positive; default 1.
        friction : float or sequence of 3 floats, optional
            Sliding friction (torsional and rolling keep their defaults), or all three.
        rgba : sequence of 4 floats, optional
            Colour, each value in ``[0, 1]``.

        Returns
        -------
        str
            MJCF text with one height-field asset and one geom on the world body.

        Raises
        ------
        InvalidArgumentError
            An argument is not valid.
        """
        from neuron_sim.terrain import terrain_hfield

        return terrain_hfield.to_mjcf(self, name=name, pos=pos, base=base, friction=friction, rgba=rgba)


def _single(values, scale, kind, difficulty):
    """A one-tile terrain whose origin is the centre of the grid."""
    terrain = Terrain(values, scale, ((kind,),), ((difficulty,),), np.zeros((1, 1, 3)))
    return dataclasses.replace(terrain, origins=[[[0.0, 0.0, float(terrain.height_at(0.0, 0.0))]]])


def from_heights(heights, horizontal_scale):
    """A one-tile terrain from a height array.

    Parameters
    ----------
    heights : array_like
        Heights in metres, shape ``(rows, cols)``, row ``i`` along +Y and column ``j`` along +X.
    horizontal_scale : float
        Spacing of the samples in metres, positive.

    Returns
    -------
    Terrain
        One tile of kind ``"custom"`` with difficulty 0; its origin is the centre of the grid.

    Raises
    ------
    ShapeError
        ``heights`` is not 2-D with at least 2 rows and 2 columns.
    InvalidArgumentError
        A height is not finite or ``horizontal_scale`` is not positive.
    """
    return _single(heights, horizontal_scale, "custom", 0.0)


def generate(kind="flat", *, size=(8.0, 8.0), horizontal_scale=0.1, difficulty=None, seed=0, **params):
    """A one-tile terrain of a kind.

    The grid has ``round(size_y / h) + 1`` rows and ``round(size_x / h) + 1`` columns, ``h`` being
    ``horizontal_scale``, so its extent is ``size`` rounded to whole samples.

    Parameters
    ----------
    kind : str, optional
        One of :data:`neuron_sim.terrain.KINDS`.
    size : sequence of 2 floats, optional
        Extent ``(size_x, size_y)`` in metres.
    horizontal_scale : float, optional
        Spacing of the samples in metres.
    difficulty : float, optional
        In ``[0, 1]``; sets the kind's parameters through :func:`neuron_sim.terrain.difficulty_params`.
    seed : int or None, optional
        Seed of the random generator; ``None`` takes fresh entropy from the operating system.
    **params
        Keyword arguments of the kind's function; they override the difficulty's.

    Returns
    -------
    Terrain
        One tile; its difficulty is ``difficulty`` (0.0 when not given) and its origin the grid centre.

    Raises
    ------
    UnknownNameError
        ``kind`` is not a terrain kind.
    InvalidArgumentError
        An argument is out of range or a parameter is not one the kind takes.
    """
    size_x, size_y = _pair(size, "size")
    scale = _number(horizontal_scale, "horizontal_scale", "positive")
    rows = _samples(size_y, scale, "size[1]") + 1
    cols = _samples(size_x, scale, "size[0]") + 1
    rng = np.random.default_rng(_seed(seed))
    values = terrain_heights.heights(kind, rows, cols, scale, difficulty=difficulty, rng=rng, **params)
    level = 0.0 if difficulty is None else _number(difficulty, "difficulty")
    return _single(values, scale, kind, level)


def grid(kinds=terrain_heights.KINDS, *, levels=5, tile_size=(8.0, 8.0), horizontal_scale=0.1, border=0.0,
         difficulty_range=(0.0, 1.0), seed=0):
    """A tiled terrain: one column of tiles per kind, one row of tiles per difficulty level.

    Tile ``(r, c)`` is of kind ``kinds[c]`` at difficulty ``lo + (hi - lo) * r / (levels - 1)``; the first row is
    at ``lo`` and the last at ``hi`` exactly (``lo`` when ``levels`` is 1), so difficulty grows along +Y. Each tile has ``round(tile_y / h)`` by
    ``round(tile_x / h)`` samples and its own random generator, spawned from
    ``numpy.random.SeedSequence(seed)`` in row-major tile order; changing one tile's kind does not
    change the others. A flat border of ``round(border / h)`` samples at height 0 surrounds the tiles,
    and one last row and column, copies of their neighbours, close the grid.

    Parameters
    ----------
    kinds : str or sequence of str, optional
        Kinds of the tile columns, each one of :data:`neuron_sim.terrain.KINDS`; every kind by default.
    levels : int, optional
        Number of difficulty levels (tile rows), at least 1.
    tile_size : sequence of 2 floats, optional
        Extent ``(tile_x, tile_y)`` of one tile in metres.
    horizontal_scale : float, optional
        Spacing of the samples in metres.
    border : float, optional
        Width of the flat border in metres, not negative.
    difficulty_range : sequence of 2 floats, optional
        ``(lo, hi)``: difficulties of the first and last level, each in ``[0, 1]``.
    seed : int or None, optional
        Seed of the tile generators; ``None`` takes fresh entropy from the operating system.

    Returns
    -------
    Terrain
        ``kinds`` and ``difficulties`` have layout ``(levels, len(kinds))``; ``origins[r, c]`` is the
        centre of tile ``(r, c)`` in terrain-centred coordinates with the height there.

    Raises
    ------
    UnknownNameError
        A kind is not a terrain kind.
    InvalidArgumentError
        An argument is out of range.
    """
    names = (kinds,) if isinstance(kinds, str) else tuple(kinds)
    if not names:
        raise _fail("kinds must name at least one terrain kind")
    for name in names:
        if not isinstance(name, str) or name not in terrain_heights.KINDS:
            from neuron_sim.errors import UnknownNameError, unknown

            raise UnknownNameError(unknown("terrain kind", name, terrain_heights.KINDS))
    if isinstance(levels, bool) or not isinstance(levels, numbers.Integral) or levels < 1:
        raise _fail(f"levels must be an integer of at least 1, got {levels!r}")
    levels = int(levels)
    tile_x, tile_y = _pair(tile_size, "tile_size")
    scale = _number(horizontal_scale, "horizontal_scale", "positive")
    edge = int(round(_number(border, "border", "nonnegative") / scale))
    try:
        bounds = tuple(difficulty_range)
    except TypeError:
        bounds = ()
    if len(bounds) != 2:
        raise _fail(f"difficulty_range must be two numbers (lo, hi), got {difficulty_range!r}")
    low, high = (_number(item, "difficulty_range") for item in bounds)
    if not (0.0 <= low <= 1.0 and 0.0 <= high <= 1.0):
        raise _fail(f"difficulty_range values must be between 0 and 1, got {(low, high)}")
    tile_rows, tile_cols = _samples(tile_y, scale, "tile_size[1]"), _samples(tile_x, scale, "tile_size[0]")
    if tile_rows < 2 or tile_cols < 2:
        raise _fail(f"a tile must span at least two samples each way, got {tile_rows} by {tile_cols}; "
                    "use a smaller horizontal_scale or larger tiles")
    children = np.random.SeedSequence(_seed(seed)).spawn(levels * len(names))
    rows = 2 * edge + levels * tile_rows + 1
    cols = 2 * edge + len(names) * tile_cols + 1
    values = np.zeros((rows, cols), dtype=np.float64)
    difficulties = []
    for r in range(levels):
        # The first and last rows take the given ends exactly: low + (high - low) * r / (levels - 1) can round to
        # just outside [0, 1] at r = levels - 1 (1.0000000000000002 for 0.2..1 over 4 levels).
        if r == 0:
            difficulty = low
        elif r == levels - 1:
            difficulty = high
        else:
            difficulty = low + (high - low) * r / (levels - 1)
        difficulties.append(tuple(difficulty for _ in names))
        for c, name in enumerate(names):
            rng = np.random.default_rng(children[r * len(names) + c])
            tile = terrain_heights.heights(name, tile_rows, tile_cols, scale, difficulty=difficulty, rng=rng)
            top, left = edge + r * tile_rows, edge + c * tile_cols
            values[top:top + tile_rows, left:left + tile_cols] = tile
    values[-1, :] = values[-2, :]
    values[:, -1] = values[:, -2]
    origins = np.zeros((levels, len(names), 3), dtype=np.float64)
    for r in range(levels):
        for c in range(len(names)):
            i = edge + r * tile_rows + (tile_rows - 1) / 2
            j = edge + c * tile_cols + (tile_cols - 1) / 2
            origins[r, c, 0] = -(cols - 1) * scale / 2 + j * scale
            origins[r, c, 1] = -(rows - 1) * scale / 2 + i * scale
    origins[..., 2] = _bilinear(values, scale, origins[..., 0], origins[..., 1])
    return Terrain(values, scale, tuple(tuple(names) for _ in range(levels)), tuple(difficulties), origins)
