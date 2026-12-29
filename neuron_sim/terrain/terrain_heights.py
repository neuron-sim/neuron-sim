"""Height grids for terrain tiles: nine kinds of sub-terrain and a difficulty scale.

Every function here returns a new ``float64`` array of shape ``(rows, cols)`` holding heights in metres.
Row ``i`` runs along +Y and column ``j`` along +X; neighbouring samples are ``horizontal_scale`` metres
apart. Inside a function the first sample sits at ``x = 0, y = 0``, so sample ``[i, j]`` is at
``x = j * horizontal_scale`` and ``y = i * horizontal_scale``, and the centre of the grid is at
``((cols - 1) * horizontal_scale / 2, (rows - 1) * horizontal_scale / 2)``. Lengths are in metres too.

Randomness comes only from the ``rng`` argument, a ``numpy.random.Generator``. ``None`` means
``numpy.random.default_rng(0)``, so a call without a generator always gives the same heights.

Use :func:`heights` to make a tile by kind name, optionally with a difficulty in ``[0, 1]`` that
:func:`difficulty_params` turns into parameters; the kind functions can also be called directly::

    from neuron_sim.terrain import terrain_heights

    tile = terrain_heights.heights("stairs", 81, 81, 0.1, difficulty=0.5)
    same = terrain_heights.stairs(81, 81, 0.1, step_width=0.31, step_height=0.14)
"""

import inspect
import math
import numbers

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="terrain_heights",
    summary="Seeded height grids for nine kinds of sub-terrain, with a difficulty scale from 0 to 1.",
    host=("KINDS", "flat", "random_uniform", "slope", "pyramid_slope", "stairs", "pyramid_stairs",
          "stepping_stones", "discrete_obstacles", "wave", "difficulty_params", "heights"),
    status="reference",
    pattern="host",
)

_EDGE = 1e-9
"""Samples this close (in units of one step) below a step edge count as on the upper step."""

_DIRECTIONS = ("x", "-x", "y", "-y")

KINDS = ("flat", "random_uniform", "slope", "pyramid_slope", "stairs", "pyramid_stairs",
         "stepping_stones", "discrete_obstacles", "wave")
"""The sub-terrain kinds, in the order :func:`neuron_sim.terrain.grid` uses by default."""


# ---------------------------------------------------------------------------------------------- checks

def _fail(message):
    from neuron_sim.errors import InvalidArgumentError

    return InvalidArgumentError(message)


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise _fail(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise _fail(f"{name} must be at least {minimum}, got {value}")
    return int(value)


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


def _check(rows, cols, horizontal_scale, rng):
    """Validate the arguments every kind takes; return ``(rows, cols, h, generator)``."""
    rows = _integer(rows, "rows", 2)
    cols = _integer(cols, "cols", 2)
    scale = _number(horizontal_scale, "horizontal_scale", "positive")
    if rng is None:
        generator = np.random.default_rng(0)
    elif isinstance(rng, np.random.Generator):
        generator = rng
    else:
        raise _fail(f"rng must be a numpy.random.Generator or None, got {type(rng).__name__}")
    return rows, cols, scale, generator


def _direction(direction):
    if direction not in _DIRECTIONS:
        raise _fail(f"direction must be one of {', '.join(map(repr, _DIRECTIONS))}, got {direction!r}")
    return direction


def _coordinates(rows, cols, scale):
    """``(x, y)``: two ``(rows, cols)`` arrays of sample coordinates, 0 at the first sample."""
    return np.meshgrid(np.arange(cols) * scale, np.arange(rows) * scale)


def _along(direction, x, y, rows, cols, scale):
    """Distance along ``direction`` from the border where that direction starts."""
    if direction == "x":
        return x
    if direction == "-x":
        return (cols - 1) * scale - x
    if direction == "y":
        return y
    return (rows - 1) * scale - y


def _border_distance(x, y, rows, cols, scale, platform):
    """Distance to the nearest border, capped where the centre square of side ``platform`` begins."""
    width, depth = (cols - 1) * scale, (rows - 1) * scale
    distance = np.minimum(np.minimum(x, width - x), np.minimum(y, depth - y))
    cap = max(min(width, depth) / 2 - platform / 2, 0.0)
    return np.minimum(distance, cap)


def _centre_mask(x, y, rows, cols, scale, platform):
    """True on the samples of the centre square of side ``platform`` (empty when it is 0)."""
    centre_x, centre_y = (cols - 1) * scale / 2, (rows - 1) * scale / 2
    if platform <= 0:
        return np.zeros(x.shape, dtype=bool)
    half = platform / 2 + _EDGE * scale
    return (np.abs(x - centre_x) <= half) & (np.abs(y - centre_y) <= half)


def _interpolate(coarse, rows, cols):
    """Bilinear resampling of a coarse ``(ny, nx)`` grid spanning the same extent onto ``(rows, cols)``."""
    ny, nx = coarse.shape
    u = np.arange(cols) * ((nx - 1) / (cols - 1))
    v = np.arange(rows) * ((ny - 1) / (rows - 1))
    j0 = np.clip(np.floor(u).astype(np.int64), 0, nx - 2)
    i0 = np.clip(np.floor(v).astype(np.int64), 0, ny - 2)
    fu = np.clip(u - j0, 0.0, 1.0)[None, :]
    fv = np.clip(v - i0, 0.0, 1.0)[:, None]
    low = coarse[i0][:, j0] * (1 - fu) + coarse[i0][:, j0 + 1] * fu
    high = coarse[i0 + 1][:, j0] * (1 - fu) + coarse[i0 + 1][:, j0 + 1] * fu
    return low * (1 - fv) + high * fv


# ----------------------------------------------------------------------------------------------- kinds

def flat(rows, cols, horizontal_scale, *, height=0.0, rng=None):
    """A level tile.

    Parameters
    ----------
    rows, cols : int
        Number of samples along Y and X, each at least 2.
    horizontal_scale : float
        Spacing of the samples in metres, positive.
    height : float, optional
        Height of every sample in metres.
    rng : numpy.random.Generator, optional
        Accepted for a uniform signature; not used.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.
    """
    rows, cols, _, _ = _check(rows, cols, horizontal_scale, rng)
    return np.full((rows, cols), _number(height, "height"), dtype=np.float64)


def random_uniform(rows, cols, horizontal_scale, *, min_height=-0.05, max_height=0.05, step=0.005,
                   downsample=0.2, rng=None):
    """Rough ground: random heights on a coarse grid, smoothly interpolated.

    Heights are drawn uniformly on a coarse grid whose spacing is about ``downsample`` metres (at least
    2 by 2 points over the tile). With ``step > 0`` the drawn values are multiples of ``step`` inside
    ``[min_height, max_height]``. The coarse grid is then resampled bilinearly onto the full grid, so
    every height stays inside ``[min_height, max_height]``.

    Parameters
    ----------
    rows, cols, horizontal_scale
        As in :func:`flat`.
    min_height, max_height : float, optional
        Range of the heights in metres; ``min_height <= max_height``.
    step : float, optional
        Height quantum of the coarse values in metres; 0 draws continuous values. When no multiple of
        ``step`` lies inside the range the values are drawn without rounding.
    downsample : float, optional
        Spacing of the coarse grid in metres, positive; values below ``horizontal_scale / 4`` are raised
        to it.
    rng : numpy.random.Generator, optional
        Source of the random values; ``None`` means ``numpy.random.default_rng(0)``.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.
    """
    rows, cols, scale, generator = _check(rows, cols, horizontal_scale, rng)
    low, high = _number(min_height, "min_height"), _number(max_height, "max_height")
    if low > high:
        raise _fail(f"min_height must not exceed max_height, got {low:g} > {high:g}")
    quantum = _number(step, "step", "nonnegative")
    spacing = _number(downsample, "downsample", "positive")
    # A coarse grid more than 4 times finer than the output grid adds nothing after the bilinear
    # resampling, and a tiny spacing would allocate without bound, so the spacing is raised to h / 4.
    spacing = max(spacing, scale / 4)
    nx = max(2, int(round((cols - 1) * scale / spacing)) + 1)
    ny = max(2, int(round((rows - 1) * scale / spacing)) + 1)
    first = math.ceil(low / quantum - _EDGE) if quantum > 0 else 0
    last = math.floor(high / quantum + _EDGE) if quantum > 0 else -1
    if quantum > 0 and first <= last:
        coarse = quantum * generator.integers(first, last + 1, size=(ny, nx)).astype(np.float64)
        coarse = np.clip(coarse, low, high)
    else:
        coarse = generator.uniform(low, high, size=(ny, nx))
    return _interpolate(coarse, rows, cols)


def slope(rows, cols, horizontal_scale, *, grade=0.2, direction="x", rng=None):
    """A plane that rises by ``grade`` metres per metre.

    ``direction="x"`` gives ``h = grade * x`` (0 on the first column), ``"y"`` gives ``h = grade * y``;
    ``"-x"`` and ``"-y"`` are the mirror images (0 on the last column or row). A negative grade goes down.

    Parameters
    ----------
    rows, cols, horizontal_scale
        As in :func:`flat`.
    grade : float, optional
        Rise over run.
    direction : {"x", "-x", "y", "-y"}, optional
        Axis and sense of the rise.
    rng : numpy.random.Generator, optional
        Accepted for a uniform signature; not used.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.
    """
    rows, cols, scale, _ = _check(rows, cols, horizontal_scale, rng)
    rise = _number(grade, "grade")
    x, y = _coordinates(rows, cols, scale)
    return rise * _along(_direction(direction), x, y, rows, cols, scale)


def pyramid_slope(rows, cols, horizontal_scale, *, grade=0.2, platform=1.0, inverted=False, rng=None):
    """A four-sided pyramid with a flat top, or a pit when inverted.

    The height grows with the distance ``d`` to the nearest border, ``h = grade * d``, up to the edge of
    a centre square of side ``platform`` metres, which is flat at the top height.

    Parameters
    ----------
    rows, cols, horizontal_scale
        As in :func:`flat`.
    grade : float, optional
        Rise over run of the sides.
    platform : float, optional
        Side of the flat centre square in metres, not negative.
    inverted : bool, optional
        Negate the heights (a pit with a flat bottom).
    rng : numpy.random.Generator, optional
        Accepted for a uniform signature; not used.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.
    """
    rows, cols, scale, _ = _check(rows, cols, horizontal_scale, rng)
    rise = _number(grade, "grade")
    top = _number(platform, "platform", "nonnegative")
    x, y = _coordinates(rows, cols, scale)
    result = rise * _border_distance(x, y, rows, cols, scale, top)
    return -result if inverted else result


def stairs(rows, cols, horizontal_scale, *, step_width=0.3, step_height=0.1, direction="x", rng=None):
    """A straight staircase.

    ``h = step_height * floor(x / step_width)`` for ``direction="x"`` (``y`` for ``"y"``; ``"-x"`` and
    ``"-y"`` mirror it). A negative ``step_height`` goes down.

    Parameters
    ----------
    rows, cols, horizontal_scale
        As in :func:`flat`.
    step_width : float, optional
        Depth of one step in metres, positive.
    step_height : float, optional
        Rise of one step in metres.
    direction : {"x", "-x", "y", "-y"}, optional
        Axis and sense of the climb.
    rng : numpy.random.Generator, optional
        Accepted for a uniform signature; not used.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.
    """
    rows, cols, scale, _ = _check(rows, cols, horizontal_scale, rng)
    width = _number(step_width, "step_width", "positive")
    rise = _number(step_height, "step_height")
    x, y = _coordinates(rows, cols, scale)
    distance = _along(_direction(direction), x, y, rows, cols, scale)
    return rise * np.floor(distance / width + _EDGE)


def pyramid_stairs(rows, cols, horizontal_scale, *, step_width=0.3, step_height=0.1, platform=1.0,
                   inverted=False, rng=None):
    """Concentric square steps up to a flat centre square, or down into a pit when inverted.

    Ring ``k = floor(min(d, d_platform) / step_width)`` has height ``step_height * k``, where ``d`` is the
    distance to the nearest border and ``d_platform`` that distance at the edge of the centre square of
    side ``platform``.

    Parameters
    ----------
    rows, cols, horizontal_scale
        As in :func:`flat`.
    step_width : float, optional
        Depth of one ring in metres, positive.
    step_height : float, optional
        Rise of one ring in metres.
    platform : float, optional
        Side of the flat centre square in metres, not negative.
    inverted : bool, optional
        Negate the heights.
    rng : numpy.random.Generator, optional
        Accepted for a uniform signature; not used.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.
    """
    rows, cols, scale, _ = _check(rows, cols, horizontal_scale, rng)
    width = _number(step_width, "step_width", "positive")
    rise = _number(step_height, "step_height")
    top = _number(platform, "platform", "nonnegative")
    x, y = _coordinates(rows, cols, scale)
    result = rise * np.floor(_border_distance(x, y, rows, cols, scale, top) / width + _EDGE)
    return -result if inverted else result


def stepping_stones(rows, cols, horizontal_scale, *, stone_size=1.0, gap=0.2, height_noise=0.0,
                    pit_depth=1.0, platform=1.0, rng=None):
    """Square stones separated by pits.

    The tile starts at ``-pit_depth`` everywhere. Rows of square stones of side ``stone_size`` are laid
    along X, ``stone_size + gap`` apart in both directions; each row of stones is shifted along X by a
    random offset in ``[0, stone_size + gap)``. Each stone's top is at a random height in
    ``[-height_noise, height_noise]`` (0 when ``height_noise`` is 0). A centre square of side
    ``platform`` is set to height 0. The work grows with the number of samples, also when every sample is a
    stone.

    Parameters
    ----------
    rows, cols, horizontal_scale
        As in :func:`flat`.
    stone_size : float, optional
        Side of one stone in metres, positive.
    gap : float, optional
        Width of the pits between stones in metres, not negative. A ``stone_size + gap`` below
        ``horizontal_scale`` is scaled up to it, keeping the ratio of ``stone_size`` to ``gap``, so a stone
        and its gap always span at least one sample (on a coarse grid the hard levels of
        :func:`difficulty_params` reach this).
    height_noise : float, optional
        Largest change of a stone's height in metres, not negative.
    pit_depth : float, optional
        Depth of the pits below 0 in metres, not negative.
    platform : float, optional
        Side of the centre square at height 0 in metres, not negative.
    rng : numpy.random.Generator, optional
        Source of the offsets and stone heights; ``None`` means ``numpy.random.default_rng(0)``.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.
    """
    rows, cols, scale, generator = _check(rows, cols, horizontal_scale, rng)
    size = _number(stone_size, "stone_size", "positive")
    space = _number(gap, "gap", "nonnegative")
    noise = _number(height_noise, "height_noise", "nonnegative")
    depth = _number(pit_depth, "pit_depth", "nonnegative")
    top = _number(platform, "platform", "nonnegative")
    width, length = (cols - 1) * scale, (rows - 1) * scale
    pitch = size + space
    if pitch < scale:
        # A stone and its gap narrower than one sample cannot be drawn on the grid: scale both up to one sample,
        # keeping their ratio. Inputs with a pitch of at least one sample are not touched.
        factor = scale / pitch
        size *= factor
        space *= factor
        pitch = scale
    # One pass per row of stones. A stone covers the samples in [start, start + size) less the edge tolerance,
    # along X and along Y; on the sorted sample coordinates those are index ranges (searchsorted, side "left" at
    # both ends), so a row costs a few sorted searches and one assignment instead of a full-grid mask per stone.
    xs, ys = np.arange(cols) * scale, np.arange(rows) * scale
    columns = np.arange(cols)
    edge = _EDGE * scale
    result = np.full((rows, cols), -depth, dtype=np.float64)
    row_start = 0.0
    while row_start <= length:
        first_row = int(np.searchsorted(ys, row_start - edge, side="left"))
        end_row = int(np.searchsorted(ys, row_start + size - edge, side="left"))
        starts = _stone_starts(float(generator.uniform(0.0, pitch)) - pitch, pitch, width)
        # The same draws in the same order as one draw per stone: the row's offset, then its stone heights, also
        # for a row of stones that covers no sample.
        stone_heights = generator.uniform(-noise, noise, len(starts)) if noise > 0 else np.zeros(len(starts))
        if end_row > first_row:
            left = np.searchsorted(xs, starts - edge, side="left")
            right = np.searchsorted(xs, starts + size - edge, side="left")
            # The last stone that starts at or before a sample; it covers the sample when the sample is before
            # its end. Starts and ends rise with the stone, so no earlier stone covers a sample this one does not,
            # and where stones overlap the later one wins, as when each stone was written in turn.
            stone = np.searchsorted(left, columns, side="right") - 1
            covered = (stone >= 0) & (columns < right[np.maximum(stone, 0)])
            result[first_row:end_row, covered] = stone_heights[stone[covered]]
        row_start += pitch
    x, y = _coordinates(rows, cols, scale)
    result[_centre_mask(x, y, rows, cols, scale, top)] = 0.0
    return result


def _stone_starts(first, pitch, width):
    """``first``, ``first + pitch``, ... while ``<= width``, each the previous plus ``pitch`` in float64.

    ``np.add.accumulate`` adds in order, so the values are those of ``start += pitch`` in a loop.
    """
    count = max(int((width - first) / pitch), 0) + 2
    while True:
        steps = np.full(count, pitch, dtype=np.float64)
        steps[0] = first
        starts = np.add.accumulate(steps)
        if starts[-1] > width:
            return starts[:int(np.searchsorted(starts, width, side="right"))]
        count *= 2


def discrete_obstacles(rows, cols, horizontal_scale, *, count=20, min_size=0.4, max_size=2.0,
                       max_height=0.1, platform=1.0, rng=None):
    """Random rectangular blocks and holes on level ground.

    ``count`` axis-aligned rectangles with side lengths uniform in ``[min_size, max_size]`` and centres
    uniform over the tile. Each is raised or sunk by a height whose size is uniform in
    ``[max_height / 2, max_height]`` (never close to 0) and whose sign is random. Later rectangles
    overwrite earlier ones. A centre square of side ``platform`` is set to height 0.

    Parameters
    ----------
    rows, cols, horizontal_scale
        As in :func:`flat`.
    count : int, optional
        Number of rectangles, not negative.
    min_size, max_size : float, optional
        Range of the side lengths in metres, ``0 < min_size <= max_size``.
    max_height : float, optional
        Largest height or depth of a rectangle in metres, not negative.
    platform : float, optional
        Side of the centre square at height 0 in metres, not negative.
    rng : numpy.random.Generator, optional
        Source of the rectangles; ``None`` means ``numpy.random.default_rng(0)``.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.
    """
    rows, cols, scale, generator = _check(rows, cols, horizontal_scale, rng)
    number = _integer(count, "count", 0)
    smallest = _number(min_size, "min_size", "positive")
    largest = _number(max_size, "max_size", "positive")
    if smallest > largest:
        raise _fail(f"min_size must not exceed max_size, got {smallest:g} > {largest:g}")
    tallest = _number(max_height, "max_height", "nonnegative")
    top = _number(platform, "platform", "nonnegative")
    x, y = _coordinates(rows, cols, scale)
    width, length = (cols - 1) * scale, (rows - 1) * scale
    result = np.zeros((rows, cols), dtype=np.float64)
    for _ in range(number):
        side_x, side_y = generator.uniform(smallest, largest, size=2)
        centre_x, centre_y = generator.uniform(0.0, width), generator.uniform(0.0, length)
        size = generator.uniform(tallest / 2, tallest)
        sign = 1.0 if generator.integers(0, 2) else -1.0
        block = (np.abs(x - centre_x) <= side_x / 2) & (np.abs(y - centre_y) <= side_y / 2)
        result[block] = sign * size
    result[_centre_mask(x, y, rows, cols, scale, top)] = 0.0
    return result


def wave(rows, cols, horizontal_scale, *, amplitude=0.1, wavelength=2.0, rng=None):
    """Rolling ground: ``h = amplitude / 2 * (sin(2 pi x / wavelength) + cos(2 pi y / wavelength))``.

    Parameters
    ----------
    rows, cols, horizontal_scale
        As in :func:`flat`.
    amplitude : float, optional
        Peak height in metres; every height lies within ``[-|amplitude|, |amplitude|]``.
    wavelength : float, optional
        Length of one period in metres, positive.
    rng : numpy.random.Generator, optional
        Accepted for a uniform signature; not used.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.
    """
    rows, cols, scale, _ = _check(rows, cols, horizontal_scale, rng)
    peak = _number(amplitude, "amplitude")
    period = _number(wavelength, "wavelength", "positive")
    x, y = _coordinates(rows, cols, scale)
    return peak / 2 * (np.sin(2 * np.pi * x / period) + np.cos(2 * np.pi * y / period))


# ------------------------------------------------------------------------------------------ difficulty

def _kind(kind):
    if not isinstance(kind, str) or kind not in KINDS:
        from neuron_sim.errors import UnknownNameError, unknown

        raise UnknownNameError(unknown("terrain kind", kind, KINDS))
    return kind


def difficulty_params(kind, difficulty):
    """Parameters of a kind at a difficulty between 0 (easiest) and 1 (hardest).

    ========================== ==========================================================
    kind                       parameters at difficulty ``d``
    ========================== ==========================================================
    flat                       none
    random_uniform             ``max_height = 0.02 + 0.08 d``, ``min_height = -max_height``
    slope, pyramid_slope       ``grade = 0.4 d``
    stairs, pyramid_stairs     ``step_height = 0.05 + 0.18 d``, ``step_width = 0.31``
    stepping_stones            ``stone_size = 1.5 - 1.0 d``, ``gap = 0.05 + 0.35 d``
    discrete_obstacles         ``max_height = 0.05 + 0.2 d``
    wave                       ``amplitude = 0.05 + 0.25 d``
    ========================== ==========================================================

    Parameters
    ----------
    kind : str
        One of :data:`KINDS`.
    difficulty : float
        In ``[0, 1]``.

    Returns
    -------
    dict
        Keyword arguments for the kind's function.

    Raises
    ------
    UnknownNameError
        ``kind`` is not one of :data:`KINDS`.
    InvalidArgumentError
        ``difficulty`` is outside ``[0, 1]``.
    """
    kind = _kind(kind)
    d = _number(difficulty, "difficulty")
    if not 0.0 <= d <= 1.0:
        raise _fail(f"difficulty must be between 0 and 1, got {d:g}")
    if kind == "flat":
        return {}
    if kind == "random_uniform":
        top = 0.02 + 0.08 * d
        return {"min_height": -top, "max_height": top}
    if kind in ("slope", "pyramid_slope"):
        return {"grade": 0.4 * d}
    if kind in ("stairs", "pyramid_stairs"):
        return {"step_width": 0.31, "step_height": 0.05 + 0.18 * d}
    if kind == "stepping_stones":
        return {"stone_size": 1.5 - 1.0 * d, "gap": 0.05 + 0.35 * d}
    if kind == "discrete_obstacles":
        return {"max_height": 0.05 + 0.2 * d}
    return {"amplitude": 0.05 + 0.25 * d}


def heights(kind, rows, cols, horizontal_scale, *, difficulty=None, rng=None, **params):
    """Heights of one tile of a kind, by name.

    The parameters are those of :func:`difficulty_params` at ``difficulty`` (none when it is ``None``),
    updated with ``params``; explicit ``params`` win.

    Parameters
    ----------
    kind : str
        One of :data:`KINDS`.
    rows, cols, horizontal_scale
        As in :func:`flat`.
    difficulty : float, optional
        In ``[0, 1]``.
    rng : numpy.random.Generator, optional
        Source of randomness; ``None`` means ``numpy.random.default_rng(0)``.
    **params
        Keyword arguments of the kind's function.

    Returns
    -------
    numpy.ndarray
        ``float64`` heights, shape ``(rows, cols)``.

    Raises
    ------
    UnknownNameError
        ``kind`` is not one of :data:`KINDS`.
    InvalidArgumentError
        A parameter is not one the kind takes, or a value is out of range.
    """
    function = _FUNCTIONS[_kind(kind)]
    merged = {**(difficulty_params(kind, difficulty) if difficulty is not None else {}), **params}
    accepted = [name for name, parameter in inspect.signature(function).parameters.items()
                if parameter.kind is inspect.Parameter.KEYWORD_ONLY and name != "rng"]
    wrong = sorted(name for name in merged if name not in accepted)
    if wrong:
        takes = ", ".join(accepted) if accepted else "no parameters"
        raise _fail(f"terrain kind {kind!r} takes no parameter {', '.join(map(repr, wrong))}; it takes: {takes}")
    return function(rows, cols, horizontal_scale, rng=rng, **merged)


_FUNCTIONS = {
    "flat": flat,
    "random_uniform": random_uniform,
    "slope": slope,
    "pyramid_slope": pyramid_slope,
    "stairs": stairs,
    "pyramid_stairs": pyramid_stairs,
    "stepping_stones": stepping_stones,
    "discrete_obstacles": discrete_obstacles,
    "wave": wave,
}
