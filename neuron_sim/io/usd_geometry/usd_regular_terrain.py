"""Explicit, loss-checked conversion of local USDA triangle grids to height fields."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.io.usd_geometry.usda_mesh import UsdaMesh
from neuron_sim.contact.core.mesh import HField
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_regular_terrain",
    summary="Convert regular USDA triangle grids to height fields with loss checks.",
    reference=(),
    kernel=(),
    static=(),
    host=("RegularTerrain", "TerrainImport", "import_regular_terrain"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True, eq=False)
class RegularTerrain:
    hfield: HField
    geom_pos: np.ndarray
    spacing: np.ndarray
    vertex_indices: np.ndarray


@dataclass(frozen=True, eq=False)
class TerrainImport:
    mesh: UsdaMesh
    terrain: RegularTerrain | None
    diagnostic: str | None


def _axis(values, name):
    if len(values) < 2:
        raise ValueError(f'{name}: need at least two grid lines')
    half = (values[-1] - values[0]) / 2
    center = values[0] + half
    step = 2 * half / (len(values) - 1)
    expected = np.arange(len(values), dtype=values.dtype) * step - half + center
    eps = np.finfo(values.dtype).eps
    tolerance = min(4 * eps * np.abs(values).max(), step * np.sqrt(eps))
    if not np.isfinite(step) or step <= 0 or not np.all(np.abs(expected - values) <= tolerance):
        raise ValueError(f'{name}: irregular or unrepresentable spacing')
    return half, center, step


def _check_faces(triangles, grid_ids, rows, cols):
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if np.any(triangles < 0) or np.any(triangles >= len(grid_ids)):
        raise ValueError('triangle index out of range')
    if len(triangles) != 2 * (rows - 1) * (cols - 1):
        raise ValueError('missing or extra triangles')
    first, middle, last = np.sort(grid_ids[triangles], axis=1).T
    if np.any(first % cols == cols - 1) or np.any(last != first + cols + 1):
        raise ValueError('incompatible diagonal or nonlocal triangle')
    if not np.all((middle == first + 1) | (middle == first + cols)):
        raise ValueError('degenerate or nonlocal triangle')
    keys = 2 * first + (middle == first + 1)
    if len(np.unique(keys)) != len(keys):
        raise ValueError('duplicate triangle and missing cell coverage')


def _recover(mesh, up_axis, base_depth):
    points = mesh.points
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 point triples')
    if not np.isfinite(points).all():
        raise ValueError('nonfinite point')
    if up_axis == 'Z':
        horizontal, forward, heights = points.T
    elif up_axis == 'Y':
        horizontal, heights, backward = points.T
        forward = -backward
    else:
        raise ValueError('up_axis must be Y or Z')

    xs, col = np.unique(horizontal, return_inverse=True)
    ys, row = np.unique(forward, return_inverse=True)
    rows, cols = len(ys), len(xs)
    half_x, center_x, step_x = _axis(xs, 'X')
    half_y, center_y, step_y = _axis(ys, 'Y')
    grid_ids = row * cols + col
    order = np.argsort(grid_ids)
    if np.any(np.diff(grid_ids[order]) == 0):
        raise ValueError('duplicate grid point')
    if rows * cols != len(points):
        raise ValueError('missing grid point')
    _check_faces(mesh.triangles, grid_ids, rows, cols)

    indices = order.reshape(rows, cols)
    base = heights.min()
    scale = heights.max() - base
    size = np.array([half_x, half_y, scale or 1, base_depth], dtype=points.dtype)
    if not np.isfinite(size).all() or size[3] <= 0:
        raise ValueError('height range and positive base depth must be representable')
    ordered = heights[indices]
    data = (ordered - base) / size[2]
    error = np.abs((data * size[2] + base) - ordered)
    if np.any(error > 16 * np.finfo(points.dtype).eps * (np.abs(ordered) + 1)):
        raise ValueError('height precision lost in normalization')
    position = np.array([center_x, center_y, base], dtype=points.dtype)
    spacing = np.array([step_x, step_y], dtype=points.dtype)
    for array in (data, size, position, spacing, indices):
        array.setflags(write=False)
    return RegularTerrain(HField(data, size), position, spacing, indices)


def import_regular_terrain(mesh: UsdaMesh, *, up_axis: str = 'Z', base_depth: float = 1.0) -> TerrainImport:
    """Keep the original mesh and return either a local terrain or a diagnostic.

    Z-up is identity; Y-up rotates (x,y,z) to (x,-z,y). Columns increase
    along target X, rows along target Y. Spacing is (dx,dy); vertex_indices
    maps [row,col] back to the source mesh. Face order and winding do not
    affect connectivity. geom_pos is the XY center at the minimum height.
    base_depth is the positive thickness below it, not a height offset.
    """
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            terrain = _recover(mesh, up_axis, base_depth)
    except (ValueError, FloatingPointError, OverflowError) as error:
        return TerrainImport(mesh, None, f'{mesh.path}: {error}')
    return TerrainImport(mesh, terrain, None)
