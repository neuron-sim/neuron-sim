"""Uniform solid mass properties from local USD triangle data."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_mesh_mass",
    summary="Integrate volume, moments, mass and inertia of one closed triangle shell.",
    reference=(),
    kernel=(),
    static=(),
    host=("MeshMassProperties", "mesh_mass_properties"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True, eq=False)
class MeshMassProperties:
    volume: np.floating
    first_moment: np.ndarray
    second_moment: np.ndarray
    mass: np.floating
    center_of_mass: np.ndarray
    inertia: np.ndarray


def _check_shell(triangles):
    links = {}
    edges = {}
    for face, vertices in enumerate(triangles.tolist()):
        if len(set(vertices)) != 3:
            raise ValueError(f'degenerate triangle {face}: repeated index')
        first, second, third = vertices
        for start, end, opposite in ((first, second, third), (second, third, first), (third, first, second)):
            edge = min(start, end), max(start, end)
            edges.setdefault(edge, []).append(start)
            links.setdefault(start, {})[end] = opposite

    for edge, starts in edges.items():
        if len(starts) != 2:
            problem = 'open' if len(starts) == 1 else 'non-manifold'
            raise ValueError(f'{problem} edge {edge}: {len(starts)} incident triangles')
        if starts[0] == starts[1]:
            raise ValueError(f'inconsistent winding at edge {edge}')

    for vertex, ring in links.items():
        neighbor = next(iter(ring))
        visited = set()
        while neighbor not in visited:
            visited.add(neighbor)
            neighbor = ring[neighbor]
        if len(visited) != len(ring):
            raise ValueError(f'non-manifold vertex {vertex}: disconnected triangle fans')

    pending = [next(iter(links))]
    while pending:
        vertex = pending.pop()
        pending.extend(links.pop(vertex, ()))
    if links:
        raise ValueError('disconnected shells: expected a single closed surface')


def mesh_mass_properties(points, triangles, density=1.0) -> MeshMassProperties:
    """Integrate one closed, non-self-intersecting shell; accept either global winding.

    Pass UsdaMesh.points and UsdaMesh.triangles. First and second moments are
    integrals of x and x xᵀ over positive volume in the input frame. Only mass
    and the full inertia tensor about the center of mass include density.
    Self-intersections are not tested. Float32/64 points retain their precision.
    """
    points, triangles = np.asarray(points), np.asarray(triangles)
    if points.ndim != 2 or points.shape[1] != 3 or not points.size or points.dtype.kind not in 'iuf':
        raise ValueError('points must be a nonempty real (N, 3) array')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or not triangles.size or triangles.dtype.kind not in 'iu':
        raise ValueError('triangles must be a nonempty integer (F, 3) array')
    if not np.isfinite(points).all():
        raise ValueError('points must be finite')
    if triangles.min() < 0 or triangles.max() >= len(points):
        raise ValueError('triangle index out of range')
    density = np.asarray(density)
    if density.ndim or density.dtype.kind not in 'iuf' or not np.isfinite(density) or density <= 0:
        raise ValueError('density must be a finite positive scalar')
    _check_shell(triangles)
    dtype = np.float32 if points.dtype == np.float32 else np.float64
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            return _integrate(points[triangles].astype(dtype, copy=False), dtype(density))
    except FloatingPointError as error:
        raise ValueError('mesh mass properties outside numeric range') from error


def _integrate(faces, density):
    lower = faces.min(axis=(0, 1))
    extent = faces.max(axis=(0, 1)) - lower
    origin = lower + extent / 2
    faces -= origin
    first, second, third = faces.transpose(1, 0, 2)
    normals = np.cross(second - first, third - first)
    flat = np.flatnonzero(~normals.any(axis=1))
    if flat.size:
        raise ValueError(f'degenerate triangle {flat[0]}: zero area')
    weights = np.einsum('ij,ij->i', first, normals) / 6
    signed = weights.sum()
    if abs(signed) <= np.finfo(faces.dtype).eps * extent.max() ** 3:
        raise ValueError('degenerate volume relative to mesh extent')
    if signed < 0:
        weights = -weights
    volume = abs(signed)
    sums = faces.sum(axis=1)
    offset = (weights[:, None] * sums).sum(axis=0) / (4 * volume)
    center = origin + offset
    products = faces.transpose(0, 2, 1) @ faces + sums[:, :, None] * sums[:, None, :]
    central = (weights[:, None, None] * products).sum(axis=0) / 20 - volume * np.outer(offset, offset)
    raw = central + volume * np.outer(center, center)
    inertia = density * (np.eye(3, dtype=faces.dtype) * np.trace(central) - central)
    mass = density * volume
    if not np.isfinite(inertia).all() or not np.all(inertia.diagonal() > 0) or not 0 < mass < np.inf:
        raise ValueError('unreliable mesh mass or inertia')
    return MeshMassProperties(volume, volume * center, raw, mass, center, inertia)
