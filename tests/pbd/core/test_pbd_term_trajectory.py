"""Fifty steps of synchronous (Jacobi) PBD constraint operators on a device against the float32 reference.

Each operator projects all its rows from one snapshot per round and scales each row's correction by one over the
largest number of rows with a response at any of its nodes; a plain sum over-shot every node with several rows,
which on a mesh is a divergent iteration (most of these went to inf or NaN within ten steps of a 10 x 10 cloth sheet
or a 6 x 3 x 3-voxel tetrahedral box with rigid rows). Here each runs as a term runs after the PBD step: a pinned
sheet or bar sags under gravity, its own stretch rows are projected by an averaged distance-mode step on the cpu
(the same for every run), and the operator then continues that step (``ns.pbd.wiring.common.continued``) on the
device. Rows are rigid and bound tightly enough that every operator moves nodes in every step.

The bound is the one of ``test_pbd_step_trajectory``: the single-value bound ``16 eps (1 + |x|)`` plus what a one-ulp
change of every free node per step, run through the reference, has grown to; that growth must itself stay inside the
single-value bound.
"""

import contextlib
import importlib

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued
from tests.pbd.core.test_pbd_step_trajectory import EPS, STEPS

F = np.float32
NENV = 2
DT = F(2e-3)
ROUNDS = 4
GRAVITY = np.array([0, 0, -9.81], F)
# Operators reached through their PBD term glue (no array entry on a device); the others through ops.run.
GLUE = ('pbd_strain_limit', 'pbd_volume_step', 'pbd_orientation_barrier')
# pbd_dihedral solves the hinges with at least two free nodes. A hinge along a held edge has one: its spine node
# next to the edge, and its two tips project onto the held spine end, where the angle is stationary in that node, so
# its gradient is zero but for rounding and the response is rounding noise (1e-12 against 1e3); dividing by it, a
# one-ulp change grows past the float32 bound in two steps (a spread of 3096 at 4 rounds). Without those 4 hinges
# (92 of 96 kept) the spread stays below 0.47.
SHEET = ('pbd_area_step', 'pbd_shear', 'pbd_triangle_conformal', 'pbd_face_orientation',
         'pbd_vector_angle_limits', 'pbd_isometric_bend', 'pbd_strain_limit', 'pbd_dihedral')
BOX = ('pbd_volume_step', 'pbd_tet_shear', 'pbd_principal_limits', 'pbd_orientation_barrier')
# pbd_principal_limits gets a 2 x 2 x 1 box (24 tetrahedra, one chunk): larger meshes are solved in chunks
# (tests/pbd/material/test_pbd_principal_limits.py runs 200), but fifty steps of them are slow on the simulator.
BOX_SIZE = {'pbd_principal_limits': (2, 2, 1)}


def _sheet(cells=6, spacing=.05):
    """Square sheet in the plane z = 0.5 held along y = 0 and y = 0.3: triangles wound up (+z), edges, hinges."""
    index = np.arange((cells + 1) ** 2).reshape(cells + 1, cells + 1)
    grid = np.stack(np.meshgrid(np.arange(cells + 1), np.arange(cells + 1), indexing='ij'), -1).reshape(-1, 2)
    rest = np.concatenate([grid * spacing, np.full((len(grid), 1), .5)], axis=1).astype(F)
    triangles = []
    for i in range(cells):
        for j in range(cells):
            a, b, c, d = index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]
            triangles += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    triangles = np.array(triangles, np.int64)
    sides = {}
    for corners in triangles:
        for k in range(3):
            sides.setdefault(tuple(sorted(corners[[k, (k + 1) % 3]])), []).append(corners[(k + 2) % 3])
    edges = np.array(sorted(sides), np.int64)
    hinges = np.array([(a, b, *tips) for (a, b), tips in sorted(sides.items()) if len(tips) == 2], np.int64)
    pinned = np.concatenate([index[:, 0], index[:, cells]])
    return rest, triangles, edges, hinges, pinned


def _box(size=(4, 2, 2), spacing=.02):
    """Voxel bar, six positive tetrahedra per voxel, with its tetrahedron edges and the -x face pinned."""
    nx, ny, nz = size
    index = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    grid = np.stack(np.meshgrid(*(np.arange(n + 1) for n in size), indexing='ij'), -1).reshape(-1, 3)
    rest = (grid * spacing + [0, 0, .5]).astype(F)
    tets = []
    for i, j, k in np.ndindex(nx, ny, nz):
        corner = [index[i + (bit & 1), j + (bit >> 1 & 1), k + (bit >> 2 & 1)] for bit in range(8)]
        for first, second in ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6)):
            tets.append((corner[0], corner[first], corner[second], corner[7]))
    tets = np.array(tets, np.int64)
    points = rest[tets]
    volume = np.einsum('ij,ij->i', np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]),
                       points[:, 3] - points[:, 0])
    tets[volume < 0] = tets[volume < 0][:, [0, 2, 1, 3]]
    edges = np.array(sorted({tuple(sorted(tet[[a, b]])) for tet in tets for a in range(4) for b in range(a + 1, 4)}),
                     np.int64)
    return rest, tets, edges, np.flatnonzero(rest[:, 0] == 0)


def _rows(rows):
    return np.tile(rows.astype(F), (NENV,) + (1,) * rows.ndim)


def _constants(name, rest, topology, edges, pinned):
    """The operator's own arguments besides time step, node state, inverse masses and node validity."""
    on = lambda count: np.ones((NENV, count), bool)                     # noqa: E731
    zeros = lambda *shape: np.zeros((NENV, *shape), F)                  # noqa: E731
    if name in BOX:
        tets = topology
        points = rest[tets]
        volume = np.einsum('ij,ij->i', np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]),
                           points[:, 3] - points[:, 0]) / 6
        cells = len(tets)
        return {
            'pbd_volume_step': lambda: dict(endpoints=tets, rest_volume=_rows(volume),
                                            strength=np.ones((NENV, cells), F), constraint_valid=on(cells)),
            'pbd_tet_shear': lambda: dict(reference=rest, compliance=zeros(cells, 3), tets=tets,
                                          axis_pairs=np.array([[0, 1], [1, 2], [0, 2]]), constraint_valid=on(cells)),
            'pbd_principal_limits': lambda: dict(reference=rest, lower=np.full((NENV, cells, 3), F(-.01)),
                                                 upper=np.full((NENV, cells, 3), F(.01)), compliance=zeros(cells, 3),
                                                 tets=tets, constraint_valid=on(cells)),
            'pbd_orientation_barrier': lambda: dict(reference=rest, endpoints=tets, min_ratio=np.ones((NENV, cells), F),
                                                    compliance=zeros(cells), constraint_valid=on(cells)),
        }[name]()
    triangles, hinges = topology
    first, second, third = (rest[triangles[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(second - first, third - first), axis=-1) / 2
    faces, count = len(triangles), len(hinges)
    material = np.tile(rest[triangles][..., :2], (NENV, 1, 1, 1))
    if name == 'pbd_vector_angle_limits':
        pairs = np.stack([triangles[:, 0], triangles[:, 1], triangles[:, 0], triangles[:, 2]], axis=1)
        left, right = second - first, third - first
        angle = np.arccos(np.einsum('ij,ij->i', left, right)
                          / (np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)))
        return dict(lower=_rows(angle - .002), upper=_rows(angle + .002), compliance=zeros(faces),
                    endpoints=pairs, constraint_valid=on(faces))
    if name == 'pbd_dihedral':
        from neuron_sim.pbd.core.pbd_dihedral.reference import _dihedral_gradients

        hinges = hinges[np.isin(hinges, pinned, invert=True).sum(axis=1) >= 2]
        angle = _dihedral_gradients(rest[hinges].astype(float))[0]
        return dict(rest_angle=_rows(angle), hinges=hinges, constraint_valid=on(len(hinges)))
    length = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=-1)
    return {
        'pbd_area_step': lambda: dict(rest_area=_rows(area), triangles=triangles, constraint_valid=on(faces)),
        'pbd_shear': lambda: dict(material=material, compliance=zeros(faces), triangles=triangles,
                                  constraint_valid=on(faces)),
        'pbd_triangle_conformal': lambda: dict(reference=material, compliance=zeros(faces, 2), triangles=triangles,
                                               constraint_valid=on(faces)),
        'pbd_face_orientation': lambda: dict(reference_normal=np.tile(np.array([0, 0, 1], F), (NENV, faces, 1)),
                                             min_area=_rows(area), compliance=zeros(faces), triangles=triangles,
                                             constraint_valid=on(faces)),
        'pbd_isometric_bend': lambda: dict(rest_position=np.tile(rest, (NENV, 1, 1)), compliance=zeros(count),
                                           hinges=hinges, constraint_valid=on(count)),
        'pbd_strain_limit': lambda: dict(rest_length=_rows(length), compression=zeros(len(edges)),
                                         stretch=zeros(len(edges)), endpoints=edges, constraint_valid=on(len(edges))),
    }[name]()


def scene(name, device, wrap=contextlib.nullcontext):
    """``(position, velocity, step, free)``: start state, ``step(position, velocity)`` and the (P,) free nodes.

    ``wrap()`` encloses the operator's call, not the advance on the cpu.
    """
    if name in BOX:
        rest, tets, edges, pinned = _box(BOX_SIZE.get(name, (4, 2, 2)))
        topology = tets
    else:
        rest, triangles, edges, hinges, pinned = _sheet()
        topology = triangles, hinges
    constants = dict(_constants(name, rest, topology, edges, pinned), iterations=ROUNDS)
    count = len(rest)
    inv_mass = np.ones((NENV, count), F)
    inv_mass[:, pinned] = 0
    valid = np.ones((NENV, count), bool)
    acceleration = np.where(inv_mass[..., None] > 0, GRAVITY, F(0)).astype(F)
    length = _rows(np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=-1))
    stretch = np.ones(length.shape, bool)
    timestep = np.full(NENV, DT)

    def step(position, velocity):
        advanced = ops.run('pbd_distance_step', timestep=DT, position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, rest_length=length, endpoints=edges,
                           valid=valid, constraint_valid=stretch, iterations=ROUNDS).position
        if name in GLUE:
            glue = importlib.import_module(f'neuron_sim.pbd.wiring.{name}')
            with wrap():
                result = glue.run(timestep, advanced, position, velocity, inv_mass, valid, np.ones(NENV, bool),
                                  device, **constants)
            return result['position'], result['velocity']
        start, carry, zero = continued(timestep, advanced, position)[1:]
        with wrap():
            result = ops.run(name, timestep=DT, position=start, velocity=carry.astype(F), acceleration=zero,
                             inv_mass=inv_mass, valid=valid, device=device, **constants)
        return result.position, result.velocity

    position = np.tile(rest, (NENV, 1, 1))
    free = inv_mass[0] > 0
    return position, np.zeros_like(position), step, free


def trajectory(name, device, wrap=contextlib.nullcontext):
    """Step ``device`` and the reference ``STEPS`` times; return the worst error and perturbation ratios.

    ``wrap`` (a context manager factory) encloses each operator call on the device.
    """
    position, velocity, step, free = scene(name, 'reference')
    nudged = [list(scene(name, 'reference')[:3]) for _ in range(2)]
    if device != 'reference':
        tested, speed, run = scene(name, device, wrap)[:3]
    rng = np.random.default_rng(7)
    worst = dict(error=0., spread=0.)
    for number in range(1, STEPS + 1):
        position, velocity = step(position, velocity)
        for copy in nudged:
            moved, copy[1] = copy[2](copy[0], copy[1])
            ulp = np.where(rng.random(moved.shape) < .5, np.nextafter(moved, np.inf), np.nextafter(moved, -np.inf))
            copy[0] = np.where(free[:, None], ulp, moved).astype(F)
        target = position.astype(float)
        assert position.dtype == np.float32 and np.isfinite(target).all(), (name, number)
        single = EPS * (1 + abs(target))
        spread = np.max([abs(copy[0].astype(float) - target) for copy in nudged], axis=0)
        ratio = float((spread / single).max())
        assert ratio <= 1, (name, number, 'a one-ulp change grew past the single-value bound', ratio)
        worst['spread'] = max(worst['spread'], ratio)
        if device == 'reference':
            continue
        tested, speed = run(tested, speed)
        assert tested.dtype == np.float32 and np.isfinite(tested).all(), (name, number)
        error = float((abs(tested - target) / (single + spread)).max())
        assert error <= 1, (name, device, number, error)
        worst['error'] = max(worst['error'], error)
    return worst


@pytest.mark.parametrize('name', SHEET + BOX)
def test_reference_keeps_a_one_ulp_change(name):
    """The reference against itself: only the perturbation check, no device."""
    trajectory(name, 'reference')


@pytest.mark.simulator
@pytest.mark.parametrize('name', SHEET + BOX)
def test_simulator_trajectory(name):
    from tests.support import kernel_contract_checks as _testing

    trajectory(name, 'simulator', _testing.simulator_only)
