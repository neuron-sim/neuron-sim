"""A square cloth pinned along one edge swings down under its own weight.

One ``scene.add_deformable("cloth", ...)`` call meshes a flat sheet into triangles, gives every vertex its
share of the cloth's mass, fixes the vertices the ``pin`` selector picks and adds the weight term. The sheet
starts flat at 1 m; the free edge falls and swings below the pinned edge, slowed by a little node drag.

What main() does:

1. Build a scene with one sheet (``nd.Cloth``) pinned along its +y edge, then the Sim.
2. Run ``--steps`` simulation steps and print every 100 steps how far the free edge hangs below the start
   and the centroid height of environment 0.
3. Print how far the pinned vertices moved and how much the environments differ.

Outputs go to ``--out``: ``summary.json`` with the free edge drop and the centroid height at every printed
step, the movement of the pinned vertices and the spread between environments.

The weight of the cloth is the ``cloth_mass_load`` term, which runs on the Sim's device: its NumPy reference on
``--device cpu`` (the default), its kernel on ``--device simulator`` (which needs the AWS Neuron toolchain) and on
``--device trainium``, where the resident cloth program takes its force. That program keeps the cloth state of
one environment in one SBUF partition, so on trainium the sheet is 0.2 m (5 x 5 vertices) instead of 0.5 m
(11 x 11 vertices). The cloth has no contact with anything.

    python examples/cloth/hanging_cloth.py
    python examples/cloth/hanging_cloth.py --device simulator --nenv 2 --steps 2000
    python examples/cloth/hanging_cloth.py --device trainium --nenv 2 --steps 2000
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

DEVICES = ('cpu', 'simulator', 'trainium')

SIZE = 0.5             # sheet side, m (11 x 11 vertices)
# On trainium the cloth program keeps an environment per partition, so the sheet is smaller there.
TRAINIUM_SIZE = 0.2    # sheet side on trainium, m (5 x 5 vertices)
HEIGHT = 1.0           # start height of the flat sheet, m
SPACING = 0.05         # triangle edge length, m
DT = 1e-3              # time step, s
REPORT_EVERY = 100     # steps between two printed lines


def plain(value):
    """``value`` with NumPy arrays and scalars turned into lists and numbers, for JSON."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=1000, help='simulation steps')
    parser.add_argument('--out', default='hanging_cloth_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. One sheet pinned along its +y edge, then the Sim.
    size = TRAINIUM_SIZE if args.device == 'trainium' else SIZE
    edge = size / 2 - 1e-6                                      # just inside the pinned edge, y = +size / 2
    scene = ns.Scene(dt=DT)
    sheet = scene.add_deformable(
        'cloth', nd.Sheet((size, size)), name='sheet',
        material=nd.Cloth(youngs_modulus=50.0, bending_stiffness=1e-6, areal_density=0.2, damping=1e-3),
        pos=(0.0, 0.0, HEIGHT), resolution=SPACING,
        pin=lambda points: points[:, 1] > edge)                 # every vertex on the +y edge
    rest = sheet.rest_positions                                 # (count, 3), world, as built
    free = rest[:, 1] < -edge                                   # the opposite edge
    mass = sheet.material.areal_density * size * size
    print(f'{sheet.count} vertices, {len(sheet.faces)} triangles, {int(sheet.pinned.sum())} pinned, '
          f'mass {mass:.3f} kg')

    sim = scene.build(nenv=args.nenv, device=args.device)

    # 2. Step; print the drop of the free edge and the centroid height of environment 0.
    printed, drops, centroids = [], [], []
    done = 0
    while True:
        x = sheet.get_positions()                               # (nenv, count, 3)
        drop = HEIGHT - x[:, free, 2].mean(axis=1)              # how far the free edge hangs below the start
        centroid = float(sheet.get_pos()[0, 2])
        printed.append(done)
        drops.append(float(drop[0]))
        centroids.append(centroid)
        print(f'step {done:5d}  free edge {drop[0]:.3f} m below the pinned edge   centroid z {centroid:.3f} m')
        if done == args.steps:
            break
        chunk = min(REPORT_EVERY, args.steps - done)
        sim.step(chunk)
        done += chunk

    # 3. How far the pinned vertices moved, how much the environments differ, and the summary.
    x = sheet.get_positions()
    moved = float(np.abs(x[:, sheet.pinned] - rest[sheet.pinned]).max())
    spread = float(np.abs(x - x[:1]).max())
    print(f'pinned vertices moved at most {moved:.2e} m; environments differ by at most {spread:.2e} m')

    summary = dict(example='cloth/hanging_cloth.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   vertices=sheet.count, triangles=len(sheet.faces), pinned=int(sheet.pinned.sum()), mass_kg=mass,
                   printed_steps=printed, free_edge_drop_m=drops, centroid_z=centroids, pinned_moved_m=moved,
                   environment_spread_m=spread)
    (out / 'summary.json').write_text(json.dumps(plain(summary), indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
