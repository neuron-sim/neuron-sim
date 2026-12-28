"""A cable held at one end falls and swings like a pendulum; it is stepped with ``entity.advance``.

One ``scene.add_deformable("cable", ...)`` call resamples a straight polyline into nodes, sets the node masses
from the linear density, fixes the first node and declares the cable sizes the model needs. The cable starts
straight and level and swings down under gravity.

What main() does:

1. Build a scene with a ground, a resting rigid ball and one cable (``nd.Cable``) pinned at its first node.
2. Run ``--steps`` simulation steps with ``rope.advance`` and print every 50 steps the height and x of the
   free end of environment 0 and the longest segment against its rest length.
3. Print how far the pinned node moved and how much the environments differ.

Outputs go to ``--out``: ``summary.json`` with the free end at every printed step, the longest segment
stretch, the movement of the pinned node and the spread between environments.

The cable step runs on the simulator and on Trainium only (there is no cpu cable step), so the default device
is the simulator and this example needs the simulator extra:
``pip install ".[simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com``.

    python examples/cable/cable_hang.py
    python examples/cable/cable_hang.py --device trainium --nenv 2 --steps 400

Each cable step needs the next frame bound on the host after it. ``rope.advance(n)`` (or ``scene.step(n)``)
does that after every step, and ``sim.step(n)`` before every step that no bind preceded; all three give the
same cable on every device.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

DEVICES = ('simulator', 'trainium')

LENGTH = 0.5           # cable length, m
HEIGHT = 1.0           # height of the cable at the start, m
SPACING = 0.1          # segment length, m
DT = 1e-3              # time step, s
REPORT_EVERY = 50      # steps between two printed lines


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
    parser.add_argument('--steps', type=int, default=200, help='simulation steps')
    parser.add_argument('--out', default='cable_hang_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. The ground, a resting rigid ball and one cable pinned at its first node, then the Sim.
    scene = ns.Scene(dt=DT)
    scene.add_plane()
    # A rigid ball resting on the ground beside the cable, so the rigid side of the scene has a moving body.
    # The cable has no contact: the two never meet.
    scene.add_sphere(0.05, name='ball', pos=(0.25, 0.5, 0.05))
    rope = scene.add_deformable(
        'cable', nd.Polyline.line((0.0, 0.0, HEIGHT), (LENGTH, 0.0, HEIGHT)), name='rope',
        material=nd.Cable(stiffness=50.0, damping=0.5, bending_stiffness=1e-4, linear_density=0.1),
        resolution=SPACING, pin=[0])                            # node 0, the start of the polyline
    rest = rope.rest_positions
    segment = np.linalg.norm(np.diff(rest, axis=0), axis=1)     # rest segment lengths, m
    mass = rope.material.linear_density * LENGTH
    print(f'{rope.count} nodes, {len(segment)} segments of {segment.mean():.3f} m, mass {mass:.3f} kg')

    scene.build(nenv=args.nenv, device=args.device)

    # 2. Step with rope.advance; print the free end of environment 0 and the longest segment.
    printed, end_z, end_x, stretches = [], [], [], []
    done = 0
    while True:
        x = rope.get_positions()                                # (nenv, count, 3)
        stretch = float((np.linalg.norm(np.diff(x[0], axis=0), axis=1) / segment).max())
        printed.append(done)
        end_z.append(float(x[0, -1, 2]))
        end_x.append(float(x[0, -1, 0]))
        stretches.append(stretch)
        print(f'step {done:4d}  t {done * DT:5.3f} s  '
              f'free end z {x[0, -1, 2]:.3f} m  x {x[0, -1, 0]:.3f} m  longest segment {stretch:.4f} x rest')
        if done == args.steps:
            break
        chunk = min(REPORT_EVERY, args.steps - done)
        rope.advance(chunk)                                     # sim.step(1) and the frame bind, each step
        done += chunk

    # 3. How far the pinned node moved, how much the environments differ, and the summary.
    x = rope.get_positions()
    moved = float(np.abs(x[:, 0] - rest[0]).max())
    spread = float(np.abs(x - x[:1]).max())
    print(f'pinned node moved {moved:.1e} m; environments differ by at most {spread:.1e} m')

    summary = dict(example='cable/cable_hang.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   nodes=rope.count, segments=len(segment), mass_kg=mass, printed_steps=printed,
                   free_end_z=end_z, free_end_x=end_x, longest_segment_over_rest=stretches,
                   pinned_moved_m=moved, environment_spread_m=spread)
    (out / 'summary.json').write_text(json.dumps(plain(summary), indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
