# Tutorial 5: Beyond rigid bodies

**Goal:** hang a rigid box from a soft block, then meet the other five soft-body kinds.

What you will learn:

- how one `scene.add_deformable` call adds a soft body (fem, mpm, sph, pbd, cloth or cable);
- how `pin=` holds points still and `attach=` ties points to a rigid body;
- how the tie works both ways: the box stretches the block, the block holds the box up;
- how `attachment_gaps` tells you whether a tie holds;
- which soft bodies can meet rigid bodies, and how.

The full program runs on the reference device (`device="cpu"`), which needs only the base install. One kind,
cable, has no cpu step (see the table below).

## The full program

A soft FEM block hangs with its top face pinned. Its bottom face is tied to a free 0.5 kg box. Each
environment gives the box a different downward start speed. This is a shorter copy of
`examples/tutorials/05_soft_and_rigid.py`, without its command-line flags and its `summary.json`.

```python
import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

DT = 5e-4            # s, time step: well below the explicit FEM limit of this block
RESOLUTION = 0.05    # m, voxel edge of the block
NENV = 4             # environments, one start speed each


def face_box(z):
    """A world box around the block's face at height z, a quarter voxel wider on every side."""
    m = RESOLUTION / 4
    return (-0.05 - m, -0.05 - m, z - m), (0.05 + m, 0.05 + m, z + m)


# 1. A scene with a small time step. No ground: the box hangs from the block.
scene = ns.Scene(dt=DT)

# 2. The payload: a free box whose top face touches the bottom of the block (z = 0.4).
payload = scene.add_box((0.1, 0.1, 0.05), name="payload", pos=(0.0, 0.0, 0.375), mass=0.5,
                        rgba=(0.8, 0.4, 0.1, 1.0))

# 3. The block: 0.1 x 0.1 x 0.2 m of soft foam, top face pinned, bottom face tied to the payload.
block = scene.add_deformable(
    "fem", nd.Box((0.1, 0.1, 0.2)), name="block",
    material=nd.FemElastic(youngs_modulus=5e4, poisson_ratio=0.3, density=500.0),
    pos=(0.0, 0.0, 0.5), resolution=RESOLUTION,
    pin=face_box(0.6),
    attach=[(face_box(0.4), "payload")])

# 4. What the handle knows before the build.
rest = block.rest_positions                  # (count, 3) world positions as built
top = block.pinned                           # bool (count,): the nodes pin= picked
bottom, target = block.attachments[0]        # bool (count,) and the name they are tied to
rest_length = rest[top, 2].mean() - rest[bottom, 2].mean()
print(f"{block.count} nodes, {int(top.sum())} pinned, {int(bottom.sum())} tied to {target!r}")

# 5. Build, then push the payload down at a different speed in every environment.
sim = scene.build(nenv=NENV, device="cpu")
qvel = np.zeros((NENV, payload.n_dofs))
qvel[:, 2] = -np.linspace(0.0, 0.5, NENV)    # vz of the free joint, m/s
payload.set_qvel(qvel)

# 6. Step and measure every 50 steps.
np.set_printoptions(precision=2, suppress=True)
for step in range(0, 401, 50):
    if step:
        sim.step(50)
    nodes = block.get_positions().astype(np.float64)     # (NENV, count, 3)
    height = payload.get_pos()[:, 2]                     # (NENV,)
    stretch = nodes[:, top, 2].mean(axis=1) - nodes[:, bottom, 2].mean(axis=1) - rest_length
    (gap,) = block.attachment_gaps(refresh=True)         # (NENV, k): one array per attach= entry
    print(f"step {step:3d}  payload z {height}  stretch {1000 * stretch} mm  "
          f"largest gap {1000 * gap.max(axis=1)} mm")
```

The full example also runs on the other devices:

```bash
python examples/tutorials/05_soft_and_rigid.py
python examples/tutorials/05_soft_and_rigid.py --device simulator --nenv 8 --steps 2000
```

<!-- figure: the block and the hanging payload at step 0 and at step 400, side by side, one environment.
Capture on the first run of: python examples/tutorials/05_soft_and_rigid.py -->

## The program, part by part

### 1. The time step

The FEM step is explicit. The step must stay below the time sound takes to cross the shortest tetrahedron
edge. For this material the sound speed is `sqrt((lambda + 2 mu) / density)`, about 11.6 m/s. The shortest edge
is one voxel, 0.05 m, so the limit is about 4.3 ms. `dt=5e-4` is about one eighth of that.

A softer material or a finer `resolution` lowers the limit. Shrink `dt` with it.

### 2. The payload

`scene.add_box(size, name=..., pos=..., mass=...)` adds a free rigid box: one body with a free joint. `size` is the
full edge lengths. `mass` is the total mass in kg. The call returns an entity handle that works after the
build.

### 3. The block, `pin=` and `attach=`

`scene.add_deformable(kind, shape, ...)` adds one soft body. Here:

- `"fem"` picks tetrahedral finite elements.
- `nd.Box((0.1, 0.1, 0.2))` is the shape, centred at the origin. `pos=` places it in the world.
- `nd.FemElastic(...)` is the material, in SI units. Mass comes from `density`, never from the resolution.
- `resolution=0.05` is the voxel edge. The box becomes 2 x 2 x 4 cubes, each split into six tetrahedra.

`pin=` and each `attach=` entry take a selector. A selector picks points of the body. It can be:

- a world box `((x0, y0, z0), (x1, y1, z1))`, boundary included (used here);
- a boolean mask of shape `(count,)`;
- a list of point indices, for example `pin=[0]`;
- a function of the `(n, 3)` world points that returns a mask, for example `pin=lambda p: p[:, 1] > 0.24`.

`face_box(z)` is a thin world box around one face. It is a quarter voxel wider than the face, so it catches
the face's nodes and no others.

- `pin=face_box(0.6)` holds the top-face nodes still.
- `attach=[(face_box(0.4), "payload")]` ties the bottom-face nodes to the entity named `"payload"`. Each tied
  node gets a spring and damper to an anchor fixed on the box, at the box's initial pose.

The link works both ways. The box's weight pulls the block longer, and the block holds the box up. A selector
that picks no point is refused when you call `add_deformable`.

### 4. The handle before the build

`add_deformable` returns an `ns.DeformableEntity`. Some members work at once:

- `count`: the number of points (nodes for fem).
- `rest_positions`: `(count, 3)` world positions as built.
- `pinned`: the bool mask `pin=` picked.
- `attachments`: one `(mask, name)` pair per `attach=` entry, in the order given.

The program uses them to find the top and bottom nodes and the rest length of the block.

### 5. Build and start speeds

`scene.build(nenv=4, device="cpu")` makes the Sim. Every handle is now bound to it.

`payload.set_qvel(qvel)` writes the box's velocity coordinates, shape `(nenv, payload.n_dofs)`. For a free
body the first three are the linear velocity in the world frame, then the angular velocity. Column 2 is
therefore the vertical speed.

### 6. Step and measure

- `sim.step(50)` advances every environment 50 steps.
- `block.get_positions()` gives `(nenv, count, 3)` node positions in metres.
- `payload.get_pos()` gives the box centre, `(nenv, 3)`.
- `block.attachment_gaps(refresh=True)` gives one `(nenv, k)` array per `attach=` entry. Each value is the
  distance from a tied node to the point of the box it was tied to. A gap near zero means the tie holds. A
  growing gap means the link stretches. `refresh=True` recomputes the box pose from the current state first.

The stretch is how much longer the block is than at rest, from the mean height of its top and bottom faces.

## The other five kinds

Every kind uses the same call. Only the shape, the material and a few keywords change. Each snippet below
comes from one example script. Some leave out other shapes that script adds, such as a ground or a ball.

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

# mpm: an elastic jelly cube in a grid box, falling on a ground (examples/mpm/jelly_on_ground.py)
scene = ns.Scene(dt=1e-3)
scene.add_plane(friction=0.5)
jelly = scene.add_deformable("mpm", nd.Box((0.2, 0.2, 0.2)), name="jelly",
                             material=nd.MpmElastic(youngs_modulus=1e5, poisson_ratio=0.2, density=1000.0),
                             pos=(0.0, 0.0, 0.3), resolution=0.02,
                             domain=((-0.4, -0.4, 0.0), (0.4, 0.4, 0.8)))

# sph: a pool of liquid that pushes a floating ball and is pushed back (examples/coupling/liquid_and_ball.py)
scene = ns.Scene(dt=2.5e-4, integrator="euler")
ball = scene.add_sphere(0.04, name="ball", pos=(0.0, 0.0, 0.18), density=500.0)
water = scene.add_deformable("sph", nd.Box((0.3, 0.12, 0.12)), name="water",
                             material=nd.SphLiquid(rest_density=1000.0, stiffness=400.0, viscosity=0.2),
                             pos=(0.0, 0.0, 0.06), resolution=0.02,
                             domain=((-0.16, -0.07, 0.0), (0.16, 0.07, 0.35)), walls="box", couple="ball")

# pbd: an elastic bar pinned on its -x face (examples/pbd/elastic_bar.py)
scene = ns.Scene(dt=1e-3)
bar = scene.add_deformable("pbd", nd.Box((0.4, 0.06, 0.06)), name="bar", material=nd.PbdElastic(),
                           pos=(0.0, 0.0, 0.5), resolution=0.02,
                           pin=lambda p: p[:, 0] < p[:, 0].min() + 1e-6)

# cloth: a square sheet pinned along its +y edge (examples/cloth/hanging_cloth.py)
scene = ns.Scene(dt=1e-3)
sheet = scene.add_deformable("cloth", nd.Sheet((0.5, 0.5)), name="sheet",
                             material=nd.Cloth(youngs_modulus=50.0, bending_stiffness=1e-6, areal_density=0.2,
                                               damping=1e-3),
                             pos=(0.0, 0.0, 1.0), resolution=0.05,
                             pin=lambda p: p[:, 1] > 0.25 - 1e-6)

# cable: a straight cable pinned at its first node (examples/cable/cable_hang.py)
scene = ns.Scene(dt=1e-3)
rope = scene.add_deformable("cable", nd.Polyline.line((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)), name="rope",
                            material=nd.Cable(stiffness=50.0, damping=0.5, bending_stiffness=1e-4,
                                              linear_density=0.1),
                            resolution=0.1, pin=[0])
```

What each kind needs to know:

| Kind | Shape | Extra keywords | Devices of the default material |
|---|---|---|---|
| fem | any solid shape | `tetrahedralizer` | cpu, simulator, trainium |
| mpm | any solid shape | `domain=`, `grid_spacing`, `wall_friction` | cpu, simulator, trainium |
| sph | any solid shape | `domain=`, `walls`, `smoothing`, `step`, `couple=` | cpu, simulator, trainium |
| pbd | solid, `Sheet` (with `PbdCloth`) or particles | `tetrahedralizer` | cpu, simulator, trainium |
| cloth | `Sheet`, or a solid's closed surface | `weight` (default `True`) | cpu, simulator; trainium only with `weight=False` |
| cable | `Polyline` | `max_stretch` | simulator, trainium (no cpu step) |

<!-- figure: one frame of each of the five scenes above, in a row. Capture on the first run of:
python examples/mpm/jelly_on_ground.py, python examples/coupling/liquid_and_ball.py, python examples/pbd/elastic_bar.py,
python examples/cloth/hanging_cloth.py, python examples/cable/cable_hang.py -->

## Which soft bodies meet rigid bodies

- `attach=` ties fem, pbd, cloth and cable points to a rigid body (this tutorial).
- `couple=` lets an SPH liquid push and be pushed by rigid bodies (the sph line above). It needs the Euler
  integrator.
- An MPM body meets only the walls of its grid and the scene's ground planes.
- fem, pbd, cloth and cable bodies have no contact with the ground or rigid geoms. They meet rigid bodies only
  through `attach=`.
- One scene steps one coupling link. So only one deformable kind per scene may attach or couple to rigid
  bodies.
- PBD `attach=` is refused on trainium. Cloth `attach=` needs `weight=False` on every cloth body.

## Stepping a scene with a cable

A cable that is not tied to a rigid body binds its next frame on the host between steps; `sim.step(n)` does
that bind, on every device. `scene.step(n)` and `rope.advance(n)` are the same `sim.step(n)` call, so every
scene, this tutorial's included, may use any of them.

## Try next

- [Deformable bodies guide](../guide/deformables.md): every argument, shape, material and limit.
- [Coupling](../topics/coupling.md): the links behind `attach=` and `couple=`.
- Topic pages: [FEM](../topics/fem.md), [MPM](../topics/mpm.md), [SPH](../topics/sph.md), [PBD](../topics/pbd.md),
  [cloth](../topics/cloth.md), [cables](../topics/cable.md).
- API: [`ns.deformables`](../api/deformables.md), [`DeformableEntity`](../api/deformable-entity.md),
  [`Scene`](../api/scene.md), [`Entity`](../api/entity.md).
- [Devices](../devices.md): what cpu, simulator and trainium run.
