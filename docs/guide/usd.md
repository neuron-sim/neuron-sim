# USD import

This page covers reading USD stages: a rigid stage becomes a Sim, and deformable prims become plain arrays for
the deformable bodies. Only the text form of USD (USDA) is read. The code uses `device="cpu"`, the reference
device (NumPy on the host); `"reference"` is also accepted, and a rigid stage runs on `"simulator"` and
`"trainium"` as well.

## What a stage is

Every entry of `ns.usd` (and `ns.Sim` on a stage) takes the stage in one of two forms:

- a path to a `.usda` file, as a `str` or any path-like;
- USDA text: a string that starts with `#usda`.

Binary `.usd`, `.usdc` and `.usdz` files raise `ns.errors.UnsupportedModelError`: export the stage as `.usda`
text first. A path with another suffix raises `ns.errors.InvalidArgumentError`. A missing file raises
`FileNotFoundError`. The text must start with the `#usda 1.0` header.

## Rigid stages

The stage `examples/assets/slider_pendulum.usda` holds a ball on a vertical slider (`/Slider`, limited) and a
paddle on a hinge (`/Hinge`, no limits). Run the snippet from the root of the repository:

```python
import neuron_sim as ns

stage = "examples/assets/slider_pendulum.usda"
sim = ns.Sim(stage, nenv=16, device="cpu")              # like any model file
sim.step(200)                                           # the ball falls onto its lower limit

same = ns.usd.load(stage, nenv=16, device="cpu")        # the same Sim
model = ns.usd.compile(stage)                           # the mujoco.MjModel only
sim.joint("/Slider:transZ").range                       # about (-0.3, 0.1): metres from the start pose
```

| Call | Returns |
|---|---|
| `ns.Sim(stage, nenv=1, device="cpu", dtype=np.float32, *, options=())` | a Sim of the stage, the same as for an MJCF file |
| `ns.usd.load(stage, nenv=1, device="cpu", dtype=np.float32)` | a reset Sim of the stage |
| `ns.usd.compile(stage)` | the `mujoco.MjModel` of the stage |
| `ns.usd.limit_sources(sim, env=0)` | the USD joint and side behind every active joint-limit row of one environment |

`ns.Scene` does not read USD. Use `ns.Sim` or `ns.usd.load` for a rigid stage.

### What is read

- Prims: `Scope`, `Xform`, and the shapes `Cube`, `Sphere` and `Cylinder`.
- Schemas on them: `PhysicsRigidBodyAPI`, `PhysicsMassAPI` (mass, density, centre of mass, diagonal inertia,
  principal axes) and `PhysicsCollisionAPI`.
- Joints: fixed (`PhysicsFixedJoint`), revolute (`PhysicsRevoluteJoint`), prismatic (`PhysicsPrismaticJoint`)
  and generic six-axis joints (`PhysicsJoint` with `PhysicsLimitAPI` per axis), with their limits. A joint
  without `physics:body0` connects to the world. A body without a joint is free.
- Joint drives (`PhysicsDriveAPI`): `angular` on a revolute joint, `linear` on a prismatic joint, one of
  `transX` ... `rotZ` on a generic joint, with `stiffness`, `damping`, `targetPosition`, `targetVelocity` and
  `maxForce` (USD units: degrees for angles, the stage's length and mass units). Each force drive becomes one
  actuator named `<joint>:<axis>:drive`, in joint order: force = kp (target + ctrl - q) + kd (target velocity -
  qdot), limited to `maxForce`. With `ctrl = 0` it is the authored drive; `ctrl` moves the position target (the
  velocity target on a drive without stiffness). A drive without stiffness and damping exerts no force and adds
  no actuator. Acceleration drives raise `UnsupportedModelError`.
- Collision groups (`PhysicsCollisionGroup` with its `collection:colliders` includes, excludes, expansion rule
  and `physics:filteredGroups`). Two bodies whose collider pairs are all filtered get a contact exclude; a body
  pair with some filtered and some unfiltered collider pairs raises `UnsupportedModelError`, since an exclude
  acts on whole bodies.
- At most one `PhysicsScene`: its gravity, and the time step when the stage authors a physics rate.
  Otherwise the time step is MuJoCo's default.
- Layer metadata: `upAxis` (`"Y"` or `"Z"`; a Y-up stage is turned to Z-up), `metersPerUnit` (default 0.01,
  the USD centimetre), `kilogramsPerUnit`, `defaultPrim`, `framesPerSecond` and `timeCodesPerSecond`.
- Transform operations: translations, rotations and orientations in order, and a positive scale as the last
  operation of a shape.
- `.usda` sublayers of a stage given as a file, in the stage's own folder or below it.

How the stage becomes a model:

- Body poses define joint zero. Prim paths become the model names, and joint names carry an axis suffix,
  such as `/Arm/Hinge:rotY` or `/Slider:transZ`.
- `ns.usd.compile` keeps a missing limit side infinite. `ns.Sim` and `ns.usd.load` replace it with the
  largest finite value of the Sim dtype, so that the step never multiplies an infinity by zero. A limit
  that the dtype cannot represent raises `InvalidArgumentError`.
- The model uses the CG solver with 10 iterations and 4 line-search steps, and islands off.
- `ns.usd.load` on the simulator or trainium needs at least one moving degree of freedom
  (`UnsupportedModelError` otherwise).

### What raises

Every entry raises the same error for the same stage. The class says which kind of problem it is:

- `ns.errors.UnsupportedModelError` (also a `NotImplementedError`): a USD feature the reader does not handle.
  Examples: a binary file, a `Mesh` with a physics schema or any other prim type not listed above,
  composition (references, payloads, inherits), time samples, more than one physics scene, a disabled or
  kinematic rigid body, a scale inherited from a parent, an unknown layer metadata key, a transform operation
  other than those above.
- `ns.errors.InvalidArgumentError` (also a `ValueError`): a stage that is malformed or holds something not
  allowed on a prim the reader does handle. Examples: a missing `#usda 1.0` header, a property that is not
  read on a joint or a shape, a drive instance that does not fit its joint, a disabled joint, inverted limits, a
  non-uniform sphere, an elliptical cylinder, a sublayer outside the stage's folder, a cycle of joints.
- `FileNotFoundError`: the file does not exist.

The original reader error is kept as `__cause__`. Both package classes are subclasses of the builtin ones, so
code that catches `NotImplementedError` or `ValueError` keeps working.

Not read: meshes and physics materials. A stage that holds them raises one of the two errors above.

### Where a limit row comes from

`ns.usd.limit_sources(sim, env=0)` names the USD joint and side of every active joint-limit row of one
environment:

```python
# sim: the Sim of slider_pendulum.usda above, after its 200 steps
found = ns.usd.limit_sources(sim, 0)
for row, source in sorted(found.by_row.items()):
    print(row, source.name, source.side)       # /Slider:transZ lower, once the ball rests on its limit
```

- `by_row` maps an active limit row to the joint name and `"lower"` or `"upper"`; `row_for` maps back;
  `by_path` groups the model joints by USD prim path.
- Row numbers are valid for the current step only.
- It reads the solver state of row `env` through `sim.read`, so it works on every device.
- `env` that is not an integer raises `InvalidTypeError`; a row outside the Sim raises `OutOfRangeError`; a
  Sim whose joints do not come from a USD stage raises `InvalidArgumentError`.

## Deformable inputs

These readers return plain arrays for the deformable bodies. They run on the host.

| Reader | Prims read | What it returns |
|---|---|---|
| `ns.usd.tet_meshes(stage)` | every `TetMesh` | one layout: `points` (N, 3) float32 rest positions, `tets` (T, 4) int32 (turned to positive orientation), `material_ids` (T,), `partitions`, the outward boundary triangles `faces` with `owner` and `opposite`, and `node_map` and `tet_sources` back to the prims |
| `ns.usd.particles(stage)` | every `Points` | one entry per prim: `position` (N, 3) in metres and `velocity` (N, 3) in metres per second (float32), sorted `ids`, `source_index`, `widths` or None |
| `ns.usd.meshes(stage)` | every plain triangle `Mesh` | one entry per prim: `points` (N, 3) float32 and `triangles` (F, 3) int32 |
| `ns.usd.cloth_materials(stage)` | every `Mesh` with `cloth:` properties | per-face material axes with warp, weft and shear stiffness, hinges, bending stiffness and damping, crease arrays, and the triangle `mesh` |
| `ns.usd.cloth_layout(stage, *, material=None, fixed_nodes=())` | one `Mesh` | the static cloth tables: rest triangles and areas, material inverses, hinges with rest angles, boundary edges, pinned nodes |
| `ns.usd.curves(stage)` | every linear `BasisCurves` | one entry per prim: `points` (N, 3), `curve_vertex_counts`, `wrap`, `edges` (E, 2), node `radius`, `edge_length` |
| `ns.usd.cable_materials(stage)` | every linear `BasisCurves` with `cable:` properties | one entry per prim, in metres: positions, edges, frame transport seeds, bending and twisting stiffness per node, and the per-edge inputs |

One stage may hold rigid bodies and these prims together: `ns.usd.compile` skips `TetMesh`, `Points`,
`BasisCurves` and plain `Mesh` prims, and each reader reads its own prims and skips the others. A prim a reader reads must sit
at the root or under plain `Scope`/`Xform` prims (no metadata, no properties); under a transformed or physics
prim it raises `UnsupportedModelError`. The readers accept the layer metadata of a rigid stage; `upAxis` must
be `"Z"`. Author a combined stage with `upAxis = "Z"` and `metersPerUnit = 1`. `cloth_materials`,
`cloth_layout` and `cable_materials` keep their own stricter subsets.

Units: `particles` converts to metres with the stage's `metersPerUnit` (default 0.01) and `cable_materials`
returns metres. `tet_meshes`, `meshes` and `curves` return the values as authored; when the stage gives
`metersPerUnit` it must be 1. Scale them to metres yourself, for example with the `scale=` of
`scene.add_deformable`.

Every reader but `cable_materials` refuses composition, instancing, animation and transform operations:
author those prims in their local frame. Transform operations are refused on the prims a reader reads and the
containers above them; a transformed prim of another kind is skipped. `cable_materials` reads `Scope` and `Xform` containers and applies
their ordered translate, rotateXYZ, scale and matrix operations. The readers raise the same error classes as
the rigid entries.

### From the arrays to a deformable body

`scene.add_deformable(kind, shape, *, mesh=None, file=None, tets=None, points=None, ...)` takes a shape, a
surface mesh as `(vertices, faces)` arrays, a tetrahedral mesh file, a tetrahedral mesh as arrays (`tets=`) or
particle positions (`points=`). The USD arrays enter it like this:

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

scene = ns.Scene()
scene.add_plane()

# A cloth from a USD triangle mesh authored in centimetres.
flag = ns.usd.meshes("flag.usda")[0]                     # your own file
scene.add_deformable("cloth", mesh=(flag.points, flag.triangles), material=nd.Cloth(), scale=0.01,
                     pos=(0, 0, 1.0))

# A soft solid from a USD tetrahedral mesh authored in centimetres, its tetrahedra kept as authored.
block = ns.usd.tet_meshes("block.usda")                  # your own file
scene.add_deformable("fem", tets=block, material=nd.FemElastic(), scale=0.01, pos=(0.5, 0, 0.3))

# A liquid from the USD Points prims (already in metres).
water = ns.usd.particles("water.usda")                   # your own file
scene.add_deformable("sph", points=water, material=nd.SphLiquid())

# A cable along the first curve of a USD BasisCurves prim.
rope = ns.usd.curves("rope.usda")[0]                     # your own file
count = int(rope.curve_vertex_counts[0])
scene.add_deformable("cable", nd.Polyline(rope.points[:count]), material=nd.Cable(), pos=(0, 0.5, 1.0))
```

The scene is then built as usual. [Deformable bodies](deformables.md) says which kinds can share one scene and
on which devices each material runs; a cable, for example, has no step on the reference device.

| Reader | Into `add_deformable` | Notes |
|---|---|---|
| `meshes` | `mesh=(points, triangles)` for `"cloth"`; a closed mesh also for `"fem"`, `"pbd"`, `"mpm"` and `"sph"` | the body is sampled from the surface |
| `tet_meshes` | `tets=layout` for `"fem"`, or `"pbd"` with `PbdElastic` | the authored tetrahedra are used as given (`resolution` must be `None`); every node must be a corner of a tetrahedron (a node no tetrahedron uses is refused), so node rows and index selectors follow the arrays; one material per body, so `material_ids` are not used. `mesh=(points, faces)` instead tetrahedralises the boundary again at `resolution` |
| `curves` | `nd.Polyline(points)` per curve for `"cable"` | one curve per call; split the points with `curve_vertex_counts` |
| `particles` | `points=sets` for `"mpm"`, `"sph"`, or `"pbd"` with `PbdParticles` | the sets are joined in order; the spacing comes from `resolution`, else the `widths`, else the nearest-neighbour distance; the authored velocities are not used (give `velocity=`) |
| `cloth_materials`, `cloth_layout`, `cable_materials` | none | the material comes from the `material=` of `add_deformable` |

To keep the authored material of each tetrahedron, build the FEM tables yourself with
`nd.fem_tables(points, tets, materials, material_index, nenv=..., dtype=...)` and pass them to
`ns.fem.Options(mesh=..., state=...)`; `material_index` is the row of each tetrahedron in `materials`, which you
map from `material_ids`. The topic pages say how each solver takes its own arrays: [FEM](../topics/fem.md),
[cloth](../topics/cloth.md), [cable](../topics/cable.md), [SPH](../topics/sph.md) and [MPM](../topics/mpm.md).

## Example

`examples/usd/usd_import.py`: a rigid USDA stage as a Sim, joint limits traced back to the USD joints, and the
`TetMesh` and `Points` readers, whose results go into `add_deformable` with `tets=` and `points=`.

```
python examples/usd/usd_import.py --steps 400
```

## Limits

- Only USDA text is read; binary stages must be exported as `.usda` first.
- Rigid stages hold `Cube`, `Sphere` and `Cylinder` shapes only. Meshes and physics materials are not read;
  joint drives are read as force drives only, and collision groups only where they filter whole body pairs.
- A rigid stage compiles to the CG solver with islands off. To use Newton, pass
  `options=[ns.solver.Options(method="newton")]` to `ns.Sim`.
- `ns.Scene` does not read USD stages.
- Cloth materials, cloth layouts and cable materials have no `add_deformable` form: the material comes from
  `material=`. A body from `tets=` has one material, and a body from `points=` ignores the authored
  velocities.

See also: the API page [usd](../api/usd.md) and the [io operators](../operators/io.md).
