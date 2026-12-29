# Deformable bodies

This page shows how to add soft bodies, liquids, cloth and cables to a scene with one call. It covers the
kinds, the shapes and mesh files, the samplers, the materials and the devices they run on, pins and
attachments, the handle you get back, and the FEM tables you can build by hand. Each kind also has its own
topic page: [MPM](../topics/mpm.md), [SPH](../topics/sph.md), [PBD](../topics/pbd.md), [FEM](../topics/fem.md),
[cloth](../topics/cloth.md) and [cables](../topics/cable.md).

The shapes, samplers and materials live in `ns.deformables` ([API](../api/deformables.md); the builders and
samplers in the [operator catalogue](../operators/deformables.md)). The examples import it as `nd`:

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

scene = ns.Scene(dt=1e-3)
scene.add_plane(friction=0.5)
jelly = scene.add_deformable("mpm", nd.Box((0.2, 0.2, 0.2)), name="jelly",
                             material=nd.MpmElastic(youngs_modulus=1e5, poisson_ratio=0.2, density=1000.0),
                             pos=(0.0, 0.0, 0.3), resolution=0.02,
                             domain=((-0.4, -0.4, 0.0), (0.4, 0.4, 0.8)))
sim = scene.build(nenv=4, device="cpu")
sim.step(500)
x = jelly.get_positions()          # (4, jelly.count, 3), metres, world frame
```

`device="cpu"` is the reference device (NumPy on the host); `"reference"` is also accepted. `"simulator"` runs
the NKI kernels in the NKI simulator and `"trainium"` runs them on a NeuronCore. See [Devices](../devices.md).

## The call

```text
scene.add_deformable(kind, shape=None, *, mesh=None, file=None, tets=None, points=None, material=None,
                     name=None, pos=(0, 0, 0), quat=(1, 0, 0, 0), scale=1.0, resolution=None,
                     sampler="grid", seed=0, velocity=(0, 0, 0), pin=None, attach=None,
                     couple=None, domain=None, **options)
```

It returns an `ns.DeformableEntity`. The source is sampled at once, so a bad shape or file raises here, not at
build time. `scene.build` then fills every array and `Options` of the body's solver.

| Argument | Default | What it does |
|---|---|---|
| `kind` | (required) | `"mpm"`, `"sph"`, `"pbd"`, `"fem"`, `"cloth"` or `"cable"`, in any case. |
| `shape` | `None` | A shape of `ns.deformables`, in its own frame (see Shapes). |
| `mesh` | `None` | A surface mesh: a file, an `ns.deformables.Mesh` or `(vertices (n, 3), faces (m, 3))`. |
| `file` | `None` | A tetrahedral mesh file, for fem bodies and PBD solids. |
| `tets` | `None` | A tetrahedral mesh as arrays: a layout of `ns.usd.tet_meshes` or `(nodes (n, 3), tets (m, 4))`, for fem bodies and PBD solids (see Arrays and USD stages). |
| `points` | `None` | Particle positions: a particle set of `ns.usd.particles`, a list of them or an `(n, 3)` array, for mpm, sph and `PbdParticles` bodies. |
| `material` | `None` | A material instance of this kind; `None` is the kind's default material. |
| `name` | `None` | The entity name; default the kind (`"mpm"`, then `"mpm_1"`, ...). |
| `pos`, `quat`, `scale` | origin, identity, `1.0` | Placement: position in metres, unit quaternion `w x y z`, one or three scale factors (a negative factor mirrors). |
| `resolution` | `None` | Sampling spacing in metres (see Resolution). `None` picks a default from the size of the source. |
| `sampler` | `"grid"` | Particle sampler of particle bodies: `"grid"` or `"poisson"`. |
| `seed` | `0` | Seed of the `"poisson"` sampler. The same inputs and seed give the same particles. |
| `velocity` | `(0, 0, 0)` | Initial velocity of every point in every environment, m/s. |
| `pin` | `None` | Points held fixed (fem, pbd, cloth, cable). |
| `attach` | `None` | Points tied to rigid bodies, as `[(selector, name), ...]` (fem, pbd, cloth, cable). |
| `couple` | `None` | SPH only: the rigid bodies the liquid pushes and is pushed by. |
| `domain` | `None` | MPM and SPH only: the world box `((x0, y0, z0), (x1, y1, z1))` of the MPM grid or the SPH container. |
| `**options` | | Keywords of the kind (see Kind keywords). |

Give exactly one of `shape`, `mesh`, `file`, `tets` and `points`. Mass always comes from the material's
density, never from the resolution.

Every refusal is an `ns.errors.SceneError` (also a `ValueError`) whose message says what to do instead. A
mesh format or tetrahedralizer that needs a missing optional package raises `ns.errors.DependencyError`
(also an `ImportError`).

## Kinds

| Kind | What it simulates | Sources | Solver |
|---|---|---|---|
| `"mpm"` | Material point method: elastic solids, liquid, plastic, sand | `shape`, `mesh`, `points` | [MPM](../topics/mpm.md) |
| `"sph"` | Particle liquid (weakly compressible SPH) | `shape`, `mesh`, `points` | [SPH](../topics/sph.md) |
| `"pbd"` | Position-based solids, cloth and free particles | `shape`, `mesh`, `file`, `tets` (`PbdElastic`), `points` (`PbdParticles`) | [PBD](../topics/pbd.md) |
| `"fem"` | Tetrahedral finite elements | `shape`, `mesh`, `file`, `tets` | [FEM](../topics/fem.md) |
| `"cloth"` | Triangle membrane with hinge bending | `shape`, `mesh` | [Cloth](../topics/cloth.md) |
| `"cable"` | Point masses joined by segments along a path | `shape` (a `Polyline`) | [Cables](../topics/cable.md) |

All bodies of one kind share one solver: one MPM grid, one SPH liquid, one cloth model, one cable grid. Some
values must therefore agree between bodies of a kind (for example the cloth stiffness or the SPH viscosity);
the build names the values that differ.

## Shapes

Every shape is a frozen dataclass in its own frame, centred at the origin, in metres. The placement maps local
points to the world: `world = R @ (scale * local) + pos`.

| Shape | Arguments | Used by |
|---|---|---|
| `ns.deformables.Box` | `size` (full edge lengths; one number makes a cube) | every solid kind |
| `ns.deformables.Sphere` | `radius` | every solid kind |
| `ns.deformables.Ellipsoid` | `radii` (three semi-axes) | every solid kind |
| `ns.deformables.Cylinder` | `radius`, `length` (along local z) | every solid kind |
| `ns.deformables.Capsule` | `radius`, `length` (of the straight part, along local z) | every solid kind |
| `ns.deformables.Mesh` | `vertices`, `faces`; `Mesh.load(path, scale=1.0)` | every solid kind (closed mesh), cloth |
| `ns.deformables.Sheet` | `size` (two edge lengths), `normal_axis="z"` | cloth, PBD cloth |
| `ns.deformables.Polyline` | `points` (n >= 2, 3); `Polyline.line(start, end)` | cable |

A cloth body also takes a solid shape: it becomes the closed surface of that shape (a closed cloth shell).

## Mesh files and tetrahedral files

`mesh=` takes surface meshes only:

- OBJ and STL (ASCII and binary) are read with NumPy alone.
- PLY, GLB, GLTF, OFF and every other format need the optional package `trimesh` (`pip install trimesh`).
  When `trimesh` is installed it reads every surface file, OBJ and STL included.
- `mesh=` also takes an `ns.deformables.Mesh` or a `(vertices, faces)` pair of arrays.

Tetrahedral files go through `file=`, for fem bodies and PBD solids (`PbdElastic`):

- Gmsh `.msh` (ASCII, format 2.2 and 4.1, 4-node tetrahedra);
- legacy VTK `.vtk` (ASCII `UNSTRUCTURED_GRID`, tetrahedron cells);
- TetGen `.node` + `.ele` pairs (either file may be given; the other is found beside it).

A tetrahedral file passed to `mesh=` is refused with a message that points to `file=`. A tetrahedral file is
used as it is, so `resolution` must be `None` with `file=`. Files in other units take `scale=`; a file in
millimetres wants `scale=1e-3`.

The readers are public: `ns.deformables.load_surface(path, *, scale=1.0)` returns `(vertices, faces)` and
`ns.deformables.load_tets(path)` returns `(nodes, tets)`, both as float64 coordinates and zero-based int64
indices.

## Arrays and USD stages

Two sources take arrays as they are, with no sampling:

- `tets=`: a tetrahedral mesh, for fem bodies and PBD solids (`PbdElastic`). Give the layout that
  `ns.usd.tet_meshes(path)` returns (anything with `points` `(n, 3)` and `tets` `(m, 4)`), or a
  `(nodes, tets)` pair with zero-based node indices, such as the result of `ns.deformables.load_tets`. It is
  used as given, so `resolution` must be `None`. Every node must be a corner of a tetrahedron (a node no
  tetrahedron uses is refused), so node rows and index selectors follow the arrays. The body has one material: per-tetrahedron
  material ids of a stage are not used.
- `points=`: particle positions, for mpm and sph bodies and `PbdParticles`. Give the list that
  `ns.usd.particles(path)` returns (its sets are joined in order), one set, or an `(n, 3)` array. `sampler`
  and `seed` do not apply. Each particle stands for `spacing**3` of volume; the spacing is `resolution` when
  given, else the median of the stage's positive `widths`, else the median distance from each point to its
  nearest neighbour. Per-point velocities of a stage are not used: give `velocity=` or call
  `set_velocities` after the build.

`pos`, `quat` and `scale` place both sources as they place a shape.

```python
# scene: an ns.Scene; nd: neuron_sim.deformables; beam.usda and water.usda: your own files
beam = scene.add_deformable("fem", tets=ns.usd.tet_meshes("beam.usda"), material=nd.FemElastic(),
                            pos=(0.0, 0.0, 0.5))
water = scene.add_deformable("sph", points=ns.usd.particles("water.usda"), material=nd.SphLiquid())
```

`ns.deformables.point_particles(points, spacing=None)` is the sampler behind `points=`: it returns the
particles with their volumes, measuring the spacing as above when it is not given.

## Samplers and resolution

`resolution` is the sampling spacing in metres in the world, for every kind: a `scale=` stretches the shape,
not the spacing. What it means depends on the kind:

| Kind | `resolution` is | Default when `None` |
|---|---|---|
| mpm | particle spacing | smallest extent of the placed shape / 8 |
| sph | particle spacing | shortest side of the scaled bounding box / 10 |
| pbd, `PbdElastic` | voxel (cube) edge | smallest extent / 6 |
| pbd, `PbdCloth` | edge length | largest extent / 20 |
| pbd, `PbdParticles` | particle spacing | smallest extent / 10 |
| fem | voxel (cube) edge | smallest world extent / 6 |
| cloth | edge length | largest extent / 20 |
| cable | segment length | placed length / 20 |

How each source is sampled:

- **Particles** (mpm, sph, `PbdParticles`): `sampler="grid"` keeps the centres of a regular grid of pitch
  `resolution` inside the shape; each particle stands for `resolution**3`. `sampler="poisson"` places
  Poisson-disk points no closer than `resolution`, seeded by `seed`, and shares the shape's volume equally.
- **Tetrahedra** (fem, `PbdElastic`): the default `tetrahedralizer="voxel"` needs only NumPy. It fills the
  shape with cubes of edge `resolution` and splits each cube into six tetrahedra along its main diagonal (the
  Kuhn split). The tetrahedron edges run from `resolution` up to `sqrt(3) * resolution`, and the boundary is a
  staircase at that resolution. `tetrahedralizer="tetgen"` and `"tetwild"` mesh the shape's surface with the
  optional packages `tetgen` or `pytetwild`.
- **Surfaces** (cloth, `PbdCloth`): a `Sheet` gives a regular grid of triangles, a solid its closed surface,
  and a `Mesh` its own triangles (resolution does not apply to a mesh).
- **Paths** (cable): the polyline is resampled at equal arc length; both end points are kept.

The samplers are public too, in the shape's local frame: `ns.deformables.sample_particles(shape, spacing, *,
sampler="grid", seed=0)`, `ns.deformables.tetrahedralize(shape, spacing, *, method="voxel")`,
`ns.deformables.tet_mesh(nodes, tets, *, tolerance=None)`, `ns.deformables.surface_mesh(shape_or_arrays, spacing=None)`,
`ns.deformables.cable_path(polyline, spacing)` and `ns.deformables.surface_points(shape, spacing)`.

## Kind keywords

The `**options` of `add_deformable`. Any other keyword is refused with the list of valid ones.

| Kind | Keyword | Default | What it does |
|---|---|---|---|
| mpm | `grid_spacing` | `None` | Grid node spacing in metres; `None` is twice the smallest particle spacing. |
| mpm | `wall_friction` | `0.3` | Coulomb friction of the six walls of the grid domain. |
| sph | `walls` | `"box"` | `"box"`: the five faces of the domain box (the top is open); `"none"`: no box. |
| sph | `smoothing` | `2.0` | Support radius in particle spacings; must be above 1. |
| sph | `step` | `None` | SPH step: `None` picks it by size (cpu warns when it switches); `"all-pairs"` or `"cell-sorted"` forces one. |
| fem, pbd | `tetrahedralizer` | `"voxel"` | `"voxel"`, `"tetgen"` or `"tetwild"`. |
| cloth | `weight` | `True` | Apply the scene gravity to the cloth (the `cloth_mass_load` term, on the Sim's device). |
| cable | `max_stretch` | `0.0` | Strain the cable may stretch beyond its rest length. |

## Materials and devices

Materials are small frozen dataclasses in SI units, checked when they are made: a value that is not a finite
real number, a negative value, a zero where a positive value is needed, or a Poisson ratio outside `[0, 0.5)`
raises `SceneError`. Each class has three class attributes: `kind`, `devices` and `model` (a short name used in
messages). `devices` holds the device names as `Sim.device` gives them, so `sim.device in
nd.MpmLiquid.devices` asks whether a material runs on a Sim's device. `MpmLiquid`, `MpmPlastic` and `MpmSand` run
the host MPM advance with their stress model, whose stages launch their kernels on the simulator and trainium;
their frame keeps one environment per SBUF partition (the wide, bricked and streamed steps for large scenes are
`MpmElastic`'s).

| Class | Kind | Model | Devices |
|---|---|---|---|
| `ns.deformables.MpmElastic` (default) | mpm | Saint Venant-Kirchhoff | cpu, simulator, trainium |
| `ns.deformables.MpmLiquid` | mpm | compressible Newtonian fluid | cpu, simulator, trainium |
| `ns.deformables.MpmPlastic` | mpm | small-strain J2 plasticity, deviatoric only | cpu, simulator, trainium |
| `ns.deformables.MpmSand` | mpm | cohesionless Drucker-Prager with a tension cutoff | cpu, simulator, trainium |
| `ns.deformables.SphLiquid` (default) | sph | weakly compressible liquid, linear equation of state | cpu, simulator, trainium |
| `ns.deformables.FemElastic` (default) | fem | Saint Venant-Kirchhoff with material damping | cpu, simulator, trainium |
| `ns.deformables.FemPlastic` | fem | small-strain J2 plasticity (history advance) | cpu, simulator |
| `ns.deformables.FemViscoelastic` | fem | Maxwell branch beside a StVK solid (history advance) | cpu, simulator |
| `ns.deformables.PbdElastic` (default) | pbd | distance rows along the tetrahedron edges | cpu, simulator, trainium |
| `ns.deformables.PbdCloth` | pbd | edge, triangle-area and bending distance rows | cpu, simulator, trainium |
| `ns.deformables.PbdParticles` | pbd | free particles, no rows | cpu, simulator, trainium |
| `ns.deformables.Cloth` (default) | cloth | StVK membrane, hinge bending, air drag | cpu, simulator, trainium (with or without weight) |
| `ns.deformables.Cable` (default) | cable | axial spring-damper, hinge bending, relaxing branch | simulator, trainium |

The fields and defaults of each class:

| Class | Fields (defaults) |
|---|---|
| `MpmElastic` | `youngs_modulus=3e5` Pa, `poisson_ratio=0.2`, `density=1000.0` kg/m^3 |
| `MpmLiquid` | `bulk_modulus=2e5` Pa, `viscosity=1e-3` Pa s, `density=1000.0` |
| `MpmPlastic` | `youngs_modulus=3e5`, `poisson_ratio=0.2`, `density=1000.0`, `yield_stress=1e4` Pa, `hardening=0.0` Pa |
| `MpmSand` | `youngs_modulus=3e5`, `poisson_ratio=0.3`, `density=1600.0`, `friction=0.6` |
| `SphLiquid` | `rest_density=1000.0` kg/m^3, `stiffness=1e4` m^2/s^2, `viscosity=0.0` Pa s |
| `FemElastic` | `youngs_modulus=1e5`, `poisson_ratio=0.3`, `density=1000.0`, `bulk_damping=0.0`, `shear_damping=0.0` Pa s |
| `FemPlastic` | `youngs_modulus=1e5`, `poisson_ratio=0.3`, `density=1000.0`, `yield_stress=1e4`, `hardening=0.0` |
| `FemViscoelastic` | `youngs_modulus=1e5`, `poisson_ratio=0.3`, `density=1000.0`, `branch_youngs_modulus=5e4`, `relaxation_time=0.1` s |
| `PbdElastic` | `density=1000.0`, `stretch_compliance=1e-6` m/N, `iterations=10`, `substeps=1`, `mode="compliant"` (or `"distance"`) |
| `PbdCloth` | `areal_density=0.2` kg/m^2, `stretch_compliance=1e-7`, `area_compliance=1e-6`, `bend_compliance=1e-4`, `iterations=10`, `mode="mixed"` |
| `PbdParticles` | `density=1000.0`, `mode="distance"` |
| `Cloth` | `youngs_modulus=1e3` N/m (membrane), `poisson_ratio=0.3`, `areal_density=0.2`, `bending_stiffness=1e-4` N m, `damping=0.0`, `air_density=0.0`, `drag_normal=1.0`, `drag_tangent=0.0` |
| `Cable` | `stiffness=1e3` N (EA), `damping=1.0` N s, `bending_stiffness=1e-3` N m^2 (EI), `linear_density=0.1` kg/m, `transient_stiffness=0.0` N, `relaxation_time=1.0` s |

Each class docstring says how its values become the inputs of the step (`help(nd.Cloth)`). Building a scene
on a device a material does not run on raises `SceneError` naming the material and the devices it runs on.

Models the steps do not implement are listed, with the reason, in `ns.deformables.NOT_AVAILABLE`: corotated
and Neo-Hookean elasticity (mpm, fem), snow and muscle on MPM, muscle on FEM (a term of `ns.fem.Options`), a
position-based liquid, and the divergence-free SPH solver (`ns.sph.Options(pressure="dual")` is the
velocity-divergence projection). `ns.deformables.materials.lame` and `ns.deformables.materials.bulk` convert a
Young's modulus and a Poisson ratio.

## Pins, attachments and coupling

`pin=` and the selector of each `attach=` entry pick points of the body. A selector is one of:

- a boolean mask of shape `(count,)`;
- a list of point indices, for example `pin=[0]` for the first node of a cable;
- a function of the `(n, 3)` world points that returns a boolean mask, for example
  `pin=lambda p: p[:, 1] > 0.49`;
- a world box `((x0, y0, z0), (x1, y1, z1))`, boundary included.

A selector that picks no point is refused.

- `pin=` holds points fixed (fem, pbd, cloth, cable). Pinned points start at rest whatever `velocity=` says.
  MPM and SPH particles cannot be pinned.
- `attach=[(selector, name), ...]` ties points to a rigid body through a coupling link (fem, pbd, cloth,
  cable). `name` is an entity of the scene or a model body name. The tie is fixed in the body at the scene's
  initial pose. The world body is refused: use `pin=` for points that do not move.
- `couple=` is for SPH only: `True` or `"all"` couples the liquid with every rigid body, a name or a list of
  names with those bodies. Without it a liquid meets only the scene's static geoms and its container.

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

scene = ns.Scene(dt=5e-4)
payload = scene.add_box((0.1, 0.1, 0.05), name="payload", pos=(0.0, 0.0, 0.375), mass=0.5)
top = ((-0.1, -0.1, 0.59), (0.1, 0.1, 0.61))           # world boxes around the top and bottom faces
bottom = ((-0.1, -0.1, 0.39), (0.1, 0.1, 0.41))
block = scene.add_deformable("fem", nd.Box((0.1, 0.1, 0.2)), name="block",
                             material=nd.FemElastic(youngs_modulus=5e4, poisson_ratio=0.3, density=500.0),
                             pos=(0.0, 0.0, 0.5), resolution=0.05,
                             pin=top, attach=[(bottom, "payload")])
```

This is the scene of `examples/tutorials/05_soft_and_rigid.py`.

Rules for rigid bodies (each refusal says what to do instead):

- One scene steps one coupling link, so only one deformable kind may couple or attach to rigid bodies.
  Such a scene takes no `ns.coupling.Options` of its own.
- A scene with deformable bodies of a kind takes no `ns.<kind>.Options` of that kind: the bodies fill it.
- An MPM body meets only the walls of its grid domain and the scene's ground planes. `couple=` is refused for
  MPM: the MPM-rigid coupling step applies no gravity and no stress model to the particles.
- `couple=` (the SPH-rigid link) needs the Euler integrator, no constraints between rigid bodies (no possible
  contact between rigid geoms, no equality, no joint or tendon limit, no friction loss), bodies that hang
  directly from the world, no mocap body (so no camera in the scene), principal inertia axes aligned with
  the body frames and at least one degree of freedom.
- PBD `attach=` needs a float32 simulation, the Euler integrator, no actuator activation state and bodies that
  hang directly from the world, with their centre of mass at the body origin and either a free joint or no
  joint (a fixed support). Mocap bodies are refused, and a free body must carry no other bodies and have a
  mass. It is refused on trainium. Next to `ns.randomize.Options` or
  `ns.rigid.Options(body_override=True)` the tied bodies turn about their drawn centre of mass with the drawn
  mass and inertia.
- Cloth `attach=` moves every cloth body of the scene onto the cloth-rigid link, which has no weight term: every
  cloth body then needs `weight=False` (or zero gravity).
- Only plane and primitive geoms are surfaces for deformable bodies. Mesh, height-field and SDF geoms are not
  felt (an SPH build skips them with a warning).

### Measuring an attachment

The handle tells how well each `attach=` entry holds:

- `entity.attachments` gives the entries in the order given, as `(bool mask (count,), name)`; it works
  before the build.
- `entity.attachment_gaps(env_ids=None, *, refresh=False)` gives one `(n, k)` array per entry: the distance
  in metres from each attached point to the point of its rigid body it was tied to at build. A gap near zero
  means the link holds the point; a growing gap means it stretches. Body poses are those of the last
  kinematics pass; `refresh=True` runs `sim.forward()` first. A body without `attach=` returns `()`.

```python
# scene, block: the scene of the snippet above
sim = scene.build(nenv=4, device="cpu")
sim.step(200)
(gap,) = block.attachment_gaps(refresh=True)       # (4, k): the bottom face against the payload
print(gap.max(axis=1))
```

The [coupling page](../topics/coupling.md) shows the links behind `attach=` and `couple=`.

## The DeformableEntity handle

`add_deformable` returns an `ns.DeformableEntity`. After `scene.build`, `sim.entity(name)` and
`scene.entity(name)` return the same object.

Available at once:

| Member | What it gives |
|---|---|
| `name`, `kind`, `material` | The entity name, the kind and the material it was built with. |
| `count` | Number of points: particles, nodes or vertices. |
| `rest_positions` | `(count, 3)` float64 world positions as built (a copy). |
| `edges`, `faces`, `tets` | `(e, 2)`, `(m, 3)`, `(t, 4)` index arrays, or `None` where the body has none. |
| `pinned` | Bool `(count,)`: the points `pin=` fixed. |
| `attachments` | The `attach=` entries, `(bool mask (count,), name)` each (copies). |
| `bound` | Whether the handle is bound to a Sim. |

After `scene.build` (before it they raise `ns.errors.NotBuiltError`):

| Method | What it does |
|---|---|
| `get_positions(env_ids=None)` | Positions `(n, count, 3)`, m, world frame. |
| `get_velocities(env_ids=None)` | Velocities `(n, count, 3)`, m/s. |
| `set_positions(positions, env_ids=None)` | Write positions `(n, count, 3)` or `(count, 3)` for the following steps. |
| `set_velocities(velocities, env_ids=None)` | Write velocities `(n, count, 3)`, `(count, 3)` or `(3,)`. |
| `get_pos(env_ids=None)` | Centroid of the points `(n, 3)` (not mass weighted). |
| `get_vel(env_ids=None)` | Mean velocity `(n, 3)` (not mass weighted). |
| `attachment_gaps(env_ids=None, *, refresh=False)` | Distance of each attached point from its tie point, one `(n, k)` array per `attach=` entry (see Measuring an attachment). |
| `advance(n=1)` | Step the Sim `n` times with the host work every deformable body needs after a step. |

`n` is `len(env_ids)`, or `sim.nenv` when `env_ids` is `None`. Getters return new arrays in the Sim dtype.

Some writes are not available. Each raises `NotImplementedError` with a message that says what to do instead:

- cloth: positions can be set on trainium only, and not on a cloth attached to rigid bodies; velocities
  cannot be set (use `velocity=` of `add_deformable`);
- cable: neither positions nor velocities, node by node: a cable takes a new frame target
  (`sim.solver("cable").write(target=...)`).

## When to use `scene.step` or `advance`

Every scene may use `sim.step(n)`; each step starts from the last commit on every device. Only one body needs
host work between steps: a cable that is not tied to rigid bodies, which binds its next frame. `sim.step(n)`
binds it from the last commit before a step when no `sim.solver("cable").write` did (on the simulator it then
runs one step at a time), and `scene.step(n)` and `entity.advance(n)` run one step at a time with the bind after
each. Both give the same cable.

For every other scene, including one whose cable is tied to rigid bodies with `attach=`, `scene.step(n)` and
`advance(n)` are one `sim.step(n)` call.

A scene with a cable that binds frames also skips the warm-up step of `scene.build`.

## FEM tables

The tables of the tetrahedral step are public, for Sims you build by hand with `ns.fem.Options`:

| Function | What it returns |
|---|---|
| `ns.deformables.fem_mesh(nodes, tets, materials, material_index=None, *, node_id=None, element_id=None, material_key=None, dtype=np.float32)` | The shared mesh and material table that `ns.fem.Options` takes: every `ns.fem.MODEL_FIELDS` array plus the sizes `nnode`, `ntet`, `nmaterial`. |
| `ns.deformables.fem_state(mesh, nenv, dtype, **fields)` | An `ns.fem.FemData` with every `ns.fem.FIELDS` array zero-filled (identity fields -1), and the given fields copied in. |
| `ns.deformables.fem_tables(nodes, tets, materials, material_index=None, *, nenv=1, dtype=np.float32, fixed=None, velocity=None, acceleration=(0.0, 0.0, -9.81), dt=1/500)` | `(mesh, state)` for a body at rest at its reference nodes: lumped masses, gravity, fixed nodes. The pair passes the step's own check. |

`materials` is one FEM material or a list of them; elastic and history materials cannot be mixed. Each
tetrahedron gives a quarter of `density x volume` to each corner. The [FEM page](../topics/fem.md) shows a Sim
built from these tables, and `examples/fem/beam.py` compares them with what `add_deformable` built.

## Optional packages

None of these is needed by the default path:

- `trimesh`: surface mesh formats other than OBJ and STL (PLY, GLB, GLTF, OFF, ...).
- `tetgen`: `tetrahedralizer="tetgen"`.
- `pytetwild`: `tetrahedralizer="tetwild"`.

Install them with pip. Without them the call raises `ns.errors.DependencyError` naming the package.

## Examples

Run from the repository root:

| Example | Command |
|---|---|
| `examples/mpm/jelly_on_ground.py` | `python examples/mpm/jelly_on_ground.py` |
| `examples/sph/liquid_in_box.py` | `python examples/sph/liquid_in_box.py --steps 1200` |
| `examples/pbd/elastic_bar.py` | `python examples/pbd/elastic_bar.py` |
| `examples/fem/beam.py` | `python examples/fem/beam.py --resolution 0.025 --steps 4000` |
| `examples/cloth/hanging_cloth.py` (cpu, simulator) | `python examples/cloth/hanging_cloth.py` |
| `examples/cable/cable_hang.py` (simulator, trainium) | `python examples/cable/cable_hang.py` |
| `examples/coupling/liquid_and_ball.py` | `python examples/coupling/liquid_and_ball.py --no-compare` |
| `examples/tutorials/05_soft_and_rigid.py` | `python examples/tutorials/05_soft_and_rigid.py` |

## Limits

- Only one deformable kind per scene may couple or attach to rigid bodies.
- MPM meets only its grid walls and the ground planes; MPM and SPH particles cannot be pinned or attached.
- PBD, FEM, cloth and cable bodies have no contact with the ground or with rigid geoms; they meet rigid bodies
  only through `attach=`.
- Cloth and cable run in float32 only. A cable has no cpu step.
- `FemPlastic` and `FemViscoelastic` get no gravity (a warning says so) and run on cpu and the simulator.
- PBD `attach=` is refused on trainium.
- Attachment anchors and the MPM contact and SPH boundary tables are set up from the scene's initial pose.
- MuJoCo flex bodies in a model file are refused: use `scene.add_deformable`.
