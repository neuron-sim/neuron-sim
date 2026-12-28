# FEM

The finite element method (topic `ns.fem`) advances a tetrahedral mesh. This page covers what the FEM step
simulates, how to switch it on, its state, its terms, queries and tools, and where it runs.

## What it simulates

- Elastic solids: Saint Venant-Kirchhoff (StVK) with material damping, under gravity (`FemElastic`).
- Material history: small-strain J2 plasticity and a Maxwell viscoelastic branch (`Options(history=True)`).
- Loads as terms before the step: surface pressure and traction, fibres, cavities, foundations, drag, Rayleigh
  damping, moving frames.
- Heat as terms after the step: conduction, convection, radiation, phase change, thermoelastic work.
- Other stress laws, node updates and whole advances (thermal strain, creep, implicit steps).
- Ties to rigid bodies through the FEM-rigid link (`attach=`).

## How to switch it on

The short way is a scene body:

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

scene = ns.Scene(dt=2e-4)
beam = scene.add_deformable("fem", nd.Box((0.4, 0.05, 0.05)), name="beam",
                            material=nd.FemElastic(youngs_modulus=1e6, poisson_ratio=0.3, density=1000.0),
                            pos=(0.0, 0.0, 0.5), resolution=0.025,
                            pin=lambda p: p[:, 0] < -0.199)                # the -x face
sim = scene.build(nenv=4, device="cpu")
sim.step(1000)
lowest = beam.get_positions()[:, :, 2].min(axis=1)    # (4,) lowest node height, m
```

`device="cpu"` is the reference device (`"reference"` is also accepted). The FEM keyword of `add_deformable`
is `tetrahedralizer` (`"voxel"`, `"tetgen"` or `"tetwild"`); `resolution` is the voxel edge. A body also comes
from a surface mesh (`mesh=`), a tetrahedral file (`file=`) or tetrahedral arrays such as a USD `TetMesh`
(`tets=ns.usd.tet_meshes(path)`). All FEM bodies of a scene share one mesh. See
[Deformable bodies](../guide/deformables.md).

The full form is `ns.fem.Options(mesh, state, ...)`. `ns.deformables.fem_tables` builds both from arrays:

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

XML = """<mujoco><option timestep="0.0002"/>
<worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>"""

bar = nd.tetrahedralize(nd.Box((0.4, 0.05, 0.05)), 0.025)            # a TetMesh in the box's frame
mesh, state = nd.fem_tables(bar.points, bar.tets, nd.FemElastic(youngs_modulus=1e6), nenv=4,
                            fixed=bar.points[:, 0] < -0.199, dt=2e-4)
sim = ns.Sim(XML, nenv=4, device="cpu")
sim.attach(ns.fem.Options(mesh, state, terms=(ns.ops.Use("fem_rayleigh_loss", alpha=0.1, beta=1e-4),)))
sim.step(100)
position = sim.solver("fem").read("position")["position"]           # (4, nnode, 3)
```

| Field | Default | What it does |
|---|---|---|
| `mesh` | (required) | The shared mesh and material table: sizes `nnode`, `ntet`, `nmaterial` and one array per `ns.fem.MODEL_FIELDS` spec. |
| `state` | (required) | An `ns.fem.FemData(nenv, dtype, ...)` with one array per `ns.fem.FIELDS` spec. |
| `history` | `False` | The mixed viscoelastic and J2 advance instead of the elastic one. |
| `terms` | `()` | Operators that run before or after every step. |
| `stress` | `None` | An operator that replaces the StVK stress of the elastic advance. |
| `nodal` | `None` | An operator that replaces the node update of the elastic advance. |
| `advance` | `None` | An operator that replaces the whole elastic advance. |
| `partitions` | `None` | Partitions per environment on device: `None` or 1 one partition, 128 wide or streamed. |

## State

`sim.solver("fem")` reads and writes the FEM state:

- `read(*fields, env_ids=None)` returns fields by name, for example `position`, `velocity`, `temperature`,
  `nodal_mass` and `inv_mass`.
- `write(env_ids=None, **fields)` replaces declared fields for the following steps, whole batch (`env_ids`
  must stay `None`); for example `velocity`, or `acceleration` (the body acceleration, elastic advance only).
  The term state (`ns.fem.TERM_FIELDS`, with `external_force`) is declared only when a load term, a term
  with term state or a `stress`, `nodal` or `advance` option is selected; then `write(external_force=...)`
  loads the next step. Without one, `external_force` is not a field and the write raises `ValueError`.
- `reset(env_ids=None)` restores environments.

Some term constants only give a term field its starting value and are read once, at attach
(`ns.fem.Solver.TERM_SEEDS`). `sim.configure` refuses them with `OptionsError`; write the term field instead:

| Term | Constant | Term field to write |
| --- | --- | --- |
| `fem_active_fiber` | `ctrl` | `fiber_ctrl` |
| `fem_chamber_heat` | `internal_energy`, `previous_volume` | `gas_energy`, `gas_volume` |
| `fem_open_interface_heat` | `opening`, `damage` | `interface_opening`, `interface_damage` |
| `fem_phase_enthalpy` | `plateau_fraction` | `enthalpy` |

Some term constants also set the size of a term field when the topic is attached
(`ns.fem.Solver.TERM_SIZES`). `sim.configure` accepts a new value with the same count and refuses, with
`OptionsError`, one that changes it; attach the term again for a new count:

| Term | Constants | Count they fix |
| --- | --- | --- |
| `fem_chamber_heat` | `cavity` | cavities (`nfem_cavity`) |
| `fem_open_interface_heat` | `nodes_a`, `nodes_b` | point pairs (`nfem_pair`) |
| `fem_relaxation_heat` | `branch_lambda`, `branch_mu`, `tau` | Maxwell branches (`nfem_branch`) |

With attachments the bodies are advanced by the FEM-rigid link, and `sim.solver("coupling")` reads and writes
`position` and `velocity`. A body handle uses whichever solver advances it.

## Terms, queries and tools

Typical ones:

- `ns.ops.Use("fem_surface_load", faces=..., pressure=..., traction=...)`: pressure and traction on boundary
  faces, before every step.
- `ns.ops.Use("fem_rayleigh_loss", alpha=..., beta=...)`: Rayleigh damping force, before every step.
- `ns.ops.Use("fem_heat_transfer", conductivity=..., heat_capacity=..., heat_flux=..., convection=...,
  ambient=...)`: explicit heat conduction, after every step.
- `ns.ops.Use("fem_interface_heat", points_a=..., face_a=..., points_b=..., face_b=..., capacity=...,
  resistance=..., active=..., fraction=None)`: heat exchange across a contact resistance between two boundary
  patches, after every step. `fraction` is the share of each face a pair carries: None (the default) for equal
  shares among the samples bound to a face, a scalar or one `(pair,)` array for both sides, or a tuple
  `(fraction_a, fraction_b)` for each side's own.
- `sim.query("fem_stable_step", max_substeps=..., safety=...)`: the stable explicit step and substep plan of
  the elastic material.
- `sim.query("fem_stress_recovery", owner=..., weights=..., normal=...)`: Cauchy stress at elements, nodes and
  surface points. The Green strain, the StVK stress and the recovery run on the Sim's device (kernels on the
  simulator and trainium); the deformation gradient and the first Piola stress have no kernel of their own and
  run their NumPy references.
- `sim.tool("fem_restart", action=..., saved=..., reset=...)`: checkpoint export and restore.

The full list, with the status of each operator: [operator catalogue](../operators/fem.md).

The constants of `fem_active_fiber`, `fem_chamber_heat`, `fem_heat_transfer`, `fem_interface_tie`,
`fem_open_interface_heat`, `fem_phase_enthalpy`, `fem_rayleigh_loss` and `fem_surface_load` are checked when the
options are attached and by `sim.configure`: a bad value raises `ns.errors.OptionsError` naming the term and the
constant.

## Devices

- The elastic step runs on cpu, the simulator and trainium. `FemElastic` runs on all three.
- `history=True` (`FemPlastic`, `FemViscoelastic`) runs on cpu and the simulator only; trainium raises
  `NotImplementedError`.
- Load terms (they add to `external_force`), terms that keep term state (`ns.fem.TERM_FIELDS`), and the
  `stress`, `nodal` and `advance` options need the host advance: on cpu, and on the simulator, where the
  advance runs on the host and the terms and options launch their kernels in the simulator. Trainium refuses
  them. `fem_linear_implicit` has no array-level kernel entry: on the simulator its kernel is built for the rest
  mesh and the round count and launched port by port.
  The `fem_thermal_clock` kernel shares one element density across the environments of a launch, so in the
  simulator the advance launches it once per distinct density row; environments with the same density share
  a launch.
  The rest of the host advance (viscous force, StVK stress, mass load, node update) is the NumPy reference.
- The heat terms that read and write only `temperature` and the other `ns.fem.FIELDS`
  (`fem_aniso_conduction`, `fem_damping_heat`, `fem_heat_transfer`, `fem_implicit_heat`,
  `fem_interface_heat`, `fem_surface_convection`, `fem_surface_radiation`, `fem_thermal_boundary`,
  `fem_volume_heat`) run on all three devices.
- The FEM-rigid link behind `attach=` runs on all three devices. For a mesh beyond one SBUF partition it runs
  on the reference device and, up to the wide path's bound, on the simulator; trainium refuses it.

## Examples

- `examples/fem/beam.py`: a beam pinned at one face sags under gravity; it also rebuilds the tables with
  `nd.fem_tables`. Run `python examples/fem/beam.py --resolution 0.025 --steps 4000`. `--large` builds a beam
  of 52,728 tetrahedra, which runs on the wide path on the simulator and trainium:
  `python examples/fem/beam.py --large --device simulator --nenv 1 --steps 200`.
- `examples/tutorials/05_soft_and_rigid.py`: a soft block holds a rigid box through `attach=`, measured with
  `attachment_gaps()`. Run `python examples/tutorials/05_soft_and_rigid.py`.

## Limits

- The step is explicit: a stiff or finely meshed body needs a small time step. The build warns when a body's
  shortest edge is crossed by sound in less than one step.
- `FemPlastic` and `FemViscoelastic` get no gravity and no material damping, and use small strains (a large
  rotation reads as strain). A warning says so.
- Elastic and history materials cannot share a scene: the step runs one advance for the whole mesh.
- A FEM body has no contact with the ground or with rigid geoms; it meets rigid bodies only through `attach=`.
- With the voxel split the boundary is a staircase at the resolution.
- Size on the simulator and trainium: `scene.build` picks the path of the elastic step by size. It sets
  `ns.fem.Options(partitions=128)` for the wide path. Options made by hand keep today's kernels unless they
  give `partitions=128` themselves: elastic advance only (no history, terms or step options), without
  `ns.envs_per_partition` above 1. With 128 a mesh too large for the wide path takes the streamed path, and
  one too large for that fails with `CapacityError` when the options are attached.
- One partition per environment: a mesh whose step fits one SBUF partition of 212,984 bytes keeps today's
  kernels, so up to 128 environments share one launch. The step copies each output out as soon as it is final
  and frees every table after its last use. On the simulator the one fused step kernel declares 492 bytes per
  tetrahedron and 128 per node. On trainium the step runs as four kernels one after the other, and the
  largest, the material stage, declares 372 bytes per tetrahedron. So a 0.1 x 0.1 m voxel bar at 0.05 m fits
  up to 384 tetrahedra (0.8 m long) on the simulator and 552 (1.15 m long) on trainium. The count is the SBUF
  the kernels declare, a little stricter than their build.
- The wide path: a larger elastic mesh is spread over the 128 partitions of a launch, one environment per
  launch, and the matrix engine moves values between the elements and the nodes. The environments of a scene
  then run one launch after another. The simulator runs the same four stage kernels as trainium. Each device
  decides by its own one-partition count, so a mesh between the two limits, such as a 0.85 m bar at 0.05 m
  (408 tetrahedra), is wide on the simulator and one partition on trainium. The largest
  stage needs 372 bytes in each partition per 128 tetrahedra, so up to 73,216 tetrahedra fit (fewer once the
  mesh has more than about 86,000 nodes). The node sums add in the matrix engine's order, so the wide path
  matches the reference device to float32 rounding, not bit for bit. The wide path has not yet been run on
  the simulator or a chip.
- What runs on the wide path: the elastic advance with its body load (gravity, and
  `sim.solver("fem").write(acceleration=...)`), its material damping (`bulk_damping`, `shear_damping`) and the
  stress state it writes. Resetting some environments (`sim.reset(env_ids=...)`) restores their rows on both
  devices. On the simulator, nodes attached to a rigid body (`attach=`) run there too: the FEM-rigid link keeps
  its links and the bodies whole in every partition and meets the mesh nodes on the matrix engine. A scene with
  more attached nodes than that fits (each partition holds every link) is refused with the bytes.
- What keeps one partition and is refused on the wide path with the reason: FEM terms
  (`ns.fem.Options(terms=...)`), the step options (`stress`, `nodal`, `advance`), the link's heat term
  (`fem_rigid_heat`), `temperature` and variants, and `attach=` on trainium, whose link program reads the rigid
  bodies (one partition per environment) and the wide FEM fields in one program, which the runtime cannot mix
  yet.
- The streamed path: an elastic mesh too large for the wide path, without `attach=`, keeps its fields in
  device memory (HBM) and five stage kernels pass them through SBUF a few rows at a time, so the SBUF it needs
  no longer grows with the mesh. `scene.build` picks it and still sets `partitions=128`. Values equal the wide
  path's (node sums up to the sign of a zero sum). Gravity, damping and partial reset run as on the wide path;
  `attach=`, history materials, FEM terms and step options do not. Not yet run on the simulator or a chip.
- Streamed path, device memory: about 824 bytes per tetrahedron and 184 per node for each environment, plus
  about 200 bytes per tetrahedron of mesh tables once, against about 12 GiB per NeuronCore (an estimate). The
  0.4 x 0.1 x 0.1 m box at 6.25 mm (98,304 tetrahedra) fits up to 152 environments; one environment of about
  12 million tetrahedra fits.
- Streamed path, mesh order: each group of rows reads a window of neighbouring rows that must fit one
  partition. The voxel mesher numbers neighbours close; a voxel cross-section beyond about 100 x 100 cells, or
  a mesh numbered at random, is refused with the window sizes. Time grows with the mesh: the groups run one
  after another, one launch per environment.
- `scene.build` counts these bytes exactly and refuses a mesh beyond every path with a `SceneError` that gives
  the counts, the bytes they need and how many tetrahedra fit on the wide path, or, beyond the streamed path,
  the window sizes or the device memory and the most environments that fit; use a coarser `resolution`, a
  smaller body, fewer environments, or `device="cpu"`, which has no such limit. An attached mesh (`attach=`)
  beyond the wide path is refused. History materials have no wide path: on the simulator their
  one kernel keeps one environment per partition, so `scene.build` refuses a history mesh whose tables alone
  pass one partition (204 bytes per tetrahedron and 48 per node; the 1,536-tetrahedron beam needs 333,744).
- The beam of `examples/fem/beam.py` fits one partition at its default resolution of 0.05 (192 tetrahedra,
  81 nodes: 104,832 bytes on the simulator, 71,424 on trainium). At 0.025 (1,536 tetrahedra, 425 nodes, about
  810 KB in one partition) it takes the wide path, and so does `--large` (52,728 tetrahedra, 10,388 nodes,
  153,264 bytes in each partition).
- There is no Neo-Hookean or corotated FEM material.
