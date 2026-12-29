# MPM

The material point method (topic `ns.mpm`) moves particles through a background grid. This page covers what
the MPM step simulates, how to switch it on, its state, its terms, queries and tools, and where it runs.

## What it simulates

- Elastic solids: compressible Saint Venant-Kirchhoff (StVK) stress, the default step on every device.
- Liquids, plastic solids and sand, through other stress models (`MpmLiquid`, `MpmPlastic`, `MpmSand`).
- Grid walls with Coulomb friction, and the ground planes of a scene as boundaries.
- Other particle-grid transfers (affine, PIC/FLIP blends, finite particle domains, periodic and moving grids).
- Heat, species and particle sources as terms after the step.
- Passive, tension-only fibres (`Options(fibers=True)`).

## How to switch it on

The short way is a scene body. One call fills a shape with particles and lays out the grid:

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
height = jelly.get_pos()[:, 2]        # (4,) centroid height, m
```

`device="cpu"` is the reference device (`"reference"` is also accepted). The MPM keywords of
`add_deformable` are `grid_spacing` (default twice the particle spacing) and `wall_friction` (default 0.3).
All MPM bodies of a scene share one grid and one material class. A body also comes from given particle
positions (`points=`), such as the `Points` prims of a USD stage (`ns.usd.particles(path)`). See
[Deformable bodies](../guide/deformables.md) for shapes, samplers and materials.

The full form is `ns.mpm.Options`, given to `ns.Sim(..., options=[...])` or `sim.attach(...)`. Its frame
capacities come from MJCF custom numerics of the model (`mpm_nparticle`, `mpm_grid_shape`, `mpm_nneighbor`,
and `mpm_ngroup` with `mpm_fiber_materials` for fibres); `ns.mpm.layout(sim)` gives the shapes and dtypes of
the frame. The numeric `mpm_partitions` (128) runs the elastic step spread over the partitions of a core on
the simulator and trainium (see [Limits](#limits)); it needs the default elastic step, with no other operator,
term or fibres. A scene with MPM bodies fills this Options itself and refuses a second one.

| Field | Default | What it does |
|---|---|---|
| `state` | (required) | Every MPM field by name, with the shapes and dtypes `ns.mpm.layout(sim)` gives. |
| `axes` | `None` | Axis labels of `state`; the layout's own when omitted. |
| `fibers` | `False` | The fibre advance instead of the elastic one. |
| `terms` | `()` | Operators that run after every step (heat, species, sources, volume projection). |
| `transfer` | `"pic"` | Particle-grid transfer: trilinear PIC or another transfer operator. |
| `stress` | `"mpm_stress_scatter"` | Stress model (StVK by default). |
| `force_terms` | `()` | Operators that add grid forces after the stress model. |
| `grid_solve` | `"mpm_grid_update"` | Grid velocity solve; the multi-phase solves keep one velocity per phase. |
| `velocity_terms` | `()` | Operators that change the grid velocity after the boundary. |
| `particle_terms` | `()` | Operators that change the gathered particle velocity. |
| `gradient` | `"mpm_deformation_update"` | Velocity gradient and deformation-gradient update. |
| `added` | `None` | Initial arrays of the extra state fields the selected operators need. |

Each operator value is a name or `ns.ops.Use(name, **constants)`. The Options docstring lists every value and
the combinations that are refused.

The constants of the force, velocity and particle inserts, and the `conductance` of `mpm_heat_transfer`, are
checked when the options are attached: a bad value raises `ns.errors.OptionsError` naming the field, the
operator and the constant.

## State

`sim.solver("mpm")` reads and writes the MPM frame:

- `read(*fields, env_ids=None)` returns the named fields (all fields when none is named), for example
  `particle_position`, `particle_velocity`, `deformation_gradient` and `affine`. The handle's `fields` maps
  each name to its shape and dtype, including the extra fields the selected operators add.
- `write(env_ids=None, **fields)` replaces fields for the whole batch. Without fibres `env_ids` is not
  available.
- `reset(env_ids=None)` restores environments.
- `rebucket(env_ids=None)` matters only on the bricked device path (`mpm_rebucket`, see [Limits](#limits)): it
  moves on the host the particles the step could not move to their new bucket, in the environments flagged in
  `abnormal` by default, and returns the environments it changed. Elsewhere it does nothing. On that path
  `read` and `write` give and take the per-particle fields in particle order (by `particle_id`), whatever slot
  a particle sits in.

A body handle reads `particle_position` and `particle_velocity` at the body's slice of particles.

## Terms, queries and tools

Typical ones:

- `ns.mpm.Options(state, terms=[ns.ops.Use("mpm_heat_transfer", specific_heat=..., conductance=...,
  boundary_power=..., fixed=..., fixed_temperature=...)])`: heat conduction on the particle temperature,
  after every step (needs the added `temperature` field), on the Sim's device: the operator's kernel on
  `"simulator"` and `"trainium"`, its NumPy reference on `"cpu"`.
- `ns.mpm.Options(state, terms=[ns.ops.Use("mpm_directional_heat", specific_heat=..., conductivity=...)])`:
  conduction along the rotated principal axes of each particle, after every step, on the Sim's device like
  `mpm_heat_transfer` (both operators' kernels on `"simulator"` and `"trainium"`).
- `ns.mpm.Options(state, stress=ns.ops.Use("mpm_deviatoric_plasticity", yield_stress=...,
  hardening_modulus=...))`: J2 plasticity in place of StVK.
- `ns.mpm.Options(state, transfer="mpm_affine_transfer")`: affine particle-grid transfer.
- `sim.query("mpm_boundary_reactions")`: impulse, power and moment of each boundary plane in the last step.
- `sim.query("mpm_grid_transfer", to_fine=True)`: the step's grid moved to a finer or coarser level.
- `saved = sim.tool("mpm_base_restart", action="checkpoint")`, then
  `sim.tool("mpm_base_restart", action="restore", saved=saved)`: checkpoint and restore of the base frame
  (identities, inputs, particle history) with any transfer width. Added fields and the simulation time are
  not saved, so both actions are refused while an operator with added state is attached.
- With `mpm_rebucket` (simulator and trainium) `mpm_base_restart` and `mpm_history_remap` run;
  `mpm_scene_layout` and the resample tools that give new identities or retire them raise
  `NotImplementedError`.
- `sim.tool("mpm_fiber_remesh", split=...)` or `sim.tool("mpm_fiber_remesh", merge=...)`, with
  `Options(fibers=True)`: split or merge fibre material points. Give exactly one of the two.
- `sim.tool("mpm_shard_layout", physical_envs=..., mapping=...)`: which rows of each field move between the
  batch and one shard. It maps every advance: the default step, the fibre step and the host composition, with
  the extra fields the selected operators add and the time the host stages read.

The full list, with the status of each operator: [operator catalogue](../operators/mpm.md).

## Nearly empty grid nodes

The grid update divides each node's momentum and force by its mass. A node at the edge of a particle's stencil
gets a share of the particle's mass that vanishes with the particle's weight, but the stress force it gets does
not: the weight gradient stays about one over the grid spacing. Such a node is a tiny mass on a full-size spring.
The explicit step cannot hold it, and its velocity grows without bound. A body whose particles sit on grid nodes
showed this: about 1e19 m/s within 50 steps.

So the grid update gives a light node no force: its velocity is its momentum over its mass, the mean velocity of
its particles, plus gravity. That stays bounded, and a body in free fall keeps falling at `g`. Zeroing the light
node's velocity instead would drag every particle that reaches it: the same block then fell a third as far as it
should in its first 0.1 s. Only a node with no mass is empty (zero velocity). This holds on every device, in the
NumPy reference and in the kernels.

- The floor is the numeric `mpm_mass_floor`, in kg. Nodes at or below it take no force. Without it every node
  with mass takes its force.
- `scene.build` declares it as `(dt / h)^2 * max(V_p * M_p)`. Here `h` is the grid spacing, `V_p` a particle's
  volume and `M_p` its P-wave modulus: `lambda + 2 mu` for a solid, the bulk modulus for a liquid.
- Where it comes from: one particle gives a node of mass `m` a stiffness of at most `V_p M / h^2`. The explicit
  step holds that node only when `m >= dt^2 V_p M / (4 h^2)`. The floor is four times this bound, a margin for a
  node at the stencil edge of the 2 x 2 particles of a cell layer.
- As a fraction of the particle mass the floor is `(c dt / h)^2`, with `c` the material's P-wave speed: the square
  of the particle's CFL number. A scene with `E = 1e5`, `nu = 0.2`, `dt = 1e-3` and `h = 0.05` gets 0.044
  particle masses (the jelly above, at `h = 0.04`, gets 0.069). A step that resolves the material's waves keeps
  the floor far below the mass a node gets from a particle it really carries.
- A model made by hand (`ns.mpm.Options` with your own numerics) can declare `mpm_mass_floor` itself;
  `neuron_sim.mpm.core.mpm_grid_update.static.floor` gives the value. The floor is fixed when the model is built: it
  does not follow moduli or particle volumes written into the frame later.
- The two-field grid solves (`mpm_multimaterial`, `mpm_phase_exchange`, `mpm_porosity_evolution`) give no phase
  force at a node whose total mass is at or below the floor; each phase keeps its momentum and gravity.
- A node mass or heat capacity at or below the smallest normal float32 (2**-126) is empty on every device: the
  kernels multiply by reciprocals, and the reciprocal of a subnormal number overflows. The same rule covers a
  particle's heat capacity (the enthalpy operators and `sph_enthalpy_phase`), a particle's weight total
  (`mpm_adaptive_transfer`: no support, no FLIP change), a particle mass (`sph_mpm_drag`), and the rank cutoff of
  `mpm_gradient_fit`, taken in units of the stencil's reach so that it does not depend on the length unit: a
  stencil whose weights next to the anchor node are below about 2**-86 of it has no velocity gradient.
- `mpm_directional_heat` leaves an empty node out of the conduction stencil of every particle that reaches it, and
  renormalises the particle's weights and gradients over its other nodes, so conduction still conserves energy.

## Devices

- The default step (trilinear PIC, StVK, `mpm_grid_update`, `mpm_deformation_update`) runs on cpu, the
  simulator and trainium. On trainium it is one fused program.
- Any other value of `transfer`, `stress`, `grid_solve` or `gradient`, and any force, velocity or particle
  term, makes the step a host composition. It runs on every device. On trainium it runs on the host between
  the resident segments: each step reads the MPM frame from the resident batch and writes it back (checked on
  the NKI simulator; not yet run on a chip). On the simulator and trainium every stage launches its operators'
  kernels:
  the selected transfers, stress models, grid solves, force, velocity and particle terms and the gradient fit,
  and the default sub-stages the selection keeps (stress, grid update, boundary, gather, advection, F update).
  The trilinear stencil and deposit, and the per-phase deposit of the two-field grid solves, stay host code
  (`mpm_particle_grid` has no kernel of its own). The docstring of `neuron_sim.mpm.solver` has the details.
- Terms after the step run on every device. On trainium they read the MPM frame from the resident batch and
  write it back. Every term launches its operator on the Sim's device: the NumPy reference on cpu, the kernel
  on the simulator and trainium. `sim.query` and the resampling and remeshing tools of `sim.tool` do the same;
  they still read and write the frame on the host.
- Every material runs on every device. `MpmLiquid`, `MpmPlastic` and `MpmSand` select other stress models,
  which run in the host advance (`ns.mpm.Options(stress=...)`): on trainium between the resident segments, their
  kernels launched on the core.
- On the simulator and trainium the build picks the path of the default step by the scene's size. A scene
  that fits one SBUF partition of 212,984 bytes (a few hundred particles on a grid of a few hundred nodes)
  keeps one environment per partition, 128 environments per launch. A larger one is spread over the 128
  partitions of a NeuronCore, one environment per launch: up to 25,600 particles on a small grid, or about
  200,000 grid nodes for a few hundred particles. When that does not fit, the grid is cut into bricks if a plan
  fits, and the step keeps each particle in the bucket of its brick (about 27,000 particles on a 20 x 20 x 20
  grid). Beyond that the particles stay in HBM and pass through the grid a block at a time, so HBM bounds the
  particle count rather than SBUF: about ten million on a small grid (est.), fewer on a larger one, and 97,336 in
  `examples/mpm/jelly_on_ground.py --huge`. The bricked and streamed paths have not run yet. See the size limit
  under [Limits](#limits).

## Examples

- `examples/mpm/jelly_on_ground.py`: an elastic cube lands on the ground, each environment with its own start
  speed. Run `python examples/mpm/jelly_on_ground.py`, or add `--device simulator`. On the simulator and
  trainium the example samples the cube at 0.04 m (125 particles) on a 7 x 7 x 9 node grid so that it fits
  one partition (85,820 bytes per environment); on cpu it uses 0.02 m (1,000 particles). `--large` drops a
  cube of 8,000 particles (0.01 m) on a 19 x 19 x 27 node grid on every device; on the simulator and trainium
  each environment of it is spread over the 128 partitions of a core (70,040 bytes in each). `--huge` drops a
  cube of 97,336 particles (0.0044 m) on a 40 x 40 x 58 node grid; on the simulator and trainium its particles
  stream from HBM in blocks of 8 rows (96,328 bytes in each partition, about 134 MB of HBM per environment,
  est., so at most 96 environments).

## Limits

- An MPM body meets only the walls of its grid domain and the ground planes of the scene. Other rigid geoms in
  the domain are not felt (the build warns), and the domain walls stop bodies even where no ground lies under
  them.
- MPM particles cannot be pinned or attached, and `couple=` is refused: the MPM-rigid coupling step applies no
  gravity and no stress model to the particles.
- All MPM bodies of a scene share one material class, because one Options carries one stress model.
- StVK softens under strong compression; keep strains moderate. `MpmPlastic` has no volumetric stiffness.
- Particles can sink at most about one cell into a boundary.
- Size on the simulator and trainium: the `MpmElastic` step there is an NKI kernel, and `scene.build` picks
  one of four paths by the scene's size, the first that fits.
  - A scene that fits one SBUF partition of 212,984 bytes keeps one environment per partition, 128 per
    launch, with the same kernel and numbers as before. The step loads each field of the frame
    (`ns.mpm.layout(sim)`) when a stage needs it and copies it out when it is final, so what must fit is the
    largest working set of one stage: about 490 bytes per particle when the particles set it, about 132 bytes
    per grid node when the grid does (64 without boundary planes). At most 434 particles fit on the smallest
    grid (4 x 4 x 4 nodes) and 402 on a 7 x 7 x 9 grid; 125 particles fit on grids of up to about 1,350
    nodes. `resolution=0.04` with `domain=((-0.16, -0.16, 0.0), (0.16, 0.16, 0.48))` (125 particles, 441
    nodes, 85,820 bytes) fits.
  - A larger scene is spread over the 128 partitions of a NeuronCore, one environment per launch, and
    `scene.build` declares the numeric `mpm_partitions` = 128. Each partition holds every 128th particle and
    grid node, and the particle-grid exchange runs on the matrix engine: about 1,060 bytes per row of 128
    particles and 131 per row of 128 nodes, and about 48 exchange instructions per step for every pair of a
    particle row and a node row, at most 1,000,000. At most 25,600 particles fit on the smallest grid; 125 to
    1,000 particles fit on grids of up to 59 x 59 x 59 nodes; 10,000 particles fit on up to 32 x 32 x 32. The
    scene in "How to switch it on" (1,000 particles, 12,167 nodes) takes this path (15,120 bytes in each
    partition, 37,203 exchange instructions).
  - A scene whose spread step does not fit, by bytes or by exchange, is cut into bricks when a brick plan
    fits: blocks of node rows, each with a bucket of particle slots, so that a particle row meets only the node
    rows near its brick. `scene.build` plans the bricks from the bodies' particles and declares
    `mpm_brick_rows`, `mpm_rebucket` = 1 and, as `mpm_nparticle`, the slots of all buckets; the spare slots are
    invalid particles. The step moves a particle that leaves its brick to the bucket of its new brick, and
    `ns.mpm` reads and writes the particles in particle order, so handles do not see the slots. The step works
    one bucket at a time inside its brick loops, so it can fit where the spread step's bytes do not. Its
    program holds each brick loop once (the pairing and move of the re-bucketing, and the two transfers), at
    most 1,000,000 exchange instructions, and a step runs every brick, at most 100,000,000. Of the plans that
    fit, `scene.build` takes the one with the fewest instructions per step. 8,000 particles at 0.01 m on the
    cpu jelly's 43 x 43 x 43 node grid take this path: two bricks of 5,760 slots, at most 203,304 bytes in each
    partition, 843,504 exchange instructions in the program and 1,686,843 per step, where one brick would need
    1,882,233. A 27,000-particle cube on 20 x 20 x 20 nodes takes 21 bricks (at most 198,064 bytes), where one
    brick would need about 224,000 bytes in each partition. Compact bodies at two particles per cell reach about
    27,000 particles this way; larger ones are streamed. It has not yet run on the simulator or a chip.
  - A scene too large for SBUF is streamed: still one environment over the 128 partitions, with the grid in
    SBUF and the particles in HBM, read and written a block of particle rows at a time in runtime loops, on
    two sets of block tiles when they fit. `scene.build` adds the numerics `mpm_stream_rows` (particle rows
    per block) and `mpm_stream_buffers`. The grid is bounded about as on the spread path; the particles by
    the HBM of a NeuronCore, about 1.2 kB per particle and environment (est.), and by the exchange, still
    about 48 instructions per pair of a particle row and a node row, at most 100,000,000 per step (a
    placeholder until chip timing exists). The bytes per partition do not grow with the particles: 27,000
    particles on the smallest grid need 144,704 bytes and 1,000,064 particles on 12 x 12 x 12 nodes 145,276.
    Grids of up to 59 x 59 x 59 nodes fit. One environment holds up to 10,666,112 particles on the smallest
    grid (4 x 4 x 4, HBM, est.), 1,018,496 on 32 x 32 x 32 nodes and 162,688 on 59 x 59 x 59 (exchange). Its results agree with
    the spread path to float32 rounding. It has not yet run on the simulator or a chip.
  - The bricked and streamed paths also need their environments in the HBM of a core; a bricked scene with too
    many environments for its spare slots is streamed instead.
  - `scene.build` counts these bytes exactly, the count each kernel build refuses on. On the bricked path the
    count is an upper bound instead (every tile that may be live in each stage), so the kernel build needs at
    most that much. It refuses a scene that fits none of the paths with a `SceneError` that gives the particle
    and node counts, the bytes and instructions they need, the closest brick plan, the most environments, the
    largest grid and the most streamed particles that fit. The way out is a coarser resolution (fewer
    particles), a larger `grid_spacing` or a tighter `domain=` (fewer grid nodes), fewer environments for a
    streamed scene, or `device="cpu"`, which has no such limit.
  - The spread path sums the particle-grid exchange in another order, so its results agree with the reference
    device to float32 rounding, not bit for bit; a non-finite value gives NaN where the reference may give an
    infinity. The indexed reset of a device batch (`step_index_reset`) refuses its spread fields, and it
    takes the default step only: no other operator, term or fibres. The same holds for the bricked and
    streamed paths. None of the three has run on the simulator or a chip yet.
  - On the bricked path a particle that moves more than about one cell in a step, or finds its new bucket
    full, keeps its slot. If its stencil has left the window it is flagged in `abnormal` and loses part of its
    exchange for that step. `sim.solver("mpm").rebucket()`, or a write of the positions, moves it on the host.
  - `MpmLiquid`, `MpmPlastic` and `MpmSand` run the host advance on the simulator and trainium and are not
    refused by these sizes. The force-free mpm-rigid link (`build_mpm.build_linked`) runs its own kernels and
    only warns.
