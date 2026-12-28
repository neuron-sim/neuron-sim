# SPH

Smoothed particle hydrodynamics (topic `ns.sph`) simulates liquids as particles. This page covers what the SPH
step simulates, how to switch it on, its state, its terms, queries and tools, and where it runs.

## What it simulates

- A weakly compressible liquid with a linear equation of state `p = k (rho - rho0)` and a pair viscous force.
- Walls as boundary samples: a container box and the static geoms of a scene.
- Two-way coupling with rigid bodies (`couple=`), through the SPH-rigid link of `ns.coupling`.
- Other pressure, viscosity, density and wall models as step variants.
- Heat, species, surface tension, buoyancy, sources and open boundaries as terms.

## How to switch it on

The short way is a scene body:

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

scene = ns.Scene(dt=2.5e-4)
water = scene.add_deformable("sph", nd.Box((0.12, 0.12, 0.24)), name="water",
                             material=nd.SphLiquid(rest_density=1000.0, stiffness=400.0, viscosity=0.2),
                             pos=(-0.19, 0.0, 0.12), resolution=0.02,
                             domain=((-0.25, -0.06, 0.0), (0.25, 0.06, 0.4)), walls="box")
sim = scene.build(nenv=2, device="cpu")
sim.step(800)
x = water.get_positions()             # (2, water.count, 3)
```

`device="cpu"` is the reference device (`"reference"` is also accepted). The SPH keywords of `add_deformable`
are `walls` (`"box"`, the default, or `"none"`), `smoothing` (support radius in particle spacings, default
2.0) and `step` (`None`, the default: the build picks the SPH step by size; `"all-pairs"` or `"cell-sorted"`:
that step, see [Large scenes](#large-scenes)). All SPH bodies of a scene form one liquid: they must agree on
`walls`, `smoothing`, `step` and the material's `viscosity`. A body also comes from given particle positions
(`points=`), such as the `Points` prims of a USD stage (`ns.usd.particles(path)`). See
[Deformable bodies](../guide/deformables.md).

The full form is `ns.sph.Options(config, state, ...)`. `ns.sph.Config` holds the particle, pair, boundary and
wall sizes, the grid and the viscosity; `ns.sph.state(config, nenv, dtype)` builds a starting snapshot.

| Field | Default | What it does |
|---|---|---|
| `config` | (required) | An `ns.sph.Config`. |
| `state` | (required) | The initial snapshot, with the Sim's `nenv` and dtype. |
| `terms` | `()` | Operators that run before or after every step. |
| `viscosity_model` | `"explicit"` | `"implicit"` (backward-Euler viscosity) or `"variable"` (shear-rate dependent). |
| `pressure` | `"eos"` | `"dual"` (divergence and density projections), `"hydrostatic"` or `"rotating"`. |
| `advection` | `"velocity"` | `"transport"`: particles move with the XSPH transport velocity. |
| `wall` | `"samples"` | `"ghost"`: ghost-sample walls, slip or no-slip. |
| `support` | `"shared"` | `"particle"`: each particle's own smoothing length for density and pressure. |
| `density` | `"summation"` | `"shepard"` or `"diffusive"` density correction before the pressure. |
| `advance` | `"cartesian"` | `"rotating"`, `"periodic"` or `"batch"`: a replacement of the whole advance. |

Further fields hold the state some terms need (`concentration`, `enthalpy`, `wall_temperature`, `sources`,
`inlets`, ...) and the parameters of the variants. The Options docstring lists them all.

## State

`sim.solver("sph")` reads and writes the SPH snapshot:

- `read(*fields, env_ids=None)` returns snapshot fields by name, for example `pos`, `vel`, `mass` and
  `valid`; the prefixed names (`sph_pos`) are accepted too.
- `write(env_ids=None, **fields)` updates state or inputs for the whole batch, all or nothing (`env_ids` must
  stay `None`).
- `reset(env_ids=None)` restores environments, the state of the terms included.

The time step `dt` of each environment must be finite and at least 0; a negative or non-finite `dt` is
refused at attach and at `write`, naming the environments. `dt = 0` holds that environment's particles still.
A particle whose position becomes non-finite is frozen and left out of the step on every device; the rest of
its environment and every other environment keep stepping.

A body handle reads `pos` and `vel` at the body's slice (from `sim.solver("coupling")` when the liquid is
coupled).

## Terms, queries and tools

Typical ones:

- `ns.sph.Options(config, state, terms=[ns.ops.Use("sph_surface_tension", surface_tension=...)])`: continuum
  surface tension, before every step.
- `ns.ops.Use("sph_vorticity", epsilon=..., fixed=...)`: vorticity confinement, before every step.
- `ns.ops.Use("sph_heat_transport", conductivity=..., heat_capacity=..., fixed=..., boundary_heat_rate=...)`:
  explicit heat conduction, after every step.
- `sim.query("sph_step_budget")`: the stable time step and substep count of each environment.
- `sim.query("sph_field_probes", probe_pos=..., radius=...)`: density, velocity and temperature at probe points.
- `sim.tool("sph_restart")` saves the SPH state; `sim.tool("sph_restart", snapshot=...)` restores it.

Terms that change a particle's mass carry its declared state along in the same step:

- `sph_volume_sources`: a sink takes fluid in the particle's state, so `enthalpy`, `component_mass` and the
  ledgers shrink with the mass that stays. Injected fluid carries no species, so `concentration` is diluted
  and the species mass is kept. It adds its heat (mass times `source_specific_heat` times
  `source_temperature`) to `enthalpy`. For liquid fed into a melt, pass `source_latent_heat=` the
  `latent_heat` of `sph_enthalpy_phase`.
- `sph_surface_evaporation`: the particle gives up the latent heat of the vapour, then the vapour leaves with
  its share of `enthalpy`, so the temperature that `sph_enthalpy_phase` recovers drops. `concentration` and
  `component_mass` are left as they are.

The full list, with the status of each operator: [operator catalogue](../operators/sph.md).

## Devices

- The base step runs on cpu, the simulator and trainium. `SphLiquid` runs on all three.
- The step variants (`viscosity_model`, `pressure`, `advection`, `wall`, `support`, `density`, `advance` other
  than their defaults) run the advance on the host: cpu and the simulator. On trainium `attach` raises
  `NotImplementedError` naming them.
- The SPH-rigid link behind `couple=` runs on all three devices, on the all-pairs step only.
- The terms, queries and tools run their operators on the Sim's device: on the simulator and trainium their
  kernels, on cpu the NumPy references. That includes the frame the frame-based glue evaluates
  (`sph_fluid_step` at a zero time step). Each kernel holds an environment in one SBUF partition and refuses a
  scene past it, as the step does. The periodic forms of `sph_adaptive_support` and `sph_volume_sources`
  (`advance='periodic'`, minimum images) pass the Config's box to the kernel too. Still on the host on every
  device: the velocity kick of `sph_compression_loss` and `sph_wetting` (`sph_particle_step`, which has no kernel
  of its own).
- `scene.build` picks one of two steps for a scene; see [Large scenes](#large-scenes). A scene that fits the
  all-pairs step keeps it, with the same kernels and the same numbers as before. The bounds below are those of
  the all-pairs step.
- On the simulator and trainium the all-pairs step keeps all of one environment in one SBUF partition of 212,984
  bytes: its particles, every particle pair (particles x (particles - 1) / 2), every boundary pair
  (particles x boundary samples) and the step's temporaries for each.
  - With no boundary samples at most 32 particles fit on the simulator and 31 on trainium (trainium adds the
    packed ports of the resident step).
  - A box container adds particles x samples boundary pairs. With 66 samples at most 13 particles fit on the
    simulator and 12 on trainium; with 52 samples, 15 and 14.
  - The device scene of `examples/sph/liquid_in_box.py` has 8 particles and 52 boundary samples: 98,940
    bytes on the simulator and 107,228 on trainium, about half the partition.
- `scene.build` on the simulator or trainium counts the bytes the all-pairs step kernel will hold per
  environment, tile by tile, and the instructions it unrolls per step (at most 1,000,000). A scene past either
  limit takes the cell-sorted step. A coupled scene (`couple=`) has no other step, so there it raises
  `SceneError` before any kernel is built. The message gives the bytes or instructions, the particle and
  boundary pair counts, the 212,984-byte partition and how many particles can fit. To shrink the scene, use
  fewer particles (a coarser `resolution` or a smaller body) and fewer boundary samples (a smaller `domain`, a
  coarser `resolution` or `walls="none"`). The byte count is the one the kernel build refuses on; the
  trainium compile checks its own allocation on top.

## Large scenes

`scene.build` runs a liquid too large for the all-pairs step on the cell-sorted step (`ns.sph.SortedConfig`,
`ns.sph.sorted_state`). The script does not change: the body handle reads and writes positions and velocities
as before.

Which step a scene takes with `step=None` (the default):

- simulator and trainium: the all-pairs step while its kernel fits one SBUF partition and 1,000,000
  instructions, otherwise the cell-sorted step;
- cpu: the all-pairs step while its state needs at most 256 MiB per environment, otherwise the cell-sorted step,
  with a warning. The bound is in bytes, so it depends on the real dtype: with no boundary samples it is about
  2,800 particles in float32 and about 2,200 in float64. Boundary samples lower it (each particle and sample
  pair adds 9 bytes);
- coupled bodies (`couple=`): always the all-pairs step.

On cpu the switch changes more than speed, which is why `scene.build` warns. The results differ from the
all-pairs step in summation order. A long neighbour list sets `overflow` per particle. The solver handle has
fewer fields, and the SPH terms, step variants, queries and tools do not run on it (see the limits below).

To choose the step yourself, pass `step=` to every SPH body:

- `step="all-pairs"`: the all-pairs step at any size. On the simulator and trainium a scene that does not fit
  raises `SceneError` with the numbers.
- `step="cell-sorted"`: the cell-sorted step at any size, also for a small scene. It does not run with
  `couple=`.

What the cell-sorted step does:

- Every boundary sample becomes a boundary particle, so there is no particles x samples pair list.
- The particles are sorted by cell on a grid over the domain box. The cells are as wide as the list radius:
  the support plus a skin of half a spacing.
- Each particle keeps a padded list of its neighbours. The lists are rebuilt only when a particle has moved
  more than half the skin, or when the active set, support or skin changes.
- On the simulator and trainium one environment spans the 128 partitions of a launch, in rows of 128 slots.
  The particles live in device memory (HBM). Each of the five stages streams one block of 128 slots at a time
  through SBUF: sort, cell ranges, lists, density, forces.
- The density, pressure and forces are those of the all-pairs step. Terms are added in cell order, so they agree
  with it to float32 rounding, not bit for bit.

Limits of the cell-sorted step:

- Size on the simulator and trainium: one environment holds up to about 300,000 fluid and boundary particles (an
  estimate; only the sort keeps a few values per particle in SBUF). Each particle takes about 690 bytes of
  device memory, so the 60,000-particle `large` example needs about 52 MB per environment and about 240
  environments fit one NeuronCore. Each environment is one launch.
- `scene.build` refuses a scene whose stage kernels need more than one SBUF partition, or whose environments
  need more device memory than one NeuronCore has (12 GiB, an estimate). The message gives the bytes and the
  most environments that fit. It also refuses a grid of more than 2^24 cells or slots, the range float32 holds
  exactly.
- It runs the default step only: no terms, no step variants, no term state and no moving frame. `ns.sph.Options`
  names what it refuses. The queries and tools that read the all-pairs fields do not run on it.
- The sph-rigid link (`couple=`) does not run on it; a coupled scene too large for the all-pairs step is refused.
- On the simulator and trainium the external force must be the same for every particle of an environment.
  Gravity is, only when every particle has the same mass: the same material and the same volume per particle.
  Grid-sampled bodies (shapes or meshes) at one `resolution` with no non-uniform `scale` meet it. Poisson
  sampling (the volume of the shape over its particle count), a non-uniform `scale` and given points with
  different spacings can give particles different volumes, and so different masses, even with one material and
  one `resolution`. `scene.build` refuses such scenes there, and cpu takes
  them.
- The per-list-slot pair outputs (`ns.sph.SortedConfig(pair_outputs=True)`) run on cpu only; the simulator and
  trainium refuse such a Config when it is attached.
- A list longer than its width, or a block of 128 slots with more candidate blocks than the kernels hold, sets
  `overflow` (read it with `sim.solver("sph").read("overflow")`); such a particle may miss neighbours.
- The stage kernels have not yet run on the simulator or a chip. [Device scene size](../design/device-scene-size.md)
  (sections 5.10 to 5.12) has the design.

## Examples

- `examples/sph/liquid_in_box.py`: a liquid column collapses in a box container (a dam break). Run
  `python examples/sph/liquid_in_box.py --steps 1200`. On the simulator and trainium it builds a smaller
  scene by default: `python examples/sph/liquid_in_box.py --device simulator --steps 400`. `--scene large`
  runs 60,000 particles in a 3 m tank on the cell-sorted step:
  `python examples/sph/liquid_in_box.py --scene large --nenv 1 --steps 200`.
- `examples/coupling/liquid_and_ball.py`: a light ball floats on a pool coupled to it with `couple=`. Run
  `python examples/coupling/liquid_and_ball.py --no-compare`.

## Limits

- SPH particles cannot be pinned or attached; they meet rigid bodies only through `couple=`.
- Mesh, height-field and SDF geoms are not boundaries for the liquid; the build skips them with a warning.
- Coupled and uncoupled SPH bodies cannot share a scene: they form one liquid.
- `couple=` needs the Euler integrator, no constraints (no possible contact between rigid geoms, no equality,
  no joint or tendon limit, no friction loss), bodies that hang directly from the world, no mocap body (so a
  coupled scene has no camera), principal inertia axes aligned with each body frame and at least one degree
  of freedom.
- Boundary pairs are listed once for every particle and sample, so their number is particles times samples per
  environment; above one million the build warns.
- A coupled scene on the simulator or trainium must fit the all-pairs step: one environment in one SBUF
  partition (212,984 bytes). A larger coupled scene is refused at build with a `SceneError` (see
  [Devices](#devices)). An uncoupled scene too large for it takes the cell-sorted step, with its own limits (see
  [Large scenes](#large-scenes)).
- A stiffer liquid compresses less and needs a smaller time step. The default `stiffness` of `SphLiquid`
  (1e4 m^2/s^2, a numerical sound speed of 100 m/s) needs a time step below about 1e-4 s at a 0.02 m
  spacing; the examples use 400 m^2/s^2 with a 2.5e-4 s step.
