# PBD

Position-based dynamics (topic `ns.pbd`) moves nodes by projecting constraint rows. This page covers what the
PBD step simulates, how to switch it on, its state, its terms, queries and tools, and where it runs.

## What it simulates

- Elastic solids: one distance row along every tetrahedron edge (`PbdElastic`).
- Cloth: edge, triangle-area and bending distance rows (`PbdCloth`).
- Free particles with gravity only (`PbdParticles`).
- Rigid or compliant rows, in several schedules (`Plan` modes `mixed`, `distance`, `compliant`, `frame`,
  `batch`). Modes `mixed` and `distance` project a group of rows together; `compliant`, `frame` and `batch`
  project row after row.
- Many more constraints as terms after the step: bending, shape matching, volumes, chambers, strain limits,
  sliders and more.
- Rows projected together (modes `mixed` and `distance`, and every term that projects its rows in Jacobi
  rounds) each take a fraction of their correction: one over the largest number of rows with a response at any
  of the row's nodes (binding or not; in modes `mixed` and `distance`, at its movable nodes). The fraction
  scales the row's multiplier change, so the multiplier, the reaction and the motion stay consistent: a row
  keeps its momentum balance and, once the rounds converge, a compliant row settles at the stretch its
  compliance gives. The fractions at a node add up to at most one, so a round never over-shoots (the plain sum
  of the corrections did, by up to a node's row count, which diverges on a mesh). A fraction slows convergence:
  with too few rounds a stiff compliant row (compliance / dt² below its rows' inverse mass) settles softer than
  its compliance, more so than row after row (a 10-node chain at compliance 1e-6, dt 2e-3 and 10 rounds
  stretches 2.3 times as far, and 1.1 times at 40 rounds; row after row, 1.08 and 1.00).
- Modes `batch`, and `frame` with `warm_start=True`, seed each row with half the multiplier it ended the last
  step with (times the squared ratio of the step lengths), times one over the largest number of seeded rows at
  its movable nodes. The whole multiplier would hold a static load from the first round, but it makes the step
  grow every mode the rounds leave more than half unconverged: a 10 x 10 cloth or a 5 x 5 x 5 lattice box with
  rigid rows diverged after about 100 steps, in float64 too. Half is the largest seed for which no mode grows,
  whatever the compliance; and the seed moves every row at once, so like a synchronous round it takes each
  row's fraction (unscaled, half the multiplier stretched edges of that box solved in one round by up to
  280 %, a cold start by 4 %). `pbd_cloth_anchor` and
  `pbd_fem_interface` seed their ties the same way, with their rounds' fractions.
- A term that holds only angles or frames (bending, hinges, frame alignment) does not hold lengths: a sheet with
  no stretch rows falls and stretches freely under gravity, and its triangles can collapse, where an angle or a
  direction is undefined and the projection blows up. Run such terms with stretch rows (the PBD step's own, or a
  distance term).
- Ties to rigid bodies through the PBD-rigid link (`attach=`).

## How to switch it on

The short way is a scene body:

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

scene = ns.Scene(dt=1e-3)
bar = scene.add_deformable("pbd", nd.Box((0.4, 0.06, 0.06)), name="bar",
                           material=nd.PbdElastic(density=1000.0, stretch_compliance=1e-6, iterations=10),
                           pos=(0.0, 0.0, 0.5), resolution=0.02,
                           pin=lambda p: p[:, 0] < -0.199)                 # the -x face
sim = scene.build(nenv=4, device="cpu")
sim.step(500)
x = bar.get_positions()               # (4, bar.count, 3)
```

`device="cpu"` is the reference device (`"reference"` is also accepted). The PBD keyword of `add_deformable`
is `tetrahedralizer` (`"voxel"`, `"tetgen"` or `"tetwild"`). All PBD bodies of a scene run one `Plan`, so
bodies with rows must share the mode and the iteration counts: a `PbdElastic` body and a `PbdCloth` body
cannot share a scene. See [Deformable bodies](../guide/deformables.md).

The full form is `ns.pbd.Options(plan, position, velocity, acceleration, inv_mass, valid, families)`.
`ns.pbd.Plan` holds the static topology, the schedule and the mode.

| Field | Default | What it does |
|---|---|---|
| `plan` | (required) | An `ns.pbd.Plan`: node ids, distance, angle and area rows, schedule, `mode`, `iterations`, `substeps`. |
| `position`, `velocity`, `acceleration` | (required) | Node arrays `(nenv, nnode, 3)`. |
| `inv_mass` | (required) | Node inverse masses `(nenv, nnode)`; zero fixes a node. |
| `valid` | (required) | Node masks `(nenv, nnode)`. |
| `families` | (required) | `(ids, rest, compliance, valid)` per constraint family of the plan. |
| `enabled` | `None` | Per-environment mask of the environments the step advances. |
| `old_outputs` | `None` | Scratch fields seeded by their plain name, in the shapes and dtypes `read` gives. |
| `terms` | `()` | Operators that run before or after every step. |
| `carried` | `None` | Initial arrays of the state the selected terms and the selected `advance` carry from step to step. |
| `advance` | `None` | An operator that replaces the projection of the plan's mode. |
| `advance_inputs` | `None` | The constants of `advance`. |

## State

`sim.solver("pbd")` reads the step state and changes its controls:

- `read(*fields, env_ids=None)` returns step fields by name, for example `position` and `velocity`; the
  prefixed names (`pbd_position`) are accepted too.
- `write(env_ids=None, **fields)` changes the family masks (`<family>_valid`), the `enabled` mask, the
  `schedule` and carried fields, for the whole batch (`env_ids` must stay `None`). Any other name, such as
  `position`, raises `NotImplementedError`.
- `reset(env_ids=None)` restores environments.

A body handle reads `position` and `velocity` at the body's slice of nodes, and its writes replace the stored
node state for the following steps.

## Terms, queries and tools

Typical ones:

- `ns.pbd.Options(..., terms=[ns.ops.Use("pbd_dihedral", rest_angle=..., hinges=..., constraint_valid=...,
  iterations=...)])`: dihedral bending of hinges, after every step. `rest_angle` is in radians, in any real
  dtype, as one `(nhinge,)` table or one row per environment `(nenv, nhinge)`.
- `ns.ops.Use("pbd_shape_matching", fixed_mass=..., rest_position=..., membership=..., iterations=...)`: shape
  matching of node clusters.
- `ns.ops.Use("pbd_strain_limit", rest_length=..., compression=..., stretch=..., endpoints=...,
  constraint_valid=..., iterations=...)`: limits on the strain of distance rows.
- `ns.pbd.Options(..., advance="pbd_colored_step", advance_inputs={"colors": ..., "iterations": ...})`:
  graph-coloured projection in place of the mixed schedule. Each advance row of the
  [operator catalogue](../operators/pbd.md) names the `advance_inputs` it needs and the `carried` fields it
  keeps from step to step.
- The constants of `pbd_dihedral`, `pbd_shape_matching` and `pbd_strain_limit`, and the `advance_inputs` of
  `advance=`, are checked when the options are attached (term constants again by `sim.configure`): a bad value
  raises `ns.errors.OptionsError` naming the term or advance and the constant.
- `sim.tool("pbd_restart")` returns a checkpoint of the last committed step; `sim.tool("pbd_restart",
  snapshot=...)` binds the next step from one. An environment the step has not advanced yet (turned off
  with `enabled`, or nothing stepped) is saved with its start positions and velocities and no history.
- `sim.tool("pbd_scene_layout", position=..., inv_mass=..., triangles=..., tetrahedra=...)` builds the
  constraint tables of a mesh; `position` and `inv_mass` are required.
- `sim.tool("pbd_shard_layout", groups=..., G=1)` returns the row transfers of the advance between the batch
  and core shards; `groups` (a core count or a partition of the environment IDs) is required.

The full list, with the status of each operator: [operator catalogue](../operators/pbd.md).

## Devices

- The plan modes run on cpu, the simulator and trainium. All three PBD materials run on all three devices.
  Tests run the `mixed` and `frame` modes on Trainium; the `distance`, `compliant` and `batch` modes are
  verified in the simulator only.
- `advance=` is refused on trainium: the resident PBD program runs only the plan's own projection.
- On trainium the step computes in float32.
- PBD `attach=` (the PBD-rigid link) is refused on trainium by `add_deformable`: the link there runs one free
  body in a model with a single free joint.

## Examples

- `examples/pbd/elastic_bar.py`: a bar pinned at one face sags under gravity. Run
  `python examples/pbd/elastic_bar.py`.

## Limits

- PBD bodies meet nothing: no ground, no rigid contact, no self-collision. They meet rigid bodies only through
  `attach=`.
- There is no position-based liquid; use `SphLiquid` or `MpmLiquid`.
- `PbdElastic` and `PbdCloth` bodies cannot share a scene (one plan, one mode).
- `PbdElastic` in mode `"distance"` takes `substeps=1` only.
- PBD `attach=` needs a float32 simulation, the Euler integrator, no actuator activation state and rigid bodies
  that hang directly from the world with their centre of mass at the body origin and either a free joint or no
  joint (a fixed support). Mocap bodies are refused (so is a scene camera, which is one).
- A free body tied with PBD `attach=` must carry no other bodies and must have a mass; the link moves it with its
  own mass and inertia alone.
