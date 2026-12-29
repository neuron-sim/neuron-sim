# Cables

The cable topic (`ns.cable`) advances chains of point masses joined by segments, in float32. This page covers
what the cable step simulates, how to switch it on, its frames and state, its terms, queries and tools, and
where it runs.

## What it simulates

- An axial spring-damper along each segment, hinge bending and a relaxing (tension-only) branch (`Cable`).
- Payout: every segment stays within its payout length, so a cable does not stretch past it.
- Other axial laws (implicit, plastic, creep, thermal), added fluid mass, cable networks, anisotropic and
  plastic bending, reels and material transport, as step variants.
- Heat, twist, sections, sliders and supports (capstans, pulleys, spools, buffers) as terms.
- Ties to rigid bodies through the cable-rigid link (`attach=`).

## How to switch it on

The short way is a scene body:

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

scene = ns.Scene(dt=1e-3)
scene.add_plane()
scene.add_sphere(0.05, name="ball", pos=(0.25, 0.5, 0.05))
rope = scene.add_deformable("cable", nd.Polyline.line((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)), name="rope",
                            material=nd.Cable(stiffness=50.0, damping=0.5, bending_stiffness=1e-4,
                                              linear_density=0.1),
                            resolution=0.1, pin=[0])                        # node 0 is held
scene.build(nenv=4, device="simulator")
rope.advance(200)                     # sim.step(200): a frame bind before each step
x = rope.get_positions()              # (4, rope.count, 3)
```

There is no cpu step for cables: build on `device="simulator"` or `device="trainium"`. `device="cpu"` (the
reference device) is refused with a message that says so. The cable keyword of `add_deformable` is
`max_stretch` (default 0): the payout is `(1 + max_stretch)` times the rest length, so by default the axial
spring acts in compression only. See [Deformable bodies](../guide/deformables.md).

### Stepping a cable

The cable advance binds one frame per step. Every step starts from the last commit, on every device:
`sim.step(n)` binds the next frame from the last commit before a step when no `write` bound one since the last
step (on the simulator it then runs one step at a time). `scene.step(n)` and `entity.advance(n)` are that same
`sim.step(n)`. Bind a frame yourself with `sim.solver("cable").write(...)` between steps to give a new grid or new
controls. After a restore, `set_state`, fork or load the first step binds the restored rows with the controls of
the Sim that steps them (a saved state does not hold them; see [State](../guide/state.md)). `Sim.reset(env_ids)` does
the same: a reset row goes back to the grid of `Options` and steps from its first step after the reset with the
controls the Sim holds then (those of the last `write`, else of `Options`), on every device, as the same row of a
fresh Sim attached with those controls would.

A cable tied to rigid bodies with `attach=` is advanced by the cable-rigid link, which carries its grid in its
own step. It needs no frame bind, and `sim.step(n)` works. Its controls (`sim.solver("coupling").write(...)`) are
part of each environment's state, so `Sim.reset(env_ids)` puts them back to those given at attach, on every device.

### The Options

The full form is `ns.cable.Options(target, materials, controls={...}, ...)`. The model declares the grid size
with the MJCF custom numerics `cable_ncable` and `cable_capacity`.

| Field | Default | What it does |
|---|---|---|
| `target` | (required) | Every cable step field by name; its environment count is the Sim's. |
| `materials` | (required) | One material binding per cable identity. |
| `controls` | `{}` | Keywords of the frame binding: `inv_mass`, `external_force`, `rest_position`, `stiffness`, `damping`, `bending_stiffness`, `speed`, `min_length`, `max_length`. Later frames keep them unless `write` changes them. |
| `terms` | `()` | Operators that run before or after every step. |
| `axial` | `"spring"` | `"implicit"`, `"plastic"`, `"creep"` or `"thermal"`. |
| `node_step` | `"plain"` | `"added_mass"`: transverse added mass of a surrounding fluid. |
| `chain` | `"full"` | `"network"`: unilateral spring-dampers, no bending. |
| `bending` | `"isotropic"` | `"anisotropic"` or `"plastic"`. |
| `reel` | `"winch"` | `"dual"`, `"buffer"` or `"substeps"`. |
| `transport` | `"batch"` | `"material"`: remap mass, momentum and markers when a frame is bound (by `write`, or by the bind `sim.step` makes before each step; on an unchanged grid it keeps the mass and momentum as they are). The feed values must broadcast to one per end; a wrong shape is refused at attach. Runs on the simulator and trainium. |
| `parameters` | `{}` | Constants of the selected variants, by operator name. |
| `state` | `{}` | Initial values of the added step fields the selected operators need. |

## State

`sim.solver("cable")` is the owner of the cable frames:

- `read(*fields, env_ids=None)` returns the cable snapshot after a step.
- `write(env_ids=None, **fields)` binds the next frame for the whole batch (`env_ids` must stay `None`):
  `target=` a new grid, other names are controls; with no arguments it binds the next frame from the last
  committed one. A step with no write before it binds that frame itself (`sim.step`, which the handle's
  `advance` and `scene.step` call), so a write is needed only to change the grid or the controls, and only
  once per step: a second write before the frame has advanced raises `RuntimeError`. A bad
  control (unknown name, wrong shape, not finite, negative where it must not be, `min_length > max_length`)
  raises `OptionsError` and binds nothing; `Options(controls=...)` is checked the same way at attach.
- `committed(*fields)` returns the last committed snapshot; a body handle reads its nodes from it.
- `chains(snapshot=None)` lays out the live chains, and `load(node_id, force=None, mass=None, ...)` adds nodal
  loads to the bound frame.
- There is no `reset`: `sim.solver("cable").reset()` raises `NotImplementedError`.
- A cable that diverges (NaN or Inf) in one environment does not stop the batch. `read` and `committed`
  return its values as they are, `sim.solver("cable").diverged()` names it, `load` adds nothing to it, the
  terms pass it through unchanged, and `Sim.reset(env_ids)` recovers it.
- A cable term whose other side holds a NaN or an Inf in one environment does not stop the batch either. It
  holds that environment (the cable and the other side keep their values, no load, no heat) when the bad value
  is a PBD temperature (`cable_pbd_heat`), a cloth, body or junction temperature (`rigid_cloth_cable_heat`), a
  cloth position (`cloth_cable_eyelet`, which also keeps the eyelet coordinates) or a particle position,
  velocity or mass (`mpm_cable_exchange`). In `mpm_cable_heat` only the particle with the bad value sits out
  and keeps its values; the rest of that environment exchanges heat as usual.
- With `attach=`, or with a link that carries its own cable (`Link("cable", "pbd", ...)` and its anchor
  variant, `Link("fem", "cloth", "cable", ...)`, `Link("mpm"|"sph", "cable", "rigid", ...)`),
  `sim.solver("coupling").diverged()` names a diverged environment. The link keeps that row as it is and
  puts no load on its bodies, the other environments step on, and `Sim.reset(env_ids)` recovers it. On cpu and
  the simulator a body pose that is not finite (xipos, xquat, cvel, subtree_com, cdof or xpos) holds a
  cable-rigid row too; `diverged()` does not name it.
- `write` looks at the commit only. An environment whose commit diverged keeps its frame, and a `target` may
  hold its row as it is (a grid from `read`). An environment that diverged only in an added state field (such
  as `cable_node_temperature`) has a finite commit: it gets the new frame, and that field is carried into it
  by node identity, still non-finite.
- A `target` row that holds a NaN or an Inf in an environment whose last commit is finite is a user error.
  On every device `write` refuses the whole call with a `ValueError` that names those environments, for
  example `cable target: environments [1] hold NaN or Inf but their last commit is finite`, and binds
  nothing. `sim.solver("coupling").write(target=...)` follows the same rule.

A body handle cannot set positions or velocities node by node: a cable takes a new frame target with
`write(target=...)`. With `attach=` the cable is read through `sim.solver("coupling")`.

## Terms, queries and tools

Typical ones:

- `ns.cable.Options(target, materials, terms=[ns.ops.Use("cable_drag", flow=..., axial_drag=...,
  transverse_drag=...)])`: linear drag in a uniform flow, before every step.
- `ns.ops.Use("cable_buoyancy", water_level=..., gravity=..., density=..., area=...)`: hydrostatic buoyancy
  below a water level, before every step.
- `ns.ops.Use("cable_heat", area=..., conductivity=..., heat_capacity=..., transfer=..., ambient=...,
  edge_source=...)`: conduction, surface exchange and sources, after every step.
- `sim.query("cable_bending_geometry")`: the discrete bending geometry of the committed chains.
- `sim.query("cable_bend_twist", stiffness=...)`: coupled bending and torsion of the committed chains.
- `sim.tool("cable_restart")`: export the committed step state, or restore a saved one into the next frame.
  A restore, `set_state`, fork or load of a Sim with a free cable puts back each row's bound cable grid. A row
  saved before its first step, or between `sim.solver("cable").write()` and the next step, reports its bound
  frame and refuses a second write until it steps. On trainium only the first case holds. `sim.clone` moves a
  row's bound grid, its controls and its last commit with it, so the destination goes on like its source.

The full list, with the status of each operator: [operator catalogue](../operators/cable.md).

Term constants (shape, finiteness, range) are checked when the options are attached and by `sim.configure`: a
bad value raises `ns.errors.OptionsError` naming the term and the constant.

## Devices

- The cable step runs on the simulator and on trainium. There is no cpu step:
  `sim.attach(ns.cable.Options(...))` raises `NotImplementedError` on the reference device (building the
  `Options` object itself does not), and `add_deformable` refuses `device="cpu"`.
- The step variants (`axial`, `node_step`, `chain`, `bending`, `reel` other than their defaults) and the operators
  that need added step fields run on the simulator only, except the node temperatures and the material transport:
  on trainium device memory carries `cable_node_temperature` (allocated only when a thermal term is selected), so
  `cable_heat`, `cable_convection`, `cable_radiation`, `cable_dissipation_heat` and `cable_bending_heat` run there.
  The resident cable program refuses the others, and `cable_plastic_heat` (it writes the committed plastic
  stretch).
- `transport="material"` runs on trainium too: the resident cable program reads `cable_transported` in its grid
  restore, and the host binds a frame before every step that follows a step, as on the simulator, so the transport
  runs at the same binds on both devices and `sim.step(n)` steps the cable one step at a time. Trainium gives the
  simulator's cable, mass, momentum, markers and scalar bit for bit, checked on trainium code whose launches run in
  the NKI simulator; the chip test has not run yet.
- The step computes in float32; a float64 scene with a cable is refused.
- The cable-rigid link behind `attach=` runs on the simulator and on trainium for `add_deformable` bodies.
- A diverged environment on trainium: `write` keeps its frame (its row of a target is bound from the target
  it was last bound with), and the resident program goes on stepping it from its diverged commit, so it stays
  diverged until `Sim.reset`. A target row that holds a NaN or an Inf while its commit is finite is refused,
  as on the simulator; only that check reads the commit back from the device, and a finite target reads
  nothing. With `attach=` on trainium the link's bodies in that environment may take non-finite loads;
  `sim.solver("coupling").diverged()` names it. The rigid step keeps those loads inside that environment,
  except possibly through the transposes of a few contact kernels; this is still to be confirmed on the chip.

## Examples

- `examples/cable/cable_hang.py`: a cable held at one end swings like a pendulum; it is stepped with
  `advance`. It runs on the simulator (its default) and trainium. Run `python examples/cable/cable_hang.py`.

## Limits

- No cpu step; float32 only.
- On the simulator `sim.step(n)` runs a cable not tied to rigid bodies one step at a time, with a host frame
  bind before each.
- A cable has no contact with the ground, rigid bodies or itself; it meets rigid bodies only through `attach=`.
- `attach=` refuses the world body, mocap bodies and bodies fixed to a mocap body with no joint between them (also
  as an entity's first body). The rigid state carries no velocity for them, so the tether damping would resist their
  motion. Tie to a body with joints, or use `pin=`.
- The step is explicit: a stiff, finely sampled cable needs a time step well below
  `sqrt(node mass / (EA / l))`.
- Positions and velocities are set as a new frame target, not node by node.
