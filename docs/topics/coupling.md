# Coupling

The coupling topic (`ns.coupling`) advances two or three topics together in one step, or joins two deformable
topics that are attached side by side. This page covers the links that exist, how to switch them on, their
state, their terms, queries and tools, and where they run.

## What it simulates

- Deformable bodies tied to rigid bodies: MPM, SPH, PBD, FEM, cloth and cables, each with the rigid side.
- Deformable pairs with a coupling step of their own: FEM-cloth, cloth-PBD, cable-PBD, SPH-cloth, SPH-FEM and
  SPH-PBD.
- Triples: FEM-cloth-cable; MPM with a cable or a cloth and rigid bodies; SPH with a cable, a cloth, FEM or
  MPM and rigid bodies.
- Two deformable topics attached in the same Sim, joined by terms that exchange forces, velocities or heat
  before or after each step.
- Heat exchange across most links, as terms.

## How to switch it on

The short way is a scene body. `add_deformable` makes the link for you:

- `couple=` on an SPH body makes the SPH-rigid link: the liquid pushes the named rigid bodies and is pushed by
  them.
- `attach=` on a fem, pbd, cloth or cable body makes the FEM-rigid, PBD-rigid, cloth-rigid or cable-rigid link:
  the selected points are tied to a rigid body. The handle's `attachment_gaps()` measures how far each tied
  point is from its place on the body.

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

scene = ns.Scene(dt=2.5e-4, integrator="euler")
ball = scene.add_sphere(0.04, name="ball", pos=(0.0, 0.0, 0.18), density=500.0)
water = scene.add_deformable("sph", nd.Box((0.3, 0.12, 0.12)), name="water",
                             material=nd.SphLiquid(rest_density=1000.0, stiffness=400.0, viscosity=0.2),
                             pos=(0.0, 0.0, 0.06), resolution=0.02,
                             domain=((-0.16, -0.07, 0.0), (0.16, 0.07, 0.35)), walls="box",
                             couple="ball")
scene.build(nenv=2, device="cpu")
scene.step(1000)
height = ball.get_pos()[:, 2]         # (2,) height of the ball, m
```

`device="cpu"` is the reference device (`"reference"` is also accepted). A scene steps one coupling link, so
only one deformable kind may couple or attach to rigid bodies. See
[Deformable bodies](../guide/deformables.md) for the rules of `couple=` and `attach=`.

The full form is `ns.coupling.Options(*links, terms=(), temperature=None, variant=None, moisture=None,
slider=None)`, with one `ns.coupling.Link` per pair or triple:

- `ns.coupling.Link(first, second, third=None, **arrays)` names the topics in any order. With arrays, the link
  has a coupling step that replaces the plain advance of the deformable side, so that topic is not attached
  on its own. The arrays are the inputs of the step (the `Link` docstring lists them per pair).
- A link of two deformable topics without a coupling step of its own (`Link("fem", "pbd")`,
  `Link("mpm", "sph")`, ...) takes no arrays. It joins two topics that are attached in the same Sim; each
  advances as it does alone, and the link's terms exchange between them:

```python
# sim: a Sim made by hand; mesh, state: the FEM tables (FEM page, ns.deformables.fem_tables);
# the PBD arguments and each "..." below are your own arrays
sim.attach(ns.fem.Options(mesh, state), ns.pbd.Options(...),
           ns.coupling.Options(ns.coupling.Link("fem", "pbd"),
                               terms=[ns.ops.Use("fem_pbd_binding", owner=..., fem_weights=..., particles=...,
                                                 pbd_weights=..., compliance=..., constraint_valid=...,
                                                 iterations=...)]))
```

`Link("cloth", "pbd")`, `Link("cable", "pbd")`, `Link("sph", "cloth")`, `Link("sph", "fem")` and
`Link("sph", "pbd")` have a coupling step when given arrays, and join attached topics when given none.

| Field | Default | What it does |
|---|---|---|
| `links` | (positional) | `Link` values: at most one with a coupling step, and any number that join two attached topics. |
| `terms` | `()` | Operators that run before or after every step, by name or `ns.ops.Use(name, **constants)`. |
| `temperature` | `None` | Initial temperatures of the link's thermal state, by key (`"cloth"`, `"mpm"`, `"pbd"`, `"body"`). |
| `variant` | `None` | An operator that computes part of the link's step. |
| `moisture` | `None` | The per-face moisture of `variant="cloth_wet_anchor"`. |
| `slider` | `None` | Rigid sliders on one cable of the cable-rigid link. |

### The links that exist

| Link | Coupling step | Devices |
|---|---|---|
| `("mpm", "rigid")` | MPM-rigid exchange (force-free particles) | cpu, simulator, trainium |
| `("sph", "rigid")` | SPH-rigid exchange (`couple=`) | cpu, simulator, trainium |
| `("pbd", "rigid")` | PBD-rigid ties (`attach=`) | cpu, simulator, trainium (one free body in a model with a single free joint); float32 only |
| `("fem", "rigid")` | FEM-rigid springs (`attach=`) | cpu, simulator, trainium |
| `("cloth", "rigid")` | cloth-rigid springs (`attach=`) | cpu, simulator, trainium |
| `("cable", "rigid")` | cable-rigid links | cpu, simulator, trainium; float32 only (`attach=` through `add_deformable`: simulator, trainium) |
| `("fem", "cloth")` | combined FEM and cloth advance | cpu, simulator |
| `("cloth", "pbd")`, `("cable", "pbd")` | binding steps (`cloth_pbd_binding`, `cable_pbd_binding`) | cpu, simulator |
| `("sph", "cloth")`, `("sph", "fem")`, `("sph", "pbd")` | `sph_cloth_coupling`, `sph_fem_coupling`, `sph_pbd_exchange` | cpu, simulator |
| `("fem", "cloth", "cable")` | `fem_cloth_cable` | cpu, simulator |
| `("mpm", "cable", "rigid")`, `("mpm", "cloth", "rigid")` | `mpm_cable_body`, `mpm_cloth_body` | cpu, simulator |
| `("sph", "cable", "rigid")`, `("sph", "cloth", "rigid")`, `("sph", "fem", "rigid")`, `("sph", "mpm", "rigid")` | `sph_cable_body`, `sph_cloth_body`, `sph_fem_body`, `sph_mpm_body` | cpu, simulator |

The triples with rigid bodies put their loads on the model's bodies through `qfrc_coupling`. Next to
per-environment body records (`ns.randomize.Options`, `ns.rigid.Options(body_override=True)`) their points stay
on the bodies and their operators use each environment's record mass and inertia. The pbd-rigid link does the
same on cpu and the simulator.

`ns.deformables.build_mpm.link_numerics` and `ns.deformables.build_mpm.build_linked` build the force-free
MPM-rigid link for a Sim made by hand, for cases where only momentum exchange matters.

## State

`sim.solver("coupling")` reads and writes the link:

- `read(*fields, env_ids=None)` returns the fields of the link (`fields` lists them). The SPH state
  (SPH-rigid), the PBD node state (PBD-rigid) and the cable grid (cable-rigid) come without the batch prefix;
  every other field keeps its own name, for example `sim.solver("coupling").read("position")` on a FEM-rigid
  link.
- `write(env_ids=None, **fields)` forwards to the pair's write function: link inputs, attachment springs
  (`stiffness`, `damping`, `active` on FEM-rigid), cable controls, SPH state, `moisture`, and so on. A write
  replaces the whole batch: `env_ids` must stay `None` (`NotImplementedError` otherwise).
- `reset(env_ids=None)` restores environments. The FEM-cloth link has no initial snapshot, so its `reset`
  raises `NotImplementedError`. A link that only joins attached topics keeps no state of its own but what its
  terms carry; without a link with a coupling step, `reset` raises `ValueError`: reset the topics through
  their own handles or `sim.reset`.
- `diverged()` returns an `(env,)` bool array. It is True for an environment where a node of a carried set
  holds a NaN or an Inf in its position, its velocity or a carried load. Padding nodes (`valid` False) do not
  count. For the anchor variants it is also True where the kept anchor history holds a non-finite multiplier.
  The links with a coupling step that carry node sets are:
  - cable-pbd and its `pbd_cable_anchor` variant, fem-cloth-cable, mpm-cable-rigid and sph-cable-rigid (see
    the cable topic);
  - cloth-pbd (`cloth_pbd_binding`) and its `pbd_cloth_anchor` variant, sph-cloth, sph-pbd, and sph-fem with
    its `sph_fem_wall` variant. For `cloth_pbd_binding` it is also True where a valid node holds a non-finite
    inverse mass or a valid binding a non-finite multiplier;
  - sph-cloth-rigid, sph-fem-rigid, sph-mpm-rigid and mpm-cloth-rigid.

  A diverged environment does not stop the others. Its link keeps that row as it is, and a link on the model's
  bodies puts no load on them from it (its `qfrc_coupling` row is zero). `sim.reset(env_ids)` recovers it.

  These links have a `diverged()` of their own:
  - cable-rigid (see the cable topic);
  - cloth-rigid: True where a live cloth node (below the environment's `cloth_count`) holds a NaN or an Inf in
    its position or velocity;
  - fem-rigid: True where an FEM node does;
  - sph-rigid: True where a valid particle holds a NaN or an Inf in its position or velocity;
  - mpm-rigid: True where a valid particle with a positive mass does;
  - pbd-rigid: True where a valid PBD node holds one in its position, velocity or inverse mass, the PBD
    distance history a non-finite multiplier on a valid slot, or the kept link history a non-finite
    multiplier, weight, anchor or compliance on a valid link. On trainium it reads the same state from the
    program's `pr_*` fields.

  On cpu and the simulator the cloth-rigid and fem-rigid steps hold such an environment: it keeps its cloth or
  FEM state and puts no load on its bodies. On trainium their resident programs go on stepping a diverged
  environment and put no load on its bodies whenever that load is not finite.

  A body pose that is not finite (xipos, xquat, cvel, subtree_com or cdof) holds a cloth-rigid or fem-rigid row
  on every device, trainium included: it keeps its cloth or FEM state, shows no exchange and puts no load on its
  bodies. `diverged()` does not name it (it is rigid state, not link state). On trainium a held fem-rigid row
  keeps its position, velocity and material history, but its strain, stress and force outputs are left as the
  step computed them.

  A body pose that is not finite (xipos, xquat, cvel, subtree_com, cdof or xpos) also holds a cable-rigid row on
  cpu and the simulator: it keeps its grid, ledger and slider coordinates and puts no load on its bodies.
  `diverged()` does not name it.

  The sph-rigid, mpm-rigid and pbd-rigid steps hold such an environment on every device, trainium included, in
  the same way, and a body pose that is not finite holds it too (sph-rigid: `xipos`, `xquat`, `cvel`,
  `subtree_com`, `cdof`, `xpos` or `xmat`; mpm-rigid: `xpos`, `xquat`, `xipos`, `cvel`, `cdof` or
  `subtree_com`):
  - sph-rigid: the row keeps its SPH state and wall ports. Its sample velocities, reactions and impulses are
    zero, and so is its `qfrc_constraint`. Its bodies take the step's acceleration without the liquid.
  - mpm-rigid: the row keeps its particles, material history and versions (`contact_version` does not
    advance). Its contact points (`point`, `point_velocity`) and grid scratch, which the step rebuilds every
    step, read as zero. Its `qfrc_coupling`, `merged_impulse` and `merged_moment` are zero. Its bodies take the
    free Euler step.
  - pbd-rigid: the row steps as a disabled environment does (its bodies take the free Euler step). It keeps
    its nodes, its PBD history and its link history. Its other outputs read as a disabled row's (zero, -1 for
    `claimed_slot`), so it shows no load.

  A row whose loads come out non-finite inside the step puts no load on its bodies either. Its particles or
  nodes take the step, so the next read shows them and `diverged()` names the row.

  On trainium:
  - pbd-rigid: the program holds such a row too (a body pose there is `qpos` and `qvel`). Its bodies take the
    free Euler step. It keeps its nodes (`pr_position`, `pr_velocity`), its PBD history and scratch
    (`pr_distance_old_*`, `pr_distance_claimed_slot`, `pr_distance_initial_multiplier`,
    `pr_distance_predicted_position`) and its link history (`pr_old`), as cpu keeps them. Its other outputs
    read as a disabled row's on cpu: zero, and -1 for `pr_claimed_slot`. So it shows no load, no exchange pose,
    no anchors, multipliers or sweep traces, and claims no slot. A disabled row (`enabled` False) reads the
    same as on cpu: it keeps its nodes and its PBD history and scratch, shows zero (-1 for `pr_claimed_slot`)
    in its other outputs and no load, and drops its link history (`pr_old` all zero), so it resumes with none.
    Both claimed slots (`pr_claimed_slot`, `pr_distance_claimed_slot`) start and reset at -1, as on cpu.
  - sph-rigid: the program holds such a row as cpu does. Its first leaf (`sph_rigid_hold`) sets a flag per
    row from the state at the start of the step. The row's liquid is stepped with its own values, but the keep
    leaves (`sph_rigid_keep`) commit its SPH state, the other SPH step outputs and its wall ports
    (`sph_boundary_pos`, `sph_wall_center`, `sph_wall_vel`, `sph_wall_omega`) as they were at the start of the
    step, and zero `sph_sample_velocity` and `sph_sample_reaction`. The project leaf puts no load on its
    bodies: zero `qfrc_constraint` and impulses, `qacc` the solve of `qfrc_smooth` alone.
  - mpm-rigid: the program holds such a row as cpu does. Its first leaf (`mpm_rigid_hold`) sets a flag per
    row from the state at the start of the step. The keep leaves (`mpm_rigid_keep`) commit the outputs the step
    reads (its particles, material history and particle, grid and response versions) as they were at the start
    of the step, and the ports it only writes (`point`, the grid scratch, the exchange's body records and
    impulses) as zero. The loads leaf puts no load on its bodies (zero `qfrc_coupling`, `merged_impulse` and
    `merged_moment`; the bodies take the free Euler step), shows a zero `point_velocity` and keeps its
    `contact_version`.
  - Both programs keep a row with a select (a copy under the flag), so a NaN the step computed in a held row
    does not reach its outputs, and every other row gives the same bits as without the hold. A row whose load
    alone is not finite puts no load on its bodies either, and its particles take the step, as on cpu.
  - `diverged()` reads the link state, so on every device it names a held sph-rigid or mpm-rigid row whose
    particles are not finite. A row held only for its body pose is not named.

  The `pbd_fem_interface` term of a joined pbd-fem link has a `diverged()` too. It is True where a valid PBD
  node holds a NaN or an Inf in its start position, position or velocity, an FEM node holds one in its
  position, velocity or start position, or a kept interface multiplier is not finite. The term holds such an
  environment: no tie, and both sides stay as their own advances left them.

  The other links (fem-cloth, and joined links without the `pbd_fem_interface` term) raise
  `NotImplementedError`.

## Terms, queries and tools

Typical ones:

- `ns.coupling.Options(link, terms=[ns.ops.Use("fem_rigid_heat", nodal_capacity=..., body_capacity=...,
  face_id=..., weights=..., body_id=..., resistance=...)], temperature={"body": ...})`: heat exchange between
  the FEM nodes and the rigid bodies, after every step.
- `ns.ops.Use("sph_rigid_heat", volume=..., conductivity=..., heat_capacity=..., ...)`: heat between the liquid
  and the rigid walls, after every step.
- `ns.coupling.Options(link, variant="fem_rigid_attachment")`: another exchange in every FEM-rigid substep.
- `sim.query("fluid_reaction_sources", ...)`: the particles behind each rigid reaction of the last exchange
  (SPH-rigid or MPM-rigid).
- `sim.tool("scene_fem_rigid_links", ...)`: the FEM-rigid link declaration from the FEM-to-rigid attachments of
  a scene (it needs no link).

The full list, with the status of each operator: [operator catalogue](../operators/coupling.md).

The constants of `fem_rigid_heat`, `cloth_cable_eyelet`, `pbd_fem_interface`, `rigid_cloth_cable_heat`,
`sph_fem_permeation` and `mpm_pbd_attachment` are checked when the options are attached: a bad value raises
`ns.errors.OptionsError` naming the term and the constant. The other terms check their constants only when
they first run.

## Devices

- The six links with rigid bodies run on cpu, the simulator and trainium (see the table). The other pairs and
  the triples run on cpu and the simulator.
- The `terms`, `temperature`, `variant` and `slider` of a link with a coupling step run on cpu and the simulator;
  on trainium they are refused.
  So the operators reached only through `variant` or `slider` (`cloth_rigid_coupling`, `cloth_wet_anchor`,
  `fem_rigid_attachment`, `mpm_rigid_coupling`, `pbd_cable_anchor`, `pbd_cloth_anchor`, `sph_fem_wall` and
  `cable_rigid_slider`) are listed as verified in the NKI simulator, not on Trainium. On the simulator
  `variant='cloth_wet_anchor'` and `slider` stop at the first step ("kernel binding mismatch": their step plan is
  not a single kernel, which the simulator launcher refuses); they run on cpu.
- The fluid-only density of the sph-pbd, sph-cloth, sph-cloth-rigid and sph-cable-rigid steps (and of a joined SPH
  term on a row with no SPH step yet) is `sph_density` on the Sim's device, and the joined MPM terms gather their
  grid velocity changes with the `mpm_grid_to_particle` kernel on the simulator and trainium; the grid the
  particles deposit (`mpm_particle_grid`) has no kernel and is formed by its NumPy reference.
- The terms of joined links run before or after each step on the host. They read and write the state of the
  joined topics, and on trainium that state is copied from and into device memory. Their operators run on the
  Sim's device. On trainium the state such a term needs is carried in device memory once the topic term that
  keeps it is attached: the cloth's `cloth_applied_force` (a cloth load term; the trainium cloth program adds it to
  the step and zeroes it) and `cloth_temperature` (a cloth thermal term), and the cable's `cable_node_temperature`
  (a cable thermal term). `pbd_fem_interface` keeps the FEM positions of the start of the step with a one-copy
  kernel inside the step (also on the simulator). On trainium a Sim attaches every term of a joined link.

  `rigid_fem_cable_joint` and `rigid_cloth_cable_joint` take the bodies as the coming step starts (`xipos`,
  `xquat`, `cvel`, `subtree_com`). Before each call they run the kinematics, centre-of-mass and body-velocity
  passes of the step on the current state. These are the passes of a forward pass that those fields come from.
  On cpu and the simulator the passes run on a copy of the state. On trainium they run on the device state, and
  their outputs go to scratch device memory, so no field the step or `sim.read` sees is written. The poses device
  memory holds after a trainium step are those the step started from: one step behind, and zero before the first
  step. So the passes are needed, and they cost three kernel launches per call (see
  [Devices](../devices.md#terms-queries-and-tools)).

  The terms that run on trainium are checked against cpu (the simulator, for those with a cable) on the
  simulator; the same check on a NeuronCore is `tests/chip/coupling/test_joined_resident.py`, not yet run on a
  chip. `rigid_fem_cable_joint` and `rigid_cloth_cable_joint` are also checked on a trainium Sim whose launches
  run in the NKI simulator, over three coupled steps with a moving body.
- Through `add_deformable` the device is also limited by the material: a cable runs on the simulator and
  trainium only, and PBD `attach=` is refused on trainium.

## Examples

- `examples/coupling/liquid_and_ball.py`: a light ball floats on a liquid pool coupled to it with `couple=`,
  and sinks in a second scene without it. Run `python examples/coupling/liquid_and_ball.py --no-compare`.
- `examples/tutorials/05_soft_and_rigid.py`: a soft FEM block holds a rigid box through `attach=`. Run
  `python examples/tutorials/05_soft_and_rigid.py`.

## Limits

- One link with a coupling step per Sim; in a scene, one deformable kind that couples or attaches.
- A scene whose bodies couple or attach takes no `ns.coupling.Options` of its own.
- MPM bodies of a scene cannot couple to rigid bodies: the MPM-rigid step moves particles force-free.
- Attachments and coupling samples are set up at the scene's initial pose.
- The SPH-rigid link needs the Euler integrator, no constraints (no possible contact between rigid geoms, no
  equality, no joint or tendon limit, no friction loss), every body a direct child of the world, no mocap
  body (so no camera in a coupled scene), principal inertia axes aligned with each body frame, and at least
  one degree of freedom.
- The PBD-rigid and cable-rigid links need a float32 simulation (the default dtype of `scene.build`).
