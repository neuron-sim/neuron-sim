# Constraints and solver settings

This page covers two topics that work together: `ns.constraint`, which assembles the constraint rows of a
step, and `ns.solver`, which solves them. It also covers maximal-coordinate joints and loop graphs, sleeping
and the solver variants that run on the host.

## What it simulates

- Constraint rows assembled in every step from the model: equality constraints (`connect`, `weld`, `joint`
  and `tendon`), joint and tendon limits, friction loss, and contacts with frictionless, pyramidal or
  elliptic cones.
- The model's constraint solver, Newton or conjugate gradient (CG), with its iteration budget; Newton also
  per island when the model keeps MuJoCo's islands on.
- Fixed-round projected Gauss-Seidel (PGS), and a TGS solve that also integrates, with substeps.
- A NoSlip pass after the Newton solve, and a cone-group solve.
- Sleeping islands of maximal-coordinate bodies.
- Maximal-coordinate joints of all kinds (point on a line, universal, gear, screw, latch, distance and
  more) on the population of `ns.rigid.Options(maximal=...)`, and the recovery of a separate loop graph.

## Switching it on

Constraint assembly and the model's solver run in every step; no option is needed. Equality constraints,
limits and the solver settings come from the model (`<equality>`, joint `range`, `<option solver=...
iterations=...>`).

`ns.solver.Options` replaces or follows the solve:

```python
import neuron_sim as ns

sim = ns.Sim(ns.asset("boxstack"), nenv=8, device="cpu",
             options=[ns.solver.Options(method="newton", iterations=50)])
sim.step(600)
```

| Field | Default | What it does |
|---|---|---|
| `method` | `None` | `None` keeps the model's solver. `"newton"` or `"cg"` replaces it. `"pgs"` declares fixed-round PGS. `"tgs"` declares TGS as solver and integrator. |
| `iterations` | `None` | TGS iterations with `method="tgs"`; otherwise the model's iteration budget. |
| `substeps`, `restitution`, `threshold`, `load_steps` | `1`, `0.0`, `0.0`, `()` | TGS settings, only with `method="tgs"` (`ValueError` otherwise). `load_steps` apply `xfrc_applied` at resident substeps instead of through the start velocity (it counts once) and run on device `"trainium"` only (`NotImplementedError` on `"cpu"` and `"simulator"`). |
| `noslip_iterations` | `0` | A positive count runs that many NoSlip iterations after the Newton solve. The model must disable islands and use Newton (or set `method="newton"`). |
| `cone_groups` | `False` | `True` replaces the Newton or CG solve by the cone-group solve; the model must disable islands. |
| `sleep` | `None` | An `ns.solver.Sleep(nbody, linear_threshold, angular_threshold, sleep_duration, ...)` advance of maximal-coordinate bodies. |
| `terms` | `()` | Terms to run before or after every step (below). |
| `pgs_contact`, `pgs_warmstart`, `pgs_solve`, `pgs_rows`, `pgs_rows_beta`, `clutches`, `motors` | `None`, `None`, `None`, `()`, `0.2`, `None`, `None` | Variants of the PGS solve, with `method="pgs"`. |
| `noslip`, `conveyor` | `None`, `None` | Variants of the NoSlip pass, with `noslip_iterations`. |
| `tgs_contact`, `tgs_friction`, `tgs_warmstart`, `tgs_anchor_tol`, `distance_pairs`, `joint_loss`, `rotational_friction`, `tgs_exit` | `None`, `None`, `False`, `0.0`, `None`, `False`, `False`, `False` | Variants of the TGS solve, with `method="tgs"`. |

`method="pgs"` or `"tgs"`, `noslip_iterations` and `cone_groups` each replace the solve: set at most one of
them. The `ns.solver.Options` docstring describes every variant and the state it adds.

`ns.constraint.Options` recovers a separate maximal-coordinate loop graph after every step:

| Field | Default | What it does |
|---|---|---|
| `graph` | `None` | An `ns.constraint.LoopModel(nbody, body_id, joint_id, position_iterations, velocity_iterations)`: recover that graph after every step. |
| `inputs` | `{}` | Initial arrays of every loop field, by name without the `loop_` prefix (`xpos`, `xquat`, `velocity`, ...). Needs `graph`. |
| `loop` | `"sweep"` | How the graph is recovered: `"sweep"` (ordered position and velocity sweeps), `"moving"` (one mass-weighted solve per round, fixed and kinematic bodies as moving supports) or `"wake"` (a regularized velocity solve that also wakes and puts islands to sleep). |
| `wake` | `{}` | The constants of `loop="wake"`: `regularization`, `linear_threshold`, `angular_threshold`, `sleep_duration`. |
| `terms` | `()` | The constraint topic has no terms yet. |

Maximal-coordinate joints belong to the bodies of `ns.rigid.Options(maximal=ns.rigid.MaximalBodies(...,
joints=...))`. Each joint is an `ns.constraint.Joint(kind, ...)`; the kind selects the operator that projects
it in every step: `"point_line"`, `"point_plane"`, `"cylindrical"`, `"universal"`, `"planar"`, `"axis"`,
`"distance"`, `"clearance"`, `"bushing"`, `"spring"`, `"gear"`, `"screw"`, `"rack"`, `"differential"` and
`"latch"`, besides the base kinds `"ball"`, `"hinge"`, `"slider"` and `"fixed"`. `ns.constraint.Sweep(joints,
warmstart=True)` replays the previous step's impulses, and `Sweep(joints, method="iterated" | "wake" |
"breakable", iterations=n)` replaces the ordered sweep. Naming one of these operators in
`ns.constraint.Options(terms=...)` raises `ValueError` with the `ns.rigid.Options` call that selects it.

## State

The rows of the last step are simulation fields, read with `sim.read`: `efc_type`, `efc_id`, `efc_J`,
`efc_force` and `efc_active`. `qfrc_constraint` is the generalized constraint force. The keys `efc_type` and
`efc_id` are filled for the equality, friction-loss and limit rows; contact slots read as key 0, unless
`ns.solver.Options(cone_groups=True)` is set: then every row, contact slots included, carries its fixed key
from the model's row layout, and a reset keeps it. The key of every slot is fixed by the model, and the row queries (`equality_violation`, `constraint_row_view`,
`task_constrained_response`) take the keys of all rows from the model's row layout.

With `method="pgs"` or `method="tgs"`, `efc_force` is filled on every device: impulse / dt in the cone's row
encoding. TGS fills the contact rows (normal and sliding) and the slide-limit rows; its other rows are zero.
A `pgs_solve=...` hook leaves every row at zero, so touch, contact, force and torque sensors are refused next
to it.

- `sim.solver("solver")` reads the PGS histories (`pgs_type`, `pgs_impulse`, ...), the extra state of the
  selected PGS, NoSlip and TGS variants (`pgs_clutch_*`, `noslip_anchor_*`, `tgs_frame_*`, ...) and the sleep
  state without its `sleep_` prefix (`sleeping`, `body_island`, ...). `write` takes the sleep inputs
  (`wake_request`, `xfrc_applied`, ...) and the writable variant fields and replaces the whole batch.
  `reset(env_ids)` restores the selected environments with their histories. Without any of these choices
  there is no state, and `read` raises `NotImplementedError`.
- `sim.solver("constraint")` reads, writes and resets the loop graph by field name without the `loop_`
  prefix. It holds state only with a `graph`; `write` replaces the whole batch.

## Terms, queries and tools

- `ns.solver.Options(terms=[ns.ops.Use("pgs_split_impulse", slop=..., beta=..., max_speed=...,
  iterations=...)])`: after each step, pushes penetrating bodies apart in `qpos` without changing `qvel`.
  Needs a model whose joints are all free joints; `pgs_loop_drift` closes the drift of `connect`
  equalities on such models the same way.
- `ns.solver.Options(terms=[ns.ops.Use("tgs_joint_motor_budget", joints=..., target_pos=..., ...)])`:
  before each step, velocity motors with a force budget on hinge and slide joints, writing `qvel` only.
  `tgs_polynomial_joint` and `tgs_transmission_limit` work the same way.
- `sim.query("constraint_row_view", sources=..., capacity=...)`: the rows, forces and generalized force of
  chosen constraint sources; `sources` are `(type, id)` pairs, `(query, 2)` or `(nenv, query, 2)`, and
  `capacity` the rows kept per source.
- `sim.query("mixed_contact_dim_force")`: the generalized force of the contact rows alone.
- `sim.query("equality_violation", eq_ids=None)`: how far each equality constraint is from being met, in the
  last solved frame (the start of the last step, or the last `sim.forward()`). `eq_ids` takes equality names
  or ids, or one of them alone; in a scene a short name without the entity prefix works too. It returns
  `position`, `rotation` and `rows`, each `(nenv, k)` with one column per equality:
  - `position`: the distance between the two anchors of a `connect` or `weld`, or the absolute error of a
    `joint` or `tendon` equality (in the joint's or tendon's unit);
  - `rotation`: for a `weld`, `torquescale * |sin(angle / 2)|` of the relative rotation; 0 for other kinds;
  - `rows`: the active rows found (3, 6 or 1; 0 where the equality is inactive, and its errors are 0 there).
- `sim.tool("noslip_restart", ...)`, `sim.tool("sleep_restart", ...)` and `sim.tool("tgs_restart", ...)`:
  save and restore the state of the NoSlip pass, the sleep advance and the last TGS step. `tgs_restart`
  restores on cpu only; it saves on every device.
- `sim.tool("maximal_joint_restart", action="save", body_ids=...)`: a checkpoint of the maximal bodies by
  stable body ID; `action="restore", saved=..., body_ids=...` writes one back, mapping its environments
  `src_ids` onto `dst_ids` (all, in order, by default). Every joint kind and param without carried state
  works, with the ordered sweep or `Sweep(method="iterated")`; the joint endpoints must form a forest (each
  body has at most one parent joint), else `ValueError`. The checkpoint holds `xpos`, `xquat`, `velocity` and
  `omega` only, so a population that carries joint or sweep state between steps (`Joint("screw")`,
  `Joint("rack")`, `Joint("latch")`, hinge or slider `params={"latch": True}`, `Sweep(warmstart=True)`,
  `Sweep(method="wake")` or `Sweep(method="breakable")`) is refused on save and restore with
  `NotImplementedError`. Restore is refused on device `"trainium"`.
- `sim.tool("maximal_shard_layout", groups=...)`: the shard partition of the maximal bodies' environments and
  the copies that move their step fields into and out of each shard. A population that carries joint or sweep
  state (the same list as above) is refused with `NotImplementedError` naming that state, since the copies
  would drop it. Not on device `"trainium"`.
- With a loop `graph` attached: `sim.tool("closed_loop_restore", action="save")` and
  `sim.tool("loop_edge_restart", action="save")` return a checkpoint of the loop state; `action="restore",
  saved=..., src_ids=..., dst_ids=...` writes one back. Both follow the loop recovery: an edge is active when
  it lies on a cycle or is enabled and resident, and a resident edge keeps its history whatever its cycles.
  `sim.tool("loop_constraint_history", previous=(graph, state))` plans the history transfers from a previous
  graph into the attached one (any number of resident edges), and `sim.tool("partition_closed_loop",
  before=..., after=...)` plans the copies of a shard repartition. These four tools hold the fields of
  `loop="sweep"`. With `loop="moving"` they work too: its added fields are outputs that every step rewrites
  and are not saved or moved. With `loop="wake"`, `closed_loop_restore`, `loop_edge_restart` and
  `partition_closed_loop` raise `NotImplementedError`, because its carried state (`qacc_warmstart`,
  `sleeping`, `quiet_time`, `previous_valid`) is not part of a checkpoint or a move.
  `loop_constraint_history` only plans: it writes nothing and works with every loop method.

The full lists, with the status of each operator: [constraint operators](../operators/constraint.md) and
[solver operators](../operators/solver.md).

## Devices

`device="cpu"` is the reference device (NumPy on the host; `"reference"` is also accepted). `"simulator"`
runs the NKI kernels in the NKI simulator and `"trainium"` on a NeuronCore. See [devices](../devices.md).

- Constraint assembly, Newton (with or without islands), CG, `method="pgs"`, `method="tgs"`,
  `noslip_iterations`, `cone_groups` and a `Sleep` advance with its default decision and wake run on every
  device.
- The variants run inside the step, in the host form of their stage, on every device: `pgs_contact`,
  `pgs_warmstart`, `pgs_solve`, `pgs_rows`, `clutches`, `motors`, `noslip`, `conveyor`, every `tgs_*` field,
  `distance_pairs`, `joint_loss`, `rotational_friction` and the `Sleep` choices that add a hook to the sleep
  advance (decision, wake, joints, `source="noslip"`). The reference PGS, TGS or NoSlip solve or sleep step runs
  on the host and the variant's operators run on the Sim's device (on `"simulator"` and `"trainium"` their
  kernels, launched from the host stage). On `"trainium"` the stage runs between the resident launches: its
  ports are copied off the resident batch and its writes copied back before the next launch
  ([host stages](../devices.md#host-stages-in-the-trainium-step)). The `Sleep` before terms (supports, contacts,
  targets, gravity) run on every device, trainium included: they read and write the resident batch through the solver handle, and the resident sleep
  advance carries their state.
  The terms `tgs_joint_motor_budget`, `tgs_polynomial_joint`, `tgs_transmission_limit`, `pgs_split_impulse`
  and `pgs_loop_drift`, and the solver tools (`sim.tool`), run their operator on the Sim's device too: the NumPy
  reference on `"cpu"`, the kernel on `"simulator"` (the restart, restore, shard-layout and wake-receipt tools
  are host tables with no kernel).
- `ns.constraint.Options(loop="moving")` and `loop="wake"` run on the host; `"trainium"` raises
  `NotImplementedError`.
- Maximal joint kinds other than plain `"ball"`, `"hinge"`, `"slider"` and `"fixed"` (without params), and
  every `Sweep` other than the plain ordered sweep (`warmstart`, `drift` and the `"iterated"`, `"wake"` and
  `"breakable"` methods), run on the reference device only; `"simulator"` and `"trainium"` raise
  `NotImplementedError` naming the operator. The operator list gives these operators, and `maximal_motor`
  that the iterated and wake sweeps run, the status "reference only", because the step runs them on cpu
  only. Their kernels can still be tried by name: `ns.ops.run(name, ..., device="simulator")` when the
  kernel has an array-level entry, otherwise `kernel = ns.ops.build(name, ...)` and
  `ns.ops.launch(kernel, device="simulator", **ports)`.
- A maximal population without joints (`MaximalBodies(..., joints=())`, free motion only) runs on `"cpu"`
  and `"simulator"`; on `"trainium"` attaching it raises `NotImplementedError` naming `maximal_free_motion`,
  because the trainium step program needs at least one joint. Give the population at least one joint there.
- `maximal_loop_step` is called by name: `ns.ops.run("maximal_loop_step", graph, data)` on `"cpu"`, with
  `graph` an `ns.constraint.LoopModel` and `data = ns.ops.locate("maximal_loop_step",
  "static").make_data(graph, nenv, dtype)` filled in; on a device `kernel = ns.ops.build("maximal_loop_step",
  graph)` and `ns.ops.launch(kernel, device="simulator", **ports)`.
- `equality_violation` reads the rows with `sim.read` and reduces them on the host, on every device.
- `mixed_contact_dim_force` runs on `"simulator"` and `"trainium"` only; the reference device raises
  `NotImplementedError`. `maximal_joint_restart` cannot restore on `"trainium"`, and `maximal_shard_layout`
  does not run there.

## Examples

- `examples/solver/constraints_and_solvers.py`: a box stack with the model's solver, then Newton and CG
  (`ns.solver.Options(method=...)`) on the model with islands off; a chain of `connect` joints and a `weld` with a stiff and a soft
  `solref`, measured with `sim.query("equality_violation")`.
  `python examples/solver/constraints_and_solvers.py --steps 600`

## Limits

- MuJoCo models solve with islands by default, and Newton then solves island by island. The step plan has
  a CG solve only with islands off: a CG model with constraints and islands on raises `NotImplementedError`
  ("Missing plan segments") when the step is planned. `noslip_iterations` and `cone_groups` need islands off
  too. Turn them off with `<flag island="disable"/>` in the model.
- The model's own `solver="PGS"` and `noslip_iterations` settings are refused when the Sim is made; use
  `ns.solver.Options(method="pgs")` and `ns.solver.Options(noslip_iterations=n)` instead.
- With the `rk4` integrator, `method="pgs"`, `noslip_iterations` and `cone_groups` raise
  `NotImplementedError` when the step is planned (the intermediate solves cannot use a replaced solver).
- Equality constraints other than `connect`, `weld`, `joint` and `tendon` raise `NotImplementedError`.
- The solver variants and the sleep choices run their reference solve or sleep step on the host on every device
  (on `"trainium"` as a host stage between the resident launches); the maximal joint kinds with params and the
  `Sweep` methods run on the reference device only. A maximal population without joints is
  refused on `"trainium"`.
- `sim.solver("solver").write` and `sim.solver("constraint").write` replace the whole batch.
