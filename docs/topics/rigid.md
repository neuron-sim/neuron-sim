# Rigid bodies

This page covers the rigid topic, `ns.rigid`: the MuJoCo-style rigid-body pipeline that every step runs, the
options that change it, the load terms that push bodies around, and the queries on the current state.

## What it simulates

- Kinematics of bodies, joints, geoms and sites, centres of mass and the joint-space mass matrix of every
  kinematic tree.
- Bias and passive forces: gravity, Coriolis and centrifugal terms, joint and tendon springs and dampers,
  fluid forces and gravity compensation.
- Tendons as kinematics (length, velocity and their Jacobian).
- Integration with the model's integrator, or one chosen in the options: `"euler"`, `"implicitfast"` or `"rk4"`.
- Per-environment body records (mass, centre of mass, inertia) for the centre-of-mass pass, so each
  environment can carry its own bodies.
- A separate population of maximal-coordinate bodies, advanced on the same clock as the model.

## Switching it on

The rigid step runs in every simulation; no option is needed. A scene of simple shapes:

```python
import neuron_sim as ns

scene = ns.Scene(dt=0.002, integrator="implicitfast")
scene.add_plane()
box = scene.add_box((0.2, 0.2, 0.2), name="box", pos=(0.0, 0.0, 1.0), mass=0.5)
sim = scene.build(nenv=8, device="cpu")
sim.step(500)
print(box.get_pos()[:, 2])        # one height per environment
```

`ns.rigid.Options` changes the step. Pass it to `ns.Sim(..., options=[...])`, to `ns.Scene(options=[...])`
or to `scene.add_options(...)`:

```python
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu",
             options=[ns.rigid.Options(integrator="rk4", body_override=True)])
```

| Field | Default | What it does |
|---|---|---|
| `integrator` | `None` | `None` keeps the model's integrator; `"euler"`, `"implicitfast"` or `"rk4"` replaces it. Given to `ns.Sim(..., options=...)` or a Scene, it replaces the integrator before the model is checked, so it also loads a model whose own integrator is `implicit` or `discrete`, also when contact `Options(nonconvex=...)` builds the model. Any other value raises `ValueError`. |
| `body_override` | `False` | `True` declares per-environment `body_mass`, `body_ipos` and `body_inertia` (a `(3, 3)` central inertia in the body frame), each environment starting from the model's values. A mapping of those names gives the initial `(nenv, nbody, ...)` arrays; a name it leaves out starts from the model's values. The records reach the mass matrix, the gravity and velocity bias and the joint motion axes, so `M`, gravity and bias match a model recompiled with those values. They also set `xipos` (`sim.read`) to the record centre of mass, so `xfrc_applied`, gravity compensation, fluid forces and the load terms apply their loads there, with the record mass (and, for fluid forces and `noninertial_frame_load`, the record inertia). Only `ximat` keeps the model's inertial frame. The subtree velocity sensors (`subtree_linvel`, `subtree_angmom`) use the record mass, the subtree mass summed from it and the record inertia, on every device. Gravity compensation and fluid forces follow the records on `"cpu"` only (see Devices). A model with simple bodies (a root body with its centre of mass at its origin) has no mass-matrix entries between their own dofs, so attaching gives the model the full layout, as `<body simple="false">` on every body would: `M` and `qLD` then hold more entries than `sim.mjmodel.nC`. `ns.randomize.Options` does the same. |
| `maximal` | `None` | An `ns.rigid.MaximalBodies(...)` population of maximal-coordinate bodies advanced with the step. Its joints are `ns.constraint.Joint` records (see [constraints](constraints.md)). |
| `terms` | `()` | Load terms and mocap playback to run before every step: operator names or `ns.ops.Use(name, ...)` values (below). |

`ns.rigid.model_overrides(model, nenv=1, dtype=np.float32, names=None)` returns the starting body tables of
`body_override=True`: `body_mass` `(nenv, nbody)`, `body_ipos` `(nenv, nbody, 3)` and `body_inertia`
`(nenv, nbody, 3, 3)`, new writable arrays. `ns.randomize` starts from the same tables.

The body records are checked at attach and at `sim.solver("rigid").write(...)`: every value finite, masses at
least 0, and each inertia symmetric with principal moments that keep the triangle inequality. A bad record
raises `ValueError` naming the field, the first bad environment and body, and nothing is written.

## State

The rigid state is the simulation state itself: `sim.read("qpos", "qvel")`, body poses such as `xpos` and
`xquat`, `qfrc_applied` and `xfrc_applied` for your own loads (`sim.write(xfrc_applied=...)`), and the
per-body handles of a Scene (`sim.entity(name).get_pos()`, `set_qpos`, ...).

`sim.solver("rigid")` exists when `ns.rigid.Options` is attached. It reads and writes:

- the maximal-body fields by their plain names (`xpos`, `xquat`, `velocity`, `force`, ...); writes accept
  loads, `beta` and the masks only;
- the body-override tables `body_mass`, `body_ipos` and `body_inertia`;
- the history of each switched-on load term, `<term>_<field>` (for example `disturbance_event_load`).
- the step counter `<term>_step` of `disturbance_event`, `spatial_load_regions` and
  `resident_mocap_sequence`: the number of steps since attach or since the environment's last reset.

`write` replaces the whole batch (it takes no `env_ids`). `sim.solver("rigid").reset(env_ids)` restores the
selected environments with their declared state, load-term history included. A plain `sim.reset` also puts
that history back to its attach values, the `correlated_external_load` episode number included, so that term
repeats its attach episode. Only `sim.solver("rigid").reset` starts a new random episode of
`correlated_external_load` in those environments.

## Terms, queries and tools

Load terms run before every step and add a body load to `xfrc_applied`. Each keeps its own history, so it
replaces its load of the previous step and keeps every other change of `xfrc_applied` as your own load. It
computes its load from the poses and velocities the step starts from, so no `sim.forward()` is needed after
a reset. Before each step every load term runs the kinematics, centre-of-mass and body-velocity passes of the
step on the current state: on `"cpu"` and `"simulator"` on a copy of it, on `"trainium"` on the device state
with their outputs in scratch device memory, which leaves the state unchanged. A saved state (`sim.save`,
`sim.get_state`) records the terms, their order and their constants with every `sim.configure` applied, and
restores only into a Sim whose terms are the same (see [state](../guide/state.md)).

- `disturbance_event`: scheduled world wrenches at body-local points. Constants: `start`, `stop` (step
  indices), `body_id`, `local_pos`, `force`, `torque`; tables are `(N, ...)` for every environment or
  `(nenv, N, ...)`.

  The step index is the term's own counter of steps since attach or the environment's last reset, not
  the simulation time: it stays exact over any number of steps, and writing `time` does not move it.

  ```python
  import neuron_sim as ns

  push = ns.ops.Use("disturbance_event", start=(200,), stop=(210,), body_id=(1,),
                    local_pos=((0.0, 0.0, 0.0),), force=((0.0, 80.0, 0.0),), torque=((0.0, 0.0, 0.0),))
  sim = ns.Sim(ns.asset("humanoid"), nenv=8, device="cpu", options=[ns.rigid.Options(terms=[push])])
  sim.configure("disturbance_event", force=((0.0, -80.0, 0.0),))   # new constants for the next steps
  ```

- `correlated_external_load`, `disturbance_envelope`, `impulse_envelope`, `body_drag_view`,
  `noninertial_frame_load` and `spatial_load_regions`: the other load terms, switched on the same way
  (`Options(terms=["noninertial_frame_load"])` with its constants in `ns.ops.Use`). The constants of each
  are listed in the `ns.rigid.Options` docstring. A term may be named once in `terms`; give one `ns.ops.Use`
  with all its events.
- `sim.query("inverse", qacc=None)`: the generalized force `qfrc_inverse[nenv, nv]` that produces the
  acceleration `qacc` at the current state (the stored `qacc` when none is given). `qacc` is a
  `(nenv, nv)` NumPy array of the Sim dtype. The simulation is unchanged. The constraint force in it is the
  reaction of the constraint rows (joint limits, contacts, equalities, friction loss) at the requested
  acceleration, as in MuJoCo's `mj_inverse`: applying the result as `qfrc_applied` gives back `qacc`, also at
  an active limit or contact. A non-finite `qacc` row gives a non-finite result row on every device; the
  other rows are answered.
- `sim.query("dynamics_query", body_ids=..., points=..., env_ids=None)`: point Jacobians (`jacp`, `jacr`),
  the mass matrix, gravity and the whole velocity-dependent bias for one body and one world point per
  selected environment. The bias includes the tendon-armature bias of spatial tendons. With
  `Options(body_override=...)` or randomized bodies, mass, gravity and bias use each environment's own body
  records. Nothing is stepped or changed.
- `sim.query("task_effective_mass", body_ids=..., points=..., direction=..., dof_mask=None, env_ids=None)`:
  mobility and effective mass along a world direction at a body point, with chosen dofs locked (`dof_mask`
  is boolean, `(nv,)` or `(N, nv)`, False for a locked dof).
- `sim.query("task_constrained_response", direction=..., env_ids=None)`: mobility along a generalized
  direction (`(nv,)` or `(N, nv)`) under the active equality constraints, from the last forward pass
  (call `sim.forward()` first after a step for the current positions).

Queries need no option: the topic does not have to be attached.

Seven rigid operators are not part of any step and have no `ns.ops.run` call (it raises `DeviceUnavailable`
for them):

- `rk4_external_inputs`, `rk4_stage_refresh`, `smooth_force_sources` and `tendon_path_index` are host
  descriptions: host code with no kernel and no reference. Get the module with `ns.ops.locate(name, "host")`
  and use the functions it defines (each has a `build`).
- `rk4_stage_contact_accel`, `rk4_transient_contact_velocity` and `rk4_warmstart_commit` are kernels with no
  array-level entry. Build one with `ns.ops.build(name, ...)` and run it port by port with
  `ns.ops.launch(kernel, device=..., **ports)`. `rk4_warmstart_commit` is the whole free-sphere contact RK4
  program (four stages, the committed state and the warm-start acceleration); the RK4 step
  (`Options(integrator="rk4")`) uses only its warm-start copy, not the program. All three are verified on
  Trainium: their simulator tests, against the MuJoCo C step, pass with every launch on a NeuronCore.

The full list, with the status of each operator: [operator catalogue](../operators/rigid.md).

## Devices

`device="cpu"` is the reference device (NumPy on the host; `"reference"` is also accepted). `"simulator"`
runs the NKI kernels in the NKI simulator and `"trainium"` on a NeuronCore. See [devices](../devices.md).

- The rigid step, the integrator choice, `body_override` and the maximal population (ball, hinge, slider and
  fixed joints) run on every device.
- Gravity compensation and fluid forces follow per-environment body records on `"cpu"` only: their
  `"simulator"` and `"trainium"` kernels take the model's body mass and inertia. Attaching `body_override`
  on those devices to a model with gravity compensation (bodies with `gravcomp`, gravity on) or fluid forces
  (`density` or `viscosity` above zero) raises `ns.errors.UnsupportedSettingError`
  (also a `NotImplementedError`). `ns.randomize.Options` with a body range (`mass`, `com` or `shape`) does
  the same.
- The subtree momentum kernel reads the record mass and inertia on `"simulator"` and `"trainium"`, so the
  subtree velocity sensors follow the records on every device.
- The load terms run between steps on the host; `disturbance_event`, `disturbance_envelope`, `impulse_envelope` and
  `correlated_external_load` launch their operator on the Sim's device (the kernel on `"simulator"` and
  `"trainium"`, the NumPy reference on `"cpu"`). On `"trainium"` they read their history and `xfrc_applied` from
  the device, and the passes that give the bodies' poses run there (three kernel launches per term and step). That
  path is checked on trainium code whose launches run in the NKI simulator, not yet on a chip. Next to body
  records, a model with gravity compensation or fluid forces is refused on `"trainium"` as above.
- `resident_mocap_sequence` (mocap playback, one sample per step) runs on `"simulator"` only; other devices
  raise `NotImplementedError`.
- `inverse` evaluates the constraint reaction at the requested acceleration on every device. On `"trainium"` it
  computes the same terms from the device state: with constraint rows (a joint limit, contact, equality or
  friction loss in the model) it first runs the passes of the forward pass the rows come from (kinematics, the
  centre-of-mass pass, tendons, `crb`, collision, contact material, constraint assembly and its row
  extensions, `com_vel`, `passive`, `rne`; not the factorization, actuation or solver) on the resident state,
  into storage of the query's own, so no tensor of the Sim is written. It needs continuous dynamics without
  tendon armature, and raises `NotImplementedError` naming the reason otherwise. It also needs one core and
  envs_per_partition 1: a sharded or packed Sim raises `ns.errors.UnsupportedSettingError` (also a
  `NotImplementedError`). `dynamics_query` runs on every device (on trainium: one core, envs_per_partition 1).

## Examples

- `examples/rigid/falling_shapes.py`: a box, a sphere, a capsule and a cylinder fall on a plane; rest heights
  against the expected ones. `python examples/rigid/falling_shapes.py --nenv 8 --steps 800`
- `examples/quick_start.py`: a batch of humanoids with `ns.Sim`: controls, steps, state, a reset and status
  flags. `python examples/quick_start.py --device cpu --nenv 4 --steps 50`

## Limits

- The engine runs the `euler`, `rk4` and `implicitfast` integrators. A model with MuJoCo's `implicit` or
  `discrete` integrator raises `ns.errors.UnsupportedModelError` when the Sim is made, unless
  `ns.rigid.Options(integrator=...)` is among its options: the override is applied before the model is
  checked, so the model loads and runs with the integrator the Options name. `sim.mjmodel` keeps the
  model's own integrator, and a `mujoco.MjModel` you pass is not changed. This holds with contact
  `Options(nonconvex=...)` too: the override is set in the source before the meshes are decomposed.
- Model enable flags other than `energy` and `invdiscrete` raise `NotImplementedError` when the Sim is made,
  and so do MJCF `flex`, plugins and the ellipsoid fluid model.
- Fluid forces (`density` or `viscosity` above 0) with the `implicitfast` integrator raise
  `ns.errors.UnsupportedModelError` when the Sim is made, unless both the spring and damper passive forces
  are disabled: that step has no fluid-drag derivative. Use `euler` or `rk4`, or set both to 0.
- A spatial tendon that wraps two or more geoms in a row between two sites (or the idlers after a spool) must
  use only cylinders there; spheres raise `ns.errors.UnsupportedModelError` when the Sim is made. The
  `implicitfast` integrator refuses damped slack cables and plastic tendons the same way, when the Sim is
  made, unless the damper passive force is disabled; use `euler` or `rk4`. A tendon spring range with
  lower > upper raises `ns.errors.InvalidArgumentError` when the Sim is made.
- Polynomial stiffness or damping, actuator damping and geom or pair adhesion raise `NotImplementedError`
  later, when the step is built (the first step or forward).
- Mocap playback runs on `"simulator"` only; the load terms run on every device (see Devices).
- Per-environment body records (`body_override`, `ns.randomize`) set the mass matrix, gravity, bias, joint
  motion axes and `xipos`, and through `xipos` the point where `xfrc_applied`, gravity compensation, fluid
  forces and the load terms apply. `sim.read("ximat")` keeps the model's inertial frame. The subtree
  velocity sensors (`subtree_linvel`, `subtree_angmom`) weight each body with its record mass and spin it
  with its record inertia, on every device. Gravity compensation and fluid forces use the records on
  `"cpu"` only; on the other devices the combination is refused at attach (see Devices). The sph-rigid,
  cable-rigid, cloth-rigid and fem-rigid links (cable, cloth and FEM `attach=`) keep their samples and tie
  points on the bodies on `"cpu"` and `"simulator"`; on `"trainium"` they are refused next to the records.
  The sph-cable-rigid, sph-cloth-rigid, sph-fem-rigid, sph-mpm-rigid, mpm-cable-rigid and mpm-cloth-rigid
  links keep their points on the bodies on `"cpu"` and `"simulator"` (they have no trainium program), and
  their operators move the bodies with each environment's record mass and inertia. The rigid_fem_cable_joint
  and rigid_cloth_cable_joint terms of the joined fem-cable and cloth-cable links keep their anchors on the
  bodies, and their operators use the record masses and inertias. The pbd-rigid link (PBD `attach=`,
  `Link('pbd', 'rigid')`) turns each body about its record centre of mass with the record mass and inertia on
  `"cpu"` and `"simulator"` (its step runs on the host there) and is refused next to the records on
  `"trainium"`. The PGS and TGS solves
  follow the records on every device: their kernels read the record mass and inertia from `cinert` (and TGS
  the record centre of mass).
  The cable slider path (`ns.coupling.Options(link, slider=...)`, cpu and simulator) keeps its anchors on the
  bodies too, and carries the slider's inverse masses and inertias, given for the model's bodies, to the
  records. The render pose export and shadows (`ns.render.Options(poses=..., shadows=True)`) pose the cameras
  and lights that track a centre of mass from the records, on every device.
- `sim.solver("rigid").write` replaces the whole batch; it has no `env_ids`.
- Maximal joint kinds other than plain ball, hinge, slider and fixed joints run on the reference device only
  (see [constraints](constraints.md)).
