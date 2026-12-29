# Actuation and PD control

This page covers the actuation topic, `ns.actuation`: the model's actuators, PD servos added with
`Scene.add_robot`, per-joint control from an entity handle, and the drives, PD laws and tools that
`ns.actuation.Options` adds.

## What it simulates

- The model's actuators in every step: joint, tendon and site transmissions, activation dynamics (none,
  integrator, filter, exact filter, muscle) and the fixed, affine and muscle gain and bias laws.
- PD servos per joint, added by `Scene.add_robot(kp=, kv=, control=)`: position servos, velocity servos and
  plain motors, chosen per joint.
- Implicit PD feedback after ordinary actuation, with per-environment targets and gains.
- Explicit scalar drives with delay lines: a motor curve or a small MLP per actuator.
- A general drive that advances activation itself, and a chain of drive laws and in-step operators (rate
  limits, thermal derating, power budgets, DC windings, drivetrains and more) on the host.

## Switching it on

The model's actuators run in every step; no option is needed. Write controls with `sim.write(ctrl=...)` or
through an entity. The shortest way to PD control is `Scene.add_robot`:

```python
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
# ns.asset("arm") is a fixed forearm with a five-finger hand, raised above the ground without its own floor;
# every hinge joint gets a position servo
arm = scene.add_robot(ns.asset("arm"), name="arm", pos=(0.0, 0.0, 0.15), world=False, kp=50.0, kv=5.0,
                      force_range=(-20.0, 20.0))
sim = scene.build(nenv=16, device="cpu")

for _ in range(100):
    arm.control_dofs_position(0.3)
    sim.step()
print(arm.get_dofs_force().shape)      # (16, n_dofs): the actuator force on each dof in the last step
```

The PD arguments of `scene.add_robot(file, *, name=None, pos=(0, 0, 0), quat=(1, 0, 0, 0), fixed_base=None,
kp=None, kv=None, control=None, force_range=None, joints=None, world=True)`:

| Argument | Default | What it does |
|---|---|---|
| `kp` | `None` | Position gain: one value, one per controlled joint, or a mapping joint name to value. Needed (> 0) for position control. |
| `kv` | `None` | Damping gain of position servos (>= 0, default 0) and gain of velocity servos (> 0). |
| `control` | `None` | `"position"` (the default when `kp` is given), `"velocity"` (the default when only `kv` is given) or `"force"` (a motor; `kp` and `kv` are not used); or a mapping joint name to kind. |
| `force_range` | `None` | `(low, high)` limits of the actuator force (position and velocity servos) or of the control (motors), for every controlled joint or per joint. |
| `joints` | `None` | Names of the hinge and slide joints to control; default every hinge and slide joint, in file order. |

When `kp`, `kv` or `control` is given, every controlled joint gets one actuator named like the joint, and
the file's own actuators on those joints are removed. A position servo applies `kp * (target - q) - kv *
qdot`, a velocity servo `kv * (target - qdot)`, a motor the force asked for. `joints` and `force_range`
alone raise `SceneError`.

The `kv` term is a damping force. MuJoCo's Euler step integrates it explicitly, which diverges once `kv * dt`
exceeds about twice a joint's inertia (the hand's finger joints, about 2e-4 kg m^2, with `kv=5` and `dt=0.002`).
So a scene made with `ns.Scene()` and no `integrator=` is built with `implicitfast` as soon as `add_robot`
gives a position servo `kv > 0` or a velocity servo. It keeps the integrator it has when the scene came from a
source, when `integrator=` or `ns.rigid.Options(integrator=...)` chose one, or when the scene has a deformable
body (their links to rigid bodies need Euler). When the implicitfast step cannot run the model (fluid forces, a
delayed actuator), the build keeps Euler and warns.

The entity handle drives them:

- `arm.control_dofs_position(target, dofs=None, env_ids=None)`: position targets through the position
  servos.
- `arm.control_dofs_velocity(target, dofs=None, env_ids=None)`: velocity targets through the velocity servos.
- `arm.control_dofs_force(force, dofs=None, env_ids=None)`: generalized forces through the motors.
- `arm.control_kinds()`: for every dof, the kinds of the actuators that drive it (`"position"`,
  `"velocity"`, `"force"` or `"other"`).
- `arm.control(ctrl, env_ids=None)` and `arm.get_ctrl()`: the raw controls of all the entity's actuators.
- `arm.get_dofs_position(dofs=None, env_ids=None)`: `(n, k)` positions read from `qpos`; by default every
  hinge and slide dof. Selecting a ball or free joint dof raises `ControlError`: read those with `get_qpos`.
- `arm.get_dofs_velocity(dofs=None, env_ids=None)`: `(n, k)` velocities read from `qvel`; by default every dof.

Targets are `(n, k)` or `(k,)` for the `k` selected dofs. A dof without an actuator of the asked kind raises
`ControlError`, naming the dof and the kinds it has; a target of the wrong shape raises `ShapeError`.

`ns.actuation.Options` selects at most one drive per step:

| Field | Default | What it does |
|---|---|---|
| `drive` | `None` | `"general"`: a general drive replaces actuation and advances activation itself; `chambers` adds its dual-chamber fluid drives. `"resident_act_derivative_pack"`: actuation with activation derivatives packed by address (same forces). `ns.ops.Use(name, ...)` of a drive law, for example `ns.ops.Use("drive_lag", tau_rise=..., tau_release=..., gain=..., bias=...)`: a law of the drive chain replaces actuation. Every drive law has required constants, so a bare name raises `ValueError`. |
| `channels` | `()` | `ns.actuation.Channel(actuator, drive=None, delay=0)` items: explicit scalar drives with a delay line of 0 to 64 steps. `drive` is an `ns.actuation.Motor(stall, free_speed, limit, load=0.0)` or an `ns.actuation.MLP(weights, bias, output, output_bias)` with 1 to 32 hidden units. |
| `implicit_pd` | `None` | An `ns.actuation.ImplicitPD(mass_response, pd_speed=None, pd_drive=None, pd_brake=None, initial={})`: implicit feedback after ordinary actuation, before the acceleration. The torque-speed envelope (`motor_envelope`) applies only when all three tables `pd_speed`, `pd_drive` and `pd_brake` are given. |
| `pd_law` | `None` | With `implicit_pd`, always: another law in place of the implicit PD step, for example `Options(implicit_pd=ns.actuation.ImplicitPD(...), pd_law="implicit_pd")`; a `pd_law` without `implicit_pd` raises `ValueError`. Given as `ns.ops.Use(name, ...)` with its constants (joint-space, ball-joint, task-space and transmission laws). A bare name works only for the laws without required constants (`implicit_pd`, `implicit_pd_ball`, `implicit_pd_coupled`, `pd_actuator_allocation`, `pd_constraint_projection`, `pd_gain_transition`, `pd_inverse_feedforward`, `pd_periodic_track`, `pd_replan`, `pd_rotation_curve`); for the others it raises `ValueError`. |
| `inserts` | `()` | A tuple of in-step operators of the drive chain, each `ns.ops.Use(name, ...)` with its constants, with `drive=None` or a drive law, for example `inserts=(ns.ops.Use("drive_slew", rise=..., fall=..., lower=..., upper=...),)`. One insert given alone is taken as a 1-tuple. Every insert except `action_interpolation` has required constants, so a bare name raises `ValueError`. Insert constants are checked when the Sim is attached: a bad value raises `ns.errors.OptionsError` naming the insert and the constant. |
| `initial` | `{}` | Initial arrays of drive-chain state by field name (`<operator>_<field>`). |
| `chambers` | `None` | An `ns.actuation.Chambers(actuator_id, area, volume0, bulk_modulus, valve_coef, leak_coef, forcerange, supply_pressure, return_pressure, substeps=1)`: the listed unit motors become dual-chamber fluid drives of the general drive (`dual_chamber_drive`). It selects the general drive by itself (`drive` is `None` or `"general"`). Each listed actuator gets two more `act` slots, the A and B chamber pressures, after the model's own; its `ctrl` is the valve command. The pressures start at zero after attach and after `sim.reset`; set them with `sim.write(act=...)`. Refused with another drive, `channels`, `implicit_pd`, `inserts` or `initial`. |
| `terms` | `()` | `ns.ops.Use("drive_wakeup", transmission=...)`: before each step a changed `ctrl` wakes the sleeping islands its drive acts on (needs `ns.solver.Options(sleep=...)`). `transmission` is required: a bare `"drive_wakeup"` is refused when the options are attached. Its value and the sleep option are checked only at the first step. |

Two of `drive`, `channels` and `implicit_pd` together raise `ValueError`. The module docstring of
`neuron_sim.actuation.solver` lists every drive law, insert and PD law with its constants.

Three activation laws need one of two optional pairs of constants besides their required ones; the call
attaches only with one pair given:

```python
ns.actuation.Options(drive=ns.ops.Use("drive_irregular_clock", capacity=..., tau=...))   # or omega=..., damping=...
ns.actuation.Options(drive=ns.ops.Use("actuator_multirate_activation", period=..., phase=..., step_ticks=...,
                                      gain=..., bias=..., tau_rise=..., tau_release=...))  # or omega, damping
ns.actuation.Options(drive=ns.ops.Use("drive_fractional_delay", capacity=..., delay=..., second_order=...,
                                      gain=..., bias=..., tau_rise=..., tau_release=...))
```

For `drive_fractional_delay`, `tau_rise` and `tau_release` serve the drives where `second_order` is false;
the drives where it is true need `omega` and `damping` too.

Dual-chamber fluid drives on two unit motors (actuators 0 and 2):

```python
chambers = ns.actuation.Chambers(actuator_id=[0, 2], area=[[1, 2], [2, 1]], volume0=[[4, 4], [4, 8]],
                                 bulk_modulus=[4, 8], valve_coef=[.25, 1], leak_coef=[.5, 0],
                                 forcerange=[[-2, 2], [-8, 8]], supply_pressure=9, return_pressure=1)
sim.attach(ns.actuation.Options(chambers=chambers))
```
A drive law's own force goes through the model's actuator settings as ordinary actuation does:
actuators in a group turned off with `actuatorgroupdisable` give no force, and the actuators' `forcerange`,
the tendon and joint `actuatorfrcrange` and gravity compensation apply. A force an insert returns goes
through the tendon and joint limits and gravity compensation, not through `forcerange`. The PD laws that
replace actuator forces (`pd_law.replace_forces`) also give no force to actuators in a group turned off with
`actuatorgroupdisable`. The laws that choose which actuators to drive (`pd_actuator_allocation`,
`pd_coupled_antiwindup`, `implicit_pd_energy_budget`, `pd_energy_tank`, `implicit_pd_sample_hold`,
`implicit_pd_transfer`, `pd_target_shaping`) treat those actuators as not driven. They allocate no command,
charge no energy and carry no integral or force state for them. Two drive laws differ:

- With `cam_profile_drive` and `drive_slider_crank`, the shaft or crank torque is added at the joint after
  the joint force limits. The joint's `actuatorfrcrange` does not bound it, for the law's own force and for
  an insert's force alike. The actuators' `forcerange` still limits the follower or slider force of the
  law's own force. `drive_slider_crank` also clips the slider force, its own and an insert's, to its
  `forcerange` constant (unlimited by default). The joint limits apply to the other actuators.

Every drive law refuses, when attached, a model whose actuators ordinary actuation does not support (for
example an actuator `delay`) with `ns.errors.UnsupportedModelError`.

## State

The actuation state is part of the simulation state: `ctrl` (written with `sim.write(ctrl=...)` or the
entity methods), `act`, `actuator_force` and `qfrc_actuator`. `entity.get_dofs_force()` reads the
`qfrc_actuator` columns of the entity's dofs as the last step or forward computed them.

`sim.solver("actuation")`:

- `read()` returns the declared drive state: implicit PD history, drive-chain state, the state of a PD law;
- `write(env_ids=None, **fields)` sets implicit PD inputs (`pd_target_length`, `pd_target_velocity`,
  `pd_kp`, `pd_kd`, `pd_selected`, `pd_enabled`, `mass_response`), drive-chain inputs or PD-law inputs, for
  all or the given environments. Written values last until the next `Sim.reset` of those environments,
  GymBatch and GymStep resets and autoresets included; `write(..., persist=True)` also makes them the reset
  values of the written environments;
- `reset(env_ids)` restores explicit delay lines, drive-chain state or PD-law state, and the inputs given at
  attach time (or by the last `persist=True` write).

## Terms, queries and tools

- `ns.actuation.Options(terms=[ns.ops.Use("drive_wakeup", transmission=T)])`: before each step, a changed
  drive command wakes the sleeping islands it acts on in the solver topic's sleep advance. `T` is
  `(nu, nbody)` over the sleep bodies.
- `sim.tool("action_routing", action=..., routes=..., slots=...)`: routes one frame of policy actions onto
  the control slots, clipped to the control ranges, and writes `ctrl`.
- `sim.tool("view_action_chunks", chunks=...)`: plays a per-environment control timeline into `ctrl` at the
  simulation time.
- `sim.tool("general_actuator_restart", action="save", actuator_id=...)`: saves `act` and `ctrl` by stable
  actuator ID and returns the archive bytes; `action="restore", actuator_id=..., archive=...` writes `act`
  back (and `ctrl` too with `restore_ctrl=True`), for all environments or the given `env_ids`.
- `sim.tool("drive_joint_init", ...)`: the entry drive state of each environment, then one frame.

The full list, with the status of each operator: [operator catalogue](../operators/actuation.md).

## Devices

`device="cpu"` is the reference device (NumPy on the host; `"reference"` is also accepted). `"simulator"`
runs the NKI kernels in the NKI simulator and `"trainium"` on a NeuronCore. See [devices](../devices.md).

- The model's actuators, the PD servos of `Scene.add_robot`, `channels`, `implicit_pd` (the implicit PD
  step), `drive="general"` and `drive="resident_act_derivative_pack"` run on every device.
- `chambers` runs on every device. On `"trainium"` attaching it places `act` and `act_dot` on the device
  again at the new width, and the general drive kernel advances the chamber pressures in the step.
- `pd_law="implicit_pd_ball"` runs on every device: on `"cpu"` its NumPy reference per ball joint, on
  `"simulator"` and `"trainium"` its kernel inside the step. There `force_min` and `force_max` are a scalar
  or one value per axis.
- The `dual_chamber_drive` and `implicit_pd_ball` kernels have chip tests in `tests/chip/actuation/` (by
  name and inside the step); they also run by name, for example
  `ns.ops.run("dual_chamber_drive", ..., device="trainium")`.
- Every other kernel of the topic is verified on Trainium by name: `tests/chip/actuation/test_<operator>.py` runs
  the operator's simulator tests with every kernel launch on a NeuronCore (`tests/support/chip_rerun.py`), against
  the same reference and tolerances. Their status is `"chip"`; inside a trainium step they launch as the next
  item says.
- The drive laws of the drive chain, every `inserts` operator and every other `pd_law` run on the host, on every
  device, at their place in the step: after `transmission` and `velocity`, before `acceleration`. On
  `"simulator"` and `"trainium"` each one launches its operator's kernel from the host, never the NumPy
  reference. The chain's standard `actuation` runs its segment kernel, and the transmission of a replaced force
  runs the `transmit` kernel of `actuation` (also by name: `ns.ops.entry("actuation", "transmit", "transmit")`).
  On `"trainium"` the step is a sequence of launches with the host between them: the chain or law reads its
  fields from the resident batch, launches its kernels on the NeuronCore, and writes its outputs back before
  `acceleration` runs. This path is verified with every launch in the NKI simulator
  (`tests/actuation/wiring/test_on_trainium.py`); `tests/chip/actuation/test_on_trainium.py` has not run on a
  chip yet.
- The constants of the chain's members and of the PD laws are checked when the Options are attached, on every
  device, and a bad one raises `ns.errors.OptionsError` naming the member and the constant. This includes the
  ranges a member's kernel does not check itself (resistances, capacities, ordered limits) and the shapes, ranges
  and masks that the NumPy reference and the kernel both refused only at the first step, each with its own
  message, also the shapes of force limits that may hold NaN (a force limit, weight or offset of the wrong shape:
  "constant force_min must be a scalar or broadcast to (2,), got shape (3,)"). A few rules only one side makes
  stay at the step, and a few attach checks are stricter than their references; `docs/design/wiring-audit-actuation.md`
  lists both.
- The drive chain guards its control as ordinary actuation does: a row with a non-finite control, or a value
  above 1e10, gets zero control in every channel; the other rows run as given.
- The drive chain and the PD laws keep a diverged environment to itself, with one rule on every device. An
  environment is refused when a field the chain or law reads holds a NaN or an infinity there (the control aside,
  which the guard above handles), or when a member's outputs or updated state come out non-finite there. A refused
  environment keeps its operator state and gets the standard actuation outputs (under a PD law: the forces
  ordinary actuation gave it); the members run on the other environments only, so no member's reference or kernel
  ever sees a non-finite value. The non-finite value stays in its own row, so a batch can reset that environment.
  The check runs on the host with the chain and the host PD laws, on cpu, `"simulator"` and `"trainium"` alike
  (no extra launch on trainium); `implicit_pd_ball`, whose kernel runs inside the resident trainium step, makes
  the same check in its kernel. A member state that may hold an infinity on purpose (`pd_async_measurement`'s held
  packet times, -inf for "no packet yet") is declared by the member (`INFINITE`); there only a NaN refuses. The
  diverged environment gets cpu's result on the simulator and on trainium, the others the result of a run without
  it, bit for bit (every member, with a NaN in every state field, in the joint velocity and in the member's own
  outputs: `tests/actuation/wiring/test_env_isolation.py`, `test_implicit_pd_ball_environments.py`). A member that
  refuses a batch whose values are all finite (a value out of its range, as a `drive_dc_link` voltage outside
  `[0, voltage_limit]`) refuses the step, on every device.
- `general_actuator_restart` and `implicit_pd_restart` work on a host batch only; `"trainium"` raises.
- `drive_wakeup` is accepted on every device.

## Examples

- `examples/actuation/control_modes.py`: one arm with position servos, velocity servos and a torque motor,
  chosen per joint with the `control=` mapping of `add_robot`. `python examples/actuation/control_modes.py`
- `examples/tutorials/03_pd_control.py`: PD control of a quadruped: `kp`, `kv` and `force_range` in
  `add_robot`, joints by name, the file's `standing` keyframe with `dog.keyframe(name)` and `set_qpos`,
  `get_dofs_position`, `control_dofs_position`, `get_dofs_force`.
  `python examples/tutorials/03_pd_control.py`

## Limits

- The PD gains of `Scene.add_robot` are fixed when the scene is built and are the same in every
  environment. For per-environment gains, use `ns.actuation.Options(implicit_pd=...)` and write `pd_kp` and
  `pd_kd` with `sim.solver("actuation").write(..., persist=True)`; without `persist=True` every reset,
  autoresets included, restores the gains given at attach time.
- `add_robot` controls hinge and slide joints only; actuators on ball or free joints are of kind `"other"`
  and are written with `entity.control`.
- Model actuators are refused with `NotImplementedError` when the Sim is made or the step is built for:
  user, DC-motor or PID dynamics, gains or biases; SO3 gains, biases or transmissions; body and
  slider-crank transmissions; an actuator delay; a nonzero actuator armature; actuators with more than one
  control, output or activation.
- On `"trainium"` the drive chain and the host PD laws copy their fields between the resident batch and the host
  in every step.
- An explicit channel's delay line holds at most 64 steps; an MLP drive has 1 to 32 hidden units.
