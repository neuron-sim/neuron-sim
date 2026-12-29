# Review of rigid-body simulation, replay and camera calibration

Reviewed [`dd22479`](https://github.com/neuron-sim/neuron-sim/commit/dd224790c1f549fcbf049b937d925f5352c1cc52) on 2026-12-27 using the CPU reference.
I would fix the first two cases or reject the unsupported inputs before relying on inverse forces or
checkpoint replay. Both calls return plausible results with no warning. Each example below runs
independently from the repository root with the test dependencies installed.

| Priority | Finding | Observed result |
| --- | --- | --- |
| High | Inverse dynamics at an active joint limit | A request for zero acceleration produces 23.75 m/s² when the returned force is applied. |
| High | Checkpoint compatibility | Opposite external forces produce identical snapshots and opposite next velocities. |
| Medium | Camera calibration | The projected centre of a sphere falls 15 pixels from its rendered centre, on background. |
| Medium | Mass redistribution | A previous centre-of-mass offset survives redistribution and shifts the group's centre by 5 cm. |

## 1. Inverse dynamics reuses the forward constraint force

A 1 kg slider starts 1 cm below its lower limit. For a target acceleration of zero, `sim.query("inverse")`
returns −25 N. Applying that force and running `forward()` gives **23.75 m/s²**. MuJoCo 4.1.0's
`mj_inverse` returns −500 N, which gives zero acceleration in neuron-sim itself. The second row, inside
the limits, gives zero force and acceleration throughout.

[The query](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/rigid/wiring/inverse.py#L21-L25) acknowledges the restriction.
It [runs forward and replaces only `qacc`](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/rigid/wiring/inverse.py#L47-L50).
[Force assembly](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/rigid/core/inverse/reference.py#L46-L54) therefore subtracts the
constraint force for the original acceleration. The [public description](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/docs/topics/rigid.md#L107-L110)
does not mention this restriction. The [MuJoCo comparison](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/tests/rigid/wiring/test_inverse.py#L36-L48)
explicitly disables constraints.

**Suggested change.** Evaluate the constraint reaction at the requested acceleration. Until supported,
reject an incompatible request with the affected row IDs and document the restriction. Keep the mixed
batch below as a round-trip test and check that the query leaves the source state unchanged.

<details>
<summary>Reproduce with two slider positions</summary>

```python
import mujoco as mj
import neuron_sim as ns
import numpy as np

xml = """<mujoco><option gravity="0 0 0"/><worldbody><body>
  <joint type="slide" axis="0 0 1" range="0 1"/>
  <geom type="sphere" size=".1" mass="1"/>
</body></worldbody></mujoco>"""
s = ns.Sim(xml, nenv=2, dtype=np.float64)
q = np.array([[-.01], [.1]])
s.write(qpos=q)
force = s.query("inverse", qacc=np.zeros_like(q))
model = mj.MjModel.from_xml_string(xml)
d = mj.MjData(model)
d.qpos[:] = q[0]
d.qacc[:] = 0
mj.mj_inverse(model, d)
for applied in (force, np.array([[d.qfrc_inverse[0]], [0.]])):
    s.write(qfrc_applied=applied)
    s.forward()
    print(applied.ravel(), s.read("qacc")["qacc"].ravel())
```

</details>

## 2. A checkpoint accepts a different disturbance

Two otherwise identical simulations attach a `disturbance_event` with opposite forces at construction.
Their initial `State.to_bytes()` values are identical. The second simulation accepts the first one's
state, then moves at **−0.002 m/s** while the source moves at **+0.002 m/s**. No remapping or later
configuration change is involved.

[The state guide](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/docs/guide/state.md#L57-L70) promises rejection for different Options.
[Checkpoint construction](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/io/checkpoint/checkpoint_step_extension.py#L59-L89)
describes the model and declared fields. The force in the [term constants used by the step](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/sim.py#L2045-L2054)
does not participate in this comparison. The [existing mismatch test](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/tests/io/checkpoint/test_checkpoint_step_extension.py#L85-L102)
covers a changed clutch ratio.

**Suggested change.** Include the ordered term names, phases and effective constants in the compatibility
check. Account for [`configure()`](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/sim.py#L1908-L1914) as well. Test equal independently
constructed terms for identical replay and opposite forces for `StateError` before any target row changes.

<details>
<summary>Reproduce with opposite 1 N forces</summary>

```python
import neuron_sim as ns

def slider(fy):
    xml = """<mujoco><option gravity="0 0 0" timestep=".002"/><worldbody><body>
      <joint type="slide" axis="0 1 0"/><geom size=".1" mass="1"/>
    </body></worldbody></mujoco>"""
    push = ns.ops.Use("disturbance_event", start=(0,), stop=(10,), body_id=(1,),
                      local_pos=((0., 0., 0.),), force=((0., fy, 0.),), torque=((0., 0., 0.),))
    return ns.Sim(xml, options=[ns.rigid.Options(terms=[push])])

a, b = slider(1.), slider(-1.)
state = a.get_state()
print(state.to_bytes() == b.get_state().to_bytes())
b.set_state(state)
for s in (a, b):
    s.step()
    print(s.read("qvel")["qvel"])
```

</details>

## 3. The projection sensor and raster camera disagree about horizontal focal length

A site and a sphere share a centre. With `focalpixel="120 60"`, the `camprojection` sensor and MuJoCo
both place the site at **(94, 48)**. The sphere occupies columns **76–81** in the segmentation image.
Pixel (94, 48) is background. Changing only the horizontal focal length to 60 moves the sensor to
(79, 48), exactly where both renders put the sphere. A dataset pairing these images with projected
keypoints would label empty pixels.

[Sensor calibration](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/sensors/core/sensor_pos_frame/static.py#L58-L75) uses both focal
lengths. [Raster rays](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/render/core/raster/static.py#L49-L58) and
[tile bounds](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/render/core/raster_setup/static.py#L33-L45) apply one pitch derived from
vertical field of view to both axes.

**Suggested change.** Share the calibrated projection between sensor, tile and pixel calculations, or
reject unsupported intrinsics before rendering. For both focal lengths below, check that the projected
centre hits the sphere and that the mask moves when only `fx` changes.

<details>
<summary>Reproduce with a stationary camera and sphere</summary>

```python
import mujoco as mj
import neuron_sim as ns
import numpy as np

for fx in (60, 120):
    xml = f"""<mujoco><worldbody>
      <camera name="eye" resolution="128 96" sensorsize=".032 .024" focalpixel="{fx} 60"/>
      <geom type="sphere" pos=".5 0 -2" size=".1"/>
      <site name="point" pos=".5 0 -2"/>
    </worldbody><sensor><camprojection name="pixel" camera="eye" site="point"/></sensor></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    s = ns.Sim(xml)
    s.forward()
    u, v = s.sensor("pixel")[0]
    mask = s.camera("eye").render(segmentation=True)["segmentation"][0]
    cols = np.where(mask == 0)[1]
    print(fx, d.sensordata, (u, v), cols.min(), cols.max(), mask[int(v), int(u)])
```

</details>

## 4. Redistribution preserves the wrong centre after a per-row offset

Three 1 kg bodies sit at x = 0, 1 and 2 m. Moving the middle body's local centre by 0.3 m in row 0
puts the two group centres at **[1.10, 1.00] m**. A redistribution with the default `preserve_com=True`
changes them to **[1.05, 1.00] m**, including after reset. Both rows still weigh 3 kg.

[The projection](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/neuron_sim/randomize.py#L656-L677) uses the original model's reference positions.
It writes masses and inertias but leaves the prior `body_ipos` installed. Row 0 thus preserves neither
the original model centre (1.00 m) nor the pre-call centre (1.10 m).
[The existing test](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/tests/api/test_randomize.py#L298-L304) checks only the mass sum.

**Suggested change.** Follow the [documented replacement rule](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/docs/guide/state.md#L367-L377)
by restoring the selected bodies' baseline offsets with the new masses and inertias, including their
persistent reset values. If offsets are meant to survive, project using each row's effective positions
and document that choice. Check the mass-weighted centre before and after reset as well as total mass.

<details>
<summary>Reproduce with one shifted row and one control</summary>

```python
import neuron_sim as ns
import numpy as np

xml = "<mujoco><worldbody>" + "".join(
    f'<body name="{b}" pos="{i} 0 0"><freejoint/><geom size=".1" mass="1"/></body>'
    for i, b in enumerate("abc")) + "</worldbody></mujoco>"
s = ns.Sim(xml, nenv=2, dtype=np.float64, options=[ns.rigid.Options(body_override=True)])

def centres():
    s.forward()
    x = s.read("xipos")["xipos"][:, 1:, 0]
    m = s.solver("rigid").read("body_mass")["body_mass"][:, 1:]
    return (m * x).sum(axis=1) / m.sum(axis=1)

ns.randomize.com(s, ((.3, .3), (0., 0.), (0., 0.)), bodies="b", env_ids=[0])
print(centres())
ns.randomize.redistribute(s, list("abc"), [.25, -.5, .25])
print(centres())
s.reset()
print(centres())
```

</details>

## Test results and scope

I ran the following selections on macOS arm64 with Python 3.12.2, NumPy 2.5.5 and MuJoCo 4.1.0.
The four probes above are separate from the test counts. I did not run the NKI simulator, compiled
kernels or Trainium hardware.

```sh
cpu='not simulator and not compiled and not chip'
python -m pytest -q -m "$cpu" tests/api
python -m pytest -q -m "$cpu" tests/io/checkpoint tests/rigid/wiring \
  tests/rigid/core/test_inverse.py tests/io/randomization/test_body_mass_redistribution.py \
  tests/sensors/core/test_sensor_pos_frame.py tests/render/core/test_batch_camera.py \
  tests/render/core/test_raster.py tests/render/wiring/test_batch_camera.py
```

| Selection | Passed | Failed | Skipped | Deselected |
| --- | ---: | ---: | ---: | ---: |
| Public API | 4,576 | 0 | 13 | 98 |
| Targeted suites | 409 | 1 | 0 | 132 |

**Separate test failure.** [`test_pixel_identity[float32-state1005]`](https://github.com/neuron-sim/neuron-sim/blob/dd224790c1f549fcbf049b937d925f5352c1cc52/tests/render/core/test_raster.py#L497-L530)
also fails in isolation and with NumPy 2.2.6. At row 3, column 11 of the egocentric view, all three
float32 paths agree on depth `5.1302695e-09`. The ray and raster agree on the head geom. MuJoCo gives
`1.1774733e-08`. The winner and tolerance checks pass before line 520 requires exactly zero.
Keep the hit, winner, cross-path and outside-miss checks. Use a controlled surface ray for the exact-zero
case so it does not depend on the rounding of a transformed humanoid pose.
