# Tutorial 6: Read sensors

**Goal:** drop a small probe that carries a touch pad, a contact sensor, an accelerometer and a gyro, in a
batch of environments, read every sensor of every environment, then add noise to the IMU readings.

## What you will learn

- How to declare sensors in a model file and find them by name after the build.
- What `sim.sensor` returns: one row per environment, one column per value of the sensor.
- How to read some environments only, or every sensor at once.
- How touch, contact, accelerometer and gyro readings behave when a body falls and lands.
- How to add observation noise with `ns.sensors.Options` and draw its random samples yourself.

Everything runs on the reference device (`device="cpu"`), which needs only the base install.

## The full program

```python
import numpy as np

import neuron_sim as ns

PROBE = """
<mujoco model="probe">
  <worldbody>
    <body name="foot" pos="0 0 0.3">
      <freejoint/>
      <geom name="foot" type="box" size="0.05 0.05 0.02" mass="0.5"/>
      <site name="imu" size="0.01"/>
      <site name="sole" type="box" pos="0 0 -0.02" size="0.055 0.055 0.01"/>
    </body>
  </worldbody>
  <sensor>
    <touch name="touch" site="sole"/>
    <contact name="contact" body1="foot" data="found force" reduce="netforce"/>
    <accelerometer name="accelerometer" site="imu"/>
    <gyro name="gyro" site="imu"/>
  </sensor>
</mujoco>
"""
NENV, STEPS = 4, 400


def build(*options):
    """A plane and the probe; environment e drops it from its own height and tilt."""
    scene = ns.Scene(dt=0.002, options=list(options))
    scene.add_plane()
    probe = scene.add_robot(PROBE, name="probe")
    sim = scene.build(nenv=NENV, device="cpu")
    heights = np.linspace(0.1, 0.4, NENV)                   # m
    tilts = np.linspace(0.0, 0.3, NENV)                     # rad, about x
    zeros = np.zeros(NENV)
    probe.set_pos(np.column_stack([zeros, zeros, heights]), zero_velocity=True)
    probe.set_quat(np.column_stack([np.cos(tilts / 2), np.sin(tilts / 2), zeros, zeros]))
    return sim


# 1. Build and list the sensors.
sim = build()
names = sim.names("sensor")
for name in names:
    print(name, sim.sensor(name).shape)                     # (NENV, width)

# 2. Drop the probes and read every sensor of every environment.
for step in range(1, STEPS + 1):
    sim.step()
    if step % 100 == 0:
        touch = sim.sensor("touch")[:, 0]                   # (NENV,) N
        contact = sim.sensor("contact")                     # (NENV, 4): found, net force
        accel = sim.sensor("accelerometer")                 # (NENV, 3) m/s^2
        gyro = sim.sensor("gyro")                           # (NENV, 3) rad/s
        print(f"step {step}")
        for env in range(NENV):
            print(f"  env {env}: touch {touch[env]:.2f}  contacts {contact[env, 0]:.0f}  "
                  f"net force {np.round(contact[env, 1:], 2)}  accel z {accel[env, 2]:.2f}  "
                  f"gyro {np.linalg.norm(gyro[env]):.3f}")

# 3. Some environments, or every sensor at once.
print(sim.sensor("touch", env_ids=[0, 2]))                  # (2, 1)
frame = sim.read("sensordata")["sensordata"]
print(frame.shape)                                          # (NENV, 11)

# 4. Noise on the accelerometer and gyro channels only.
model = sim.mjmodel
mask = np.zeros(model.nsensordata, dtype=bool)
for name in ("probe/accelerometer", "probe/gyro"):
    sensor = names.index(name)
    start, width = model.sensor_adr[sensor], model.sensor_dim[sensor]
    mask[start:start + width] = True
noise = ns.sensors.Options(observation_noise=dict(
    noise_scale=0.05, drift_scale=0.002, retention=0.99, bounds=(-1e3, 1e3), mask=mask))
noisy, clean = build(noise), build()
sensors = noisy.solver("sensors")
rng = np.random.default_rng(0)
shape = (NENV, model.nsensordata)
for step in range(STEPS):
    sensors.write(sensor_noise_sample=rng.standard_normal(shape).astype(noisy.dtype),
                  sensor_noise_drift_sample=rng.standard_normal(shape).astype(noisy.dtype))
    noisy.step()
    clean.step()
print("accelerometer error:", np.round(noisy.sensor("accelerometer") - clean.sensor("accelerometer"), 3))
print("bias:", np.round(sensors.read("sensor_noise_bias")["sensor_noise_bias"][0], 3))
print("touch untouched:", np.allclose(noisy.sensor("touch"), clean.sensor("touch")))
```

<!-- figure: touch force and accelerometer z of the four environments against time, one line per
environment; record sim.sensor("touch") and sim.sensor("accelerometer") after every step of part 2 of the
program above (saved as sensors_tutorial.py) and plot them; run with `python sensors_tutorial.py` -->

## The program, part by part

### 1. Sensors in the model file

```xml
<touch name="touch" site="sole"/>
<contact name="contact" body1="foot" data="found force" reduce="netforce"/>
<accelerometer name="accelerometer" site="imu"/>
<gyro name="gyro" site="imu"/>
```

- Sensors live in the `<sensor>` block of the model file. They need no option: every step computes them.
- A touch sensor sums the normal force of the contacts inside its site. The `sole` site is a thin box
  under the foot, a little wider than it, so it covers the bottom face. Its reading has one value, in N.
- A contact sensor matches contacts by geom, body or site. `body1="foot"` with no second object matches
  every contact of the foot. `data="found force"` asks for the number of matched contacts, then a force.
  `reduce="netforce"` adds the matched contacts up into one. So the reading has 1 + 3 = 4 values.
- The accelerometer reads the specific force at the `imu` site, in the site frame: about 0 in free fall,
  about +9.81 m/s² on z at rest. The gyro reads the angular velocity in rad/s.
- `scene.add_robot(PROBE, name="probe")` takes MJCF text directly. Every name in it gets the prefix
  `"probe/"`: the touch sensor is `"probe/touch"` in the model.

### 2. Names and widths

```python
names = sim.names("sensor")
print(name, sim.sensor(name).shape)
```

- `sim.names("sensor")` gives the sensor names in id order.
- `sim.sensor(name)` returns a new `(NENV, width)` array of the Sim dtype. Here the widths are 1, 4, 3
  and 3, in the order of the `<sensor>` block.
- `name` is the full name, the sensor id, or the short name without the entity prefix (`"touch"`) when
  only one sensor ends with it. An unknown or ambiguous name raises `ns.errors.UnknownNameError`.

### 3. Reading while the probes fall

```python
sim.step()
touch = sim.sensor("touch")[:, 0]
contact = sim.sensor("contact")
```

- The values are those of the last step. Read them after `sim.step()`.
- Row `env` belongs to environment `env`. Environment 0 starts lowest and flat; environment 3 starts
  highest and most tilted, so it lands last and rocks the most.
- What to expect, from the physics:
    - in the air: touch 0, contacts 0, accelerometer z about 0, gyro 0;
    - on landing: a short peak in touch and in the accelerometer, and the tilted probes turn, so the gyro
      reads;
    - at rest: touch and the size of the net force about the weight, 0.5 kg × 9.81 m/s² ≈ 4.9 N, and the
      accelerometer z about 9.81.
- The first column of the contact reading is a count stored as a float, as every sensor value is.

### 4. Some environments, or everything

```python
sim.sensor("touch", env_ids=[0, 2])
frame = sim.read("sensordata")["sensordata"]
```

- `env_ids` picks environments, in the order given. The result is `(2, 1)` here.
- `sensordata` holds the readings of all sensors side by side, one row per environment: 1 + 4 + 3 + 3 =
  11 columns. `sim.mjmodel.sensor_adr` and `sensor_dim` say where each sensor starts and how wide it is.

### 5. Observation noise

```python
noise = ns.sensors.Options(observation_noise=dict(
    noise_scale=0.05, drift_scale=0.002, retention=0.99, bounds=(-1e3, 1e3), mask=mask))
```

- `observation_noise` runs inside the step, on the raw readings. In every step and for every masked
  channel it does this:
    - `bias = retention * bias + drift_scale * drift_sample`: a slowly drifting offset;
    - `reading = raw + bias + noise_scale * noise_sample`, then clipped to `bounds`.
- Each parameter is one number for every channel or one per channel. `bounds` is one `(low, high)` pair
  or one per channel. `noise_scale`, `drift_scale` and `retention` must be finite in the Sim dtype.
- `mask` has one boolean per `sensordata` channel. Here it is True on the six accelerometer and gyro
  channels, so touch and contact pass through unchanged. The mask is made from the first Sim, whose model
  has the same layout.
- The options go to the scene before the build: `ns.Scene(options=[...])` in `build`.

### 6. Drawing the samples

```python
sensors = noisy.solver("sensors")
sensors.write(sensor_noise_sample=..., sensor_noise_drift_sample=...)
```

- The random samples are yours. Write fresh standard-normal samples before each step. A sample you do
  not write keeps its last value, zero at first, so without a write there is no noise.
- Each sample is `(NENV, 11)` and exactly the Sim dtype; nothing is broadcast or cast.
- `sensors.read("sensor_noise_bias")` returns the drifting bias, `(NENV, 11)`.
- Noise does not touch the physics. The noisy and clean Sims move the same way, so their difference is
  the noise and bias alone. Touch is outside the mask, so the last line should print True.

### Other ways to perturb readings

The same `ns.sensors.Options` has more operators on the raw readings: `imu_noise_process` (white noise and
a random-walk bias on one gyro and one accelerometer), `sensor_drift_process`, `sensor_digitizer`,
`sensor_calibration_batch`, `sensor_crosstalk_randomization` and `sensor_availability`. `delay=...` and
`interval=...` deliver readings late or at a slower rate. The `ns.sensors.Options` docstring lists every
parameter.

### When something is wrong

- A missing or unknown noise parameter raises `ns.errors.OptionsError` naming it, when the scene is built.
- A sample of the wrong shape or dtype raises `ValueError` with the expected shape and dtype.
- `sim.solver("sensors")` on a Sim built without `ns.sensors.Options` raises `NotAttachedError`.
- The noise operators and the model sensors run on every device; on `device="trainium"` the noise operators
  run on the host between the step's launches and launch their kernels on the NeuronCore.

## Try next

- [Sensors topic](../topics/sensors.md): schedules, every noise operator, [tactile
  pads](../topics/sensors.md#tactile-pads) and [range scans](../topics/sensors.md#range-scans).
- The sensor examples: `python examples/sensors/imu_readings.py --steps 400 --delay 0.01`,
  `python examples/sensors/tactile_pad.py` and `python examples/sensors/lidar_ring.py --beams 72`.
- [Contact](../topics/contact.md): how contacts are found and solved.
- [`ns.sensors` API](../api/sensors.md) and [`ns.Sim` API](../api/sim.md): `sensor`, `names`, `read`
  and `solver`.
- [Operator catalogue: sensors](../operators/sensors.md): the status of every sensors operator.
- [Devices](../devices.md): what changes on `"simulator"` and `"trainium"`.
