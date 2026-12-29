# Rendering

This page covers images of a simulation: cameras, the raster images they draw, videos, the lit image the
step can publish, the path tracer and the debug preview. It also gives the lighting rules, the colour spaces,
which geoms each renderer shows and the limits on simulator and trainium. Code uses `import neuron_sim as ns`.

## Which renderer made the pixels

| What you call | Renderer | Where it runs |
|---|---|---|
| `camera.render()` (the default `mode="raster"`) | the engine's batch camera | the Sim's device |
| `ns.render.Options(lighting=True)`, read with `camera.published()` or `sim.read("raster_rgb")` | the engine's raster lighting step, inside `sim.step` | the Sim's device |
| `sim.query("pathtrace")`, `camera.render(mode="pathtrace")`, `ns.render.PathTrace(every=N)` | the engine's path tracer | the Sim's device |
| `ns.preview(sim)` | MuJoCo's own OpenGL renderer | the host, one environment |

`ns.preview` is the only path that does not use this engine. It is a debugging aid: it shows what MuJoCo
would draw for the same state. The three other paths run on the device the Sim was built for:
`device="cpu"` (the reference device, NumPy on the host; `"reference"` is also accepted), `"simulator"` (the
NKI kernels in the NKI simulator) or `"trainium"` (the NKI kernels on a NeuronCore). See
[Devices](../devices.md).

## Cameras

Add cameras to a scene before `build`:

```python
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
scene.add_box((0.2, 0.2, 0.2), name="box", pos=(0.0, 0.0, 0.3))
scene.add_light("sun", type="directional", direction=(0.5, 0.3, -1.0))
front = scene.add_camera("front", pos=(1.5, -1.5, 1.0), lookat=(0.0, 0.0, 0.2), resolution=(320, 240))
sim = scene.build(nenv=8, device="cpu")

images = front.render(rgb=True, depth=True, segmentation=True)
images["rgb"].shape                       # (8, 240, 320, 3), uint8
```

`scene.add_camera(name=None, *, pos=(2.0, 0.0, 1.0), lookat=(0, 0, 0), up=(0, 0, 1), fov=45.0,
resolution=None)`:

| Argument | Default | Meaning |
|---|---|---|
| `name` | `"camera"` | the camera's name in the model |
| `pos` | `(2.0, 0.0, 1.0)` | camera position, world frame, metres |
| `lookat` | `(0, 0, 0)` | the point the camera looks at |
| `up` | `(0, 0, 1)` | the world direction that appears up in the image |
| `fov` | `45.0` | vertical field of view in degrees, between 0 and 180 |
| `resolution` | the scene's earlier cameras, else `(320, 240)` | `(width, height)` in pixels |

- All cameras of a scene share one resolution. A different `resolution` raises `SceneError`. Cameras that
  come with a robot file and have no resolution take the scene's at build.
- A camera added with `add_camera` sits on a mocap body named `"<name>/mount"`, so it can be moved while
  the simulation runs (`set_pose`, below).
- `add_camera` returns an unbound `Camera`. It works once `scene.build` has run. `sim.camera(name)` and
  `scene.camera(name)` return the same handle; `sim.cameras()` lists the camera names in id order.
- Cameras of a model file loaded with `ns.Sim(path)` work too. They must also share one resolution: the
  loader refuses cameras of different sizes.
- A calibrated MJCF camera (`sensorsize` with `focal` or `focalpixel`, optionally `principalpixel` or
  `principal`) is drawn as MuJoCo's renderer draws it, on every device: two focal lengths, and the image moved
  by minus the principal point. A `camprojection` sensor (here as in MuJoCo) uses the two focal lengths with the
  principal point at the image centre, so its pixel lands on the drawn point when the principal point is zero.
  The path tracer (`mode="pathtrace"`, its rays from `camera_lens`, and its temporal reprojection) and
  `screen_occlusion` take the same calibration on every device, so they draw the camera where the raster does.

Lights for a scene: `scene.add_light(name=None, *, pos=(0, 0, 3), direction=(0, 0, -1), type="directional",
diffuse=(0.7, 0.7, 0.7), specular=(0.3, 0.3, 0.3), castshadow=True)`. `type` is `"directional"`, `"point"` or
`"spot"`. Each renderer uses lights in its own way (see [Lighting rules](#lighting-rules)).

## Raster images: `camera.render`

`camera.render(rgb=True, depth=False, segmentation=False, normal=False, *, env_ids=None, refresh=False,
mode="raster")` returns a dict with the requested keys only:

| Key | dtype | Shape | Meaning |
|---|---|---|---|
| `"rgb"` | `uint8` | `(n, height, width, 3)` | shaded colours |
| `"depth"` | `float32` | `(n, height, width)` | distance along the camera's viewing axis (not the ray length); `-1` where nothing is hit |
| `"segmentation"` | `int32` | `(n, height, width)` | MJCF geom id of each pixel (with contact `Options(nonconvex=...)` every convex piece of a split mesh reports its MJCF geom); `-1` where nothing is hit |
| `"normal"` | `float32` | `(n, height, width, 3)` | surface normal, world frame |

`n` is `len(env_ids)`, or `nenv` by default.

- One call draws every camera of every environment in one batch query and keeps this camera's rows. To get
  every camera from one query, use `neuron_sim.camera.render_all(sim, ...)`, which returns
  `{camera name: images}`.
- The images show the poses of the last `sim.step` or `sim.forward`. After a `step` these are the poses at
  the start of that step. `refresh=True` runs `sim.forward()` first, so the images show the current state,
  including a `set_pose` or a state write made since the last step.
- `camera.render` needs no render Options: the batch camera is always available.
- `Options.clip` does not apply here: the raster pass of the lit and textured frame and the shadow
  step's frame render through raster_clip; `camera.render()` and `sim.query("batch_camera")` ignore
  clip on every device.
- Shading: each pixel is the geom's colour (`geom_rgba`) times `0.3 + 0.7 * max(0, n . l)`, where `l` is
  the direction of the model's first light, or the camera's viewing axis when the model has no light.
  Material colours, textures and shadows are not used. The result is scaled to 0..255 and rounded.
- On trainium the batch stays on the device: `camera.render` writes its images into the published raster
  fields (`raster_rgb`, `raster_depth`, `raster_geomid`, `raster_normal`) and reads them back. Read a
  published lit frame (next sections) before you call `camera.render`.
- `ns.write_png(path, image)` writes one `uint8` RGB or gray image, `(height, width, 3)` or
  `(height, width)`, as a PNG with the standard library only. Its folder must exist.
- `ns.to_rgb8(image)` turns float colours into `uint8`: each value is clipped to [0, 1], scaled by 255 and
  rounded to the nearest integer. It works on any shape. `camera.render()` makes its `"rgb"` image this way.

```python
# front: the camera of the snippet above
images = front.render(env_ids=[0])
ns.write_png("front.png", images["rgb"][0])
```

## Moving cameras

```python
# sim, front: the Sim and the camera of the first snippet on this page
front.set_pose(pos=(2.0, 0.0, 1.0), lookat=(0.0, 0.0, 0.2))           # every environment
front.set_pose(quat=(1.0, 0.0, 0.0, 0.0), env_ids=[0])                 # one environment
pos, quat = front.get_pose()                                           # (n, 3), (n, 4)
```

- `set_pose(pos=None, lookat=None, up=(0.0, 0.0, 1.0), *, quat=None, env_ids=None)`. `pos`, `lookat`, `up`
  take `(3,)` or `(n, 3)`; `quat` takes `(4,)` or `(n, 4)`, `(w, x, y, z)`. Give `lookat` or `quat`, not
  both; with neither, the orientation is kept.
- It needs a camera on a mocap body (`camera.movable`). Every camera from `add_camera` is one. Otherwise it
  raises `CameraError`.
- The new pose takes effect at the next `step` or `forward`. `render(refresh=True)` shows it at once.
- `get_pose(env_ids=None)` returns the world pose from the last `step` or `forward`, in the Sim's dtype.

## Videos

Record the rgb image of one environment at every render:

```python
# sim, front: the Sim and the camera of the first snippet on this page
front.start_recording(env=0)
for _ in range(120):
    sim.step()
    front.render(refresh=True)
path = front.stop_recording("orbit.mp4", fps=30)
```

- Every `render` of the camera adds one frame, whatever images and environments it returns. In
  `mode="pathtrace"` the frame is the path traced rgb image.
- `stop_recording(path, fps=30)` writes the frames with `ns.VideoWriter` and returns what was written. If the
  write fails (a wrong `fps`, a used PNG folder), the camera keeps its frames and goes on recording: call
  `stop_recording` again with a corrected argument.
- `ns.VideoWriter(path, fps=30)` writes `uint8` frames of shape `(height, width, 3)`. A path ending in `.mp4`,
  `.mov` or `.gif` is a video file; it needs the optional `imageio` package (`pip install imageio[ffmpeg]`
  for MP4). Without it the frames go to the folder `<stem>_frames` next to the path as
  `frame_00000.png`, `frame_00001.png`, ..., with one warning. Any other path is taken as that PNG folder.
- A PNG folder that already holds numbered frames (`frame_<digits>.png`) is refused with `CameraError`, which
  names it, so two recordings never mix; write to a new folder or move the old frames away.

```python
# sim, front: the Sim and the camera of the first snippet on this page
with ns.VideoWriter("run.mp4", fps=30) as video:
    for _ in range(100):
        sim.step()
        video.add(front.render(refresh=True)["rgb"][0])
```

## A lit image on every step

`ns.render.Options(lighting=True)` makes every `sim.step` render every camera and light the frame with the
scene's lights. Read one camera's part of the frame with `camera.published()`, or every camera with `sim.read`:

```python
# scene, front: the scene and the camera of the first snippet on this page, in place of its build
scene.add_options(ns.render.Options(lighting=True))
sim = scene.build(nenv=4, device="cpu")
sim.step()
lit = front.published(depth=True)                 # {"rgb": uint8 (4, 240, 320, 3), "depth": ...}
frame = sim.read("raster_rgb")["raster_rgb"]      # float, (nenv, ncam, height, width, 3)
```

- `camera.published(rgb=True, depth=False, segmentation=False, normal=False, *, env_ids=None)` returns the
  same keys, dtypes and shapes as `camera.render`, without rendering again. Its `"rgb"` is
  `ns.to_rgb8` of `raster_rgb`. It raises `CameraError` when the Sim publishes no frame, and adds no frame to
  a recording.
- Fields: `raster_rgb` (linear colours, not clipped), `raster_depth`, `raster_geomid` and `raster_normal`,
  each `(nenv, ncam, height, width, ...)`. The frame shows the poses at the start of the step. Only a step
  publishes a frame: `sim.forward`, `set_pose` and state writes do not change it. `sim.read("raster_geomid")`
  and `sim.solver("render").read(...)` of the geom id fields (`render_geomid`, `render_history_geomid`,
  `shadow_geomid`, `shadow_ray_geomid`) give MJCF geom ids: with contact `Options(nonconvex=...)` every convex
  piece of a split mesh reports its MJCF geom.
- To make a video frame from `raster_rgb`, pass it to `ns.to_rgb8`.
- On trainium `camera.render` writes into the same fields, so read `camera.published()` first.
- Other `ns.render.Options` fields, one line each (the `Options` docstring has every rule):
  - `shadows=True` publishes hard shadows after integration;
  - `texture=` publishes textured colours from given texture coordinates;
  - `poses=` publishes body and camera poses for an outside renderer;
  - `terms=` adds frame effects such as `depth_fog`, `auto_exposure`, `display_transform` or
    `camera_distortion`;
  - `samples=` renders several positions per pixel and averages them;
  - `pathtrace=` keeps the path tracer settings (next section).
- Next to per-environment body records (`ns.randomize.Options` with body ranges, or
  `ns.rigid.Options(body_override=...)`), `shadows=True` and `poses=` refresh the poses after integration with
  those records, as the step does. Cameras and lights that track a centre of mass (`trackcom`,
  `targetbodycom`) then follow each environment's records, on every device.
- Fields combine only in the sets the `Options` docstring lists. A set it does not list raises `ValueError`.
- On the simulator and trainium the passes that compute the lighting inserts (`light_profiles`, `layers`,
  `decals`, `two_sided`), the texture lookups (`texture_lookup`), `clip`, `samples` and the cascade fits
  `"stable"` and `"union"` are composed on the host, and the operators inside them launch their kernels
  (per-pixel kernels on tiles of pixels). On trainium such a pass runs between the resident passes, on a host
  copy of the batch, and puts its images back on the device (checked on the NKI simulator; not yet run on a
  chip). The shadow maps (`shadow_map` other than `"ray"`), `spotlight="shadow_map"` and `projector_light`
  launch their kernels at any `shadow_size`: the depth pass renders bands of map rows, and the shading kernels
  fetch only the texels their pixels sample, so no map is held whole on chip. On trainium the shadow step with a
  map (or with `clip`) runs on the host between the resident passes, like the passes above (checked on the NKI
  simulator; not yet run on a chip). The simulator is slow at a 256 map: use small images there (see
  [Limits](../known-limits.md#rendering)).
  `materials` works on trainium only, and combines with `terms`.
- The `environment_light` term runs on every device: the NumPy reference on cpu, its kernel form
  `environment_lighting` on the simulator and trainium. By name, it takes the same arguments as the reference, on float32
  fields:
  `ns.ops.run("environment_lighting", normal, view, valid, base_rgb, mat_specular, roughness, env_xmat,
  levels, device="simulator")`. It returns a dict with the keys `diffuse`, `specular`, `rgb` and `hit`, not
  the reference's tuple `(diffuse, specular, rgb, hit)`. Read the arrays by key.
- `Options.clip` renders through raster_clip: its reference on cpu, its kernel on the simulator and trainium.
  By name,
  `ns.ops.run("raster_clip", model, data, clip)` takes an explicit `(ncam, 2)` table. To run the kernel
  yourself, build it with `kernel = ns.ops.build("raster_clip", model, clip)` and call
  `kernel.simulate(data)` on a float32 engine batch; inside `neuron_sim.runtime.executor.using("trainium")`
  it launches on the chip. `ns.ops.launch` does not take this kernel.
- `ns.render.export_pose(sim)` reads the current world poses once, with no option and without stepping: a
  record with `body_names`, `geom_names`, `cam_names` and copies of `xpos`, `xmat`, `geom_xpos`, `geom_xmat`,
  `cam_xpos` and `cam_xmat` as `sim.read` returns them.
- Most render queries and tools run with no `Options` field attached. These do not:
  - `sim.query("render_pick", ...)` and `sim.tool("render_occlusion_hierarchy", ...)` read the published
    depth and geom ids. Attach `Options(lighting=True)` (or texture with those images in `outputs`). Without
    it every pick and every pixel comes back invalid.
  - `sim.tool("pose_publish_shard_layout", groups=...)` needs `Options(poses=...)`. Without it the tool raises
    `ValueError`.
  - `sim.tool("render_world_pose")` is a kernel with no NumPy reference. It runs on simulator; on cpu it
    raises `DeviceUnavailable`. Use `sim.tool("render_pose")` there.

The operators of the topic, with the status of each: [render operator catalogue](../operators/render.md).

## The path tracer

The path tracer makes physically based images of every camera of every environment: materials, area
lights, suns, an environment, glass and metal, a denoiser and extra image passes.

### Switch it on and render

A first path traced image, from the room in `examples/assets/pathtrace_room.xml`. Run it from the root of
the repository. The room has one camera, `"front"` (160 x 120 pixels), a spot light and an emissive ceiling
panel of material `"light"`; the override below makes the panel bright.

```python
import neuron_sim as ns

settings = ns.render.PathTrace(spp=16, bounces=4, materials={
    "light": ns.render.PathMaterial.emitter((12.0, 12.0, 10.0)),     # the ceiling panel
})
sim = ns.Sim("examples/assets/pathtrace_room.xml", nenv=4, device="cpu",
             options=[ns.render.Options(pathtrace=settings)])

sim.forward()                       # world poses of the current state
images = sim.query("pathtrace")
images["srgb"].shape                # (4, 1, 120, 160, 3): nenv, ncam, height, width, rgb; uint8
images["linear"].dtype              # float32
ns.write_png("room.png", images["srgb"][0, 0])      # environment 0, camera 0
```

`examples/render/pathtrace_room.py` does the same with glass and metal spheres and one PNG per environment.

- In a scene, pass the same Options with `scene.add_options(ns.render.Options(pathtrace=settings))`.
- `sim.query("pathtrace", ...)` takes the settings in this order: `settings=` given to the call, else
  `Options.pathtrace`, else `ns.render.PathTrace()`. Keyword arguments named like a `PathTrace` field replace
  that field for one call: `sim.query("pathtrace", spp=4)`. An unknown name raises `ValueError`.
- `env_ids=` renders some environments only. Each environment keys its random numbers by its own index, so
  its image does not depend on which others are rendered with it.
- `history=` continues temporal denoising across calls (see [Denoising](#denoising)).
- `latest=True` renders nothing and returns the frame the step loop made last (see
  [Frames inside the step loop](#frames-inside-the-step-loop)).
- The images use the poses of the last `step` or `forward`.
- The scene tables (mesh tiles, materials, lights) are built on the host once per model and settings.
  With `Options.pathtrace` they are built when the Options are attached, so a scene the path tracer cannot
  render is refused there (see [Limits](#limits)).

### Settings: `ns.render.PathTrace`

| Field | Default | What it does |
|---|---|---|
| `spp` | `16` | samples per pixel, at least 1 |
| `bounces` | `4` | most scattering events per path; 0 shows only emitters and the background |
| `rr_depth` | `3` | Russian roulette starts at this bounce |
| `seed` | `0` | random key, an integer in [0, 2**32) |
| `background` | `(0, 0, 0)` | linear radiance of rays that leave the scene |
| `exposure` | `1.0` | linear gain applied when the image is resolved |
| `clamp` | `0.0` | above 0, limits the largest component of each contribution (fewer fireflies) |
| `jitter` | `True` | random positions inside each pixel; `False` samples pixel centres |
| `light_sampling` | `True` | sample lights at every bounce, weighted with the scattering samples by multiple importance sampling |
| `materials` | `()` | `{key: PathMaterial}` overrides (below) |
| `emission_scale` | `1.0` | multiplies the emission of the model's materials |
| `light_scale` | `1.0` | multiplies the intensity of the model's lights |
| `textures` | `True` | use the model's 2-D textures and the `PathImage` textures of `materials` |
| `geomgroup` | groups 0, 1, 2 | six flags selecting the visible geom groups; `None` shows every group |
| `lenses` | `()` | `{camera id: Lens}`; cameras not listed are pinholes |
| `epsilon` | `1e-4` | ray offset off surfaces, relative to `max(model extent, 1)` |
| `environment` | `None` | a `PathEnvironment` that lights the scene from every direction |
| `lights` | `()` | `PathLight` values: new world lights, or overrides of model lights |
| `cutout_layers` | `4` | how many cutout surfaces one ray may pass; after that a cut surface is opaque |
| `outputs` | `None` | the images to return (below); `None` means `("linear", "srgb")`, plus the denoised pair with `denoise` |
| `denoise` | `None` | a `Denoise` to make the denoised images |
| `tonemap` | `"none"` | tone curve of the display images: `"none"` clips, `"filmic"` compresses highlights |
| `every` | `0` | N >= 1 renders a frame after every N-th step (only as `Options.pathtrace`) |
| `resident` | `False` | keep the path state and film on the device for the whole render (simulator, trainium) |

`PathTrace` is frozen and hashable. Invalid values raise `ValueError` (`TypeError` for a wrong type).

A camera lens is a `Lens`: `Lens("pinhole")` or `Lens("fisheye", xi)` with `xi` in [0.5, 1]. A pinhole is the
model's camera: square pixels from `fovy` with the axis at the image centre, or a calibrated camera's two focal
lengths and principal point. A fisheye has the focal length `xi * min(width, height) / 2` pixels and its axis at
the image centre, whatever the camera's calibration. `ns.render` does not export `Lens` today. Import it from the
module that defines it; this is the only way for now:

```python
import neuron_sim as ns
from neuron_sim.render.core.camera_lens.static import Lens

settings = ns.render.PathTrace(lenses={0: Lens("fisheye", 0.8)})     # camera 0 gets a fisheye lens
```

### Outputs

| Output | dtype | Shape | Meaning |
|---|---|---|---|
| `linear` | `float32` | `(nenv, ncam, height, width, 3)` | radiance, linear, after `exposure` |
| `srgb` | `uint8` | same | `linear` tone mapped (`tonemap`) and sRGB-encoded |
| `albedo` | `float32` | same | surface colour of the first hit |
| `normal` | `float32` | same | world normal of the first hit |
| `depth` | `float32` | `(nenv, ncam, height, width)` | distance along the viewing axis; `-1` where nothing is hit |
| `segmentation` | `int32` | same | MJCF geom id of the first hit (with contact `Options(nonconvex=...)` every convex piece of a split mesh reports its MJCF geom, also in `latest=True` frames); `-1` where nothing is hit |
| `denoised` | `float32` | `(nenv, ncam, height, width, 3)` | the filtered `linear` image (needs `denoise`) |
| `denoised_srgb` | `uint8` | same | `denoised`, tone mapped and sRGB-encoded (needs `denoise`) |

The result holds exactly the names of `outputs`. With temporal denoising it also holds `"history"`.
`nenv` here is the number of selected environments.

### Materials: `ns.render.PathMaterial`

Every geom gets a material from the model: the base colour from its material rgba (else its geom rgba),
a principled-style dielectric surface whose specular, roughness and metallic values come from the model
material (specular 0.5 and roughness 0.5 without one), and the material's emission times the base colour.
`PathMaterial` overrides fields of it. A field left `None` keeps the model value.

```python
# names of examples/assets/pathtrace_room.xml (the first snippet of the path tracer)
settings = ns.render.PathTrace(materials={
    "light": ns.render.PathMaterial.emitter((12.0, 12.0, 10.0)),     # a model material, by name
    "glass": ns.render.PathMaterial.glass(1.5),
    ("geom", "ball"): ns.render.PathMaterial.metal((0.9, 0.8, 0.6), 0.25),   # one geom
})
```

- Keys: a material id (int), a material name (str), or `("geom", id or name)` for one geom. Geom keys win
  over material keys.
- Fields: `base_color` (linear RGB), `metallic`, `roughness`, `specular`, `transmission`, `ior`,
  `transmission_roughness`, `emission` (linear radiance; replaces the model emission), `emission_strength`,
  `alpha`, `alpha_cutoff`, `normal_scale`, and one texture per slot: `base_color_texture`,
  `emission_texture`, `roughness_texture`, `metallic_texture`, `normal_texture`, `alpha_texture`.
- A texture slot takes `None` (keep the model texture of that role), a model texture id or name, a
  `PathImage`, or `False` (remove the slot's texture).
- Shortcuts: `PathMaterial.diffuse(color)`, `PathMaterial.metal(color, roughness=0.2)`,
  `PathMaterial.glass(ior=1.5, color=(1, 1, 1), roughness=0.0)`, `PathMaterial.emitter(radiance)`,
  `PathMaterial.cutout(texture, cutoff=0.5)`.
- Textures and cutouts apply to planes and to meshes with texture coordinates.
- A normal map uses the frame `(T, B, N)`: `T` along increasing u, and `B` is `N x T`, or its opposite on a
  face whose texture coordinates are mirrored. Each mesh face keeps the handedness of its texture
  coordinates, so a normal map bends the right way on mirrored texture islands too.

`ns.render.PathImage(pixels, srgb=True)` is an image given by the user: `(H, W)` or `(H, W, C)` with 1, 3
or 4 channels, `uint8` or float. Images are compared and hashed by content.

### Lights: `ns.render.PathLight` and `ns.render.PathEnvironment`

```python
# "top" is the spot light of examples/assets/pathtrace_room.xml
settings = ns.render.PathTrace(
    lights=(ns.render.PathLight.sun(direction=(-0.3, 0.5, -0.8), irradiance=(3.0, 2.8, 2.5), angle=2.0),
            ns.render.PathLight.point((0.0, 0.0, 1.5), intensity=5.0),
            ns.render.PathLight(source="top", intensity=2.0)),           # override a model light
    environment=ns.render.PathEnvironment(color=(0.4, 0.5, 0.7), strength=0.8),
)
```

- `PathLight` with `source=None` is a new light fixed in the world, the same in every environment: `kind`
  `"point"`, `"spot"` or `"directional"`, `color`, `intensity`, `position`, `direction`, `angle`, `cutoff`,
  `exponent`, `castshadow`.
- With `source` set to a model light id or name, it overrides that light's colour, intensity, `castshadow`,
  and the fields of its kind (`cutoff` and `exponent` of a spot, `angle` of a directional light). The kind
  and the pose stay the model's.
- Shortcuts: `PathLight.sun(direction=(0, 0, -1), irradiance=(1, 1, 1), angle=0.53)` (a directional light
  with an angular diameter in degrees, giving soft shadows), `PathLight.point(position, intensity=(1, 1, 1))`,
  `PathLight.spot(position, direction, intensity=(1, 1, 1), cutoff=45.0, exponent=0.0)`.
- `PathEnvironment(color=(1, 1, 1), image=None, strength=1.0, rotation=0.0, texels=2048, visible=True)`:
  a constant colour or an equirectangular `PathImage` (row 0 looks up, +z). It is importance sampled.
  `texels` box-filters the image down to at most that many texels. With `visible=False`, camera rays
  that leave the scene see `background` and the environment only lights the scene.

### Lighting rules

The path tracer is lit by these only:

- the active model lights: point, spot and directional, with the overrides of `lights`;
- the new world lights of `lights`;
- emissive geoms: spheres, finite planes (one-sided) and boxes are sampled as area lights; other emissive
  geoms are seen when a path hits them;
- `environment` for rays that leave the scene, else `background`.

There is no headlight and no ambient light, and the default background is black. A model with no light and
no emissive material renders black: add a light, an emissive material, an environment or a background.
Point and spot lights fall off as `1 / r^2`; the model's `light_attenuation` is not used. An emitter with an
emission texture or an alpha cutout is not sampled as a light: only scattered paths find it, so it is
noisier but unbiased.

The other renderers light the scene differently:

| Renderer | Light used |
|---|---|
| batch camera (`camera.render()`) | one fixed rule: the direction of the model's first light, or the camera axis without a light; no shadows |
| lit raster frame (`Options(lighting=True)`) | the active model lights (diffuse and specular) plus their ambient colours; no headlight; shadows with `shadows=True` |
| path tracer | the list above; no headlight, no ambient light, black default background |
| `ns.preview` | MuJoCo's own lights, textures and shadows |

### Colour spaces

| Where | Colour space |
|---|---|
| model rgba colours and texture bytes, in the path tracer | sRGB-encoded; decoded to linear before shading |
| `PathMaterial` colours, light colours, the environment colour, `background` | linear |
| `PathImage` with `srgb=True` | decoded for the colour slots (base colour, emission) and `uint8` environments; data slots (roughness, metallic, normal, alpha) read raw values |
| float environment images | linear radiance, whatever `srgb` says |
| path tracer `linear`, `albedo`, `denoised` | linear |
| path tracer `srgb`, `denoised_srgb` | sRGB-encoded `uint8`, after `tonemap` |
| `camera.render()["rgb"]` (batch camera) | `geom_rgba` times the shading factor, scaled to 0..255; no decoding or encoding |
| `raster_rgb` of the lit frame | linear float, not clipped |

The model's `tex_colorspace` is not read: the path tracer decodes every colour texture from sRGB.

### Visible geoms

| Renderer | Geoms shown |
|---|---|
| batch camera (`camera.render()`) and lit raster frame | every geom group; a geom with alpha 0 and no material is hidden; height fields are drawn as triangles |
| path tracer | groups 0, 1 and 2 by default (`geomgroup`), where models usually keep their visual geoms; groups 3 to 5 usually hold collision geoms; a geom with alpha 0 (its material's alpha, or its own without a material) is hidden |
| `ns.preview` | as MuJoCo shows the model |

Pass `geomgroup=None` (or six flags) to the path tracer to show other groups.

### Denoising

`ns.render.Denoise` is an edge-avoiding a-trous filter guided by the normal, depth and albedo passes:

| Field | Default | Meaning |
|---|---|---|
| `iterations` | `5` | filter passes, 1 to 8 |
| `sigma_color` | `0.6` | colour edge width |
| `sigma_normal` | `0.2` | normal edge width |
| `sigma_depth` | `0.05` | depth edge width, relative to the pixel depth |
| `sigma_albedo` | `0.1` | albedo edge width |
| `demodulate` | `True` | filter the image divided by the albedo, so texture detail is kept |
| `temporal` | `False` | blend each frame with earlier frames, reprojected to the current camera |
| `max_frames` | `16` | most frames in the running mean |
| `depth_tolerance` | `0.02` | relative depth difference up to which a reprojected pixel is accepted |

With `PathTrace(denoise=ns.render.Denoise())` the default outputs gain `denoised` and `denoised_srgb`. With
`temporal=True`, a call returns `"history"`; pass it back as `history=` with the same cameras and
environments to accumulate frames. Inside the step loop the history is kept for you.

### Frames inside the step loop

```python
# on a scene with a camera "front" and a light, before build
settings = ns.render.PathTrace(spp=8, every=10, denoise=ns.render.Denoise(temporal=True))
scene.add_options(ns.render.Options(pathtrace=settings))
sim = scene.build(nenv=4, device="cpu")
sim.step(100)

frame = sim.query("pathtrace", latest=True)        # outputs of the settings, and "step"
rgb = sim.camera("front").render(mode="pathtrace")["rgb"]     # the same frame, one camera
```

- `every=N` with N >= 1 adds the render term `pathtrace_frames`. After every N-th step it path traces every
  camera of every environment and keeps the frame. Frame k draws its samples from the counters `k * spp`
  onwards, so frames never repeat their noise.
- Steps between frames copy nothing from the device: the poses are read only on the steps that make a frame.
- `sim.query("pathtrace", latest=True, env_ids=...)` returns the last frame and `"step"`, the step count
  when it was made. It takes no `settings`, `history` or fields, and raises `ValueError` before the first
  frame.
- `camera.render(mode="pathtrace")` returns `rgb` (the `srgb` image, or `denoised_srgb` with `denoise`),
  `depth`, `segmentation` and `normal` in the raster conventions. It returns the step loop's frame when one
  was made after the latest step and holds the needed outputs; otherwise it renders once with
  `sim.query("pathtrace")`.
- `sim.reset`, `sim.write` and `set_pose` do not refresh a frame made before them. Pass `refresh=True` to
  `camera.render` to render the current state.
- `sim.restore`, `sim.set_state`, `sim.fork` and `ns.load` mark the frame stale: the next
  `render(mode="pathtrace")` renders anew, and the temporal history of the restored rows starts again.
  `sim.clone` copies the frame and history rows with the state.
- Do not name `pathtrace_frames` in `terms`: `every` adds it. A copy of the Options made with
  `dataclasses.replace` and a `pathtrace` without `every` drops it again.

### Where it runs, and `resident`

- `device="cpu"`: every stage of the path tracer is its NumPy reference on the host.
- `"simulator"` and `"trainium"`: every stage runs as its NKI kernel (in the NKI simulator, or on a
  NeuronCore). By default the stages run one by one and the host gathers the live paths and encodes sRGB
  between them.
- `PathTrace(resident=True)` keeps the rays, the path state, the film and the pass sums on the device for
  every bounce and sample; only the finished images come back. On the reference device it gives the same
  image either way.

## Device limits

These hold on simulator and trainium, where the kernels keep their tables in on-chip memory (SBUF, 212,984
bytes per partition):

- Textures: the surface kernels hold every texture of the scene in each lane, as float32 RGB (12 bytes per
  texel). All textures together must take well under 212,984 bytes: at most about 17,700 texels in total,
  and fewer in practice. Larger textures raise `CapacityError` (a `ValueError`); use smaller images or the
  reference device. The examples use 32 x 32 textures.
- The environment table must fit too. Lower `PathEnvironment.texels` when it raises `CapacityError`.
- The tables of `ns.render.Options` (`light_profiles`, `decals`, `texture_tables`, the `weight_texture` of
  `layers`) and the mip chain `levels` of the `environment_light` term are kept in every partition next to a tile
  of pixels. One that does not fit raises `CapacityError` when the options are attached (the mip chain also in
  `sim.configure`), with the bytes the kernel build needs. Without the NKI toolchain the options attach unchecked, and the first step
  raises `ns.ops.ToolchainMissing`.
- The primitive table (planes, spheres, capsules, ellipsoids, cylinders, boxes) is held whole in on-chip
  memory: a scene with many hundreds of primitive geoms raises `CapacityError`.
- `resident=True` sweeps at most 256 mesh instance tiles (a tile is 102 faces); larger scenes raise
  `ValueError`: render them with `resident=False`.
- On the simulator and trainium, in a model with a height field, the batch camera kernel takes at most
  16,384 triangles in all, the terrain's triangles included; more raise `CapacityError`. The reference
  device has no such limit.
- The batch camera kernel takes any resolution: it draws the image in tiles of 8 x 16 pixels, so its work
  grows with the pixel count. The NKI simulator is slow at full size (one `(256, 192)` frame of the
  quick-start hand took over 45 minutes); use small images there.
- The simulator and trainium run float32 only.

## Debug preview: `ns.preview`

```python
# sim: the Sim of the first snippet on this page (its camera is "front")
image = ns.preview(sim, env=0, camera="front", width=640, height=480)    # uint8 (480, 640, 3)
```

- `ns.preview(sim, *, env=0, camera=None, width=640, height=480)` copies `qpos` and the mocap poses of one
  environment into MuJoCo, runs MuJoCo's forward kinematics and draws it with MuJoCo's renderer.
  `camera=None` uses MuJoCo's free camera.
- It shows the rigid bodies of the model only: no particles, cloth or other deformable bodies.
- It needs the MuJoCo model the Sim was built from (a file, MJCF text, a `mujoco.MjModel` or a Scene) and
  OpenGL. Without a display, set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa` before MuJoCo is imported.
- The image may not be larger than the model's offscreen buffer (640 x 480 unless the model's
  `<visual><global offwidth=... offheight=.../>` says otherwise).
- There is no interactive viewer. Look at a simulation through camera images, videos and the preview.

## Examples

- `examples/tutorials/04_cameras.py`: `add_camera`, rgb, depth and segmentation of every environment in one
  call, a moving camera and a video.
  `python examples/tutorials/04_cameras.py --width 160 --height 120`
- `examples/render/raster_lighting.py`: `ns.render.Options(lighting=True)` publishes a lit image every step;
  a video of it, compared with `camera.render()`.
  `python examples/render/raster_lighting.py --width 160 --height 120`
- `examples/render/pathtrace_room.py`: a path traced room with emitter, glass and metal materials;
  `--resident` keeps the path state on the device.
  `python examples/render/pathtrace_room.py --spp 64 --bounces 4`
- `examples/render/pathtrace_materials.py`: metals, glass, a normal map, cutouts and an emitter under a sun
  and a sky; frames made inside the step loop, extra passes, the denoiser and
  `camera.render(mode="pathtrace")`.
  `python examples/render/pathtrace_materials.py --spp 32 --bounces 4 --denoise`

Every example runs on `cpu`, `simulator` and `trainium` (`--device`).

## Limits

- All cameras of a scene share one resolution. Cameras are added before `build` and moved with `set_pose`.
- The batch camera refuses transparency (a geom alpha between 0 and 1, or a material alpha other than 1)
  and orthographic cameras with `NotImplementedError`. It draws flat shaded geom colours: no textures or
  shadows.
- The path tracer refuses, when its Options are attached or when it is queried:
  - height-field and SDF geoms in a visible group (a terrain from `Scene.add_terrain` included; the batch
    camera draws terrains);
  - flex objects;
  - a model with no camera, or cameras of different resolutions;
  - more than 64 lights in all (active model lights, world lights, sampled emissive geoms and the
    environment);
  - model lights of a type other than point, spot and directional.
- Path traced textures and cutouts apply to planes and to meshes with texture coordinates only.
- The model's `tex_colorspace` is not read.
- A frame made inside the step loop is not refreshed by `sim.reset`; use `camera.render(refresh=True)`.
- The device limits above: texture budget, environment table, primitive table, resident tile count,
  terrain triangles.

See also [Known limits](../known-limits.md) and the [render operator catalogue](../operators/render.md).
