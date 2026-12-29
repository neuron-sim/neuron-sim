# Wiring audit: render and MPM, `ops.reference` on device paths

Audit of 2026-12-28. Scope: every `ops.reference(` call under `neuron_sim/render/` (28) and the MPM calls under
`neuron_sim/mpm/` left after commit b0ec0284 (75), the `reference.py` modules excluded. The goal: on a Sim on
`"simulator"` or `"trainium"` every operator with a device kernel runs that kernel, never the NumPy reference.
This page lives under `docs/design/` because `docs/operators/` holds generated pages only.

## Classes

- **A**: a run-time call on a device path, and the operator has an array-level device entry. Routed with
  `ops.run(name, ..., device=<the Sim's device>)`.
- **B**: a port-only operator (no array-level entry), marked chip. Routed with build/launch glue: the kernel is
  built for the call's sizes and launched with `ops.launch` (`neuron_sim/mpm/wiring/_ports.py`,
  `neuron_sim/render/wiring/tiles.py`, the per-geometry builds of `mpm_moving_grid.launch`).
- **C**: stays: a record type (a NamedTuple or dataclass of the reference role; no computation), a call that runs
  only on device `"cpu"`, an operator with no kernel of its own, or a kernel that does not fit the device (the
  row gives the measured reason).
- **D**: a reference used to build a binding or a static layout. None found.

After a routing the `ops.reference` call usually remains in the module, on the `"cpu"` branch (the NumPy device).
The line numbers are those of commit 1a31b3ed, before this audit.

## Numbers

| Part | Sites | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| render | 28 | 13 | 8 | 7 | 0 |
| MPM host-advance stages (stress, force, velocity and particle terms, grid solves, gradient, transfers) | 36 | 1 | 30 | 5 | 0 |
| MPM after terms, queries, tools and their helpers | 39 | 10 | 11 | 18 | 0 |
| **all** | **103** | **24** | **49** | **30** | **0** |

The render rows of the shadow maps, `spotlight_shading` and `projector_light` were C (kernels that kept whole
maps in each partition, about 262,000 bytes at the default `shadow_size=256`, above the 212,984 bytes of one
partition); they are B since the band and taps forms (the second follow-up below). The MPM C rows with a computation are the
per-phase deposits of `mpm_particle_grid`, which has no kernel role.

## Beyond the listed sites

- The host advance (`neuron_sim/mpm/wiring/advance.py`) imported the references of its default sub-stages
  directly and ran them on every device: `mpm_stress_scatter`, `mpm_grid_update`, `mpm_grid_boundary`,
  `mpm_grid_to_particle`, `mpm_particle_advection`, `mpm_deformation_update` (per phase field too). On
  `"simulator"` they now launch their kernels. The trilinear stencil and deposit (`mpm_fiber_step_entry`'s
  `_deposit`, `mpm_particle_grid`) stay host code: no kernel of its own.
- The render passes that compose the lighting and texture selections on the host (`RenderChain.host`) know the
  Sim's device from the model statics written at attach (`statics.device`). Per-pixel kernels run on tiles of
  64 pixels (32 for `texture_tile_set`) per partition (`render/wiring/tiles.py`); untiled, the whole image of an
  environment sat in one partition and overflowed on-chip memory (`two_sided_material` at 384 pixels).

## Tests

- `tests/mpm/wiring/test_step_ports_on_device.py`: 20 host-advance stages, the default sub-stages (with a plane
  and with phase fields) and the porous region's diverged environment. On a simulator Sim the kernels build, the
  references are never called, every launch is on `'sim'`, and the state after one step matches the cpu Sim
  within 64 float32 ulps of each field's largest magnitude (measured at most 10; a 0.1% change of any kernel
  output fails every case).
- `tests/mpm/wiring/test_host_operators_on_device.py`: the after terms, queries and tools (21 cases), frame and
  result against cpu within 16 eps32 (|cpu| + 1).
- `tests/render/wiring/test_host_passes_on_device.py`: 14 render cases, each result against the reference on
  the same inputs within 16 eps32 (1 + |reference|).
- Chip reruns: `tests/chip/mpm/test_step_ports_on_device.py`, `tests/chip/mpm/test_host_operators_on_device.py`,
  `tests/chip/render/test_host_passes_on_device.py`. Not yet run on a chip.

## Follow-up 2026-12-28: trainium

The fix above ran the host compositions' kernels on the simulator only; attach still refused the MPM host
advance and the render selections on trainium. That refusal is now lifted where the runtime can run the host
composition next to the resident program:

- MPM: `Implementation.host_trainium` (neuron_sim/runtime/plan.py; first named `resident_host`, then unified
  with the actuation host stages into one flag). On trainium `launcher._run_host_stage`
  reads the advance's ports from the resident batch, runs `advance.run` on the host (its stages launch their
  kernels as standalone operator launches) and writes the outputs back. The refusal in
  `neuron_sim/mpm/solver.py` attach is gone. All 39 stages of the simulator tests step 3 times on the simulated
  trainium bit for bit like the simulator (tests/mpm/wiring/test_host_advance_trainium.py).
- Render: `launcher._run_host_pass` runs a `RenderChain.host` pass between the resident passes, on a host copy of
  the batch with the current frame's images, and puts its images back as stored batches. The lighting inserts,
  texture lookups, clip, msaa and the environment_light term attach on trainium; 11 cases step twice bit for bit
  like the simulator (tests/render/wiring/test_host_passes_trainium.py). Shadow maps (with them the cascade fits),
  `spotlight="shadow_map"`, clip next to shadows and projector_light were still refused; the next follow-up lifts
  them.
- `_ports.own_batches` joins the tiles of a kernel spread over several partitions (`adapters._join`) as well as
  the `(128, G)` tiles.
- Render tables (`light_profiles`, `decals`, `texture_tables`) are checked at attach by building the lookup
  kernel for one tile (neuron_sim/render/wiring/capacity.py); the bytes are those the step's build reports.

## Follow-up: shadow maps on the device

The shadow-map kernels kept one whole map per partition. At 256 the float32 map alone is 262,144 bytes, so no
layout of one map per partition fits. Two kernel forms remove the map from the partition:

- `shadow_depth_pass` band form (`build(..., rows=n)`): one partition renders `n` rows of one light's map from one
  chunk of triangles; the x texel centres are a constant table, the y centres an input per partition. The texel
  centres and the per-texel operations are the map form's, so the maps are equal bit for bit. Triangle chunks are
  joined by nearest depth on the host (`render/wiring/shadow_taps.py`, `depth_maps`), which chooses the rows, the
  chunk and the partition group G for the fewest instructions.
- Taps form of the lookups (`build(spec, taps=True)`: shadow_filter, shadow_receiver, soft_shadow, cascade_shadow,
  point_shadow, spotlight_shading, projector_light): the map field is replaced by a one-column `taps` input; each
  gather from the map becomes a copy of its addresses to a `tap_index` output and a copy of the fetched texel
  from `taps`. The host launches, fetches the addressed texels, and launches again until the addresses repeat (2
  launches; soft_shadow 3, its filter width depends on the blockers). The outputs are the map form's bit for bit.

Bytes per partition, a tile of 64 samples and one light (one partition holds 212,984; "over" is where the build
stopped). Before, the map form:

| kernel | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|
| shadow_depth_pass (12 faces) | 90,888 | 172,808 | 262,764 | 295,532 | 262,764 |
| shadow_filter | 25,160 | 45,640 | 74,312 | 156,232 | 262,976 |
| shadow_receiver | 48,348 | 68,828 | 97,500 | 179,420 | 263,744 |
| soft_shadow | 67,660 | 88,140 | 116,812 | 198,732 | 262,976 |
| cascade_shadow | 53,016 | 73,496 | 102,168 | 184,088 | 263,244 |
| spotlight_shading | 38,028 | 58,508 | 87,180 | 169,100 | 266,104 |
| point_shadow (6 faces) | 158,976 | 225,024 | 397,056 | 888,576 | 1,576,704 |
| projector_light (2 x 2 pattern) | 72,988 | 93,468 | 122,140 | 204,060 | over |

After, the band form (one row per partition) and the taps form:

| kernel | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| shadow_depth_pass band, 1 row (12 faces) | 26,636 | 27,404 | 28,940 | 32,012 | 38,156 | 50,444 |
| shadow_filter | 8,780 | 8,780 | 8,780 | 8,780 | 8,780 | 8,780 |
| shadow_receiver | 31,968 | 31,968 | 31,968 | 31,968 | 31,968 | 31,968 |
| soft_shadow | 68,688 | 68,688 | 68,688 | 68,688 | 68,688 | 68,688 |
| cascade_shadow (1 level) | 36,636 | 36,636 | 36,636 | 36,636 | 36,636 | 36,636 |
| spotlight_shading | 23,696 | 23,696 | 23,696 | 23,696 | 23,696 | 23,696 |
| point_shadow (6 faces) | 60,676 | 60,676 | 60,676 | 60,676 | 60,676 | 60,676 |
| projector_light (2 x 2 pattern) | 58,656 | 58,656 | 58,656 | 58,656 | 58,656 | 58,656 |

A band row adds 8 x shadow_size + 4 bytes (depth and hit per texel, the y centre), a triangle about 572: at 256, 90
rows of 12 triangles fit a partition, at 2048 10. The map forms are unchanged (same operations, instructions and
bytes); so are the default programs (no shadow map): their instruction counts are those of main.

On trainium the shadow step with a map, clip or a fitted cascade runs on the host between the resident segments
(`step_shadow.declare(..., device='trn')`, `Implementation.resident_host`, the precedent of
`launcher._run_host_pass`): the simulator's local plan, its kernels launched on the NeuronCore as standalone
launches. spotlight='shadow_map' and the projector_light term launch from the lighting pass on the host and the
term. Every refusal of `Options` on trainium for these is gone (tests/render/wiring/test_shadow_maps_trainium.py,
11 cases bit for bit like the simulator; chip rerun tests/chip/render/test_shadow_maps_resident.py, not yet run).

## Sites

### render

| file:line | operator | class | action / reason |
|---|---|---|---|
| neuron_sim/render/wiring/environment_light.py:24 | `environment_light` | A | `environment_light` has manifest status "reference", but its kernel form `environment_lighting` (status chip, prepared) takes the same arguments. The term (which reads `device`) now runs the reference on cpu, and `tiles.run('environment_lighting', device, ...)` on simulator with the rotation per environment; it reads `['rgb']` of the dict result. The mip chain sits in every partition. Trainium still refuses the term at attach. |
| neuron_sim/render/wiring/light_profile.py:70 | `light_profile` | A | Routed: `tiles.run('light_profile', device, ...)`, with the light pose per environment repeated per tile; device passed by `light_step.run` (`statics.device`). The profile table sits in every partition. |
| neuron_sim/render/wiring/material_atlas.py:82 | `material_atlas` | A | Routed: `tiles.run('material_atlas', statics.device(m), ...)`, all per-pixel arguments in tiles. The packed atlas sits in every partition, so an atlas larger than a partition raises `CapacityError` on simulator. |
| neuron_sim/render/wiring/material_layer_blend.py:90 | `material_layer_blend` | A | Routed: `tiles.run('material_layer_blend', device, ...)`. The weight texture, when given, sits in every partition. |
| neuron_sim/render/wiring/projector_light.py:44 | `projector_light` | B | Routed (follow-up, below): the maps through `shadow_taps.depth_maps` (band form), the term through `shadow_taps.lookup` (taps form, tiles of 64 pixels; the 2 x 2 or larger pattern stays in every partition). Was: whole maps per partition, refused on trainium. |
| neuron_sim/render/wiring/raster_clip.py:29 | `raster_clip` | B | Routed. The raster pass with `Options.clip` (a `RenderChain.host` pass on simulator, and the shadow step's host form) now builds the raster_clip image kernel for the model and table (`ops.build('raster_clip', m, clip)`) and launches it with `kernel.simulate(d)` inside `executor.using(device)`; device from `statics.device(m)` (the Sim's, stored at attach). Reference on cpu only. |
| neuron_sim/render/wiring/render_draw_batches.py:15 | `render_draw_batches` (`RenderDrawBatches`) | C | Record type only. The device branch already runs `ops.run(..., device=device)`. The reference's NamedTuple wraps the kernel's named outputs. No NumPy computation runs. |
| neuron_sim/render/wiring/render_instances.py:25 | `render_instances` | C | cpu branch only (`device == 'reference'`, now inside the helper `place`). On simulator and trainium the tool already builds the kernel and launches it in `executor.using(device)`. |
| neuron_sim/render/wiring/render_msaa_resolve.py:68 | `raster`, `render_light_step` | C | The sample frames are the lighting pass's own composition, run on the host (`RenderChain.host`): `raster` and `render_light_step` here are the segment references the host pass is made of, run on a per-sample model (sub-pixel `raster.pixels`). The launcher has no way to run a segment kernel of a sample model inside the host pass. The operators the sample frames select launch their kernels (raster_clip, the lighting inserts). |
| neuron_sim/render/wiring/render_msaa_resolve.py:82 | `render_msaa_resolve` | A | Routed: `tiles.run('render_msaa_resolve', statics.device(m), ...)`, the device entry on tiles of 64 pixels per partition. The entry puts every pixel of an environment in one partition: 3,072 pixels with 4 samples overflow SBUF. |
| neuron_sim/render/wiring/render_occlusion_hierarchy.py:29 | `render_occlusion_hierarchy` (`RenderOcclusion`) | C | Record type only. The device branch already launched the kernel (`ops.run(..., device=device)`). The reference's NamedTuple class wraps the kernel's named outputs so every device returns the same type. No NumPy computation runs. |
| neuron_sim/render/wiring/render_shutter_samples.py:20 | `render_shutter_samples` (`ShutterSamples`) | C | Record type only. The device branch already runs `ops.run(..., device=device)`. The reference's NamedTuple wraps the kernel outputs. No NumPy computation runs. |
| neuron_sim/render/wiring/shadow_maps.py:266 | `shadow_depth_pass` | B | Routed (follow-up, below): `shadow_taps.depth_maps` launches the band form, bands of map rows per partition, triangle chunks joined by nearest depth. Was: whole maps per partition (262,764 B at 128 and 256). |
| neuron_sim/render/wiring/shadow_maps.py:332 | `cascade_shadow` (`cascade_projection`) | C | A NumPy helper function of cascade_shadow's reference role with no device entry. The cascade_shadow kernel fits the camera slices inside its map lookup, which needs the maps, and the maps are rendered on the host from these projections. |
| neuron_sim/render/wiring/shadow_maps.py:338 | `shadow_stable_cascades` | A | Routed: `ops.run('shadow_stable_cascades', ..., device=device)` in `fitted_projection`, with device from `statics.device(model)` in the shadow step's host form (fit 'stable'). |
| neuron_sim/render/wiring/shadow_maps.py:342 | `shadow_camera_union` | A | Routed: `ops.run('shadow_camera_union', ..., device=device)` in `fitted_projection` (fit 'union'). |
| neuron_sim/render/wiring/shadow_maps.py:356 | `cascade_shadow` | B | Routed (follow-up, below): `shadow_taps.lookup(..., camera=True)` per camera, the taps form. Was: K x shadow_size² floats per partition. |
| neuron_sim/render/wiring/shadow_maps.py:367 | `shadow_filter` | B | Routed (follow-up, below): `shadow_taps.lookup` of the taps form through the fitted projections. Was: 262,220 B for one 256 map. |
| neuron_sim/render/wiring/shadow_maps.py:382 | `point_shadow` / `soft_shadow` / `shadow_receiver` / `shadow_filter` (`_call`) | B | Routed (follow-up, below): `_call` runs `shadow_taps.lookup` on the Sim's device, the taps form on tiles of 64 pixels. Was: whole maps per partition. |
| neuron_sim/render/wiring/spotlight_shading.py:40 | `spotlight_shading` | B | Routed (follow-up, below): maps through `shadow_taps.depth_maps`, shading through `shadow_taps.lookup` (taps form). Was: 266,104 B at 256. |
| neuron_sim/render/wiring/surface_decal.py:116 | `render_instances` | B | Routed: decal placement through `render_instances.place(model, device, ...)`, the same build/launch glue the `render_instances` tool uses (`ops.build('render_instances', model, **table)`, `kernel.simulate` inside `executor.using(device)`). |
| neuron_sim/render/wiring/surface_decal.py:120 | `surface_decal` | A | Routed: `tiles.run('surface_decal', device, ...)`, with the placed boxes and visibility per environment repeated per tile. The decal atlas sits in every partition. |
| neuron_sim/render/wiring/texture_anisotropic.py:58 | `texture_anisotropic` | A | Routed: `tiles.run('texture_anisotropic', statics.device(m), ...)`. The atlas sits in every partition. |
| neuron_sim/render/wiring/texture_sequence.py:125 | `texture_sequence` | A | Routed: `tiles.run('texture_sequence', statics.device(m), ...)`. The display time and the per-environment rate/offset/loop are repeated per tile; the frames sit in every partition. |
| neuron_sim/render/wiring/texture_tile_set.py:57 | `texture_tile_set` | A | Routed: `tiles.run('texture_tile_set', statics.device(m), ..., pixels=32)`. Tiles hold 32 pixels: at 64 the kernel's per-pixel state needs 213,080 B/partition, above 212,984 (measured). The packed tiles sit in every partition (same capacity remark as material_atlas). |
| neuron_sim/render/wiring/texture_triplanar.py:59 | `texture_triplanar` | A | Routed: `tiles.run('texture_triplanar', statics.device(m), ...)`. The textures sit in every partition (capacity remark as material_atlas). |
| neuron_sim/render/wiring/two_sided_material.py:103 | `two_sided_material` | A | Routed: `tiles.run('two_sided_material', device, ...)`, light poses per environment repeated per tile; device from `light_step.run`. Untiled, the entry overflows SBUF at 384 pixels per environment (the test scene). |
| neuron_sim/render/wiring/two_sided_material.py:93 | `two_sided_material` (`MaterialSide`) | C | Record type only: the reference's NamedTuple of one material side. Both the reference and the kernel entry take it as input (the kernel's `pack` reads its fields). No NumPy computation runs. |

### MPM host-advance stages

| file:line | operator | class | action / reason |
|---|---|---|---|
| neuron_sim/mpm/wiring/_phases.py:27 | mpm_particle_grid | C | per-phase deposit of the two-field grid solves; the operator has no kernel role (pattern reference; its "chip" status is the P2G stage fused into `mpm_step_entry`). Host code on every device; listed in the solver docstring and docs/topics/mpm.md |
| neuron_sim/mpm/wiring/_phases.py:45 | mpm_grid_update | B | `_ports.grid_update`: kernel built for the node count, launched per phase field on the step's device |
| neuron_sim/mpm/wiring/mpm_active_grid.py:41 | mpm_active_grid | C | `ActiveGrid` record type of the previous table, passed to the kernel entry (already routed); a type, no computation |
| neuron_sim/mpm/wiring/mpm_active_grid.py:77 | mpm_particle_advection | B | `_ports.advect` on the step's device |
| neuron_sim/mpm/wiring/mpm_adaptive_transfer.py:35 | mpm_grid_update | B | `_ports.grid_update` on the step's device |
| neuron_sim/mpm/wiring/mpm_adaptive_transfer.py:38 | mpm_adaptive_transfer | B | `_ports.stage`: kernel built for the stencil sizes, launched with `ops.launch` |
| neuron_sim/mpm/wiring/mpm_affine_transfer.py:77 | mpm_affine_transfer (particle_to_grid) | C | runs only on device "cpu" (the device branch builds and launches the kernel since b0ec0284) |
| neuron_sim/mpm/wiring/mpm_affine_transfer.py:98 | mpm_affine_transfer (grid_to_particle) | C | runs only on device "cpu" (as above) |
| neuron_sim/mpm/wiring/mpm_deviatoric_plasticity.py:31 | mpm_deviatoric_plasticity | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_flip_transfer.py:35 | mpm_grid_update | B | `_ports.grid_update` on the step's device |
| neuron_sim/mpm/wiring/mpm_flip_transfer.py:38 | mpm_flip_transfer | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_fluid_stress.py:26 | mpm_grid_update | B | `_ports.grid_update` on the step's device |
| neuron_sim/mpm/wiring/mpm_fluid_stress.py:29 | mpm_fluid_stress | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_frictional_yield.py:36 | mpm_stress_scatter | A | `ops.run('mpm_stress_scatter', Layout(...), ...)`: the kernel entry takes the batch's exchange layout (`mpm_layout.Layout`, float32) in place of the node count; the earlier attempt passed the batch state layout, whose field specs the build cannot read |
| neuron_sim/mpm/wiring/mpm_frictional_yield.py:42 | mpm_frictional_yield | B | `_ports.stage`; the material tables get the environment axis (a 1-D table of nenv materials would read as per-environment values) |
| neuron_sim/mpm/wiring/mpm_gradient_fit.py:23 | mpm_gradient_fit | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_gradient_fit.py:26 | mpm_deformation_update | B | `_ports.stage` (dt 0: the volume ratio and flip flags of the fitted F) |
| neuron_sim/mpm/wiring/mpm_grid_recenter.py:50 | mpm_particle_advection | B | `_ports.advect` on the step's device |
| neuron_sim/mpm/wiring/mpm_interface_dissipation.py:36 | mpm_particle_grid | C | per-phase deposit of mass, momentum and heat capacity; no kernel role (as `_phases.py:27`) |
| neuron_sim/mpm/wiring/mpm_interface_dissipation.py:61 | mpm_interface_dissipation | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_moving_domain.py:37 | mpm_moving_domain | B | `mpm_moving_grid.launch`: kernel per grid spacing, `pack_frame` frames, `ops.launch`; its one-slot-per-node stencil is cut or padded to `mpm_nneighbor` as the reference pads (a box with more nodes is refused) |
| neuron_sim/mpm/wiring/mpm_moving_grid.py:37 | mpm_moving_grid | B | `launch`: kernel per grid spacing (`Grid`, `pack_frame`), `ops.launch` on the environments of that spacing |
| neuron_sim/mpm/wiring/mpm_multimaterial.py:39 | mpm_multimaterial | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_phase_exchange.py:37 | mpm_phase_exchange | B | `_ports.stage` (its kernel's own `batches` checks and broadcasts the reference-shaped arrays) |
| neuron_sim/mpm/wiring/mpm_phase_stress.py:33 | mpm_grid_update | B | `_ports.grid_update` on the step's device |
| neuron_sim/mpm/wiring/mpm_phase_stress.py:36 | mpm_deformation_update | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_phase_stress.py:39 | mpm_phase_stress | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_porous_region.py:45 | mpm_porous_region | B | `_ports.call` over all environments in one launch; an environment whose grid state is not finite keeps its velocity, as on cpu |
| neuron_sim/mpm/wiring/mpm_spatial_load.py:38 | mpm_spatial_load | B | `_ports.call` over all environments in one launch, time per environment |
| neuron_sim/mpm/wiring/mpm_surface_traction.py:34 | mpm_surface_traction | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_viscous_stress.py:26 | mpm_viscous_stress | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_viscous_stress.py:31 | mpm_grid_update | B | `_ports.grid_update` on the step's device |
| neuron_sim/mpm/wiring/mpm_viscous_stress.py:35 | mpm_grid_boundary | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_volume_plastic.py:24 | mpm_volume_plastic | B | `_ports.stage` on the step's device |
| neuron_sim/mpm/wiring/mpm_yield_fluid.py:27 | mpm_grid_update | B | `_ports.grid_update` on the step's device |
| neuron_sim/mpm/wiring/mpm_yield_fluid.py:30 | mpm_yield_fluid | B | `_ports.stage` on the step's device |

### MPM after terms, queries, tools and helpers

| file:line | operator | class | action / reason |
|---|---|---|---|
| neuron_sim/mpm/wiring/_resample.py:75 | mpm_cell_resample | C | `Particles` record type the tools pack the frame into; a type, no computation |
| neuron_sim/mpm/wiring/_sources.py:86 | mpm_cell_resample | C | `Particles` record type of the source terms; a type, no computation |
| neuron_sim/mpm/wiring/_transfers.py:81 | mpm_moving_grid | C | `Frame` record type, read for its field shapes by the in-step transfers (main thread's); a type, no computation |
| neuron_sim/mpm/wiring/mpm_affine_resample.py:30 | mpm_affine_resample | A | `ops.run(..., device=current.device)` per geometry group; slots now int32, as the kernel takes them |
| neuron_sim/mpm/wiring/mpm_angular_ledger.py:70 | mpm_angular_ledger | B | `_ledger`: `_ports.launch` with nparticle/nneighbor/nnode/nmaterial=1; particle, by_material and total outputs split into the reference's records |
| neuron_sim/mpm/wiring/mpm_boundary_reactions.py:45 | mpm_grid_boundary | B | `_boundary`: `_ports.call(...).velocity` for the before/after snapshots |
| neuron_sim/mpm/wiring/mpm_boundary_reactions.py:76 | mpm_boundary_reactions | B | `_reactions`: kernel's own `batches` (scalar dt, broadcasts itself) via new `_ports.own_batches`; outputs shaped as `Reactions` |
| neuron_sim/mpm/wiring/mpm_cell_resample.py:37 | mpm_cell_resample | A | `_resample_on`: `ops.run` (prepared pattern returns a dict of writes) mapped back into `Particles` + `Result` |
| neuron_sim/mpm/wiring/mpm_fiber_remesh.py:56 | mpm_fiber_remesh | B | `_remesh`: `ops.build` + `kernel.simulate(kernel.prepare(...))` under `executor.using(device)`; writes into the fiber data record |
| neuron_sim/mpm/wiring/mpm_frame_remesh.py:30 | mpm_moving_grid | C | `Frame` record type built from the attached frame; a type, no computation |
| neuron_sim/mpm/wiring/mpm_frame_remesh.py:41 | mpm_moving_grid | B | `_local`: moving_grid kernel at dt 0 through `_ports.launch` (`kernel.Grid`, `pack_frame`); local position/velocity/affine |
| neuron_sim/mpm/wiring/mpm_frame_remesh.py:48 | mpm_frame_remesh | A | `_remesh`/`_static`: `ops.run(..., device=device)` |
| neuron_sim/mpm/wiring/mpm_grid_transfer.py:41 | mpm_grid_transfer | A | `partial(ops.run, 'mpm_grid_transfer', device=sim._device)` |
| neuron_sim/mpm/wiring/mpm_history_remap.py:50 | mpm_history_remap | A | `ops.run(..., device=current.device)` |
| neuron_sim/mpm/wiring/mpm_inlet_spawn.py:36 | mpm_inlet_spawn | B | new `spawn(device, ...)`: flattened State/Inlets fields → `_ports.records` (new); absent empty outputs → zeros; rebuilt as `Result` |
| neuron_sim/mpm/wiring/mpm_inlet_spawn.py:37 | mpm_inlet_spawn | C | `State` record constructor of the term's inputs; a type, no computation |
| neuron_sim/mpm/wiring/mpm_inlet_spawn.py:39 | mpm_inlet_spawn | C | `Inlets` record constructor; a type, no computation |
| neuron_sim/mpm/wiring/mpm_joint_resample.py:55 | mpm_joint_resample | A | `_joint`: `ops.run` (flat-tuple entry) mapped back into `Particles` + `Result`, grid outputs reshaped |
| neuron_sim/mpm/wiring/mpm_joint_resample.py:73 | mpm_joint_resample | C | `OK` status constant compared on the host; no computation |
| neuron_sim/mpm/wiring/mpm_material_coarsen.py:28 | mpm_material_coarsen | A | `ops.run(..., device=current.device)` per geometry group |
| neuron_sim/mpm/wiring/mpm_moving_heat.py:32 | mpm_moving_heat | B | `_ports.call` with nparticle/nsource/nmaterial, every source enabled; 3 outputs shaped like particle_mass |
| neuron_sim/mpm/wiring/mpm_open_port.py:45 | mpm_open_port | A | `partial(ops.run, 'mpm_open_port', device=sim._device)` |
| neuron_sim/mpm/wiring/mpm_open_port.py:47 | mpm_open_port | C | `State` record constructor; a type, no computation |
| neuron_sim/mpm/wiring/mpm_open_port.py:49 | mpm_open_port | C | `Requests` record constructor; a type, no computation |
| neuron_sim/mpm/wiring/mpm_particle_refine.py:48 | mpm_particle_refine | B | `_refine`: `_ports.launch` (capacity/requests/width/history); child_slot and per-env unhandled shaped |
| neuron_sim/mpm/wiring/mpm_phase_enthalpy.py:25 | mpm_phase_enthalpy | B | `_ports.call` with nparticle/nneighbor/grid_shape; 3 outputs shaped like particle_mass |
| neuron_sim/mpm/wiring/mpm_recirculation.py:39 | mpm_cell_resample | C | `Particles` record type of the return queue; a type, no computation |
| neuron_sim/mpm/wiring/mpm_recirculation.py:44 | mpm_open_port | C | `State` record constructor; a type, no computation |
| neuron_sim/mpm/wiring/mpm_recirculation.py:48 | mpm_recirculation | C | `Queue` record constructor; a type, no computation |
| neuron_sim/mpm/wiring/mpm_recirculation.py:52 | mpm_recirculation | C | `State` record constructor; a type, no computation |
| neuron_sim/mpm/wiring/mpm_recirculation.py:53 | mpm_recirculation | C | `Ports` record constructor; a type, no computation |
| neuron_sim/mpm/wiring/mpm_recirculation.py:57 | mpm_recirculation | A | `ops.run('mpm_recirculation', ..., device=sim._device)` |
| neuron_sim/mpm/wiring/mpm_thermal_inlet.py:49 | mpm_thermal_inlet | C | `State` record type; a type, no computation |
| neuron_sim/mpm/wiring/mpm_thermal_inlet.py:54 | mpm_inlet_spawn | C | `Inlets` record constructor; a type, no computation |
| neuron_sim/mpm/wiring/mpm_thermal_inlet.py:55 | mpm_thermal_inlet | C | `Inlets` record constructor; a type, no computation |
| neuron_sim/mpm/wiring/mpm_thermal_inlet.py:59 | mpm_thermal_inlet | C | `Curves` record constructor (also the kernel's build key); a type, no computation |
| neuron_sim/mpm/wiring/mpm_thermal_inlet.py:62 | mpm_thermal_inlet | B | new `_inlet(device, ...)`: flattened fields by the kernel's BINDING.reads, reset False → `_ports.records`; rebuilt as `Result` |
| neuron_sim/mpm/wiring/mpm_thermal_remesh.py:70 | mpm_thermal_remesh | A | `carry(..., device)`: `ops.run(..., device=device)` |
| neuron_sim/mpm/wiring/mpm_volume_projection.py:31 | mpm_volume_projection | B | `_ports.call` with nnode/nmaterial/nparticle/nneighbor; deformation_gradient, volume_ratio, invalid shaped |
