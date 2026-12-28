# Wiring audit: run-time NumPy references on a device path (sph, cloth, fem, coupling)

Audit of 2026-12-28. Scope: every `ops.reference(` call in `neuron_sim/sph/`, `neuron_sim/cloth/`, `neuron_sim/fem/`
and `neuron_sim/coupling/` outside the `reference.py` modules, at commit 1a31b3ed: 110 call sites (sph 50, cloth 42,
fem 9, coupling 9). The question for each: when a Sim runs on `"simulator"` or `"trainium"`, does the operator run its
kernel there, or the NumPy reference on the host? Before this audit the 95 sites of classes A and B ran the
reference on every device.

Classes:

- **A**: a run-time call on a device path, and the operator has an array-level device entry. Routed: the glue calls
  `ops.run(name, ..., device=<the Sim's device>)` (or `partial(ops.run, name, device=...)`), which is the NumPy
  reference on `"cpu"` and the kernel on `"simulator"` and `"trainium"`. The name stays a literal first argument, so
  `tools/build_manifest.py` still sees the wiring edge.
- **B**: a port-only operator (no array-level entry), marked chip. Build/launch glue written: `ops.build` per
  geometry, `ops.launch` on the Sim's device.
- **C**: legitimately host-side: setup at attach, an input record, the cpu branch of a path that already launches the
  kernel on a device, or an operator with no kernel to launch. Left, with the reason.
- **D**: the reference used to build a binding or static layout. None found.

## Summary

| Topic | Sites | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| sph | 50 | 48 | 0 | 2 | 0 |
| cloth | 42 | 40 | 1 | 1 | 0 |
| fem | 9 | 2 | 1 | 6 | 0 |
| coupling | 9 | 2 | 1 | 6 | 0 |
| **All** | **110** | **92** | **3** | **15** | **0** |

Distinct operators now running their kernels on a device where they ran the reference: 46 in sph (with the frame,
`sph_fluid_step`), 40 in cloth (39 through `ops.run`, `cloth_seam_vent` through `ops.launch`), 3 in fem
(`fem_green_strain`, `fem_stvk_stress`, `fem_linear_implicit`) and 2 in coupling (`sph_density`,
`mpm_grid_to_particle`). One A site was only partly routed: the `membrane='tension_field'` branch of
`cloth_orthotropic.py:17`, closed the same day (see [Closed after the audit](#closed-after-the-audit)). The audit
itself changed no kernel: instruction counts are those of 1a31b3ed.

## What changed

- **sph**: the terms, queries and tools read the Sim's device (`sim._device`; `sph_thermal_buoyancy`, whose glue
  takes no Sim, reads the row source `'device': 'device'`). The frame of the frame-based glue
  (`wiring._frame.frame`) runs the `sph_fluid_step` kernel at a zero time step. Two operators needed glue beyond the
  device argument:
  - `sph_thermal_buoyancy`: the kernel reads `(T0, rho0, beta)` from a table by material id; the reference takes them
    per particle. The glue makes each environment's table of its distinct triples (compared bit for bit) and each
    particle's id (`sph_thermal_buoyancy.materials`), so the kernel reads the reference's values particle by particle.
  - `sph_topology_transfer`: the kernel holds particle ids in int32, and the SPH state numbers them from 2**34
    (`ns.sph.state`). On a device the glue passes each environment's ids (particles, `next_id`, requests, cache) less
    the environment's smallest id and adds it back to the ids the kernel returns; -1 stays -1. The operator only
    compares ids and counts up from `next_id`, so the result is the reference's (tested against cpu, bit for bit).
- **cloth**: the terms read `sim._device`; the step variants (membrane, bending, stitch, integrator, friction heat),
  which run inside the wired host step and have no Sim, read the new `_glue.Config.device` that `Options.attach` sets
  from the Sim. `cloth_seam_vent` (port-only) is built per slot topology and launched with `ops.launch`.
- **fem**: `sim.query('fem_stress_recovery')` runs the Green strain and StVK stress kernels; the
  `fem_linear_implicit` advance option (port-only) is built for the rest mesh and launched with `ops.launch`.
- **coupling**: the fluid-only `sph_density` of the sph-pbd, sph-cloth, sph-cloth-rigid and sph-cable-rigid steps
  and of the joined SPH terms runs on the link's device; the MPM grid-particle gather of the joined MPM terms
  (`mpm_grid_to_particle`, port-only) is built per grid and stencil size and launched with `ops.launch`.

On trainium these calls take the standalone launch of `neuron_sim.runtime.executor` (`ops.run` / `ops.launch`),
which has not run on a chip yet: see [Known limits](../known-limits.md).

## How it is tested

One file per topic, `tests/<topic>/wiring/test_wiring_on_device.py`, simulator cases, and one chip rerun file per
topic, `tests/chip/<topic>/test_wiring_on_device.py`, which runs the same cases with every launch on a NeuronCore.
The shared witness is `tests/support/wiring_device.py`:

- `routed(names)` records every `ops.run` call of the named operators during a block and asserts, per operator: every
  call is on `'sim'`, its default NumPy reference was never called, and its kernel was built or launched.
- `agree(name, call)` checks the last recorded call: the same call made again gives the same arrays (what the glue
  wrote is the kernel's result), and the NumPy reference on the same inputs agrees within 16 float32 eps of
  1 + |reference|, the bound of the operators' own kernel tests. Every operator met it; no case needed another
  bound. Integer and boolean outputs are equal.
- `record` / `rebuild` / `repeat` replay a cpu wiring test's Sim (its options, state writes, steps, queries and
  tools) on the simulator, so each case reuses the scene its cpu test checks against the reference. A float64 cpu
  test is replayed in float32 (`single`).

Counts: sph 44 operator cases plus the topology id round trip (against cpu, bit for bit) and the thermal-buoyancy
material table (cpu); cloth 40; fem 3; coupling 4 routed plus 5 already-device variants (2 strict xfail, below). Three
frame-based SPH terms (`sph_vorticity`, `sph_heat_transport`, `sph_surface_tension`) were also run on the simulator
at 32 particles, the all-pairs step's limit there: every kernel fits.

## Still on the host

- `sph_particle_step` (the velocity kick of `sph_compression_loss` and `sph_wetting`), `fem_tet_deformation`,
  `fem_first_piola` and `mpm_particle_grid` have no kernel role: there is nothing to build or launch alone.
- The wired cloth step itself (`cloth_step_entry/reference.py run`) runs on the host when a step variant or a
  force-adding term is selected, as before.
- Setup at attach (`fem_boundary_mesh`, `fem_phase_enthalpy` initial enthalpy) and input records
  (`CyclicHistory`, `BoundHeatSide`, `InterfaceSide`).

## Closed after the audit

The three items the audit left open, closed on 2026-12-28 (branch `work/t-launcher-cloth`). Checked on the
simulator; the chip rerun files are in place and have not run (no chip).

- **A step implementation that builds a `conv.LocalPlan`** (`cloth_wet_anchor`, `cable_rigid_slider`): the first
  `sim.step()` on the simulator raised "kernel binding mismatch", because `runtime.launcher._kernel` accepted only a
  `conv.Kernel`. The launcher now runs such a plan on the host arrays of the segment's ports and launches each of
  its leaves on the simulator (`conv.run_local_plan`, which `conv.run_segment` uses for a kernel role's plan too).
  The same fault stopped every PBD `advance=` variant on the simulator (`step_pbd.build` returns a plan for a
  variant): the eight variants (`pbd_color_balance`, `pbd_colored_step`, `pbd_compliance_switch`,
  `pbd_dynamic_coloring`, `pbd_dynamic_topology`, `pbd_mixed_step`, `pbd_multirate`, `pbd_region_iterations`) now
  step on the simulator and agree with cpu to a few float32 ulps of the positions. The other declared
  implementations build a `conv.Kernel`, run on the host (`host=True`), or are refused at build (the stateful
  maximal joints). The strict xfails are gone; `test_rigid_variant_plan_matches_cpu` compares three steps of each
  link with cpu (16 float32 eps of 1 + |value|), `tests/runtime/test_launcher_local_plan.py` the colored PBD
  advance.
- **`membrane='tension_field'`**: the `cloth_orthotropic` kernel has a tension-field mode (`tension_field=True`):
  it keeps the material stress without the area factor, relaxes it with the emitter of the `cloth_tension_field`
  kernel (`_relax`) and assembles the forces from the area-weighted effective stress, as the reference does
  through `cloth_tension_field`; the energies stay unrelaxed. The wiring calls `ops.run('cloth_orthotropic', ...,
  tension_field=True)` on the Sim's device. The default mode emits the same program as before. Kernel cases:
  `test_level1_tension_field` (13 cases, within 1.4 float32 eps of 1 + |value|) and
  `test_tension_field_relaxes_compression`; wiring: `test_tension_field_on_simulator`.
- **The periodic forms of `sph_adaptive_support` and `sph_volume_sources`** (`Options(advance='periodic')`) called
  private reference helpers with a box (`_adaptive_support(box=...)`, `_volume_sources(box=...)`) on every device.
  Both operators take `box=(box_size, periodic)` now, reference and kernel. The kernels reduce each periodic
  coordinate into the box by binary long division (as `sph_periodic_multires` wraps positions; exact float32
  subtractions) and move each offset to its nearest image, which is the reference's
  `delta - length * round(delta / length)`, a tie at half the box included. The wiring passes the Config's box
  through `ops.run`. Without a box both kernels emit the same program as before.

## Call sites

Line numbers are those of 1a31b3ed; paths are under `neuron_sim/`.

| file:line | operator | class | action |
|---|---|---|---|
| sph/wiring/_frame.py:52 | sph_fluid_step | A | `partial(ops.run, ..., device=sim._device)`: the frame of every frame-based term, query and tool runs the fluid step kernel at dt 0 |
| sph/wiring/sph_adaptive_support.py:39 | sph_adaptive_support | A | ops.run on the Sim's device; the periodic form passes the Config's box (`box=`), closed after the audit |
| sph/wiring/sph_cloud_remap.py:59 | sph_cloud_remap | A | ops.run on the Sim's device |
| sph/wiring/sph_component_tracking.py:29 | sph_component_tracking | A | ops.run on the Sim's device |
| sph/wiring/sph_compression_loss.py:35 | sph_compression_loss | A | ops.run on the Sim's device |
| sph/wiring/sph_compression_loss.py:36 | sph_particle_step | C | left: no kernel role (pattern `reference`); its device form is emitted inside the fused step kernels, there is nothing to build or launch alone. It only turns the force into a velocity kick |
| sph/wiring/sph_diffusive_interface.py:29 | sph_diffusive_interface | A | ops.run on the Sim's device |
| sph/wiring/sph_double_diffusion.py:41 | sph_double_diffusion | A | ops.run on the Sim's device |
| sph/wiring/sph_enthalpy_phase.py:29 | sph_enthalpy_phase | A | ops.run on the Sim's device |
| sph/wiring/sph_field_probes.py:26 | sph_field_probes | A | ops.run on the Sim's device |
| sph/wiring/sph_flux_control.py:48 | sph_flux_control | A | ops.run on the Sim's device |
| sph/wiring/sph_heat_transport.py:30 | sph_heat_transport | A | ops.run on the Sim's device |
| sph/wiring/sph_implicit_heat.py:30 | sph_implicit_heat | A | ops.run on the Sim's device |
| sph/wiring/sph_moving_wall_heat.py:42 | sph_moving_wall_heat | A | ops.run on the Sim's device |
| sph/wiring/sph_multiphase.py:23 | sph_multiphase | A | ops.run on the Sim's device |
| sph/wiring/sph_multiscale_probe.py:38 | sph_multiscale_probe | A | ops.run on the Sim's device |
| sph/wiring/sph_open_boundary.py:68 | sph_open_boundary, sph_open_enthalpy | A | the shared helper `run(operator, ..., device=...)` calls `ops.run(operator, ...)`; both terms pass the Sim's device |
| sph/wiring/sph_particle_shift.py:31 | sph_surface_tension | A | ops.run on the Sim's device (the colour gradient that gives the free-surface normals) |
| sph/wiring/sph_particle_shift.py:32 | sph_particle_shift | A | ops.run on the Sim's device |
| sph/wiring/sph_periodic_remap.py:34 | sph_periodic_remap | A | ops.run on the Sim's device |
| sph/wiring/sph_periodic_section.py:35 | sph_periodic_section | A | ops.run on the Sim's device |
| sph/wiring/sph_periodic_transport.py:33 | sph_periodic_step | A | ops.run on the Sim's device (the density of the periodic frame) |
| sph/wiring/sph_periodic_transport.py:34 | sph_periodic_transport | A | ops.run on the Sim's device |
| sph/wiring/sph_phase_transfer.py:23 | sph_phase_transfer | A | ops.run on the Sim's device |
| sph/wiring/sph_scalar_transport.py:24 | sph_scalar_transport | A | ops.run on the Sim's device |
| sph/wiring/sph_section_flux.py:48 | sph_section_flux | A | ops.run on the Sim's device |
| sph/wiring/sph_solutal_buoyancy.py:33 | sph_solutal_buoyancy | A | ops.run on the Sim's device |
| sph/wiring/sph_solutal_capillary.py:29 | sph_solutal_capillary | A | ops.run on the Sim's device |
| sph/wiring/sph_species_heat.py:27 | sph_species_heat | A | ops.run on the Sim's device |
| sph/wiring/sph_split_merge.py:114 | sph_split_merge | A | ops.run on the Sim's device |
| sph/wiring/sph_step_budget.py:45 | sph_step_budget | A | ops.run on the Sim's device |
| sph/wiring/sph_surface_evaporation.py:64 | sph_surface_evaporation | A | ops.run on the Sim's device |
| sph/wiring/sph_surface_exchange.py:50 | sph_surface_exchange | A | ops.run on the Sim's device (also the exposed area of `sph_surface_evaporation`) |
| sph/wiring/sph_surface_tension.py:24 | sph_surface_tension | A | ops.run on the Sim's device |
| sph/wiring/sph_tensor_conduction.py:25 | sph_tensor_conduction | A | ops.run on the Sim's device |
| sph/wiring/sph_thermal_buoyancy.py:23 | sph_thermal_buoyancy | A | the kernel reads the material values from a table by id, the reference per particle: the glue builds each environment's table of distinct `(T0, rho0, beta)` triples and the ids (`materials`), the row reads `'device': 'device'` |
| sph/wiring/sph_thermal_resample.py:47 | sph_thermal_resample | A | ops.run on the Sim's device (the rebuilt temperature of the enthalpy carry; `_enthalpy` takes the device) |
| sph/wiring/sph_thermal_resample.py:74 | sph_thermal_resample | A | ops.run on the Sim's device |
| sph/wiring/sph_thermocapillary.py:24 | sph_thermocapillary | A | ops.run on the Sim's device |
| sph/wiring/sph_topology_transfer.py:38 | sph_topology_transfer | A | ops.run on the Sim's device; the kernel holds ids in int32 and SPH ids start at 2**34, so on a device the glue shifts each environment's ids by its smallest id and back (`_local`, `_global`) |
| sph/wiring/sph_visco_remap.py:54 | sph_cloud_remap | A | ops.run on the Sim's device (the source weights) |
| sph/wiring/sph_visco_remap.py:55 | sph_visco_remap | A | ops.run on the Sim's device |
| sph/wiring/sph_viscoelastic_history.py:34 | sph_viscoelastic_history | A | ops.run on the Sim's device |
| sph/wiring/sph_viscous_heat.py:27 | sph_viscous_heat | A | ops.run on the Sim's device |
| sph/wiring/sph_volume_sources.py:108 | sph_volume_sources | A | ops.run on the Sim's device; the periodic form passes the Config's box (`box=`), closed after the audit |
| sph/wiring/sph_vorticity.py:24 | sph_vorticity | A | ops.run on the Sim's device |
| sph/wiring/sph_wall_adsorption.py:27 | sph_wall_adsorption | A | ops.run on the Sim's device |
| sph/wiring/sph_wall_heat.py:56 | sph_wall_heat | A | ops.run on the Sim's device |
| sph/wiring/sph_wetting.py:36 | sph_wetting | A | ops.run on the Sim's device |
| sph/wiring/sph_wetting.py:37 | sph_particle_step | C | left, as in `sph_compression_loss`: no kernel role |
| cloth/wiring/cloth_bend_damping.py:15 | cloth_bend_damping | A | ops.run on the Sim's device; the row reads `'device': 'device'` |
| cloth/wiring/cloth_chamber_energy.py:33 | cloth_chamber_energy | A | ops.run on the Sim's device |
| cloth/wiring/cloth_chamber_exchange.py:19 | cloth_chamber_exchange | A | ops.run on the Sim's device |
| cloth/wiring/cloth_cyclic_damage.py:36 | cloth_cyclic_damage (`CyclicHistory`) | C | left: builds the operator's input record (a NamedTuple), no computation; the kernel takes the same record |
| cloth/wiring/cloth_cyclic_damage.py:38 | cloth_cyclic_damage | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_directional_bend.py:18 | cloth_directional_bend | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_dissipation_heat.py:20 | cloth_dissipation_heat | A | ops.run on the Sim's device |
| cloth/wiring/cloth_edge_band.py:16 | cloth_edge_band | A | ops.run on the Sim's device |
| cloth/wiring/cloth_evaporation.py:20 | cloth_evaporation | A | ops.run on the Sim's device |
| cloth/wiring/cloth_forced_convection.py:19 | cloth_forced_convection | A | ops.run on the Sim's device |
| cloth/wiring/cloth_heat_diffusion.py:17 | cloth_heat_diffusion | A | ops.run on the Sim's device |
| cloth/wiring/cloth_hydrostatic.py:16 | cloth_hydrostatic | A | ops.run on the Sim's device; the row reads `'device': 'device'` |
| cloth/wiring/cloth_hygro_seam.py:43 | cloth_hygro_seam | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_hygrostrain.py:30 | cloth_hygrostrain | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_laminate.py:20 | cloth_laminate | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_mass_load.py:20 | cloth_mass_load | A | ops.run on the Sim's device |
| cloth/wiring/cloth_membrane_damping.py:13 | cloth_membrane_damping | A | ops.run on the Sim's device |
| cloth/wiring/cloth_membrane_implicit.py:26 | cloth_node_step | A | ops.run on `Config.device` (integrator variant) |
| cloth/wiring/cloth_membrane_implicit.py:30 | cloth_membrane_implicit | A | ops.run on `Config.device` (integrator variant) |
| cloth/wiring/cloth_mixed_seam_damage.py:25 | cloth_mixed_seam_damage | A | ops.run on `Config.device` (stitch variant) |
| cloth/wiring/cloth_moisture_enthalpy.py:21 | cloth_moisture_enthalpy | A | ops.run on the Sim's device |
| cloth/wiring/cloth_moisture_mass.py:28 | cloth_moisture_mass | A | ops.run on the Sim's device |
| cloth/wiring/cloth_moisture_transport.py:23 | cloth_moisture_transport | A | ops.run on the Sim's device |
| cloth/wiring/cloth_orthotropic.py:17 | cloth_orthotropic | A | ops.run on `Config.device`, `membrane='tension_field'` included (`tension_field=True`, the kernel's tension-field mode; closed after the audit) |
| cloth/wiring/cloth_permeability.py:27 | cloth_permeability | A | ops.run on the Sim's device; the row reads `'device': 'device'` |
| cloth/wiring/cloth_plastic_heat.py:20 | cloth_plastic_heat | A | ops.run on the Sim's device |
| cloth/wiring/cloth_plastic_metric.py:19 | cloth_plastic_metric | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_porous_heat.py:20 | cloth_porous_heat | A | ops.run on the Sim's device |
| cloth/wiring/cloth_pressure.py:15 | cloth_pressure | A | ops.run on the Sim's device; the row reads `'device': 'device'` |
| cloth/wiring/cloth_prestress.py:18 | cloth_prestress | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_radiative_heat.py:17 | cloth_radiative_heat | A | ops.run on the Sim's device |
| cloth/wiring/cloth_seam_friction_heat.py:43 | cloth_seam_friction_heat | A | ops.run on `Config.device` (`friction_heat=True`) |
| cloth/wiring/cloth_seam_heat.py:18 | cloth_seam_heat | A | ops.run on the Sim's device |
| cloth/wiring/cloth_seam_rotation.py:20 | cloth_seam_rotation | A | ops.run on the Sim's device |
| cloth/wiring/cloth_seam_vent.py:24 | cloth_seam_vent | B | port-only, chip: the kernel is built with `ops.build` once per slot topology (kept on the Sim's model by a digest of the topology) and launched with `ops.launch` once per group of rows that share it; cpu keeps the reference per row |
| cloth/wiring/cloth_seam_water.py:26 | cloth_seam_water | A | ops.run on the Sim's device |
| cloth/wiring/cloth_sliding_seam.py:34 | cloth_sliding_seam | A | ops.run on `Config.device` (stitch variant) |
| cloth/wiring/cloth_strain_limit.py:18 | cloth_strain_limit | A | ops.run on the Sim's device |
| cloth/wiring/cloth_thermal_bend.py:23 | cloth_thermal_bend | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_thermal_metric.py:21 | cloth_thermal_metric | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_thermal_relaxation.py:24 | cloth_thermal_relaxation | A | ops.run on `Config.device` (step variant) |
| cloth/wiring/cloth_zip_seam.py:21 | cloth_zip_seam | A | ops.run on the Sim's device |
| fem/solver.py:567 | fem_boundary_mesh | C | left: the boundary faces and degenerate elements of the reference mesh, for the attach-time check of the surface constants; setup at build time |
| fem/wiring/fem_open_interface_heat.py:17 | fem_open_interface_heat (`BoundHeatSide`) | C | left: builds the operator's input record (a NamedTuple); the operator itself already runs through `ops.run` on the Sim's device |
| fem/wiring/fem_linear_implicit.py:13 | fem_linear_implicit | B | port-only, chip: on a device `ops.build('fem_linear_implicit', reference, tets, iterations)`, the ports laid out by the kernel's own `inputs()`, then `ops.launch`; cpu keeps the reference |
| fem/wiring/fem_stress_recovery.py:37 | fem_tet_deformation | C | left: no kernel role (devices: reference) |
| fem/wiring/fem_stress_recovery.py:38 | fem_green_strain | A | ops.run on the Sim's device |
| fem/wiring/fem_stress_recovery.py:39 | fem_stvk_stress | A | ops.run on the Sim's device |
| fem/wiring/fem_stress_recovery.py:41 | fem_first_piola | C | left: no kernel role (devices: reference) |
| fem/wiring/fem_interface_heat.py:24 | fem_interface_heat (`InterfaceSide`) | C | left: input record (a NamedTuple); the operator already runs through `ops.run` |
| fem/wiring/fem_phase_enthalpy.py:15 | fem_phase_enthalpy (`initial`) | C | left: called once at attach (`fem/solver.py`) for the initial enthalpy of the term field; the per-step `run` already uses `ops.run` |
| coupling/wiring/cloth_rigid_coupling.py:69 | cloth_rigid_coupling | C | left: the cpu branch (`launch is None`); on the simulator the link step launches the kernel and never calls the reference (tested) |
| coupling/wiring/sph_pbd_exchange.py:54 | sph_density | A | ops.run on the link's device, every step |
| coupling/wiring/_joined.py:303 | mpm_particle_grid | C | left: no kernel role (devices: reference) |
| coupling/wiring/_joined.py:312 | mpm_grid_to_particle | B | port-only, chip: `mpm_gather` takes the device; on a device the kernel is built per (nnode, nparticle, nneighbor) and launched with `ops.launch`; mpm_fem_coupling, mpm_pbd_exchange and sph_mpm_drag pass their device |
| coupling/wiring/cable_rigid_slider.py:41 | cable_rigid_slider | C | left: the cpu branch; the device branch launches the kernel, which runs in a simulator Sim since the launcher fix (closed after the audit) |
| coupling/wiring/mpm_rigid_coupling.py:77 | mpm_rigid_coupling | C | left: the cpu branch; on the simulator the kernel builds and the reference is never called (tested) |
| coupling/wiring/_carried.py:145 | sph_density | A | `fluid_density(..., device=)`: ops.run on the Sim's device, every step of the sph-cloth, sph-cloth-rigid and sph-cable-rigid steps, at attach for their initial `sph_density`, and through `_joined.fluid_density` for a row with no SPH step yet (sph_cable_exchange, sph_cable_load, sph_cloth_cable_step, sph_cloth_pressure) |
| coupling/wiring/cloth_wet_anchor.py:35 | cloth_wet_anchor | C | left: the cpu branch; the device branch launches the kernel, which runs in a simulator Sim since the launcher fix (closed after the audit) |
| coupling/wiring/fem_rigid_attachment.py:45 | fem_rigid_attachment | C | left: the cpu branch; on the simulator the kernel builds and the reference is never called (tested) |
