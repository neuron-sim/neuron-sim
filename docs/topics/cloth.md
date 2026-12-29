# Cloth

The cloth topic (`ns.cloth`) advances triangle surfaces in float32. This page covers what the cloth step
simulates, how to switch it on, its state, its terms and tools, and where it runs.

## What it simulates

- A Saint Venant-Kirchhoff (StVK) membrane, hinge bending, node drag and air drag (`Cloth`).
- Gravity as a load term (`cloth_mass_load`), which `add_deformable` adds by default (`weight=True`).
- Other membrane, bending and stitch laws: orthotropic, tension field, prestress, plastic, damage, laminate,
  thermal and moisture strains, sliding seams, an implicit membrane step.
- Load terms before the step (pressure, hydrostatic, edge bands, permeability, chambers) and heat and moisture
  terms after it.
- Ties to rigid bodies through the cloth-rigid link (`attach=`).

## How to switch it on

The short way is a scene body:

```python
import neuron_sim as ns
from neuron_sim import deformables as nd

scene = ns.Scene(dt=1e-3)
sheet = scene.add_deformable("cloth", nd.Sheet((0.5, 0.5)), name="sheet",
                             material=nd.Cloth(youngs_modulus=50.0, bending_stiffness=1e-6,
                                               areal_density=0.2, damping=1e-3),
                             pos=(0.0, 0.0, 1.0), resolution=0.05,
                             pin=lambda p: p[:, 1] > 0.249)                # the +y edge
sim = scene.build(nenv=4, device="cpu")
sim.step(500)
x = sheet.get_positions()             # (4, sheet.count, 3)
```

`device="cpu"` is the reference device (`"reference"` is also accepted). The cloth keyword of
`add_deformable` is `weight` (default `True`): with it the scene gravity acts through the `cloth_mass_load`
term, which runs on the Sim's device (on trainium the cloth program takes its force). Pass `weight=False` for a
weightless cloth. All
cloth bodies of a scene form one cloth model and share its stiffness, bending and drag values; `areal_density`
may differ. See [Deformable bodies](../guide/deformables.md).

The full form is `ns.cloth.Options(panel, state, *, terms=(), ..., **material)`: `panel` is the cloth model,
`state` a float32 snapshot with one row per environment, and the keywords of `material` are the step's material
parameters (`lame_lambda`, `lame_mu`, `bending_stiffness`, `damping`, ...; `dt` defaults to the rigid time step).
`nd.Cloth(...).step_keywords()` gives them from a material.

| Field | Default | What it does |
|---|---|---|
| `panel` | (required) | The cloth model, with its node capacity. |
| `state` | (required) | A float32 snapshot of that model with one row per environment. |
| `terms` | `()` | Operators that run before or after every step. |
| `uv` | `None` | Warp and weft coordinates, needed by the variants and terms that measure strain along them. Copied at attach: later edits of the array change nothing. |
| `membrane` | `"svk"` | The membrane force: `"orthotropic"`, `"tension_field"`, `"prestress"`, `"plastic_metric"`, `"cyclic_damage"`, `"laminate"`, `"thermal_metric"`, `"thermal_relaxation"`, `"hygrostrain"`, `"hygro_seam"`. |
| `bending` | `"crease"` | The hinge force: `"directional"` or `"thermal"`. |
| `stitch` | `"damage"` | The stitch force: `"mixed"` or `"sliding"`. |
| `integrator` | `"explicit"` | `"implicit"`: a linearly implicit membrane step. |
| `friction_heat` | `False` | Add the friction work of sliding stitches to the cloth temperature. Needs `stitch="sliding"`, its `parameters=` and `cloth_temperature` and `cloth_heat_capacity` in `fields=`. |
| `parameters` | `{}` | Parameters of the selected variants, by operator name. |
| `fields` | `{}` | Initial values of the optional state fields the selection declares. |

## State

`sim.solver("cloth")` reads and writes the cloth snapshot:

- `read(*fields, env_ids=None)` returns the declared fields by name, for example `position` and `velocity`.
  The handle also has `model` (the cloth model), `material` (the frozen step parameters) and `uv` (the
  read-only copy of `Options(uv=...)` per face corner that the variants and terms read).
- `write(env_ids=None, **fields)` applies prescribed `position` values (trainium only, history kept) and
  replaces the optional state fields the selection declared (on the host).
- `reset(env_ids=None)` restores the selected rows from the material model (trainium only; on cpu and
  the simulator use `sim.reset`).

With attachments the cloth is advanced by the cloth-rigid link and read through `sim.solver("coupling")`.

## Terms, queries and tools

Typical ones:

- `ns.cloth.Options(panel, state, terms=[ns.ops.Use("cloth_mass_load", density=..., acceleration=...,
  traction=...)])`: body force of a lumped areal density, before every step.
- `ns.ops.Use("cloth_membrane_damping", stretch=..., shear=...)`: viscous membrane damping, before every step.
- `ns.ops.Use("cloth_strain_limit", lower=..., upper=..., iterations=...)`: warp and weft stretch bounds,
  after every step.
- `ns.cloth.Options(panel, state, membrane="orthotropic", uv=..., parameters={"cloth_orthotropic": {...}})`:
  an orthotropic membrane.
- `ns.cloth.Options(panel, state, uv=..., fields={"cloth_temperature": ..., "cloth_heat_capacity": ...},
  terms=[ns.ops.Use("cloth_dissipation_heat", warp=..., weft=..., shear=..., reference_temperature=...,
  alpha_warp=..., alpha_weft=...)])`: membrane damping work turned into heat, after every step. The thermal
  terms need the initial `cloth_temperature` (and most of them `cloth_heat_capacity`) in `fields=`; the
  chamber terms need the initial `cloth_gas` there (and `cloth_chamber_energy` also `cloth_gas_energy`).
- `ns.ops.Use("cloth_chamber_exchange", ...)` and `ns.ops.Use("cloth_seam_vent", ...)` can run together: gas
  flows between the chambers before every step and leaks through failed stitches after it. The exchange then
  applies the chamber pressure, and the vent only changes `cloth_gas`, so the shell carries one pressure load
  per step. `cloth_chamber_energy` keeps a gas mass in `cloth_gas`, so it runs with neither of them.
- A step variant given in `terms=` is refused with the `Options` call that selects it, for example
  `Options(friction_heat=True, stitch='sliding', parameters=..., fields=...)` for `cloth_seam_friction_heat`.
- `sim.tool("cloth_restart")` saves the cloth step state; `sim.tool("cloth_restart", saved=...)` restores it.
- `sim.tool("cloth_shard_layout", shards=...)` plans byte copies of the cloth state between resident batches.
  With another body attached that shares field names, each copy names the batch field (`cloth_position`).
- `sim.tool("scene_cloth_chambers", chambers=...)` compiles chamber declarations against the cloth model; the
  result gives the constants of the chamber terms.

Every variant takes its parameters in `parameters={operator: {...}}`, and the variants and terms that measure
strain along warp and weft need `uv=`. The catalogue below lists the `Options` fields each row needs.

The cloth topic has no queries. The full list, with the status of each operator:
[operator catalogue](../operators/cloth.md).

## Devices

- The base step runs on cpu, the simulator and trainium, in float32 only.
- A variant other than the default and a term that writes the cloth state the step owns (`cloth_strain_limit`,
  `cloth_moisture_mass`, ...) run on the host: cpu and the simulator. Attaching them on trainium raises
  `NotImplementedError`.
- The terms that add force to `cloth_applied_force` (the load terms) or write only the optional fields (the
  thermal terms, the chamber terms, ...) run on every device. On trainium the cloth program then takes
  `cloth_applied_force` (it adds it to the step and zeroes it, as the host step does) and device memory carries the
  optional fields; a cloth without such a term keeps the plain program and allocates neither.
- The operators of the terms and variants run on the Sim's device: on cpu their NumPy references, on the
  simulator and trainium their kernels. With a term and no variant, the cloth step on the simulator runs the
  kernels of the trainium cloth program too, on the host's arrays, so the two devices give the same bits; with a
  variant the wired step runs its NumPy step on the host. `cloth_seam_vent`, a kernel
  without an array-level entry, is built once per slot topology and launched port by port.
  `membrane='tension_field'` runs the `cloth_orthotropic` kernel with `tension_field=True`, which relaxes the
  stress as `cloth_tension_field` does before the forces.
- `cloth_restart` runs on every device.
- The cloth-rigid link behind `attach=` runs on all three devices, with or without seams (see Limits).

## Examples

- `examples/cloth/hanging_cloth.py`: a square cloth pinned along one edge swings down under the
  `cloth_mass_load` term, an 11 x 11 vertex sheet on cpu, the simulator and trainium. Run
  `python examples/cloth/hanging_cloth.py`.

## Limits

- Cloth does not collide with anything: not the ground, not rigid bodies, not itself.
- Float32 only: a float64 scene with cloth is refused.
- The step is explicit: a stiff or finely meshed cloth needs a small time step (about
  `edge length / sqrt(youngs_modulus / areal_density)` or less).
- On the simulator and trainium the cloth program runs one environment's cloth in one SBUF partition. A sheet
  of up to 20 x 20 vertices keeps every table in the partition; a larger one leaves its tables (nodes, faces,
  hinges and their sums) in device memory and reads them a block at a time. Flat sheets of up to 64 x 64
  vertices (4,096 vertices, 7,938 triangles) are checked, on the simulator against cpu and on trainium code in
  the NKI simulator; 128 x 128 builds. The instructions per step grow with the sheet: about 0.13 million for
  64 x 64 and 1.6 million for 128 x 128. A cloth with a step variant runs the host step on the simulator and has no such limit there.
- The cloth restore kernel is one kernel for sheets of up to 21 x 21 vertices; a larger sheet runs as a
  sequence of leaf kernels, checked to 64 x 64.
- The cloth-rigid link on trainium takes sheets of up to 64 x 64 vertices, with or without seams, so a sheet from
  `add_deformable` with `attach=` runs on every device. On a chip (2026-12-29) sheets of 12 x 12, 32 x 32 and
  64 x 64 vertices with a seam and of 5 x 5, 21 x 21 and 63 x 63 without one stepped as on cpu.
- `attach=` puts every cloth body of the scene on the cloth-rigid link, which has no weight term: every cloth
  body then needs `weight=False` or zero gravity.
- Positions of a body can be set on trainium only, for a cloth advanced alone; velocities cannot be set.
- The node capacity equals the vertex count, so a cloth made by `add_deformable` cannot tear.
