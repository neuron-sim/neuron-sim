"""SPH options and solver handle: the Cartesian SPH advance.

``Options(config, state)`` declares the advance over an SPH snapshot whose sizes come from
``config``; ``state(config, nenv)`` builds that snapshot. ``sim.solver('sph')`` reads the snapshot
fields by name, writes state and inputs for the whole batch and resets environments.

``Options(SortedConfig(...), sorted_state(config, nenv))`` declares the cell-sorted advance instead
(``step_sph_sorted``): one scene too large for the all-pairs step, with a padded neighbour list per
particle and the boundary samples as boundary particles. ``scene.build`` picks it by size. It runs the
default Cartesian step only: no terms, step variants, term state, queries or tools; its handle
(:class:`SortedSolver`) reads and writes the particles and samples in slot order.

``Options(terms=...)`` switches on the operators of ``OPERATORS`` marked ``before``, ``after`` or
``reset``; ``sim.query(name, ...)`` and ``sim.tool(name, ...)`` run the rows marked ``query`` and
``tool``. Their host glue is in ``neuron_sim.sph.wiring``. A row names an SPH field as
``state.sph_<field>``, the name the step extension declares; ``Solver.read`` accepts both forms.

Terms (``Options(terms=...)``), each after the step, on the state the step left:

sph_scalar_transport     diffusion of every species channel; needs ``concentration``.
sph_solutal_buoyancy     diffusion of one channel, then a solutal Boussinesq velocity update; needs
                         ``concentration``.
sph_solutal_capillary    thermal and solutal capillary stress at a two-phase interface (binary
                         ``material_id``) with interface transfer of one channel; needs ``concentration``.
sph_diffusive_interface  diffusion of one channel, then a diffuse-interface capillary impulse; needs
                         ``concentration``.
sph_double_diffusion     heat and solute diffusion with thermal and solutal buoyancy and the cumulative
                         heat and exchange ledgers; needs ``concentration``.
sph_species_heat         diffusion of every species channel with the heat it carries, then conduction;
                         needs ``concentration``.
sph_phase_transfer       partition-driven transfer of one dissolved component between materials;
                         needs ``component_mass``.
sph_wall_adsorption      adsorption of one channel onto finite wall reservoirs; needs ``concentration``
                         and ``wall_inventory``.
sph_enthalpy_phase       enthalpy conduction with melting and solidification and phase-dependent drag;
                         needs ``enthalpy``.
sph_tensor_conduction    anisotropic heat conduction; needs ``conductivity_tensor``.
sph_wall_heat            heat exchange with the walls through thermal ghosts (fixed, finite or adiabatic
                         walls); needs ``wall_temperature`` and wall samples.
sph_moving_wall_heat     heat exchange with the walls in relaxed sweeps, the alternative to
                         ``sph_wall_heat``; needs ``wall_temperature`` and wall samples.
sph_volume_sources       point sources and sinks of mass, momentum and heat; needs ``sources``.
sph_open_boundary        outlet removal and inlet births; needs ``inlets``.
sph_open_enthalpy        ``sph_open_boundary`` with the enthalpy and species carried in and out; needs
                         ``inlets`` and ``concentration``.
sph_periodic_transport   heat conduction and diffusion of every species channel across the periodic box;
                         needs ``advance='periodic'`` and ``concentration``.
sph_heat_transport       explicit heat conduction between particles (``conductivity``, ``heat_capacity``,
                         ``fixed``, ``boundary_heat_rate``).
sph_implicit_heat        iterated (implicit) heat conduction, the stable alternative to
                         ``sph_heat_transport`` (same constants plus ``iterations``).
sph_surface_exchange     convective and radiative heat exchange of the free surface with the ambient.
sph_surface_evaporation  evaporative cooling and mass loss at the free surface; a particle that
                         evaporates completely becomes invalid.
sph_particle_shift       particle shifting toward even spacing with Taylor-corrected velocities.

Terms before the step, on the state the step starts from (a velocity kick over ``dt``; the step then
moves the particles with it):

sph_viscoelastic_history polymer conformation update and its stress force as a velocity kick; needs
                         ``conformation``.
sph_adaptive_support     per-particle smoothing lengths from the local density; acts only with
                         ``support='particle'``.
sph_compression_loss     artificial viscosity on approaching pairs (``sound_speed``) and the heat it
                         dissipates into ``temperature`` (``heat_capacity``).
sph_multiphase           interface pressure between two phases (binary ``material_id``).
sph_surface_tension      continuum surface tension from the color-gradient curvature.
sph_thermal_buoyancy     Boussinesq buoyancy from ``temperature``.
sph_thermocapillary      Marangoni traction from temperature gradients along a two-phase interface.
sph_vorticity            vorticity confinement.
sph_wetting              contact-angle force at the fluid-wall contact line; needs wall samples.
sph_viscous_heat         viscous work of the step's fluid pairs as heat; list it after the terms that
                         kick the velocity. It excludes the variants that change the viscous pair
                         forces (``TERM_EXCLUDES``): ``viscosity_model`` ``'implicit'`` or
                         ``'variable'``, ``density`` ``'shepard'`` or ``'diffusive'``,
                         ``support='particle'`` and ``advance='batch'``.

Terms run in the order of ``Options.terms``.

Queries (``sim.query(name, ...)``), on the current state; nothing is written:

sph_field_probes         density, velocity and temperature at ``probe_pos`` within ``radius``.
sph_multiscale_probe     one particle field (``field``) and its gradient at ``probe_pos``.
sph_component_tracking   connected fluid components; pass the returned ``history`` back to keep their
                         identities.
sph_section_flux         mass, momentum, enthalpy and species through a planar section since ``start``.
sph_periodic_section     net crossings, mass and momentum through periodic lattice sections since
                         ``history``.
sph_step_budget          stable time step and substep count per environment; ``max_substeps`` (optional)
                         sets the budget that ``over_budget`` flags.

Tools (``sim.tool(name, ...)``), host work on the simulation:

scene_sph_wall_samples   wall sample tables of a scene for the rigid bodies (returned, not written).
sph_scene_layout         packs decoded scene points into fluid particles and wall samples and writes them.
sph_cloud_remap          the current cloud remapped onto ``target_pos`` (returned).
sph_periodic_remap       the same inside a periodic box (returned).
sph_visco_remap          the cloud and its polymer conformation history remapped (returned).
sph_split_merge          splits and merges particles on request and writes the new state.
sph_thermal_resample     ``sph_split_merge`` with heat capacity and species carried to the products.
sph_topology_transfer    generation-checked ``sph_split_merge`` with a pressure evaluation at the new
                         layout.
sph_flux_control         PI request of inlet mass from the flux through inlet disks since ``start``.
sph_restart              saves the persistent SPH state and the declared term state, or restores both
                         from ``snapshot``.
sph_shard_layout         per-shard transfers of the batch for environment ``groups`` (SPH step fields
                         only: not with declared term state or on ``device='trainium'``).

``sph_open_boundary`` and ``sph_open_enthalpy`` exclude each other, as do ``sph_wall_heat`` and
``sph_moving_wall_heat``. New particles of ``sph_open_boundary`` have no value for
``concentration``, ``component_mass``, ``enthalpy`` or ``conductivity_tensor``, and those of
``sph_open_enthalpy`` none for the last three; ``attach`` refuses them together
(``BIRTH_EXCLUDES``).

Per-particle term state follows the particles: ``sph_split_merge``, ``sph_topology_transfer``
and ``sph_thermal_resample`` split amounts (``enthalpy``, ``component_mass``, the ledgers
``cumulative_heat`` and ``cumulative_exchange``) in the mass ratio and add them up in a merge, copy
values per unit mass (``concentration``, ``conformation``, the conductivity tensor) to the children
and mass-average them in a merge; ``history_material`` is copied, and a merge labels its mixed
conformation with the merge's material; ``sph_scene_layout`` takes them for the new points
(``terms``); inlet births start with zero ledgers and the identity conformation, and take the step
fields their samples leave out (``temperature``, ``smoothing_length``, ``material_id``,
``material_params``) from the first valid particle of ``Options.state``. A slot vacated by
these tools, by an outlet, by ``sph_surface_evaporation`` (a particle that evaporates completely)
or by ``sph_volume_sources`` (a particle drained to zero mass) holds zero (``history_material`` -1).
Terms that change a particle's mass carry its term state along in the same call: a sink of
``sph_volume_sources`` shrinks the amounts with the mass that stays; its injected fluid dilutes
``concentration`` (it carries no species) and adds its heat to ``enthalpy`` (``source_latent_heat``
for liquid fed into a melt); ``sph_surface_evaporation`` takes the latent heat of the vapour and
the vapour's share out of ``enthalpy``.

Term state: ``Options(concentration=...)``, ``component_mass``, ``wall_inventory``, ``enthalpy``,
``conductivity_tensor``, ``wall_temperature``, ``conformation``, ``sources``, ``inlets`` declare the extra
fields these terms read and write (``TERM_STATE``). The step itself never reads them; they are
carried from step to step, read and written with ``sim.solver('sph')``, restored by its
``reset`` and saved and restored by ``sim.tool('sph_restart')``, on every device.
``Options(frame=...)`` declares the moving frame (``frame_pos``, ``frame_quat``,
``frame_vel``, ``frame_acc``, ``frame_omega``, ``frame_alpha``) that the rotating variants read and
advance.

Step variants (``Options`` fields, ``VARIANTS``), each replacing part of the advance; the advance then
runs on the host, on ``device='cpu'`` and ``'simulator'``, and ``attach`` raises ``NotImplementedError`` on
``'trainium'``:

viscosity_model='implicit'  sph_implicit_viscosity: backward-Euler viscosity solved after the explicit
                            kick, instead of the explicit viscous force.
viscosity_model='variable'  sph_variable_viscosity: shear-rate-dependent viscosity instead of the
                            constant one.
pressure='dual'             sph_dual_pressure: divergence and density projections after the kick,
                            instead of the EOS pressure force.
pressure='hydrostatic'      sph_hydrostatic_balance: analytic hydrostatic pressure with gravity plus the
                            pair force of the residual pressure, instead of the EOS pressure force.
advection='transport'       sph_transport_velocity: particles move with the XSPH transport velocity.
wall='ghost'                sph_ghost_wall: ghost-sample walls, slip or no-slip, instead of
                            sph_boundary.
support='particle'          sph_dual_support: density, pressure and pressure force from each particle's
                            own smoothing length instead of the shared support.
pressure='rotating'         sph_rotating_equilibrium: hydrostatic pressure of gravity and the centrifugal
                            potential in the rotating ``frame``, plus Coriolis, instead of the EOS
                            pressure force.
density='shepard'           sph_density_reinit: Shepard-normalised density before the pressure.
density='diffusive'         sph_density_diffusion: diffused density before the pressure.
advance='rotating'          sph_rotating_domain: the whole advance in the moving, rotating ``frame``.
advance='periodic'          sph_periodic_step, or sph_periodic_multires with ``support='particle'``: the
                            whole advance in the periodic box of the Config. The terms, queries and
                            tools that pair particles or follow them on straight segments without
                            minimum images (``PERIODIC_EXCLUDED``, every query or tool that reads
                            ``wiring._frame``, the query ``sph_section_flux`` and the tools
                            ``sph_cloud_remap``, ``sph_visco_remap``, ``sph_topology_transfer`` and
                            ``sph_flux_control``) are refused; ``sph_adaptive_support``,
                            ``sph_volume_sources`` and the merges of ``sph_split_merge`` take minimum
                            images in the box; ``sph_periodic_transport`` carries heat and species
                            across the box, ``sph_periodic_section`` counts transfers through it and
                            ``sph_periodic_remap`` remaps inside it.
advance='batch'             sph_batch_state: internal forces from the pairs of the skin cache (never
                            truncated by the pair capacity) instead of the cell pairs.
"""

from dataclasses import dataclass
from functools import partial
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.runtime import attach, step_extension
from neuron_sim.runtime.attach import Attachment, Stage
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.runtime.plan import Implementation
from neuron_sim.sph.core import sph_step_state as step
from neuron_sim.sph.core import step_sph_sorted
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.sph.core.step_sph import reference as step_reference
from neuron_sim.sph.wiring import (scene_sph_wall_samples, sph_adaptive_support, sph_cloud_remap,
                                   sph_component_tracking, sph_compression_loss, sph_diffusive_interface,
                                   sph_double_diffusion, sph_enthalpy_phase, sph_field_probes, sph_flux_control,
                                   sph_heat_transport, sph_implicit_heat, sph_moving_wall_heat, sph_multiphase,
                                   sph_multiscale_probe, sph_open_boundary, sph_open_enthalpy, sph_particle_shift,
                                   sph_periodic_remap, sph_periodic_section, sph_periodic_transport, sph_phase_transfer,
                                   sph_restart, sph_scalar_transport, sph_scene_layout, sph_section_flux,
                                   sph_shard_layout, sph_solutal_buoyancy, sph_solutal_capillary, sph_species_heat,
                                   sph_split_merge, sph_step_budget, sph_surface_evaporation, sph_surface_exchange,
                                   sph_surface_tension, sph_tensor_conduction, sph_thermal_buoyancy,
                                   sph_thermal_resample, sph_thermocapillary, sph_topology_transfer, sph_visco_remap,
                                   sph_viscoelastic_history, sph_viscous_heat, sph_volume_sources, sph_vorticity,
                                   sph_wall_adsorption, sph_wall_heat, sph_wetting)
from neuron_sim.types import Binding

__all__ = ['BIRTH_EXCLUDES', 'EXCLUSIVE', 'OPERATORS', 'PERIODIC_EXCLUDED', 'TERM_STATE', 'VARIANTS', 'Config',
           'Options', 'Solver', 'SortedConfig', 'SortedSolver', 'sorted_state', 'state']

Config = step_sph.Config
SortedConfig = step_sph_sorted.Config
sorted_state = step_sph_sorted.state

OPERATORS = {
    'sph_boundary': Stage('step'),
    'sph_cell_neighbors': Stage('step'),
    'sph_fluid_step': Stage('step'),
    'sph_force_accumulate': Stage('step'),
    'sph_neighbor_cache': Stage('step'),
    'sph_pair_force_gather': Stage('step'),
    'sph_pair_pressure_force': Stage('step'),
    'sph_particle_step': Stage('step'),
    'sph_pressure': Stage('step'),
    'sph_resident': Stage('step'),
    'sph_step_entry': Stage('step'),
    'sph_step_state': Stage('step'),
    'sph_viscosity': Stage('step'),
    'step_sph': Stage('step'),
    'step_sph_sorted': Stage('step'),
    'scene_sph_wall_samples': Stage(
        'tool', reads={'sim': 'sim', 'nbody': 'model.nbody'},
        constants=('nmaterial', 'body_id', 'boundary_id', 'boundary_local', 'boundary_normal', 'boundary_area',
                   'material_id', 'boundary_valid'), entry=scene_sph_wall_samples.entry),
    'sph_adaptive_support': Stage(
        'before', reads={'sim': 'sim', 'pos': 'state.sph_pos', 'mass': 'state.sph_mass',
                         'valid': 'state.sph_valid', 'smoothing_length': 'state.sph_smoothing_length'},
        constants=('h_min', 'h_max', 'eta', 'iterations'), entry=sph_adaptive_support.entry,
        writes={'smoothing_length': 'state.sph_smoothing_length'}),
    'sph_batch_state': Stage('step', option='advance', value='batch'),
    'sph_cloud_remap': Stage(
        'tool', reads={'sim': 'sim'}, constants=('target_pos', 'target_valid', 'heat_capacity'),
        entry=sph_cloud_remap.entry),
    'sph_component_tracking': Stage('query', reads={'sim': 'sim'}, entry=sph_component_tracking.entry),
    'sph_compression_loss': Stage(
        'before', reads={'sim': 'sim', 'dt': 'state.sph_dt'}, constants=('sound_speed', 'heat_capacity'),
        entry=sph_compression_loss.entry, writes={'vel': 'state.sph_vel', 'temperature': 'state.sph_temperature'}),
    'sph_density': Stage(
        'standalone', reason='all-pairs density; the SPH advance uses only its accumulation helpers in its kernels'),
    'sph_density_diffusion': Stage('step', option='density', value='diffusive'),
    'sph_density_projection': Stage(
        'standalone', reason="runs inside the advance with Options(pressure='dual') (sph_dual_pressure); "
                             "call it alone through ns.ops"),
    'sph_density_reinit': Stage('step', option='density', value='shepard'),
    'sph_diffusive_interface': Stage(
        'after', reads={'sim': 'sim', 'vel': 'state.sph_vel', 'temperature': 'state.sph_temperature',
                        'concentration': 'state.sph_concentration', 'dt': 'state.sph_dt'},
        constants=('channel', 'diffusivity', 'tension', 'temperature_slope', 'concentration_slope'),
        entry=sph_diffusive_interface.entry,
        writes={'concentration': 'state.sph_concentration', 'vel': 'state.sph_vel'}),
    'sph_divergence': Stage(
        'standalone', reason="runs inside the advance with Options(pressure='dual') (sph_dual_pressure); "
                             "call it alone through ns.ops"),
    'sph_double_diffusion': Stage(
        'after', reads={'sim': 'sim', 'vel': 'state.sph_vel', 'temperature': 'state.sph_temperature',
                        'concentration': 'state.sph_concentration', 'cumulative_heat': 'state.sph_cumulative_heat',
                        'cumulative_exchange': 'state.sph_cumulative_exchange', 'dt': 'state.sph_dt'},
        constants=('channel', 'heat_capacity', 'conductivity', 'diffusivity', 'reference_temperature',
                   'reference_concentration', 'thermal_expansion', 'solutal_contraction', 'gravity'),
        entry=sph_double_diffusion.entry,
        writes={'temperature': 'state.sph_temperature', 'concentration': 'state.sph_concentration',
                'vel': 'state.sph_vel', 'cumulative_heat': 'state.sph_cumulative_heat',
                'cumulative_exchange': 'state.sph_cumulative_exchange'}),
    'sph_dual_pressure': Stage('step', option='pressure', value='dual'),
    'sph_dual_support': Stage('step', option='support', value='particle'),
    'sph_enthalpy_phase': Stage(
        'after', reads={'sim': 'sim', 'enthalpy': 'state.sph_enthalpy', 'dt': 'state.sph_dt'},
        constants=('specific_heat', 'solidus', 'liquidus', 'latent_heat', 'conductivity', 'solid_viscosity',
                   'liquid_viscosity'),
        entry=sph_enthalpy_phase.entry, writes={'enthalpy': 'state.sph_enthalpy', 'vel': 'state.sph_vel'}),
    'sph_field_probes': Stage('query', reads={'sim': 'sim'}, entry=sph_field_probes.entry),
    'sph_flux_control': Stage(
        'tool', reads={'sim': 'sim'},
        constants=('start', 'center', 'normal', 'radius', 'target', 'frame', 'applied_mass', 'lower', 'upper', 'kp',
                   'ki'), entry=sph_flux_control.entry),
    'sph_ghost_wall': Stage('step', option='wall', value='ghost'),
    'sph_gradient_correction': Stage('standalone', reason='callable through ns.ops; not run by the SPH advance'),
    'sph_heat_transport': Stage(
        'after', reads={'sim': 'sim', 'dt': 'state.sph_dt'},
        constants=('conductivity', 'heat_capacity', 'fixed', 'boundary_heat_rate'), entry=sph_heat_transport.entry,
        writes={'temperature': 'state.sph_temperature'}),
    'sph_hydrostatic_balance': Stage('step', option='pressure', value='hydrostatic'),
    'sph_implicit_heat': Stage(
        'after', reads={'sim': 'sim', 'dt': 'state.sph_dt'},
        constants=('conductivity', 'heat_capacity', 'fixed', 'boundary_heat_rate', 'iterations'),
        entry=sph_implicit_heat.entry, writes={'temperature': 'state.sph_temperature'}),
    'sph_implicit_viscosity': Stage('step', option='viscosity_model', value='implicit'),
    'sph_moving_wall_heat': Stage(
        'after',
        reads={'sim': 'sim', 'boundary_pos': 'state.sph_boundary_pos', 'boundary_mass': 'state.sph_boundary_mass',
               'boundary_valid': 'state.sph_boundary_valid', 'wall_id': 'state.sph_wall_id',
               'wall_temperature': 'state.sph_wall_temperature', 'dt': 'state.sph_dt'},
        constants=('heat_capacity', 'rest_density', 'wall_capacity', 'wall_conductivity', 'wall_fixed', 'iterations'),
        entry=sph_moving_wall_heat.entry,
        writes={'temperature': 'state.sph_temperature', 'wall_temperature': 'state.sph_wall_temperature'}),
    'sph_multiphase': Stage(
        'before', reads={'sim': 'sim', 'dt': 'state.sph_dt'}, constants=('pair_coefficient',),
        entry=sph_multiphase.entry, writes={'vel': 'state.sph_vel'}),
    'sph_multiscale_probe': Stage('query', reads={'sim': 'sim'}, entry=sph_multiscale_probe.entry),
    'sph_open_boundary': Stage(
        'after', reads={'sim': 'sim', 'budget': 'state.sph_inlet_budget', 'cursor': 'state.sph_inlet_cursor',
                        'dt': 'state.sph_dt'},
        entry=sph_open_boundary.entry,
        writes={'budget': 'state.sph_inlet_budget', 'cursor': 'state.sph_inlet_cursor'}),
    'sph_open_enthalpy': Stage(
        'after', reads={'sim': 'sim', 'budget': 'state.sph_inlet_budget', 'cursor': 'state.sph_inlet_cursor',
                        'concentration': 'state.sph_concentration',
                        'cumulative_exchange': 'state.sph_cumulative_exchange',
                        'cumulative_heat': 'state.sph_cumulative_heat', 'dt': 'state.sph_dt'},
        constants=('heat_capacity',), entry=sph_open_enthalpy.entry,
        writes={'budget': 'state.sph_inlet_budget', 'cursor': 'state.sph_inlet_cursor',
                'concentration': 'state.sph_concentration', 'cumulative_exchange': 'state.sph_cumulative_exchange',
                'cumulative_heat': 'state.sph_cumulative_heat'}),
    'sph_particle_shift': Stage(
        'after', reads={'sim': 'sim'}, constants=('strength', 'max_shift', 'surface_threshold'),
        entry=sph_particle_shift.entry, writes={'pos': 'state.sph_pos', 'vel': 'state.sph_vel'}),
    'sph_periodic_multires': Stage(
        'step', option='advance', value='periodic',
        reason="with Options(support='particle'); without it the periodic advance is sph_periodic_step"),
    'sph_periodic_remap': Stage(
        'tool', reads={'sim': 'sim'}, constants=('target_pos', 'target_valid', 'box_size', 'periodic'),
        entry=sph_periodic_remap.entry),
    'sph_periodic_section': Stage('query', reads={'sim': 'sim'}, entry=sph_periodic_section.entry),
    'sph_periodic_step': Stage(
        'step', option='advance', value='periodic',
        reason="without Options(support='particle'); with it the periodic advance is sph_periodic_multires"),
    'sph_periodic_transport': Stage(
        'after', reads={'sim': 'sim', 'temperature': 'state.sph_temperature',
                        'concentration': 'state.sph_concentration',
                        'cumulative_exchange': 'state.sph_cumulative_exchange', 'dt': 'state.sph_dt'},
        constants=('conductivity', 'heat_capacity', 'diffusivity'), entry=sph_periodic_transport.entry,
        writes={'temperature': 'state.sph_temperature', 'concentration': 'state.sph_concentration',
                'cumulative_exchange': 'state.sph_cumulative_exchange'}),
    'sph_phase_transfer': Stage(
        'after', reads={'sim': 'sim', 'component_mass': 'state.sph_component_mass', 'dt': 'state.sph_dt'},
        constants=('component', 'saturation', 'partition', 'rate'), entry=sph_phase_transfer.entry,
        writes={'component_mass': 'state.sph_component_mass'}),
    'sph_pressure_step': Stage(
        'standalone', reason='the SPH advance uses only its masking helpers inside the fluid kernel'),
    'sph_restart': Stage('tool', reads={'sim': 'sim'}, entry=sph_restart.entry),
    'sph_rotating_domain': Stage('step', option='advance', value='rotating'),
    'sph_rotating_equilibrium': Stage('step', option='pressure', value='rotating'),
    'sph_scalar_transport': Stage(
        'after', reads={'sim': 'sim', 'concentration': 'state.sph_concentration',
                        'cumulative_exchange': 'state.sph_cumulative_exchange', 'dt': 'state.sph_dt'},
        constants=('diffusivity', 'fixed'), entry=sph_scalar_transport.entry,
        writes={'concentration': 'state.sph_concentration', 'cumulative_exchange': 'state.sph_cumulative_exchange'}),
    'sph_scene_layout': Stage(
        'tool', reads={'sim': 'sim'},
        constants=('points', 'particle_id', 'material_id', 'wall_id', 'mass', 'smoothing_length'),
        entry=sph_scene_layout.entry),
    'sph_section_flux': Stage('query', reads={'sim': 'sim'}, entry=sph_section_flux.entry),
    'sph_shard_layout': Stage('tool', reads={'sim': 'sim'}, constants=('groups',), entry=sph_shard_layout.entry),
    'sph_solutal_buoyancy': Stage(
        'after', reads={'sim': 'sim', 'vel': 'state.sph_vel', 'concentration': 'state.sph_concentration',
                        'dt': 'state.sph_dt'},
        constants=('channel', 'diffusivity', 'reference_concentration', 'solutal_coefficient', 'gravity'),
        entry=sph_solutal_buoyancy.entry,
        writes={'concentration': 'state.sph_concentration', 'vel': 'state.sph_vel'}),
    'sph_solutal_capillary': Stage(
        'after', reads={'sim': 'sim', 'vel': 'state.sph_vel', 'temperature': 'state.sph_temperature',
                        'concentration': 'state.sph_concentration', 'dt': 'state.sph_dt'},
        constants=('channel', 'diffusivity', 'tension', 'temperature_slope', 'concentration_slope'),
        entry=sph_solutal_capillary.entry,
        writes={'vel': 'state.sph_vel', 'concentration': 'state.sph_concentration'}),
    'sph_species_heat': Stage(
        'after', reads={'sim': 'sim', 'concentration': 'state.sph_concentration',
                        'temperature': 'state.sph_temperature', 'dt': 'state.sph_dt'},
        constants=('specific_heat', 'conductivity', 'diffusivity', 'fixed'), entry=sph_species_heat.entry,
        writes={'concentration': 'state.sph_concentration', 'temperature': 'state.sph_temperature'}),
    'sph_split_merge': Stage(
        'tool', reads={'sim': 'sim'}, constants=('request', 'request_valid'), entry=sph_split_merge.entry),
    'sph_step_budget': Stage('query', reads={'sim': 'sim', 'dt': 'state.sph_dt'}, entry=sph_step_budget.entry),
    'sph_surface_evaporation': Stage(
        'after', reads={'sim': 'sim', 'dt': 'state.sph_dt'},
        constants=('specific_heat', 'latent_heat', 'ambient_temperature', 'relative_humidity',
                   'evaporation_coefficient'), entry=sph_surface_evaporation.entry,
        writes={'mass': 'state.sph_mass', 'temperature': 'state.sph_temperature', 'valid': 'state.sph_valid'}),
    'sph_surface_exchange': Stage(
        'after', reads={'sim': 'sim', 'dt': 'state.sph_dt'},
        constants=('ambient_temperature', 'convection_coefficient', 'emissivity', 'heat_capacity'),
        entry=sph_surface_exchange.entry, writes={'temperature': 'state.sph_temperature'}),
    'sph_surface_tension': Stage(
        'before', reads={'sim': 'sim', 'dt': 'state.sph_dt'}, constants=('surface_tension',),
        entry=sph_surface_tension.entry, writes={'vel': 'state.sph_vel'}),
    'sph_tensor_conduction': Stage(
        'after', reads={'sim': 'sim', 'principal': 'state.sph_principal', 'rotation': 'state.sph_rotation',
                        'dt': 'state.sph_dt'},
        constants=('heat_capacity',), entry=sph_tensor_conduction.entry,
        writes={'temperature': 'state.sph_temperature'}),
    'sph_thermal_buoyancy': Stage(
        'before',
        reads={'pos': 'state.sph_pos', 'vel': 'state.sph_vel', 'mass': 'state.sph_mass', 'valid': 'state.sph_valid',
               'temperature': 'state.sph_temperature', 'material_params': 'state.sph_material_params',
               'dt': 'state.sph_dt', 'device': 'device'},
        constants=('reference_temperature', 'thermal_expansion', 'gravity'), entry=sph_thermal_buoyancy.entry,
        writes={'vel': 'state.sph_vel'}),
    'sph_thermal_resample': Stage(
        'tool', reads={'sim': 'sim'}, constants=('request', 'request_valid', 'heat_capacity'),
        entry=sph_thermal_resample.entry),
    'sph_thermocapillary': Stage(
        'before', reads={'sim': 'sim', 'dt': 'state.sph_dt'}, constants=('tension_slope',),
        entry=sph_thermocapillary.entry, writes={'vel': 'state.sph_vel'}),
    'sph_topology_transfer': Stage(
        'tool', reads={'sim': 'sim'}, constants=('request', 'request_valid', 'request_generation'),
        entry=sph_topology_transfer.entry),
    'sph_transport_velocity': Stage('step', option='advection', value='transport'),
    'sph_variable_viscosity': Stage('step', option='viscosity_model', value='variable'),
    'sph_visco_remap': Stage(
        'tool', reads={'sim': 'sim', 'dt': 'state.sph_dt'},
        constants=('target_pos', 'target_valid', 'material', 'modulus', 'relaxation_time'),
        entry=sph_visco_remap.entry),
    'sph_viscoelastic_history': Stage(
        'before', reads={'sim': 'sim', 'conformation': 'state.sph_conformation',
                         'history_material': 'state.sph_history_material', 'dt': 'state.sph_dt'},
        constants=('modulus', 'relaxation_time'), entry=sph_viscoelastic_history.entry,
        writes={'conformation': 'state.sph_conformation', 'history_material': 'state.sph_history_material',
                'vel': 'state.sph_vel'}),
    'sph_viscous_heat': Stage(
        'before', reads={'sim': 'sim', 'dt': 'state.sph_dt'}, constants=('heat_capacity',),
        entry=sph_viscous_heat.entry, writes={'temperature': 'state.sph_temperature'}),
    'sph_volume_sources': Stage(
        'after', reads={'sim': 'sim', 'source_pos': 'state.sph_source_pos', 'mass_rate': 'state.sph_source_mass_rate',
                        'source_vel': 'state.sph_source_vel', 'source_temperature': 'state.sph_source_temperature',
                        'source_specific_heat': 'state.sph_source_specific_heat',
                        'source_valid': 'state.sph_source_valid',
                        'applied_mass': 'state.sph_source_applied_mass', 'dt': 'state.sph_dt'},
        constants=('heat_capacity', 'min_mass', 'source_latent_heat'), entry=sph_volume_sources.entry,
        writes={'mass': 'state.sph_mass', 'vel': 'state.sph_vel', 'temperature': 'state.sph_temperature',
                'valid': 'state.sph_valid', 'cumulative_applied_mass': 'state.sph_source_applied_mass'}),
    'sph_vorticity': Stage(
        'before', reads={'sim': 'sim', 'dt': 'state.sph_dt'}, constants=('epsilon', 'fixed'), entry=sph_vorticity.entry,
        writes={'vel': 'state.sph_vel'}),
    'sph_wall_adsorption': Stage(
        'after', reads={'sim': 'sim', 'concentration': 'state.sph_concentration',
                        'boundary_pos': 'state.sph_boundary_pos', 'boundary_valid': 'state.sph_boundary_valid',
                        'wall_id': 'state.sph_wall_id', 'wall_inventory': 'state.sph_wall_inventory',
                        'dt': 'state.sph_dt'},
        constants=('channel', 'capacity', 'adsorption_rate', 'desorption_rate'), entry=sph_wall_adsorption.entry,
        writes={'concentration': 'state.sph_concentration', 'wall_inventory': 'state.sph_wall_inventory'}),
    'sph_wall_heat': Stage(
        'after',
        reads={'sim': 'sim', 'boundary_pos': 'state.sph_boundary_pos', 'boundary_mass': 'state.sph_boundary_mass',
               'boundary_valid': 'state.sph_boundary_valid', 'wall_id': 'state.sph_wall_id',
               'boundary_pair': 'state.sph_boundary_pair', 'boundary_pair_valid': 'state.sph_boundary_pair_valid',
               'wall_temperature': 'state.sph_wall_temperature', 'external_heat': 'state.sph_wall_external_heat',
               'dt': 'state.sph_dt'},
        constants=('heat_capacity', 'rest_density', 'wall_capacity', 'wall_conductivity', 'wall_mode'),
        entry=sph_wall_heat.entry,
        writes={'temperature': 'state.sph_temperature', 'wall_temperature': 'state.sph_wall_temperature',
                'external_heat': 'state.sph_wall_external_heat'}),
    'sph_wetting': Stage(
        'before',
        reads={'sim': 'sim', 'dt': 'state.sph_dt', 'boundary_pos': 'state.sph_boundary_pos',
               'boundary_mass': 'state.sph_boundary_mass', 'boundary_valid': 'state.sph_boundary_valid',
               'wall_id': 'state.sph_wall_id', 'boundary_pair': 'state.sph_boundary_pair',
               'boundary_pair_valid': 'state.sph_boundary_pair_valid'},
        constants=('surface_tension', 'contact_angle', 'rest_density'), entry=sph_wetting.entry,
        writes={'vel': 'state.sph_vel'}),
}


def state(config, nenv=1, dtype=np.float32):
    """Initial SPH snapshot for ``config``: unit mass, support, smoothing length and time step, every particle valid.

    Use it as ``Options(state=...)`` after setting positions and the other fields.

    Parameters
    ----------
    config : Config
        Sizes of the particle batch.
    nenv : int, optional
        Number of environments (default 1); must match the simulation's.
    dtype : dtype, optional
        Floating dtype of the real fields (default float32); must match the simulation's.

    Returns
    -------
    Snapshot
        Every SPH state field, environment axis first. Index fields (pair slots, wall ids, cell ordering,
        cache ids) start at -1 (unused); the other fields start at zero, with fresh particle ids and the
        first material parameter 1.
    """
    values = {}
    for spec in step_sph._SPECS:
        kind = {'real': dtype, 'bool': bool, 'int': np.int32 if spec.name in step._LOCAL else np.int64}[spec.kind]
        values[spec.name] = np.full((nenv, *field_shapes(spec, config)[0]), spec.zero, kind)
    data = step_sph._Snapshot(nenv, dtype, **values)
    data.support[:] = data.dt[:] = 1
    data.valid[:] = True
    data.mass[:] = data.smoothing_length[:] = 1
    data.particle_id[:] = 2**34 + np.arange(config.nparticle)[::-1]
    data.next_id[:] = 2**34 + config.nparticle
    data.generation[:] = data.material_id[:] = 0
    data.material_params[..., 0] = 1
    step.check_layout(config, step_sph._SPECS, data)
    return data


# Term state: operator -> the Options fields that declare the extra state its row reads.
TERM_STATE = {
    'sph_diffusive_interface': ('concentration',),
    'sph_double_diffusion': ('concentration',),
    'sph_enthalpy_phase': ('enthalpy',),
    'sph_moving_wall_heat': ('wall_temperature',),
    'sph_open_boundary': ('inlets',),
    'sph_open_enthalpy': ('inlets', 'concentration'),
    'sph_periodic_transport': ('concentration',),
    'sph_phase_transfer': ('component_mass',),
    'sph_scalar_transport': ('concentration',),
    'sph_solutal_buoyancy': ('concentration',),
    'sph_solutal_capillary': ('concentration',),
    'sph_species_heat': ('concentration',),
    'sph_tensor_conduction': ('conductivity_tensor',),
    'sph_viscoelastic_history': ('conformation',),
    'sph_volume_sources': ('sources',),
    'sph_wall_adsorption': ('concentration', 'wall_inventory'),
    'sph_wall_heat': ('wall_temperature',),
}

# Terms that update the same state in two ways; at most one of each group is switched on.
EXCLUSIVE = (('sph_open_boundary', 'sph_open_enthalpy'), ('sph_wall_heat', 'sph_moving_wall_heat'))

# Options fields that select a variant of the step: field -> (default, other values).
VARIANTS = {
    'viscosity_model': ('explicit', ('implicit', 'variable')),
    'pressure': ('eos', ('dual', 'hydrostatic', 'rotating')),
    'advection': ('velocity', ('transport',)),
    'wall': ('samples', ('ghost',)),
    'support': ('shared', ('particle',)),
    'density': ('summation', ('shepard', 'diffusive')),
    'advance': ('cartesian', ('rotating', 'periodic', 'batch')),
}

# Options fields that declare extra state; the cell-sorted advance refuses every one of them.
_OPTION_STATE = (*sorted({option for options in TERM_STATE.values() for option in options}), 'boundary_normal',
                 'frame')

# Terms that act only under a variant: operator -> (Options field, value).
TERM_VARIANT = {'sph_adaptive_support': ('support', 'particle'), 'sph_periodic_transport': ('advance', 'periodic')}

# Terms that read a force of the default advance from the frame and so exclude the variants that
# apply a different one: operator -> {Options field: excluded values}.
TERM_EXCLUDES = {'sph_viscous_heat': {'viscosity_model': ('implicit', 'variable'), 'density': ('shepard', 'diffusive'),
                                      'support': ('particle',), 'advance': ('batch',)}}

# Terms that pair particles by a cell or radius search without minimum images (the frame of
# wiring._frame or the operator's own search); Options(advance='periodic') excludes them. The glue of
# sph_adaptive_support and sph_volume_sources takes minimum images in the box under that variant.
PERIODIC_EXCLUDED = ('sph_compression_loss', 'sph_diffusive_interface', 'sph_double_diffusion', 'sph_enthalpy_phase',
                     'sph_heat_transport', 'sph_implicit_heat', 'sph_moving_wall_heat', 'sph_multiphase',
                     'sph_particle_shift', 'sph_phase_transfer', 'sph_scalar_transport', 'sph_solutal_buoyancy',
                     'sph_solutal_capillary', 'sph_species_heat', 'sph_surface_evaporation', 'sph_surface_exchange',
                     'sph_surface_tension', 'sph_tensor_conduction', 'sph_thermocapillary',
                     'sph_viscoelastic_history', 'sph_viscous_heat', 'sph_vorticity', 'sph_wall_heat', 'sph_wetting')

# Terms that create particles: operator -> the Options fields whose per-particle state a new
# particle has no value for (wiring._carry); attach refuses them together.
BIRTH_EXCLUDES = {'sph_open_boundary': ('concentration', 'component_mass', 'enthalpy', 'conductivity_tensor'),
                  'sph_open_enthalpy': ('component_mass', 'enthalpy', 'conductivity_tensor')}

# Keys of Options(frame=...), the frame state fields they declare and their defaults.
FRAME_KEYS = {'frame_pos': ('frame_pos', (0., 0., 0.)), 'frame_quat': ('frame_quat', (1., 0., 0., 0.)),
              'frame_vel': ('frame_vel', (0., 0., 0.)), 'frame_acc': ('frame_acc', (0., 0., 0.)),
              'omega': ('frame_omega', (0., 0., 0.)), 'alpha': ('frame_alpha', (0., 0., 0.))}

# Fields an inlet record may carry: SPH state fields, plus the heat capacity and mass fractions
# that sph_open_enthalpy books.
INLET_FIELDS = ('pos', 'vel', 'mass', 'temperature', 'smoothing_length', 'material_id', 'material_params',
                'generation', 'heat_capacity', 'concentration')
SOURCE_FIELDS = ('source_pos', 'mass_rate', 'source_vel', 'source_temperature', 'source_specific_heat',
                 'source_valid')


def _array(name, value, shape, dtype, field=None):
    array = np.array(value, dtype)
    if array.shape != shape:
        raise OptionsError(f'sph Options.{field or name.split()[0]}: {name} must be {shape}')
    return array


def _term_state(options, nenv, dtype):
    """Initial values of the term state the Options fields give, by plain field name."""
    nparticle, nwall = options.config.nparticle, options.config.nwall
    values = {}
    if options.concentration is not None:
        concentration = np.array(options.concentration, dtype)
        if concentration.ndim == 2:
            concentration = concentration[..., None]
        if concentration.ndim != 3 or concentration.shape[:2] != (nenv, nparticle) or not concentration.shape[2]:
            raise OptionsError(f'sph Options.concentration: concentration must be ({nenv}, {nparticle}) or ({nenv}, '
                               f'{nparticle}, S)')
        values.update(concentration=concentration, cumulative_heat=np.zeros((nenv, nparticle), dtype),
                      cumulative_exchange=np.zeros_like(concentration))
    if options.component_mass is not None:
        component_mass = np.array(options.component_mass, dtype)
        if component_mass.ndim != 3 or component_mass.shape[:2] != (nenv, nparticle) or not component_mass.shape[2]:
            raise OptionsError(f'sph Options.component_mass: component_mass must be ({nenv}, {nparticle}, C)')
        values['component_mass'] = component_mass
    if options.wall_inventory is not None:
        wall_inventory = np.array(options.wall_inventory, dtype)
        if wall_inventory.shape != (nenv, nwall):
            raise OptionsError(f'sph Options.wall_inventory: wall_inventory must be ({nenv}, {nwall})')
        values['wall_inventory'] = wall_inventory
    if options.enthalpy is not None:
        values['enthalpy'] = _array('enthalpy', options.enthalpy, (nenv, nparticle), dtype)
    if options.conductivity_tensor is not None:
        principal, rotation = options.conductivity_tensor
        values['principal'] = _array('conductivity_tensor principal', principal, (nenv, nparticle, 3), dtype)
        values['rotation'] = _array('conductivity_tensor rotation', rotation, (nenv, nparticle, 3, 3), dtype)
    if options.wall_temperature is not None:
        values['wall_temperature'] = _array('wall_temperature', options.wall_temperature, (nenv, nwall), dtype)
        values['wall_external_heat'] = np.zeros((nenv, nwall), dtype)
    if options.conformation is not None:
        shape = (nenv, nparticle, 3, 3)
        if options.conformation is True:
            values['conformation'] = np.broadcast_to(np.eye(3, dtype=dtype), shape).copy()
        else:
            values['conformation'] = _array('conformation', options.conformation, shape, dtype)
        values['history_material'] = np.asarray(options.state.material_id).astype(np.int32)
    if options.sources is not None:
        sources = dict(options.sources)
        unknown = sorted(sources.keys() - set(SOURCE_FIELDS))
        missing = sorted({'source_pos', 'mass_rate', 'source_temperature', 'source_specific_heat'} - sources.keys())
        if unknown or missing:
            raise OptionsError(f'sph Options.sources: sources keys: missing {missing}, unknown {unknown}')
        rate = np.array(sources['mass_rate'], dtype)
        if rate.ndim != 2 or len(rate) != nenv:
            raise OptionsError(f'sph Options.sources: sources mass_rate must be ({nenv}, S)')
        count = rate.shape
        values.update(
            source_pos=_array('source_pos', sources['source_pos'], (*count, 3), dtype, 'sources'),
            source_mass_rate=rate,
            source_vel=_array('source_vel', sources.get('source_vel', np.zeros((*count, 3))), (*count, 3), dtype,
                              'sources'),
            source_temperature=_array('source_temperature', sources['source_temperature'], count, dtype, 'sources'),
            source_specific_heat=_array('source_specific_heat', sources['source_specific_heat'], count, dtype,
                                        'sources'),
            source_valid=_array('source_valid', sources.get('source_valid', np.ones(count, bool)), count, bool,
                                'sources'),
            source_applied_mass=np.zeros(count, dtype))
    if options.frame is not None:
        frame = dict(options.frame)
        unknown = sorted(frame.keys() - FRAME_KEYS.keys())
        if unknown:
            raise OptionsError(f'sph Options.frame: unknown frame keys {unknown}')
        for key, (name, default) in FRAME_KEYS.items():
            width = len(default)
            value = np.array(frame.get(key, default), dtype)
            if value.shape == (width,):
                value = np.broadcast_to(value, (nenv, width)).copy()
            if value.shape != (nenv, width) or not np.isfinite(value).all():
                raise OptionsError(f'sph Options.frame: frame {key} must be finite, ({width},) or ({nenv}, {width})')
            values[name] = value
        if not np.all(np.linalg.norm(values['frame_quat'], axis=-1) > 0):
            raise OptionsError('sph Options.frame: frame frame_quat must be nonzero')
    if options.boundary_normal is not None:
        values['boundary_normal'] = _array('boundary_normal', options.boundary_normal,
                                           (nenv, options.config.nboundary, 3), dtype)
    if options.inlets is not None:
        inlets = dict(options.inlets)
        if inlets.keys() != {'planes', 'samples', 'rate'}:
            raise OptionsError('sph Options.inlets: inlets needs exactly the keys planes, samples and rate')
        planes = np.asarray(inlets['planes'])
        samples = dict(inlets['samples'])
        unknown = sorted(samples.keys() - set(INLET_FIELDS))
        missing = sorted({'pos', 'vel', 'mass'} - samples.keys())
        if unknown or missing:
            raise OptionsError(f'sph Options.inlets: inlet samples: missing {missing}, unknown {unknown}')
        if planes.ndim != 2 or planes.shape[1] != 4:
            raise OptionsError('sph Options.inlets: inlet planes must be (P, 4): normal xyz, offset')
        unsampled = [name for name in sph_open_boundary.BIRTH_FIELDS if name not in samples]
        empty = np.flatnonzero(~np.asarray(options.state.valid, bool).any(axis=1))
        if unsampled and empty.size:
            raise OptionsError(f'sph Options.inlets: inlet samples need {", ".join(unsampled)}: environments '
                               f'{empty.tolist()} start with no valid particle to copy them from')
        mass = np.asarray(samples['mass'])
        if mass.ndim != 3 or len(mass) != nenv:
            raise OptionsError(f'sph Options.inlets: inlet samples mass must be ({nenv}, I, S)')
        try:
            np.broadcast_to(np.asarray(inlets['rate']), mass.shape[:2])
        except ValueError:
            raise OptionsError(f'sph Options.inlets: inlet rate must broadcast to {mass.shape[:2]}') from None
        values.update(inlet_budget=np.zeros(mass.shape[:2], dtype), inlet_cursor=np.zeros(mass.shape[:2], np.int32))
    return values


def _vector(name, value):
    try:
        vector = tuple(float(item) for item in np.asarray(value, float).reshape(-1))
    except (TypeError, ValueError, OverflowError):
        vector = ()
    if len(vector) != 3 or not np.isfinite(vector).all():
        raise OptionsError(f'sph Options.{name}: {name} must be three finite numbers, got {value!r}')
    return vector


def _count(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise OptionsError(f'sph Options.{name}: {name} must be a nonnegative integer, got {value!r}')
    return int(value)


def _real(name, value, dtype, nonnegative=False):
    """``value`` as a Python float, refused when it is not a real number, not finite in ``dtype``
    (a float32 Sim turns 1e39 into inf) or, with ``nonnegative``, below zero."""
    if isinstance(value, (bool, np.bool_)):
        raise OptionsError(f'sph Options.{name}: {name} must be a real number, got {value!r}')
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise OptionsError(f'sph Options.{name}: {name} must be a real number, got {value!r}') from None
    if not np.isfinite(number):
        raise OptionsError(f'sph Options.{name}: {name} must be finite, got {value!r}')
    with np.errstate(over='ignore'):
        cast = np.asarray(number, dtype)
    if not np.isfinite(cast):
        raise OptionsError(f'sph Options.{name}: {name}={value!r} overflows {np.dtype(dtype).name}; the largest '
                           f'value is {float(np.finfo(dtype).max):g}')
    if nonnegative and number < 0:
        raise OptionsError(f'sph Options.{name}: {name} must be nonnegative, got {value!r}')
    return number


def _pair(name, value):
    """``value`` as a two-item tuple, refused with the field name when it is not a sequence of two."""
    if isinstance(value, (str, bytes)) or not hasattr(value, '__len__') or len(value) != 2:
        raise OptionsError(f'sph Options.{name}: {name} must be a pair of two values, got {value!r}')
    return tuple(value)


def _variants(options, dtype=np.float32):
    """The selected step variants and their settings, as sorted ``(name, value)`` pairs. Scalar settings are
    checked to be finite in ``dtype``, the floating dtype of the Sim."""
    for name, (default, others) in VARIANTS.items():
        if getattr(options, name) not in (default, *others):
            raise OptionsError(f'sph Options.{name}: {name} must be one of ' + ', '.join(map(repr, (default, *others))))
    chosen = {name: getattr(options, name) for name, (default, _) in VARIANTS.items()
              if getattr(options, name) != default}
    if options.viscosity_model == 'implicit':
        chosen['viscosity_iterations'] = _count('viscosity_iterations', options.viscosity_iterations)
    if options.viscosity_model == 'variable':
        if options.viscosity_bounds is None:
            raise OptionsError("sph Options.viscosity_model: viscosity_model='variable' needs "
                               "Options(viscosity_bounds=(min, max))")
        bounds = _pair('viscosity_bounds', options.viscosity_bounds)
        lower, upper = (_real('viscosity_bounds', value, dtype) for value in bounds)
        slope = _real('shear_slope', options.shear_slope, dtype)
        if not 0 <= lower <= upper:
            raise OptionsError('sph Options.viscosity_bounds: viscosity_bounds must be (min, max) with 0 <= min <= '
                               'max, '
                               f'got {options.viscosity_bounds!r}')
        chosen.update(viscosity_bounds=(lower, upper), shear_slope=slope)
    if options.pressure == 'dual':
        divergence, density = _pair('pressure_iterations', options.pressure_iterations)
        chosen['pressure_iterations'] = (_count('pressure_iterations', divergence),
                                         _count('pressure_iterations', density))
    if options.pressure in ('hydrostatic', 'rotating'):
        if options.free_surface is None:
            raise OptionsError(f'sph Options.pressure: pressure={options.pressure!r} needs Options(free_surface=(x, '
                               'y, z))')
        chosen['free_surface'] = _vector('free_surface', options.free_surface)
    if options.pressure in ('hydrostatic', 'rotating') or options.wall == 'ghost':
        chosen['gravity'] = _vector('gravity', options.gravity)
    rotating = 'rotating' in (options.pressure, options.advance)
    if rotating and options.frame is None:
        raise OptionsError('sph Options.frame: the rotating variants need Options(frame={...})')
    if options.frame is not None and not rotating:
        raise OptionsError("sph Options.frame: frame is read only by pressure='rotating' or advance='rotating'")
    if options.density == 'shepard':
        neighbors = _count('shepard_neighbors', options.shepard_neighbors)
        if not neighbors:
            raise OptionsError('sph Options.shepard_neighbors: shepard_neighbors must be positive')
        chosen['shepard_neighbors'] = neighbors
    if options.density == 'diffusive':
        if options.density_diffusivity is None:
            raise OptionsError("sph Options.density: density='diffusive' needs Options(density_diffusivity=...)")
        chosen['density_diffusivity'] = _real('density_diffusivity', options.density_diffusivity, dtype,
                                              nonnegative=True)
    if options.density != 'summation' and options.support == 'particle':
        raise OptionsError(f"sph Options.density: density={options.density!r} corrects the shared-support density; it "
                           "excludes support='particle'")
    periodic = any(options.config.periodic)
    if periodic != (options.advance == 'periodic'):
        raise OptionsError("sph Options.advance: advance='periodic' and periodic Config axes (with box_size) go "
                           "together")
    if options.advance != 'cartesian':
        kept = ('advance', 'support') if options.advance == 'periodic' else ('advance',)
        others = [f'{name}={getattr(options, name)!r}' for name, (default, _) in VARIANTS.items()
                  if name not in kept and getattr(options, name) != default]
        if others:
            raise OptionsError(f'sph Options.advance: advance={options.advance!r} replaces the whole advance; it '
                               'excludes '
                               + ', '.join(others))
        if options.advance != 'batch' and (options.config.viscosity or options.config.nboundary):
            raise OptionsError(f'sph Options.advance: advance={options.advance!r} has no viscosity and no walls; it '
                               'needs '
                               'Config viscosity=0 and no wall samples')
    if options.advection == 'transport':
        chosen['transport_epsilon'] = _real('transport_epsilon', options.transport_epsilon, dtype,
                                            nonnegative=True)
    if options.wall == 'ghost':
        if not options.config.nboundary:
            raise OptionsError("sph Options.wall: wall='ghost' needs wall samples (Config nboundary)")
        if options.slip not in ('slip', 'no_slip'):
            raise OptionsError("sph Options.slip: slip must be 'slip' or 'no_slip'")
        if options.slip == 'slip' and options.boundary_normal is None:
            raise OptionsError("sph Options.wall: wall='ghost' with slip='slip' needs Options(boundary_normal=...)")
        chosen['slip'] = options.slip
    if options.support == 'particle' and options.pressure != 'eos':
        raise OptionsError(f"sph Options.support: support='particle' computes the EOS pressure; it excludes "
                           f'pressure={options.pressure!r}')
    return tuple(sorted(chosen.items()))


def _selected(options):
    """The step operators that the selected variants run."""
    names = [name for name, stage in OPERATORS.items()
             if stage.mode == 'step' and stage.option and getattr(options, stage.option) == stage.value]
    if options.advance == 'periodic':
        unused = {'sph_dual_support', 'sph_periodic_step' if options.support == 'particle' else 'sph_periodic_multires'}
        names = [name for name in names if name not in unused]
    return names


def _kind(value):
    return 'bool' if value.dtype == bool else 'int' if value.dtype.kind in 'iu' else 'real'


def _term_names(terms):
    """The operator names of ``terms``; one name or one ``ops.Use`` instead of a tuple of them is refused."""
    if isinstance(terms, (str, ops.Use)) or not hasattr(terms, '__iter__'):
        attach.resolve('sph', OPERATORS, terms)
    return tuple(item.name if isinstance(item, ops.Use) else item for item in terms)


@dataclass(frozen=True)
class Options:
    """Cartesian SPH advance.

    config          an ``ns.sph.Config``: particle, pair, boundary and wall sizes, grid and viscosity,
                    periodic axes and ``box_size`` (for ``advance='periodic'``); or an
                    ``ns.sph.SortedConfig`` for the cell-sorted advance of a scene too large for the
                    all-pairs step (``step_sph_sorted``; every other option at its default).
    state           the initial snapshot: every SPH field, with the batch's ``nenv`` and ``dtype``
                    (``ns.sph.state(config, nenv, dtype)`` builds one; ``ns.sph.sorted_state`` for a
                    ``SortedConfig``).
    terms           operators that run on every step (before or after it) or after a reset: names, or
                    ``ns.ops.Use(name, constant=value, ...)`` for the constants their row names.
    concentration   initial mass fractions ``(nenv, nparticle)`` or ``(nenv, nparticle, S)``; declares
                    ``concentration (nenv, nparticle, S)`` and the ledgers ``cumulative_heat
                    (nenv, nparticle)`` and ``cumulative_exchange`` (like concentration), both zero.
    component_mass  initial dissolved component masses ``(nenv, nparticle, C)``; declares
                    ``component_mass``.
    wall_inventory  initial adsorbed mass per wall ``(nenv, nwall)``; declares ``wall_inventory``.
    enthalpy        initial total particle enthalpy (J) ``(nenv, nparticle)``; declares ``enthalpy``.
    conductivity_tensor
                    ``(principal, rotation)``: principal conductivities ``(nenv, nparticle, 3)`` and the
                    rotations ``(nenv, nparticle, 3, 3)`` whose columns are their world axes; declares
                    ``principal`` and ``rotation``.
    wall_temperature
                    initial wall temperatures ``(nenv, nwall)``; declares ``wall_temperature`` and the
                    ledger ``wall_external_heat (nenv, nwall)``, zero.
    conformation    initial polymer conformation ``(nenv, nparticle, 3, 3)``, or ``True`` for the
                    identity; declares ``conformation`` and ``history_material (nenv, nparticle)``
                    (int32, the initial ``material_id``).
    sources         mapping of point sources ``(nenv, S)``: ``source_pos (.., 3)``, ``mass_rate`` (kg/s,
                    negative drains), ``source_temperature``, ``source_specific_heat`` (J/(kg K)), and
                    optionally ``source_vel (.., 3)`` (zero) and ``source_valid`` (all true); declares
                    ``source_pos``, ``source_mass_rate``, ``source_vel``, ``source_temperature``,
                    ``source_specific_heat``, ``source_valid`` (write them to move or change the sources)
                    and the ledger ``source_applied_mass``, zero.
    inlets          mapping of open boundaries: ``planes (P, 4)`` (outlet half-spaces ``n.pos > offset``,
                    normal xyz and offset), ``samples`` (per field ``(nenv, I, S, ...)`` records that
                    new particles copy cyclically; ``pos``, ``vel``, ``mass`` and any of ``temperature``,
                    ``smoothing_length``, ``material_id``, ``material_params``, ``generation``, and for
                    ``sph_open_enthalpy`` also ``material_id``, ``temperature``, ``heat_capacity`` and
                    ``concentration``, each with its field's dtype) and ``rate`` (particles/s, scalar or
                    ``(nenv, I)``); declares ``inlet_budget (nenv, I)`` and ``inlet_cursor`` (int32), zero.
                    A new particle takes each of ``temperature``, ``smoothing_length``, ``material_id``
                    and ``material_params`` the samples leave out from the first valid particle of its
                    environment in ``state`` (``Solver.inlet_defaults``); an environment that starts
                    with no valid particle needs all four in the samples.

    Terms run after the step unless marked before: ``sph_scalar_transport``,
    ``sph_solutal_buoyancy``, ``sph_solutal_capillary``, ``sph_diffusive_interface``,
    ``sph_double_diffusion``, ``sph_species_heat`` (need ``concentration``), ``sph_phase_transfer``
    (needs ``component_mass``), ``sph_wall_adsorption`` (needs ``concentration`` and
    ``wall_inventory``), ``sph_enthalpy_phase`` (needs ``enthalpy``), ``sph_tensor_conduction``
    (needs ``conductivity_tensor``), ``sph_wall_heat`` or ``sph_moving_wall_heat`` (need
    ``wall_temperature`` and wall samples), ``sph_viscoelastic_history`` (before; needs
    ``conformation``), ``sph_volume_sources`` (needs ``sources``), ``sph_open_boundary`` (needs
    ``inlets``) or ``sph_open_enthalpy`` (needs ``inlets`` and ``concentration``),
    ``sph_periodic_transport`` (needs ``advance='periodic'`` and ``concentration``; constants
    ``conductivity`` (W/(m K)), ``heat_capacity`` (J/K per particle) and ``diffusivity``). A term that
    reads one channel of ``concentration`` takes it as the constant ``channel``.

    ``sph_adaptive_support`` (before) updates ``smoothing_length`` and needs
    ``support='particle'``. With ``advance='periodic'`` it and ``sph_volume_sources`` take minimum
    images in the box of the Config (keep ``h_max`` and the support below half the box).

    Terms on the SPH state alone, with their constants (``ns.ops.Use(name, constant=value)``):
    after the step ``sph_heat_transport`` (``conductivity``, ``heat_capacity``, ``fixed``,
    ``boundary_heat_rate``), ``sph_implicit_heat`` (the same and ``iterations``),
    ``sph_surface_exchange`` (``ambient_temperature``, ``convection_coefficient``, ``emissivity``,
    ``heat_capacity``), ``sph_surface_evaporation`` (``specific_heat``, ``latent_heat``,
    ``ambient_temperature``, ``relative_humidity``, ``evaporation_coefficient``),
    ``sph_particle_shift`` (``strength``, ``max_shift``, ``surface_threshold``); before the step
    ``sph_compression_loss`` (``sound_speed``, ``heat_capacity``; its dissipated heat goes into
    ``temperature``), ``sph_multiphase`` (``pair_coefficient``), ``sph_surface_tension``
    (``surface_tension``), ``sph_thermal_buoyancy`` (``reference_temperature``,
    ``thermal_expansion``, ``gravity``), ``sph_thermocapillary``
    (``tension_slope``), ``sph_vorticity`` (``epsilon``, ``fixed``), ``sph_wetting``
    (``surface_tension``, ``contact_angle``, ``rest_density``; needs wall samples) and
    ``sph_viscous_heat`` (``heat_capacity``; after the velocity kicks; not with the variants that
    change the viscous pair forces, ``TERM_EXCLUDES``). ``heat_capacity`` is the total J/K of a
    particle.

    Queries (``sim.query``): ``sph_field_probes``, ``sph_multiscale_probe``,
    ``sph_component_tracking``, ``sph_section_flux``, ``sph_periodic_section``, ``sph_step_budget``.
    Tools (``sim.tool``): ``scene_sph_wall_samples``, ``sph_scene_layout``, ``sph_cloud_remap``,
    ``sph_periodic_remap``, ``sph_visco_remap``, ``sph_split_merge``, ``sph_thermal_resample``,
    ``sph_topology_transfer``, ``sph_flux_control``, ``sph_restart``, ``sph_shard_layout``. Their
    arguments are listed in their modules under ``neuron_sim.sph.wiring``.

    Step variants (on the host, devices ``'cpu'`` and ``'simulator'``; ``attach`` raises ``NotImplementedError``
    on ``'trainium'``):

    viscosity_model ``'explicit'`` (default); ``'implicit'`` solves the viscosity backward in time
                    (``sph_implicit_viscosity``, ``viscosity_iterations`` rounds, default 8);
                    ``'variable'`` uses ``mu = clip(Config.viscosity + shear_slope * shear rate,
                    *viscosity_bounds)`` (``sph_variable_viscosity``; ``viscosity_bounds=(min, max)`` in
                    Pa s is required, ``shear_slope`` in Pa s² defaults to 0).
    pressure        ``'eos'`` (default); ``'dual'`` projects velocity divergence, then density, after
                    the kick (``sph_dual_pressure``; ``pressure_iterations=(divergence, density)``,
                    default ``(8, 8)``); ``'hydrostatic'`` splits the hydrostatic pressure of a free
                    surface off the EOS pressure (``sph_hydrostatic_balance``; needs ``free_surface``, a
                    point ``(x, y, z)`` of the zero-pressure plane, and one rest density per
                    environment; it applies ``gravity``, which then must not be in ``external_force``).
    gravity         ``(x, y, z)`` acceleration (m/s²) of the hydrostatic balance and the ghost walls;
                    default zero.
    advection       ``'velocity'`` (default) or ``'transport'``: positions move with the XSPH
                    transport velocity (``sph_transport_velocity``, ``transport_epsilon`` default 0.5).
    wall            ``'samples'`` (default, ``sph_boundary``) or ``'ghost'`` (``sph_ghost_wall``, needs
                    wall samples): ``slip`` is ``'no_slip'`` (default) or ``'slip'``, which needs
                    ``boundary_normal``.
    boundary_normal wall sample normals ``(nenv, nboundary, 3)``; declares the input
                    ``boundary_normal`` (write it when walls move).
    support         ``'shared'`` (default, one support radius per environment) or ``'particle'``:
                    density, pressure and the fluid pressure force use each particle's
                    ``smoothing_length`` (``sph_dual_support``); excludes the other ``pressure`` values.
                    Cell pairs, viscosity and walls keep the shared support.
    pressure        also ``'rotating'``: the hydrostatic balance in the rotating ``frame``
                    (``sph_rotating_equilibrium``): gravity and the centrifugal potential about the
                    frame origin, measured from ``free_surface``, plus the Coriolis acceleration;
                    ``gravity``, ``free_surface``, ``pos`` and ``vel`` are in frame axes. The frame
                    turns with the constant ``omega`` and moves with the constant ``frame_vel``; the
                    step advances ``frame_pos`` and ``frame_quat``.
    frame           mapping of the moving frame, each value shared ``(3,)`` / ``(4,)`` or per
                    environment: ``frame_pos`` (world origin, default zero), ``frame_quat`` (wxyz,
                    local to world, default identity), ``frame_vel``, ``frame_acc`` (origin velocity
                    and acceleration, world), ``omega`` and ``alpha`` (angular velocity and its rate,
                    frame axes); declares ``frame_pos``, ``frame_quat``, ``frame_vel``, ``frame_acc``,
                    ``frame_omega`` and ``frame_alpha`` (``nenv``, 3 or 4). Only for the rotating
                    variants.
    density         ``'summation'`` (default); ``'shepard'`` normalises the summation density by the
                    Shepard sum of its neighbors before the pressure (``sph_density_reinit``,
                    ``shepard_neighbors`` the least number of neighbors, default 1); ``'diffusive'``
                    diffuses it for ``dt`` with ``density_diffusivity`` (m²/s, required;
                    ``sph_density_diffusion``). Pressure and viscous forces then use the corrected
                    density. Needs ``support='shared'``.
    advance         ``'cartesian'`` (default), or a replacement of the whole advance that excludes the
                    other variants: ``'rotating'`` advances ``pos`` and ``vel`` relative to the moving,
                    rotating ``frame`` with its fictitious forces (``sph_rotating_domain``, all pairs
                    within the support, ``external_force`` in world axes) and advances
                    ``frame_pos``, ``frame_quat``, ``frame_vel`` and ``frame_omega``; ``'periodic'``
                    advances in the box ``Config(periodic=..., box_size=...)`` with minimum-image
                    pairs, wrapping positions and counting ``crossings`` (``sph_periodic_step``, or
                    ``sph_periodic_multires`` with ``support='particle'``); both have no viscosity and
                    no walls (``Config`` viscosity 0, no wall samples). ``'batch'`` takes pressure and
                    viscous forces from ``sph_batch_state`` on the candidate pairs of the skin cache
                    (complete, never truncated by the pair capacity) and adds walls and external force
                    as the default advance does. Periodic Config axes need ``advance='periodic'``.
                    ``'periodic'`` excludes the terms that pair particles without minimum images
                    (``PERIODIC_EXCLUDED``); the queries ``sph_field_probes``,
                    ``sph_multiscale_probe``, ``sph_component_tracking``, ``sph_step_budget``,
                    ``sph_section_flux`` and the tools ``sph_thermal_resample``, ``sph_cloud_remap``,
                    ``sph_visco_remap``, ``sph_topology_transfer`` and ``sph_flux_control`` raise
                    ``NotImplementedError`` with it (remap in the box with ``sph_periodic_remap``,
                    count section transfers with ``sph_periodic_section``). ``sph_split_merge``
                    merges at the minimum image and wraps the result into the box, keeping
                    ``crossings``.

    Per-particle term state (``concentration`` and its ledgers, ``component_mass``, ``enthalpy``,
    ``conductivity_tensor``, ``conformation`` and ``history_material``) follows the particles that
    the tools and terms create, remove or merge: ``sph_split_merge``, ``sph_topology_transfer`` and
    ``sph_thermal_resample`` split amounts (``enthalpy``, ``component_mass``, ``cumulative_heat``,
    ``cumulative_exchange``) in the mass ratio of the products and add them up in a merge, and copy
    the values per unit mass (``concentration``, ``conformation``, the conductivity tensor) to the
    children and mass-average them in a merge (the tensor through its eigen-decomposition).
    ``history_material`` is copied to the children; a merge labels its mixed conformation with the
    merge's material. ``sph_scene_layout`` takes the values of the new points as ``terms``.
    Inlet births start with zero ledgers, the identity conformation and ``history_material`` -1;
    ``sph_open_boundary`` excludes ``concentration``, ``component_mass``, ``enthalpy`` and
    ``conductivity_tensor``, ``sph_open_enthalpy`` the last three. A slot vacated by these tools, by
    an outlet, by ``sph_surface_evaporation`` or by ``sph_volume_sources`` holds zero
    (``history_material`` -1).

    The operators of ``OPERATORS`` marked standalone are not part of the step; call them by name
    through ``ns.ops``.
    """

    config: step_sph.Config | step_sph_sorted.Config
    state: object
    terms: tuple = ()
    concentration: object = None
    component_mass: object = None
    wall_inventory: object = None
    enthalpy: object = None
    conductivity_tensor: object = None
    wall_temperature: object = None
    conformation: object = None
    sources: object = None
    inlets: object = None
    viscosity_model: str = 'explicit'
    viscosity_iterations: int = 8
    shear_slope: float = 0.
    viscosity_bounds: object = None
    pressure: str = 'eos'
    pressure_iterations: tuple = (8, 8)
    free_surface: object = None
    gravity: tuple = (0., 0., 0.)
    advection: str = 'velocity'
    transport_epsilon: float = .5
    wall: str = 'samples'
    slip: str = 'no_slip'
    boundary_normal: object = None
    support: str = 'shared'
    frame: object = None
    density: str = 'summation'
    shepard_neighbors: int = 1
    density_diffusivity: object = None
    advance: str = 'cartesian'

    topic = 'sph'

    def attach(self, sim):
        """Build the SPH part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The SPH :class:`Solver` handle, the SPH advance with the selected variants and term state,
            and the initial arrays of ``state`` and of the term state.

        Raises
        ------
        TypeError
            ``config`` is not a :class:`Config` or a :class:`SortedConfig`.
        ValueError
            ``state`` does not match the simulation's ``nenv``, dtype or ``config`` or has a negative or
            non-finite time step ``dt``, a term lacks the option that declares its state, two exclusive
            terms are selected, a term does not fit the
            selected variants, or a term creates particles that have no value for the declared term state;
            with a :class:`SortedConfig`, any term, variant, term state or frame.
        NotImplementedError
            A non-default variant on device ``"trainium"``; variants run on devices ``"cpu"`` and
            ``"simulator"``.
        """
        config, initial = self.config, self.state
        if isinstance(config, step_sph_sorted.Config):
            return self._attach_sorted(sim)
        if not isinstance(config, step_sph.Config):
            raise InvalidTypeError(f'sph Options.config: expected an SPH Config or SortedConfig, '
                                   f'got {type(config).__name__}')
        if initial.nenv != sim._data.nenv or initial.dtype != sim._data.dtype:
            raise OptionsError(f'sph Options.state: the snapshot holds nenv={initial.nenv} of dtype {initial.dtype}; '
                               f'the Sim has nenv={sim._data.nenv} of dtype {sim._data.dtype}')
        step.check_layout(config, step_sph._SPECS, initial)
        for name in _term_names(self.terms):
            missing = [option for option in TERM_STATE.get(name, ()) if getattr(self, option) is None]
            if missing:
                raise OptionsError(f'sph Options.terms: {name!r} needs ' + ', '.join(f'Options({option}=...)'
                                                                            for option in missing))
        for group in EXCLUSIVE:
            chosen = [name for name in group if name in _term_names(self.terms)]
            if len(chosen) > 1:
                raise OptionsError(f'sph Options.terms: {" and ".join(map(repr, chosen))} update the same state; '
                                   'switch on one of them')
        variants = _variants(self, sim._data.dtype)
        for name in _term_names(self.terms):
            if name in TERM_VARIANT and getattr(self, TERM_VARIANT[name][0]) != TERM_VARIANT[name][1]:
                option, value = TERM_VARIANT[name]
                raise OptionsError(f'sph Options.terms: {name!r} acts only with Options({option}={value!r})')
            for option, excluded in TERM_EXCLUDES.get(name, {}).items():
                if getattr(self, option) in excluded:
                    raise OptionsError(f'sph Options.terms: {name!r} books the viscous work of the default viscous '
                                       'pair '
                                       f'forces; it excludes Options({option}={getattr(self, option)!r})')
            if self.advance == 'periodic' and name in PERIODIC_EXCLUDED:
                raise OptionsError(f"sph Options.terms: {name!r} pairs particles without minimum images; it excludes "
                                   "Options(advance='periodic') (heat and species across the periodic box: "
                                   "sph_periodic_transport)")
            unborn = [option for option in BIRTH_EXCLUDES.get(name, ()) if getattr(self, option) is not None]
            if unborn:
                raise OptionsError(f'sph Options.terms: {name!r} creates particles that have no value for the declared '
                                   + ', '.join(f'Options({option}=...)' for option in unborn))
        if variants and sim._device == 'trn':
            raise NotImplementedError(f'sph on device={sim._device!r}: the resident step program has no '
                                      f'{", ".join(_selected(self))}; these variants run on the host '
                                      '(devices cpu and simulator)')
        extra = _term_state(self, sim._data.nenv, sim._data.dtype)
        fields = tuple(step_sph._field(spec, config) for spec in step_sph._SPECS)
        fields += tuple(FieldSpec('sph_' + name, value.shape[1:], _kind(value), 'sph', 'sph_' + name)
                        for name, value in extra.items())
        reads, writes = (), ()
        if self.wall == 'ghost' and 'boundary_normal' in extra:
            reads += ('sph_boundary_normal',)
        if 'rotating' in (self.pressure, self.advance):
            reads += tuple('sph_' + name for name in step_reference._FRAME)
            moved = ('pos', 'quat', 'vel', 'omega') if self.advance == 'rotating' else ('pos', 'quat')
            writes += tuple('sph_frame_' + name for name in moved)
        if sim._device == 'trn':
            advance = step_sph._resident_advance(config, fields)
        elif reads or variants:
            binding = Binding(step_sph.BINDING.segment, (*step_sph.BINDING.reads, *reads),
                              (*step_sph.BINDING.writes, *writes))
            advance = step_sph._Advance(binding, 'advance', fields, exclusive='sph', config=config, variants=variants,
                                        implementation=Implementation(binding, step_reference.run, step_sph.build,
                                                                      host=True))
        else:
            advance = step_sph._Advance(step_sph.BINDING, 'advance', fields, exclusive='sph', config=config,
                                        variants=variants)
        values = {'sph_' + name: step_sph._encode(name, getattr(initial, name)) for name in step.BINDING.reads}
        values.update({'sph_' + name: value for name, value in extra.items()})
        if sim._device == 'sim':
            this = ops.own_module(step_sph.__name__)
            if ops.provide(step_sph.BINDING.segment, 'kernel', this) is not this:
                raise RuntimeError(f'conflicting implementation: {ops.label(step_sph.BINDING.segment, "kernel")}')
        solver = Solver(sim, self, {name: (value.shape[1:], value.dtype) for name, value in extra.items()})
        return Attachment(solver, extensions=(advance,), initial=values)

    def _attach_sorted(self, sim):
        """The cell-sorted advance of a :class:`SortedConfig` (``step_sph_sorted.advance``) and its handle."""
        config, initial = self.config, self.state
        chosen = [f'terms={_term_names(self.terms)!r}'] if self.terms else []
        chosen += [f'{name}=...' for name in _OPTION_STATE if getattr(self, name) is not None]
        chosen += [f'{name}={getattr(self, name)!r}' for name, (default, _) in VARIANTS.items()
                   if getattr(self, name) != default]
        if chosen:
            raise OptionsError('sph Options.config: the cell-sorted advance (SortedConfig, for a scene too large for '
                               'the '
                               'all-pairs step) runs the default Cartesian step only; it excludes '
                               + ', '.join(chosen) + '. Use a Config scene small enough for the all-pairs step '
                               '(device cpu has no size limit there) to run these.')
        if not isinstance(initial, step_sph_sorted._Snapshot):
            raise InvalidTypeError('sph Options.state: a SortedConfig takes the snapshot of '
                                   'ns.sph.sorted_state(config, nenv, '
                                   f'dtype), got {type(initial).__name__}')
        if initial.nenv != sim._data.nenv or initial.dtype != sim._data.dtype:
            raise OptionsError(f'sph Options.state: the snapshot holds nenv={initial.nenv} of dtype {initial.dtype}; '
                               f'the Sim has nenv={sim._data.nenv} of dtype {sim._data.dtype}')
        values = step_sph_sorted.store(config, initial, device=sim._device)
        extensions = step_sph_sorted.advance(config, sim._device)
        prepare = partial(step_sph_sorted.prepare, device=sim._device) if sim._device == 'trn' else None
        return Attachment(SortedSolver(sim, self), extensions=extensions, initial=values, prepare=prepare)


def _plain(name):
    return name.removeprefix('sph_')


class Solver(attach.Solver):
    """Handle of the attached SPH advance: the SPH state fields and the term state, by name.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('sph')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The SPH options that were attached.
    terms : mapping, optional
        ``{name: (shape, dtype)}`` of the term state fields (``concentration``, ...); they join ``fields``.

    Attributes
    ----------
    inlet_defaults : mapping or None
        With ``Options(inlets=...)``, ``{name: (nenv, ...)}`` for ``temperature``, ``smoothing_length``,
        ``material_id`` and ``material_params``: the values of the first valid particle of every
        environment in ``Options.state``. A new inlet particle takes those its samples leave out.
    """

    topic = 'sph'
    OPERATORS = OPERATORS
    # {term: check(sim, options, constants)}: the constant checks of check_constants (attach and Sim.configure), by
    # the rules of the operators: the surface tension and the confinement speed are finite scalars >= 0.
    CONSTANT_CHECKS = attach.checks('sph', {
        'sph_surface_tension': {'surface_tension': (attach.FINITE_NONNEGATIVE, {'ndim': 0})},
        'sph_vorticity': {'epsilon': (attach.FINITE_NONNEGATIVE, {'ndim': 0})},
    })

    def __init__(self, sim, options, terms=None):
        super().__init__(sim, options)
        dtypes = {'real': np.dtype(sim._data.dtype), 'bool': np.dtype(bool)}
        self._terms = MappingProxyType(dict(terms or {}))
        self.fields = MappingProxyType({
            **{spec.name: (field_shapes(spec, options.config)[0],
                           dtypes.get(spec.kind, np.dtype(np.int32 if spec.name in step._LOCAL else np.int64)))
               for spec in step_sph._SPECS},
            **self._terms,
        })
        # Values a new inlet particle takes for the step fields its samples leave out, read before the first step.
        self.inlet_defaults = (MappingProxyType(sph_open_boundary.template(options.state))
                               if options.inlets is not None else None)

    def read(self, *fields, env_ids=None):
        """Snapshot fields by name (every field when none is named), for all or the given environments.

        A name may carry the ``sph_`` prefix of the declared extension field; the result keeps the
        name as given. Term state fields (``concentration``, ...) are read as declared.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``, with or without the ``sph_`` prefix; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first, a copy.

        Raises
        ------
        ValueError
            A name is not a field.
        """
        names = tuple(dict.fromkeys(fields)) or tuple(self.fields)
        unknown = [name for name in names if _plain(name) not in self.fields]
        if unknown:
            raise ValueError(f'sph solver: unknown field {", ".join(unknown)}')
        values = {}
        if any(_plain(name) not in self._terms for name in names):
            snapshot = step_sph.read_state(self._sim)
            values.update({name: getattr(snapshot, _plain(name)) for name in names if _plain(name) not in self._terms})
        terms = [name for name in names if _plain(name) in self._terms]
        if terms and self._sim._adapter:
            stored = self._sim.read(*('sph_' + _plain(name) for name in terms))
            values.update({name: stored['sph_' + _plain(name)] for name in terms})
        else:
            values.update({name: getattr(self._sim._data, 'sph_' + _plain(name)).copy() for name in terms})
        values = {name: values[name] for name in names}
        if env_ids is None:
            return values
        ids = self._sim._env_ids(env_ids)
        return {name: value[ids] for name, value in values.items()}

    def write(self, env_ids=None, **fields):
        """Update state or inputs for the whole batch, all or nothing, as ``step_sph.write`` does.

        Term state fields must have their declared shape (with the batch) and dtype.

        Parameters
        ----------
        env_ids : None
            Must be None: a write replaces every environment.
        **fields : ndarray
            New values of SPH state or input fields or of term state fields, by name, each of the full
            ``(nenv, ...)`` shape.

        Raises
        ------
        NotImplementedError
            ``env_ids`` is given.
        ValueError
            A name is not a writable field, an array has the wrong shape or dtype, or a time step ``dt``
            is negative or not finite (``dt = 0`` holds an environment still).
        """
        if env_ids is not None:
            raise NotImplementedError('sph solver: write replaces the whole batch; env_ids is not available')
        terms = {name: value for name, value in fields.items() if name in self._terms}
        nenv = self._sim._data.nenv
        for name, value in terms.items():
            shape, dtype = self._terms[name]
            if not isinstance(value, np.ndarray) or value.shape != (nenv, *shape) or value.dtype != dtype:
                raise ValueError(f'sph solver: {name} must have shape {(nenv, *shape)} and dtype {dtype}')
        rest = {name: value for name, value in fields.items() if name not in terms}
        if rest:
            step_sph.write(self._sim, **rest)
        if terms:
            attach.write_state(self._sim, **{'sph_' + name: value for name, value in terms.items()})

    def reset(self, env_ids=None):
        """Restore environments to their initial state, SPH state and term state included.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.
        """
        step_extension.reset(self._sim, env_ids)


class SortedSolver(attach.Solver):
    """Handle of the attached cell-sorted SPH advance (``SortedConfig``): particles and samples in slot order.

    ``Options.attach`` builds it; reach it with ``sim.solver('sph')``. ``fields`` holds the names of
    ``step_sph_sorted.view``: the fluid particles (``pos``, ``vel``, ``mass``, ``material_params``,
    ``valid``, ``external_force`` and the per-particle diagnostics of the last step), the boundary samples
    (``boundary_pos``, ``boundary_mass``, ``boundary_valid``, ``wall_id``), the inputs, ``overflow``,
    ``rebuild``, ``reaction``, ``torque``, and the cache fields as stored (cell order). Queries and tools
    are not available on this advance.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The SPH options that were attached, with a ``SortedConfig``.
    """

    topic = 'sph'
    OPERATORS = MappingProxyType({name: OPERATORS[name] for name in ('sph_resident', 'step_sph_sorted')})

    def __init__(self, sim, options):
        super().__init__(sim, options)
        self.fields = MappingProxyType(step_sph_sorted.view_fields(options.config, sim._data.dtype))

    def read(self, *fields, env_ids=None):
        """Fields by name (every field when none is named), for all or the given environments, as copies.

        A name may carry the ``sph_`` prefix; the result keeps the name as given.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``, with or without the ``sph_`` prefix; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first, a copy.

        Raises
        ------
        ValueError
            A name is not a field.
        """
        names = tuple(dict.fromkeys(fields)) or tuple(self.fields)
        unknown = [name for name in names if _plain(name) not in self.fields]
        if unknown:
            raise ValueError(f'sph solver: unknown field {", ".join(unknown)}')
        values = step_sph_sorted.read_state(self._sim)
        result = {name: values[_plain(name)] for name in names}
        if env_ids is None:
            return result
        ids = self._sim._env_ids(env_ids)
        return {name: value[ids] for name, value in result.items()}

    def write(self, env_ids=None, **fields):
        """Replace particles, samples or inputs for the whole batch, then sort again (``step_sph_sorted.write``).

        Parameters
        ----------
        env_ids : None
            Must be None: a write replaces every environment.
        **fields : ndarray
            New values of particles, samples or inputs, by name (with or without the ``sph_`` prefix),
            each of the full ``(nenv, ...)`` shape.

        Raises
        ------
        NotImplementedError
            ``env_ids`` is given.
        ValueError
            A name is not writable or a value has the wrong shape or dtype.
        """
        if env_ids is not None:
            raise NotImplementedError('sph solver: write replaces the whole batch; env_ids is not available')
        step_sph_sorted.write(self._sim, **{_plain(name): value for name, value in fields.items()})

    def reset(self, env_ids=None):
        """Restore environments to their initial state, the cache of the initial sort included.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.
        """
        step_extension.reset(self._sim, env_ids)
