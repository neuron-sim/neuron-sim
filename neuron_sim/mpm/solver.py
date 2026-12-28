"""MPM options and solver handle: the elastic PIC advance, with or without fiber slots.

``Options(state)`` declares the advance over a complete MPM frame whose capacities come from the
model numerics (``mpm_nparticle``, ``mpm_grid_shape``, ``mpm_nneighbor``, and ``mpm_ngroup`` with
``mpm_fiber_materials`` for fibers). ``sim.solver('mpm')`` reads the declared fields, writes a new
frame and resets environments.

Operators of the elastic advance are switched on with ``Options`` fields; each value is an operator
name or ``ops.Use(name, **constants)`` (an operator whose glue declares constants takes ``ops.Use`` with
all of them; a bare name is refused):

transfer        the particle-grid transfer, in place of trilinear PIC: ``mpm_affine_transfer``
                (affine velocity carried to the grid and fitted back into ``affine``),
                ``ops.Use('mpm_flip_transfer', flip_ratio=...)`` (PIC/FLIP blend of the gather,
                and the advection),
                ``mpm_adaptive_transfer`` (PIC/FLIP blend chosen per particle from the grid change),
                ``mpm_particle_domain`` (finite particle boxes: their stencil and deposit in place of
                the trilinear one, under every other stage; any width that holds the boxes),
                ``mpm_convected_domain`` (particle domains convected by F: the averaged quadratic
                stencil of their eight corners and its deposit, under every other stage, 216);
                transfers that advance the whole step force-free, with their own stencil, in place
                of every other stage (no other step field, no boundary plane; ``mpm_nneighbor`` is
                the stencil width): ``mpm_domain_transfer`` (quadratic PIC renormalized at the grid
                edges, 27), ``mpm_mixed_boundary`` (quadratic APIC with periodic and bounded axes,
                27), ``mpm_periodic_transfer`` (quadratic APIC with periodic axes, counting the
                wraps, 27), ``mpm_moving_grid`` (quadratic APIC on a grid moving with a rigid frame,
                27), ``mpm_moving_domain`` (finite particle boxes on that moving grid, any width
                that holds them), ``mpm_grid_recenter`` (quadratic APIC on a grid window that
                follows the particles, 27), ``mpm_active_grid`` (PIC on a sparse table of the
                touched nodes of each material, with the stencil of ``mpm_domain_transfer``, 27)
stress          the stress model, in place of ``mpm_stress_scatter``: ``mpm_fluid_stress``,
                ``mpm_thermoelastic``, ``mpm_aniso_expansion``, ``mpm_yield_fluid``,
                ``mpm_phase_stress``, ``mpm_gas_energy``, ``mpm_deviatoric_plasticity``,
                ``mpm_damage``, ``mpm_cyclic_material``, ``mpm_frictional_yield``,
                ``mpm_viscoelastic_history``, ``mpm_thermo_relaxation``, ``mpm_thermo_visco``,
                ``mpm_solutal_strain``
force_terms     run after the stress model, before the grid solve: ``mpm_volume_plastic``,
                ``mpm_spatial_load``, ``mpm_pressure_work``, ``mpm_surface_traction`` (add to the
                grid force);
                ``mpm_plastic_heat`` (heat from the plastic work of
                ``mpm_deviatoric_plasticity``, needs it); ``mpm_interface_dissipation`` (heat from
                the drag between material phases; only with the PIC transfer)
grid_solve      one grid velocity field per material phase after ``mpm_grid_update``:
                ``mpm_multimaterial`` (two materials, Coulomb contact along a given normal),
                ``mpm_phase_exchange`` (any number of phases, frictional exchange along the mass
                gradients), ``mpm_porosity_evolution`` (porous solid and pore fluid, implicit Darcy
                drag; porosity from J); the boundary, the gather and the F update then act per phase; only with
                the PIC transfer, without velocity terms and with ``mpm_deformation_update``
velocity_terms  change the grid velocity after the boundary: ``mpm_viscous_stress``,
                ``mpm_velocity_constraints``, ``mpm_porous_region``
particle_terms  change the gathered particle velocity before the advection:
                ``mpm_return_energy_limit``
gradient        the velocity gradient and F update, in place of ``mpm_deformation_update``:
                ``mpm_gradient_fit``

Any of them makes the advance the host composition of ``neuron_sim.mpm.wiring.advance``, which runs
on the host, on devices ``'cpu'`` and ``'simulator'`` (attach refuses it on ``'trainium'``). The
glue of each operator, in ``neuron_sim.mpm.wiring``, says what it reads and writes. A stage whose
operator has an array-level device entry launches it on the Sim's device (``advance.Step.device``: its
kernel on ``'simulator'``): ``mpm_affine_transfer`` (deposit and fit), ``mpm_active_grid``,
``mpm_aniso_expansion``, ``mpm_convected_domain``, ``mpm_cyclic_material``, ``mpm_damage``,
``mpm_domain_transfer``, ``mpm_gas_energy``, ``mpm_grid_recenter`` (not its advection),
``mpm_mixed_boundary``, ``mpm_particle_domain``, ``mpm_periodic_transfer``, ``mpm_plastic_heat``,
``mpm_porosity_evolution``, ``mpm_pressure_work``, ``mpm_return_energy_limit``,
``mpm_solutal_strain``, ``mpm_thermo_relaxation``, ``mpm_thermo_visco``, ``mpm_thermoelastic``,
``mpm_velocity_constraints`` and ``mpm_viscoelastic_history``; the others run their NumPy references.

``Options(terms=...)`` names operators that run after every step, on the stencil of the step just
taken, on the host, on every device (on ``'trainium'`` they read the MPM frame from the resident batch
and write it back). ``mpm_heat_transfer``, ``mpm_directional_heat``, ``mpm_gap_conductance``,
``mpm_contact_heat_network``, ``mpm_radiative_boundary``, ``mpm_combined_heat_boundary``,
``mpm_convective_heat``, ``mpm_source_boundary_path``, ``mpm_thermal_subcycle``,
``mpm_thermal_boundary``, ``mpm_species_transport`` and ``mpm_species_partition`` launch their operators
on the Sim's device (their kernels on ``'simulator'`` and ``'trainium'``); the other terms run their NumPy
references:

after           heat terms on the particle temperature: ``mpm_heat_transfer``,
                ``mpm_directional_heat``, ``mpm_gap_conductance``, ``mpm_contact_heat_network``,
                ``mpm_radiative_boundary``; heat terms on the particle enthalpy, with melting and
                freezing: ``mpm_phase_enthalpy``, ``mpm_combined_heat_boundary``,
                ``mpm_convective_heat``, ``mpm_moving_heat``, ``mpm_source_boundary_path``,
                ``mpm_thermal_subcycle``; on the internal energy: ``mpm_thermal_boundary``; on the
                species fraction: ``mpm_species_transport``, ``mpm_species_partition``; particle
                sources and sinks, which fill and empty slots of the frame: ``mpm_inlet_spawn``,
                ``mpm_thermal_inlet``, ``mpm_open_port``, ``mpm_recirculation`` (one of the last two);
                on the deformation gradient: ``mpm_volume_projection`` (det F blended toward the
                volume ratio of the grid, per material; ``ops.Use(..., strength=...)``)

``sim.query(name, ...)`` computes from the state of the last step:

query           ``mpm_grid_transfer`` (the step's grid moved to a 2:1 finer or coarser level and
                sampled at the particles), ``mpm_angular_ledger`` (angular momentum of the particles
                and the grid before and after the step; ``start`` is the frame read before the
                step), ``mpm_boundary_reactions`` (impulse, power and moment of each boundary plane,
                attributed to particles and materials)

``sim.tool(name, ...)`` works on the attached frame on the host and installs the result for the next
step (on ``'trainium'`` the frame is read from and written into the resident batch;
``mpm_shard_layout``, ``scene_mpm_boundary`` and the checkpoint of ``mpm_base_restart`` only read it):

tool            checkpoint and restore of the frame without added state: ``mpm_base_restart``
                (``action='checkpoint'`` or ``'restore'``; refused while operators with added
                state are attached); a point set packed into the frame: ``mpm_scene_layout``; particle
                resampling, which replaces the frame and carries the attached per-particle fields
                along the lineage (``temperature`` through ``mpm_thermal_remesh``):
                ``mpm_cell_resample``, ``mpm_joint_resample``, ``mpm_particle_refine``,
                ``mpm_material_coarsen``, ``mpm_affine_resample``, ``mpm_frame_remesh``,
                ``mpm_fiber_remesh`` (``fibers=True`` only; exactly one of ``split=`` or ``merge=``);
                ``mpm_history_remap`` (material history
                moved between slots); tables that leave the frame as it is: ``mpm_shard_layout`` (row
                map of the batch onto one shard, for every advance: the elastic and fiber advances
                and the host composition, with the added state and the time the host stages
                read), ``scene_mpm_boundary`` (boundary tables of the attached grid)

Operators that need state beyond the base frame add it to the frame (``Options(added=...)`` gives
its initial arrays; ``sim.solver('mpm')`` reads and writes it; the step carries it unchanged except
where a selected in-step operator writes it, and those run in the host advance, which attach refuses on
device ``'trainium'``):

material_id           material (phase) index of each particle: ``mpm_multimaterial``,
                      ``mpm_phase_exchange``, ``mpm_gap_conductance``,
                      ``mpm_contact_heat_network``, ``mpm_combined_heat_boundary``,
                      ``mpm_moving_heat``, ``mpm_source_boundary_path``,
                      ``mpm_frictional_yield``, ``mpm_interface_dissipation``,
                      ``mpm_viscoelastic_history``, ``mpm_thermo_relaxation``, ``mpm_thermo_visco``,
                      ``mpm_species_transport``, ``mpm_species_partition``, ``mpm_solutal_strain``,
                      ``mpm_porosity_evolution``
temperature           particle temperature, K: the heat terms, ``mpm_thermal_inlet``, ``mpm_thermoelastic``,
                      ``mpm_aniso_expansion``, ``mpm_yield_fluid``,
                      ``mpm_interface_dissipation``, ``mpm_thermo_relaxation``,
                      ``mpm_thermo_visco``; the enthalpy terms write it
reference_axes        material axes in the reference configuration: ``mpm_directional_heat``,
                      ``mpm_aniso_expansion``, ``mpm_thermo_visco``
contact_heat_history  cumulative contact heat per node and material pair: ``mpm_contact_heat_network``
enthalpy              total particle enthalpy, J: the enthalpy terms, ``mpm_thermal_inlet``,
                      ``mpm_phase_stress``
liquid_fraction       liquid fraction recovered from the enthalpy: the enthalpy terms with a phase
                      interval, ``mpm_phase_stress``
specific_energy       internal energy per mass, J/kg: ``mpm_thermal_boundary``,
                      ``mpm_gas_energy``, ``mpm_pressure_work``, ``mpm_plastic_heat``
subcycle_history      heat received in the thermal substeps, J: ``mpm_thermal_subcycle``
reference_gradient,   deformation gradient at solidification and whether it is set:
has_reference         ``mpm_phase_stress``
previous_volume_ratio J at the start of the previous step: ``mpm_pressure_work``
plastic_strain        plastic strain tensor: ``mpm_deviatoric_plasticity``, ``mpm_plastic_heat``
equivalent_plastic_strain  accumulated equivalent plastic strain: ``mpm_deviatoric_plasticity``
damage_energy         peak tensile energy density: ``mpm_damage``
cyclic_previous, ...  the reversal history (``cyclic_previous``, ``cyclic_direction``,
                      ``cyclic_reversal``, ``cyclic_last_amplitude``, ``cyclic_sum_squared``,
                      ``cyclic_damage``): ``mpm_cyclic_material``
plastic_shear,        accumulated plastic shear, the corrected stress the next trial starts from
trial_stress,         and the elastic stress of the last step: ``mpm_frictional_yield``
elastic_stress
internal_strain       strain history of the Maxwell branch: ``mpm_viscoelastic_history``
branch_strain,        strain history of each Maxwell branch and the temperature-shifted clock:
reduced_time          ``mpm_thermo_relaxation``, ``mpm_thermo_visco``
species_fraction      mass fraction of the dissolved species: ``mpm_species_transport``,
                      ``mpm_species_partition``, ``mpm_solutal_strain``
reference_area        oriented reference surface area of each particle: ``mpm_surface_traction``
porosity              porosity of the solid particles: ``mpm_porosity_evolution``
inlet_remaining,      mass not yet released and next sample of each inlet: ``mpm_inlet_spawn``
inlet_cursor
thermal_inlet_*       stock mass and enthalpy, next sample, source generation and stock material of
                      each thermal inlet: ``mpm_thermal_inlet``
port_start_position,  position at the start of the step, refills per slot and last settled step:
port_generation,      ``mpm_open_port``, ``mpm_recirculation``
port_last_step
port_remaining        particles requested at each open port and not yet placed: ``mpm_open_port``
recirculation_*       the return queue (particle record, identity, due step, faces, momentum):
                      ``mpm_recirculation``
frame_origin,         position and orientation of the moving grid at the start of the step:
frame_quat            ``mpm_moving_grid``, ``mpm_moving_domain``
half_axes             half-axis columns of each particle's box: ``mpm_moving_domain``
reference_half_axes   reference half-axis columns of each particle's domain: ``mpm_convected_domain``
origin_cell           lattice cell of the grid window: ``mpm_grid_recenter``
crossings             periodic wraps of each particle per axis: ``mpm_periodic_transfer``
half_width            half widths of each particle's box: ``mpm_particle_domain``
active_key,           the active node table (material and node of each row), its live rows and the
active_count,         rows of the previous table no longer touched: ``mpm_active_grid`` (and
active_revoked        ``material_id``)
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.mpm.core import mpm_step_state, step_mpm, step_mpm_fiber
from neuron_sim.mpm.core.mpm_wide_step import static as mpm_wide_step
from neuron_sim.mpm.wiring import advance
from neuron_sim.mpm.wiring import state as added_state
from neuron_sim.mpm.wiring import (
    mpm_affine_transfer, mpm_flip_transfer, mpm_inlet_spawn, mpm_multimaterial, mpm_open_port, mpm_phase_exchange,
    mpm_recirculation, mpm_thermal_inlet,
)
from neuron_sim.mpm.wiring import (
    mpm_adaptive_transfer, mpm_convected_domain, mpm_domain_transfer, mpm_grid_recenter, mpm_mixed_boundary,
    mpm_moving_domain, mpm_moving_grid, mpm_periodic_transfer,
)
from neuron_sim.mpm.wiring import mpm_active_grid, mpm_grid_transfer, mpm_particle_domain
from neuron_sim.mpm.wiring import (
    mpm_affine_resample, mpm_angular_ledger, mpm_base_restart, mpm_boundary_reactions, mpm_cell_resample,
    mpm_fiber_remesh, mpm_frame_remesh, mpm_history_remap, mpm_joint_resample, mpm_material_coarsen,
    mpm_particle_refine, mpm_scene_layout, mpm_shard_layout, mpm_volume_projection, scene_mpm_boundary,
)
from neuron_sim.mpm.wiring import (
    mpm_aniso_expansion, mpm_combined_heat_boundary, mpm_contact_heat_network, mpm_convective_heat,
    mpm_cyclic_material, mpm_damage, mpm_deviatoric_plasticity, mpm_directional_heat, mpm_fluid_stress,
    mpm_frictional_yield, mpm_gap_conductance, mpm_gas_energy, mpm_gradient_fit, mpm_heat_transfer,
    mpm_interface_dissipation, mpm_moving_heat, mpm_phase_enthalpy, mpm_phase_stress, mpm_plastic_heat,
    mpm_porosity_evolution, mpm_porous_region, mpm_pressure_work, mpm_radiative_boundary, mpm_return_energy_limit,
    mpm_solutal_strain, mpm_source_boundary_path, mpm_spatial_load, mpm_species_partition, mpm_species_transport,
    mpm_surface_traction, mpm_thermal_boundary, mpm_thermal_subcycle, mpm_thermo_relaxation, mpm_thermo_visco,
    mpm_thermoelastic, mpm_velocity_constraints, mpm_viscoelastic_history, mpm_viscous_stress, mpm_volume_plastic,
    mpm_yield_fluid,
)
from neuron_sim.runtime import attach, step_extension
from neuron_sim.runtime.attach import Attachment, Stage
from neuron_sim.runtime.plan import Implementation, StepExtension
from neuron_sim.types import Binding

__all__ = ['OPERATORS', 'TOOL_CALL', 'Options', 'Solver', 'layout']


def _state(*names):
    """Row sources of an after term: the named fields of the MPM frame."""
    return {name: f'state.{name}' for name in names}


def _frame(*names):
    """Row sources of an after term: the simulation and the named fields of the MPM frame."""
    return {'sim': 'sim', **_state(*names)}


_STENCIL = ('particle_mass', 'temperature', 'particle_valid', 'node_index', 'weight', 'neighbor_valid')
_SLOTS = ('particle_valid', 'node_index', 'weight', 'neighbor_valid')
_PHASE = ('specific_heat', 'solidus', 'liquidus', 'latent_heat')
_FACES = ('area', 'flux', 'convection', 'ambient', 'fixed', 'fixed_temperature')
_SOURCES = ('start', 'velocity', 'radius', 'power', 'material_mask')
_ENTHALPY = {'enthalpy': 'state.enthalpy', 'temperature': 'state.temperature'}
_MELT = {**_ENTHALPY, 'liquid_fraction': 'state.liquid_fraction'}

OPERATORS = {
    'mpm_batch_state': Stage('step'),
    'mpm_deformation_update': Stage('step'),
    'mpm_elastic_step': Stage('step'),
    'mpm_fiber_batch': Stage('step', option='fibers', value=True),
    'mpm_fiber_step_entry': Stage('step', option='fibers', value=True),
    'mpm_fiber_stress': Stage('step', option='fibers', value=True),
    'mpm_grid_boundary': Stage('step'),
    'mpm_grid_to_particle': Stage('step'),
    'mpm_grid_update': Stage('step'),
    'mpm_layout': Stage('step'),
    'mpm_particle_advection': Stage('step'),
    'mpm_particle_grid': Stage('step'),
    'mpm_particle_to_grid': Stage('step'),
    'mpm_resident': Stage('step', option='fibers', value=False),
    'mpm_state_layout': Stage('step'),
    'mpm_step_entry': Stage('step', option='fibers', value=False),
    'mpm_step_state': Stage('step'),
    'mpm_stress_scatter': Stage('step'),
    'step_mpm': Stage('step', option='fibers', value=False),
    'step_mpm_fiber': Stage('step', option='fibers', value=True),
    'mpm_active_grid': Stage('step', option='transfer', value='mpm_active_grid'),
    'mpm_adaptive_transfer': Stage('step', option='transfer', value='mpm_adaptive_transfer'),
    'mpm_affine_resample': Stage('tool', reads={'sim': 'sim'}, entry=mpm_affine_resample.run),
    'mpm_affine_transfer': Stage('step', option='transfer', value='mpm_affine_transfer'),
    'mpm_angular_ledger': Stage(
        'query', reads={'sim': 'sim', 'position': 'state.particle_position', 'velocity': 'state.particle_velocity',
                        'affine': 'state.affine', 'mass': 'state.particle_mass', 'valid': 'state.particle_valid',
                        **_state('node_index', 'weight', 'neighbor_valid', 'grid_position', 'grid_mass',
                                 'grid_momentum', 'grid_velocity'),
                        'reference': 'const.reference', 'start': 'const.start'},
        entry=mpm_angular_ledger.run),
    'mpm_aniso_expansion': Stage('step', option='stress', value='mpm_aniso_expansion'),
    'mpm_base_restart': Stage(
        'tool', reads={'sim': 'sim', 'action': 'const.action'}, entry=mpm_base_restart.run),
    'mpm_boundary_reactions': Stage(
        'query', reads={**_frame('grid_position', 'grid_mass', 'free_velocity', 'point', 'normal', 'wall_velocity',
                                 'distance', 'friction', 'enabled', 'particle_mass', 'node_index', 'weight',
                                 'particle_valid', 'neighbor_valid'), 'opt': 'model.opt'},
        entry=mpm_boundary_reactions.run),
    'mpm_cell_resample': Stage('tool', reads={'sim': 'sim'}, entry=mpm_cell_resample.run),
    'mpm_combined_heat_boundary': Stage(
        'after', reads={**_state('particle_mass', 'material_id', 'enthalpy', *_SLOTS), 'device': 'device'},
        writes=_MELT,
        constants=(*_PHASE, 'heat', 'fixed', 'fixed_temperature'), entry=mpm_combined_heat_boundary.run),
    'mpm_contact_heat_network': Stage(
        'after', reads={**_frame(*_STENCIL, 'material_id', 'contact_heat_history'), 'device': 'device'},
        writes={'temperature': 'state.temperature', 'contact_heat_history': 'state.contact_heat_history'},
        constants=('specific_heat', 'resistance', 'rounds', 'conductance'), entry=mpm_contact_heat_network.run),
    'mpm_convected_domain': Stage('step', option='transfer', value='mpm_convected_domain'),
    'mpm_convective_heat': Stage(
        'after', reads={**_frame('particle_mass', 'enthalpy', *_SLOTS), 'device': 'device'}, writes=_MELT,
        constants=('specific_heat', 'area', 'ambient', 'convection', 'solidus', 'liquidus', 'latent_heat'),
        entry=mpm_convective_heat.run),
    'mpm_cyclic_material': Stage('step', option='stress', value='mpm_cyclic_material'),
    'mpm_damage': Stage('step', option='stress', value='mpm_damage'),
    'mpm_deviatoric_plasticity': Stage('step', option='stress', value='mpm_deviatoric_plasticity'),
    'mpm_directional_heat': Stage(
        'after', reads={**_frame(*_STENCIL, 'weight_gradient', 'deformation_gradient', 'reference_volume',
                                 'reference_axes'), 'device': 'device'},
        writes={'temperature': 'state.temperature'}, constants=('specific_heat', 'conductivity'),
        entry=mpm_directional_heat.run),
    'mpm_domain_transfer': Stage('step', option='transfer', value='mpm_domain_transfer'),
    'mpm_fiber_remesh': Stage('tool', reads={'sim': 'sim'}, entry=mpm_fiber_remesh.run),
    'mpm_flip_transfer': Stage('step', option='transfer', value='mpm_flip_transfer'),
    'mpm_fluid_stress': Stage('step', option='stress', value='mpm_fluid_stress'),
    'mpm_frame_remesh': Stage('tool', reads={'sim': 'sim'}, entry=mpm_frame_remesh.run),
    'mpm_frictional_yield': Stage('step', option='stress', value='mpm_frictional_yield'),
    'mpm_gap_conductance': Stage(
        'after', reads={**_frame(*_STENCIL, 'material_id'), 'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('specific_heat', 'nmaterial', 'interface', 'gap', 'area', 'gap_conductivity',
                   'contact_coefficient', 'thickness', 'conductivity'),
        entry=mpm_gap_conductance.run),
    'mpm_gas_energy': Stage('step', option='stress', value='mpm_gas_energy'),
    'mpm_gradient_fit': Stage('step', option='gradient', value='mpm_gradient_fit'),
    'mpm_grid_recenter': Stage('step', option='transfer', value='mpm_grid_recenter'),
    'mpm_grid_transfer': Stage(
        'query', reads={**_frame('grid_position', 'grid_mass', 'grid_momentum', 'grid_velocity', 'particle_position',
                                 'particle_valid'), 'to_fine': 'const.to_fine'},
        entry=mpm_grid_transfer.run),
    'mpm_heat_capacity_curve': Stage(
        'standalone', reason='enthalpy-temperature curve of a material, called by mpm_source_boundary_path, '
                             'mpm_thermal_inlet and mpm_thermal_remesh and by the MPM heat couplings of '
                             'ns.coupling'),
    'mpm_heat_transfer': Stage(
        'after', reads={**_frame(*_STENCIL), 'device': 'device'}, writes={'temperature': 'state.temperature'},
        constants=('specific_heat', 'conductance', 'boundary_power', 'fixed', 'fixed_temperature'),
        entry=mpm_heat_transfer.run),
    'mpm_history_remap': Stage('tool', reads={'sim': 'sim'}, entry=mpm_history_remap.run),
    'mpm_inlet_spawn': Stage(
        'after', reads={'sim': 'sim'}, constants=('mass_rate', 'template', 'samples'), entry=mpm_inlet_spawn.run),
    'mpm_interface_dissipation': Stage('step', option='force_terms', value=('mpm_interface_dissipation',)),
    'mpm_joint_resample': Stage('tool', reads={'sim': 'sim'}, entry=mpm_joint_resample.run),
    'mpm_material_coarsen': Stage('tool', reads={'sim': 'sim'}, entry=mpm_material_coarsen.run),
    'mpm_mixed_boundary': Stage('step', option='transfer', value='mpm_mixed_boundary'),
    'mpm_moving_domain': Stage('step', option='transfer', value='mpm_moving_domain'),
    'mpm_moving_grid': Stage('step', option='transfer', value='mpm_moving_grid'),
    'mpm_moving_heat': Stage(
        'after', reads={**_frame('particle_position', 'particle_mass', 'volume', 'material_id', 'particle_valid',
                                 'enthalpy'), 'time': 'data.time'},
        writes=_MELT, constants=(*_PHASE, *_SOURCES), entry=mpm_moving_heat.run),
    'mpm_multimaterial': Stage('step', option='grid_solve', value='mpm_multimaterial'),
    'mpm_open_port': Stage(
        'after', reads={'sim': 'sim', 'time': 'data.time'}, constants=('bounds', 'opened', 'template', 'face', 'count'),
        entry=mpm_open_port.run),
    'mpm_particle_domain': Stage('step', option='transfer', value='mpm_particle_domain'),
    'mpm_particle_refine': Stage('tool', reads={'sim': 'sim'}, entry=mpm_particle_refine.run),
    'mpm_periodic_transfer': Stage('step', option='transfer', value='mpm_periodic_transfer'),
    'mpm_phase_enthalpy': Stage(
        'after', reads=_frame('particle_mass', 'enthalpy', *_SLOTS), writes=_MELT,
        constants=(*_PHASE, 'conductance', 'boundary_power'), entry=mpm_phase_enthalpy.run),
    'mpm_phase_exchange': Stage('step', option='grid_solve', value='mpm_phase_exchange'),
    'mpm_phase_stress': Stage('step', option='stress', value='mpm_phase_stress'),
    'mpm_plastic_heat': Stage('step', option='force_terms', value=('mpm_plastic_heat',)),
    'mpm_porosity_evolution': Stage('step', option='grid_solve', value='mpm_porosity_evolution'),
    'mpm_porous_region': Stage('step', option='velocity_terms', value=('mpm_porous_region',)),
    'mpm_pressure_work': Stage('step', option='force_terms', value=('mpm_pressure_work',)),
    'mpm_quadratic_transfer': Stage(
        'standalone', reason='runs in the MPM-rigid coupling step of ns.coupling, not in the MPM advance'),
    'mpm_radiative_boundary': Stage(
        'after', reads={**_frame(*_STENCIL), 'device': 'device'}, writes={'temperature': 'state.temperature'},
        constants=('specific_heat', 'area', 'emissivity', 'ambient', 'exposure'), entry=mpm_radiative_boundary.run),
    'mpm_recirculation': Stage(
        'after', reads={'sim': 'sim', 'time': 'data.time'},
        constants=('bounds', 'inlet', 'delay', 'origin', 'basis', 'velocity', 'capacity'),
        entry=mpm_recirculation.run),
    'mpm_return_energy_limit': Stage('step', option='particle_terms', value=('mpm_return_energy_limit',)),
    'mpm_scene_layout': Stage('tool', reads={'sim': 'sim'}, entry=mpm_scene_layout.run),
    'mpm_shard_layout': Stage(
        'tool', reads={'sim': 'sim', 'physical_envs': 'const.physical_envs', 'mapping': 'const.mapping'},
        entry=mpm_shard_layout.run),
    'mpm_solutal_strain': Stage('step', option='stress', value='mpm_solutal_strain'),
    'mpm_source_boundary_path': Stage(
        'after', reads={**_frame('particle_position', 'particle_mass', 'volume', 'material_id', 'particle_valid',
                                 'enthalpy', 'node_index', 'weight', 'neighbor_valid', 'grid_position'),
                        'time': 'data.time', 'device': 'device'},
        writes=_ENTHALPY,
        constants=('knot_temperature', 'specific_heat', 'reference_temperature', 'reference_enthalpy',
                   'conductance', 'substeps', *_SOURCES, 'fixed', 'fixed_temperature'),
        entry=mpm_source_boundary_path.run),
    'mpm_spatial_load': Stage('step', option='force_terms', value=('mpm_spatial_load',)),
    'mpm_species_partition': Stage(
        'after', reads={**_frame('particle_mass', 'species_fraction', 'material_id', *_SLOTS), 'device': 'device'},
        writes={'species_fraction': 'state.species_fraction'}, constants=('partition_ratio', 'transfer_coefficient'),
        entry=mpm_species_partition.run),
    'mpm_species_transport': Stage(
        'after', reads={**_frame('particle_mass', 'species_fraction', 'material_id', *_SLOTS), 'device': 'device'},
        writes={'species_fraction': 'state.species_fraction'}, constants=('diffusivity', 'exchange'),
        entry=mpm_species_transport.run),
    'mpm_surface_traction': Stage('step', option='force_terms', value=('mpm_surface_traction',)),
    'mpm_thermal_boundary': Stage(
        'after', reads={**_frame('particle_mass', 'specific_energy', *_SLOTS), 'device': 'device'},
        writes={'specific_energy': 'state.specific_energy'}, constants=('specific_heat', 'conductance', *_FACES),
        entry=mpm_thermal_boundary.run),
    'mpm_thermal_inlet': Stage(
        'after', reads={'sim': 'sim', 'time': 'data.time'},
        constants=('mass_rate', 'template', 'samples', 'inlet_temperature', 'arrival_start', 'arrival_stop',
                   'knot_temperature', 'specific_heat', 'reference_temperature', 'reference_enthalpy'),
        entry=mpm_thermal_inlet.run),
    'mpm_thermal_remesh': Stage(
        'standalone', reason='called by the tools mpm_cell_resample, mpm_joint_resample and mpm_particle_refine '
                             'when temperature is attached'),
    'mpm_thermal_subcycle': Stage(
        'after', reads={**_frame('particle_mass', 'enthalpy', *_SLOTS, 'subcycle_history'), 'device': 'device'},
        writes={**_MELT, 'subcycle_history': 'state.subcycle_history'},
        constants=(*_PHASE, 'conductance', 'substeps', 'power', *_FACES), entry=mpm_thermal_subcycle.run),
    'mpm_thermo_relaxation': Stage('step', option='stress', value='mpm_thermo_relaxation'),
    'mpm_thermo_visco': Stage('step', option='stress', value='mpm_thermo_visco'),
    'mpm_thermoelastic': Stage('step', option='stress', value='mpm_thermoelastic'),
    'mpm_velocity_constraints': Stage('step', option='velocity_terms', value=('mpm_velocity_constraints',)),
    'mpm_viscoelastic_history': Stage('step', option='stress', value='mpm_viscoelastic_history'),
    'mpm_viscous_stress': Stage('step', option='velocity_terms', value=('mpm_viscous_stress',)),
    'mpm_volume_plastic': Stage('step', option='force_terms', value=('mpm_volume_plastic',)),
    'mpm_volume_projection': Stage(
        'after', reads=_frame('deformation_gradient', 'volume_ratio', 'reference_volume', 'node_index', 'weight',
                              'particle_valid', 'neighbor_valid'),
        writes={'deformation_gradient': 'state.deformation_gradient', 'volume_ratio': 'state.volume_ratio'},
        constants=('strength',), entry=mpm_volume_projection.run),
    'mpm_yield_fluid': Stage('step', option='stress', value='mpm_yield_fluid'),
    'scene_mpm_boundary': Stage(
        'tool', reads={'sim': 'sim', 'regions': 'const.regions'}, entry=scene_mpm_boundary.run),
}


def layout(sim):
    """Shapes, dtypes and axes of the MPM frame declared by the model of ``sim``.

    Parameters
    ----------
    sim : Sim
        A simulation whose model declares the MPM capacities (its numerics).

    Returns
    -------
    StepLayout
        ``shapes`` and ``dtypes`` of every frame field (environment axis first), ``axes`` (the axis labels
        ``Options.state`` is checked against), ``dimensions`` and the fiber materials. Build
        ``Options(state=...)`` with exactly these fields.

    Raises
    ------
    TypeError
        The simulation's dtype is not float32 or float64.
    """
    return mpm_step_state.build(sim._model, sim._data.nenv, sim._data.dtype)


def _bind_resident(sim):
    if sim._device == 'trn':
        step_mpm._bind_resident(sim._model, sim._data)


# Glue of the step options, by option: {name: glue module}. A glue with CONSTANTS is selected with
# ns.ops.Use(name, **constants); a bare name is refused.
_TRANSFER = MappingProxyType({
    'mpm_active_grid': mpm_active_grid, 'mpm_adaptive_transfer': mpm_adaptive_transfer,
    'mpm_affine_transfer': mpm_affine_transfer, 'mpm_convected_domain': mpm_convected_domain,
    'mpm_domain_transfer': mpm_domain_transfer, 'mpm_flip_transfer': mpm_flip_transfer,
    'mpm_grid_recenter': mpm_grid_recenter, 'mpm_mixed_boundary': mpm_mixed_boundary,
    'mpm_moving_domain': mpm_moving_domain, 'mpm_moving_grid': mpm_moving_grid,
    'mpm_particle_domain': mpm_particle_domain, 'mpm_periodic_transfer': mpm_periodic_transfer,
})
_STRESS = MappingProxyType({
    'mpm_aniso_expansion': mpm_aniso_expansion, 'mpm_cyclic_material': mpm_cyclic_material,
    'mpm_damage': mpm_damage, 'mpm_deviatoric_plasticity': mpm_deviatoric_plasticity,
    'mpm_fluid_stress': mpm_fluid_stress, 'mpm_frictional_yield': mpm_frictional_yield,
    'mpm_gas_energy': mpm_gas_energy, 'mpm_phase_stress': mpm_phase_stress,
    'mpm_solutal_strain': mpm_solutal_strain, 'mpm_thermo_relaxation': mpm_thermo_relaxation,
    'mpm_thermo_visco': mpm_thermo_visco, 'mpm_thermoelastic': mpm_thermoelastic,
    'mpm_viscoelastic_history': mpm_viscoelastic_history, 'mpm_yield_fluid': mpm_yield_fluid,
})
_GRID_SOLVE = MappingProxyType({
    'mpm_multimaterial': mpm_multimaterial, 'mpm_phase_exchange': mpm_phase_exchange,
    'mpm_porosity_evolution': mpm_porosity_evolution,
})
_GRADIENT = MappingProxyType({'mpm_gradient_fit': mpm_gradient_fit})
_FORCE_TERMS = MappingProxyType({
    'mpm_interface_dissipation': mpm_interface_dissipation, 'mpm_plastic_heat': mpm_plastic_heat,
    'mpm_pressure_work': mpm_pressure_work, 'mpm_spatial_load': mpm_spatial_load,
    'mpm_surface_traction': mpm_surface_traction, 'mpm_volume_plastic': mpm_volume_plastic,
})
_VELOCITY_TERMS = MappingProxyType({
    'mpm_porous_region': mpm_porous_region, 'mpm_velocity_constraints': mpm_velocity_constraints,
    'mpm_viscous_stress': mpm_viscous_stress,
})
_PARTICLE_TERMS = MappingProxyType({'mpm_return_energy_limit': mpm_return_energy_limit})
_OPTION_GLUE = MappingProxyType({
    'transfer': _TRANSFER, 'stress': _STRESS, 'grid_solve': _GRID_SOLVE, 'gradient': _GRADIENT,
    'force_terms': _FORCE_TERMS, 'velocity_terms': _VELOCITY_TERMS, 'particle_terms': _PARTICLE_TERMS})
INSERTS = MappingProxyType({name: module for table in _OPTION_GLUE.values() for name, module in table.items()})
DEFAULTS = MappingProxyType({
    'transfer': 'pic', 'stress': 'mpm_stress_scatter', 'grid_solve': 'mpm_grid_update',
    'gradient': 'mpm_deformation_update'})
SEQUENCES = ('force_terms', 'velocity_terms', 'particle_terms')
# Tool rows whose call needs exactly one of these keywords: {tool: keywords}. Nothing reads it at run time;
# the operator catalogue shows the call with the first one.
TOOL_CALL = MappingProxyType({'mpm_fiber_remesh': ('split', 'merge')})
SOURCES = ('mpm_inlet_spawn', 'mpm_thermal_inlet', 'mpm_open_port', 'mpm_recirculation')


def _named(item, field='terms'):
    """``(name, constants)`` of a name or an ``ops.Use`` given in the Options field ``field``. Anything else, or an
    ``ops.Use`` whose name is not a string, raises InvalidTypeError (also a TypeError) naming the field, as the
    runtime's terms check does (``attach._selection``)."""
    try:
        return attach._selection('mpm', item)
    except InvalidTypeError as error:
        raise InvalidTypeError(f'mpm Options.{field}: {str(error).partition(": ")[2]}') from None


def _sequence(field, items):
    """The items of the stage field ``field`` (``force_terms``, ``velocity_terms``, ``particle_terms``) as a tuple,
    by the runtime's terms check (``attach.check_terms``): one name or one ``ops.Use`` (no comma), or anything
    that is not a sequence, raises OptionsError (also a ValueError) with the comma hint, a one-pass iterator with
    the ``tuple(...)`` hint; an item that is not a
    name or an ``ops.Use``, or an ``ops.Use`` whose name is not a string, raises InvalidTypeError (also a
    TypeError). Both messages name the field."""
    try:
        return attach.check_terms('mpm', items)
    except InvalidTypeError as error:
        raise InvalidTypeError(f'mpm Options.{field}: {str(error).partition(": ")[2]}') from None
    except OptionsError:
        hint = (f'; write {field}=({items!r},) with the comma' if isinstance(items, (str, ops.Use))
                else f'; write {field}=tuple(...)' if isinstance(items, Iterator) else '')
        raise OptionsError(f'mpm Options.{field}: {field} is a tuple of operator names or ops.Use values, not '
                           f'{type(items).__name__} {items!r}{hint}') from None


def _canonical(name, field='terms'):
    """The operator's own name for any spelling ``ops.get`` accepts (``'mpm.x'``, ``'_x'``); a name no operator
    has raises OptionsError naming ``field``, the Options field the name was given in."""
    try:
        return ops.get(name).name
    except ops.MissingOperator as error:
        raise OptionsError(f'mpm Options.{field}: {error}') from None


def _insert(field, item):
    name, constants = _named(item, field)
    name = _canonical(name, field)
    stage = OPERATORS.get(name)
    if stage is None or stage.mode != 'step' or stage.option != field:
        values = sorted(key for key, row in OPERATORS.items() if row.mode == 'step' and row.option == field)
        if field in DEFAULTS:
            values.insert(0, DEFAULTS[field])
        raise OptionsError(f'mpm Options.{field}: {name!r} is not a value of {field}; expected one of {values}')
    module = INSERTS[name]
    missing = sorted(set(module.CONSTANTS) - set(constants))
    unknown = sorted(set(constants) - set(module.CONSTANTS) - set(module.OPTIONAL))
    if missing or unknown:
        raise OptionsError(f'mpm Options.{field}: {name!r} constants: missing {missing}, unknown {unknown}')
    return advance.Insert(name, module.run, MappingProxyType({**module.OPTIONAL, **constants}),
                          getattr(module, 'WHOLE', False), getattr(module, 'NEIGHBORS', 8),
                          getattr(module, 'DEPOSIT', False))


def _plan(options):
    """The ``advance.Plan`` of the step fields of ``options``; checks every value."""
    single = {}
    for field, default in DEFAULTS.items():
        value = getattr(options, field)
        name, constants = _named(value, field)
        if name == default and not constants:
            continue
        single[field] = _insert(field, value)
    sequences = {}
    for field in SEQUENCES:
        sequences[field] = tuple(_insert(field, item) for item in _sequence(field, getattr(options, field)))
    stress = single['stress'].name if 'stress' in single else DEFAULTS['stress']
    forces = {item.name for item in sequences['force_terms']}
    if 'mpm_plastic_heat' in forces and stress != 'mpm_deviatoric_plasticity':
        raise OptionsError("mpm Options.force_terms: 'mpm_plastic_heat' heats with the plastic strain of the stress "
                           "model; "
                           "it needs stress='mpm_deviatoric_plasticity'")
    if 'mpm_pressure_work' in forces and stress == 'mpm_gas_energy':
        raise OptionsError("mpm Options.force_terms: 'mpm_pressure_work' and stress='mpm_gas_energy' both advance "
                           'specific_energy by the work of the volume change; select one')
    transfer = single.get('transfer')
    if 'mpm_interface_dissipation' in forces and transfer is not None:
        raise OptionsError("mpm Options.force_terms: 'mpm_interface_dissipation' deposits each phase with the "
                           "trilinear stencil "
                           f'of the PIC transfer; not with transfer={transfer.name!r}')
    if transfer is not None and transfer.whole:
        others = [field for field in ('stress', 'grid_solve', 'gradient') if field in single]
        others += [field for field in SEQUENCES if sequences[field]]
        if others:
            raise OptionsError(f'mpm Options.transfer: transfer={transfer.name!r} advances the whole step force-free '
                               'in one '
                               f'call; not with {", ".join(others)}')
    solve = single.get('grid_solve')
    if solve is not None:
        if 'transfer' in single:
            raise OptionsError(f'mpm Options.grid_solve: grid_solve={solve.name!r} gathers each phase with the PIC '
                               'transfer; '
                               f'not with transfer={single["transfer"].name!r}')
        if sequences['velocity_terms']:
            raise OptionsError(f'mpm Options.velocity_terms: velocity_terms change the single grid velocity; not with '
                               f'grid_solve={solve.name!r}, which keeps one velocity per phase')
        if 'gradient' in single:
            raise OptionsError(f'mpm Options.grid_solve: grid_solve={solve.name!r} updates F from each phase\'s '
                               'velocity '
                               f'with mpm_deformation_update; not with gradient={single["gradient"].name!r}')
    return advance.Plan(stress=single.get('stress'), gradient=single.get('gradient'), transfer=single.get('transfer'),
                        grid_solve=solve, **sequences)


def _check_grid(plan, dimensions):
    """Refuse a model whose stencil width or boundary planes the selected transfer cannot use."""
    transfer = plan.transfer
    neighbors = 8 if transfer is None else transfer.neighbors
    name = 'trilinear PIC' if transfer is None else transfer.name
    if dimensions.nparticle and neighbors is not None and dimensions.nneighbor != neighbors:
        raise OptionsError(f'mpm Options.transfer: {name} needs mpm_nneighbor = {neighbors}; the model declares '
                           f'{dimensions.nneighbor}')
    if transfer is not None and transfer.whole and dimensions.nplane:
        raise OptionsError(f'mpm Options.transfer: transfer={transfer.name!r} applies no boundary plane; the model '
                           'declares '
                           f'mpm_nplane = {dimensions.nplane}')


# Rules of stage constants that the operators state (attach.constant): the volume_plastic limits bracket 1, as
# mpm_volume_plastic needs for a particle to take part (it drops a particle whose limits do not, with no error).
_COMPRESSION = ('values in (0, 1]', lambda value: (value > 0) & (value <= 1))
_EXPANSION = ('finite values >= 1', lambda value: np.isfinite(value) & (value >= 1))


def _per_particle(options):
    """``(shape, where)`` of a per-particle stage constant: ``(nenv, nparticle)`` and the active particles of the
    attached frame (``particle_valid``), or ``(None, None)`` when the frame holds no such array."""
    valid = options.state.get('particle_valid') if isinstance(options.state, Mapping) else None
    if valid is None or np.ndim(valid) != 2:
        return None, None
    return np.shape(valid), np.asarray(valid, bool)


def _volume_plastic(sim, options, constants):
    shape, where = _per_particle(options)
    for name, rule in (('compression_limit', _COMPRESSION), ('expansion_limit', _EXPANSION)):
        attach.constant('mpm', 'mpm_volume_plastic', name, constants[name], rule, shape=shape, where=where,
                        env=True, field='force_terms')


def _viscous_stress(sim, options, constants):
    shape, where = _per_particle(options)
    attach.constant('mpm', 'mpm_viscous_stress', 'bulk_viscosity', constants.get('bulk_viscosity', 0),
                    attach.FINITE_NONNEGATIVE, shape=shape, where=where, env=True, field='velocity_terms')


def _return_energy_limit(sim, options, constants):
    budget = attach.constant('mpm', 'mpm_return_energy_limit', 'budget', constants['budget'],
                             attach.FINITE_NONNEGATIVE, ndim=(1, 2), field='particle_terms')
    nenv = sim._data.nenv
    if budget.ndim == 2 and len(budget) != nenv:
        raise OptionsError(f'mpm Options.particle_terms: mpm_return_energy_limit budget: expected a (nmaterial,) '
                           f'table or one row per environment ({nenv}, nmaterial), got shape {budget.shape}')


def _stage_refuse(field, term, name, message):
    raise OptionsError(f'mpm Options.{field}: {term} {name}: {message}')


# Whole numbers (the wirings cast these tables to integers) of at least 0, -1 or 1.
_MATERIAL_ID = ('whole numbers >= 0', lambda value: (value >= 0) & (value == np.floor(value)))
_REGION_MATERIAL = ('whole numbers >= -1 (-1: every material)',
                    lambda value: (value >= -1) & (value == np.floor(value)))
_COUNT = ('a whole number >= 1', lambda value: np.isfinite(value) & (value >= 1) & (value == np.floor(value)))
# >= 0 with +inf allowed (no limit); NaN is refused.
_LIMIT = ('values >= 0', lambda value: value >= 0)


def _per_particle_constants(term, field, options, constants, rules):
    """Check per-particle constants ``{name: (rule, tail)}`` of ``term``: each a scalar or broadcast to
    (nenv, nparticle, *tail), the rule applied on the active particles (``particle_valid``)."""
    shape, where = _per_particle(options)
    for name, (rule, tail) in rules.items():
        if name not in constants:
            continue
        full = None if shape is None else (*shape, *tail)
        mask = None if where is None else where.reshape(where.shape + (1,) * len(tail))
        attach.constant('mpm', term, name, constants[name], rule, shape=full, where=mask, env=True, field=field)


def _regions(sim, term, field, constants, tables):
    """Check the region tables of ``term`` (``tables`` ``{name: (tail, rule)}``): each is one table (region, *tail)
    shared by every environment or one per environment (nenv, region, *tail), all with one region count; the
    rule applies on the enabled regions. Returns ``(nenv, region)`` enabled and the tables broadcast to
    (nenv, region, *tail), by name."""
    nenv, count, first, out = sim._data.nenv, None, None, {}
    for name, (tail, _) in (('enabled', ((), None)), *tables.items()):
        if name not in constants:
            continue
        value = attach.constant('mpm', term, name, constants[name], ndim=(len(tail) + 1, len(tail) + 2),
                                field=field)
        if tuple(value.shape[value.ndim - len(tail):]) != tail:
            _stage_refuse(field, term, name, f'expected a table (region, {", ".join(map(str, tail))}) or '
                                             f'(nenv, region, ...), got shape {value.shape}')
        if value.ndim == len(tail) + 2 and len(value) != nenv:
            _stage_refuse(field, term, name, f'expected one shared table (region, ...) or one per environment '
                                             f'({nenv}, region, ...), got shape {value.shape}')
        regions = value.shape[value.ndim - len(tail) - 1]
        if count is None:
            count, first = regions, name
        elif regions != count:
            _stage_refuse(field, term, name, f'expected {count} regions (as {first} gives), got {regions}')
        out[name] = np.broadcast_to(value, (nenv, regions, *tail))
    if count is None:
        return None, out
    enabled = out.pop('enabled', np.ones((nenv, count))) != 0
    for name, (tail, rule) in tables.items():
        if name in constants and rule is not None:
            attach.constant('mpm', term, name, constants[name], rule, shape=(nenv, count, *tail), env=True,
                            where=enabled.reshape(enabled.shape + (1,) * len(tail)), field=field)
    return enabled, out


def _pressure_work(sim, options, constants):
    """specific_heat finite > 0, thermal_pressure_coefficient, reference_pressure and reference_temperature finite,
    each a scalar or (nenv, nparticle), on the active particles. The operator takes a particle with a bad value
    out of the term with no error (no work, no force), so a bad specific_heat turned the term off."""
    _per_particle_constants('mpm_pressure_work', 'force_terms', options, constants, {
        'specific_heat': (attach.FINITE_POSITIVE, ()), 'thermal_pressure_coefficient': (attach.FINITE, ()),
        'reference_pressure': (attach.FINITE, ()), 'reference_temperature': (attach.FINITE, ())})


def _spatial_load(sim, options, constants):
    """The region tables (region, ...) or (nenv, region, ...) with one region count: center, half_extent,
    region_velocity and acceleration (3,), gradient (3, 3) finite on the enabled regions, half_extent >= 0 there
    (a negative extent made a box that holds nothing); region_material whole numbers >= -1. material: whole
    numbers >= 0 on the active particles, a scalar or (nenv, nparticle)."""
    term, field = 'mpm_spatial_load', 'force_terms'
    _regions(sim, term, field, constants, {
        'center': ((3,), attach.FINITE), 'half_extent': ((3,), attach.FINITE_NONNEGATIVE),
        'region_velocity': ((3,), attach.FINITE), 'acceleration': ((3,), attach.FINITE),
        'gradient': ((3, 3), attach.FINITE), 'region_material': ((), _REGION_MATERIAL)})
    _per_particle_constants(term, field, options, constants, {'material': (_MATERIAL_ID, ())})


def _porous_region(sim, options, constants):
    """The region tables (region, ...) or (nenv, region, ...) with one region count: center, region_velocity (3,)
    finite, half_extent and drag (3,) finite >= 0, rotation (3, 3) orthonormal and right-handed within 16 eps of
    the Sim's precision (the operator's tolerance), each on the enabled regions."""
    term, field = 'mpm_porous_region', 'velocity_terms'
    enabled, tables = _regions(sim, term, field, constants, {
        'center': ((3,), attach.FINITE), 'half_extent': ((3,), attach.FINITE_NONNEGATIVE),
        'rotation': ((3, 3), attach.FINITE), 'region_velocity': ((3,), attach.FINITE),
        'drag': ((3,), attach.FINITE_NONNEGATIVE)})
    if enabled is None or 'rotation' not in tables:
        return
    dtype = np.dtype(sim._data.dtype)
    axes = np.asarray(tables['rotation'], dtype)[enabled]
    tolerance = 16 * np.finfo(dtype).eps
    bad = np.any(np.abs(axes.swapaxes(-1, -2) @ axes - np.eye(3, dtype=dtype)) > tolerance, axis=(-2, -1))
    bad |= np.linalg.det(axes) <= 0
    if bad.any():
        env, region = (int(i[np.argmax(bad)]) for i in np.nonzero(enabled))
        _stage_refuse(field, term, 'rotation', f'expected orthonormal right-handed box axes (within 16 eps of '
                                               f'{dtype}) on the enabled regions; row {env} region {region} is '
                                               f'{axes[np.argmax(bad)].tolist()}')


def _surface_traction(sim, options, constants):
    """pressure finite (a scalar or (nenv, nparticle)), traction finite ((3,) or (nenv, nparticle, 3)), material
    whole numbers >= 0, each on the active particles."""
    _per_particle_constants('mpm_surface_traction', 'force_terms', options, constants, {
        'pressure': (attach.FINITE, ()), 'traction': (attach.FINITE, (3,)), 'material': (_MATERIAL_ID, ())})


def _velocity_constraints(sim, options, constants):
    """enabled (nnode, constraint) or (nenv, nnode, constraint); direction and wall_velocity (constraint, 3),
    (nenv, constraint, 3) or (nenv, nnode, constraint, 3), finite on the enabled constraints, the direction
    nonzero there (the operator refuses a zero direction on an occupied node, for every environment)."""
    term, field = 'mpm_velocity_constraints', 'velocity_terms'
    if 'enabled' not in constants:
        return
    nenv = sim._data.nenv
    enabled = attach.constant('mpm', term, 'enabled', constants['enabled'], ndim=(2, 3), field=field) != 0
    if enabled.ndim == 3 and len(enabled) != nenv:
        _stage_refuse(field, term, 'enabled', f'expected (nnode, constraint) or ({nenv}, nnode, constraint), got '
                                              f'shape {enabled.shape}')
    enabled = np.broadcast_to(enabled, (nenv, *enabled.shape[-2:]))
    for name in ('direction', 'wall_velocity'):
        if name not in constants:
            continue
        value = attach.constant('mpm', term, name, constants[name], ndim=(2, 3, 4), width=3, field=field)
        table = value[:, None] if value.ndim == 3 else value
        try:
            table = np.broadcast_to(table, (*enabled.shape, 3))
        except ValueError:
            _stage_refuse(field, term, name, f'expected (constraint, 3), ({nenv}, constraint, 3) or ({nenv}, nnode, '
                                             f'constraint, 3) for {enabled.shape[-1]} constraints on '
                                             f'{enabled.shape[1]} nodes, got shape {value.shape}')
        bad = enabled & ~np.isfinite(table).all(axis=-1)
        if name == 'direction':
            bad |= enabled & ~np.any(table != 0, axis=-1)
        if bad.any():
            env, node, slot = (int(i) for i in np.argwhere(bad)[0])
            what = 'finite nonzero directions' if name == 'direction' else 'finite values'
            _stage_refuse(field, term, name, f'expected {what} on the enabled constraints; row {env} node {node} '
                                             f'constraint {slot} is {table[env, node, slot].tolist()}')


def _plastic_heat(sim, options, constants):
    """heat_fraction in [0, 1] and specific_heat finite > 0, each a scalar or (nenv, nparticle), on the active
    particles. The operator leaves a particle with specific_heat <= 0 out of the heating with no error."""
    _per_particle_constants('mpm_plastic_heat', 'force_terms', options, constants, {
        'heat_fraction': (attach.UNIT_INTERVAL, ()), 'specific_heat': (attach.FINITE_POSITIVE, ())})


def _interface_dissipation(sim, options, constants):
    """nphase a whole number >= 1; specific_heat finite >= 0 (a scalar or (nenv, nparticle)) on the active
    particles; impulse_limit >= 0 (inf: no limit), a scalar or broadcast to (nenv, nnode)."""
    term, field = 'mpm_interface_dissipation', 'force_terms'
    if 'nphase' in constants:
        attach.constant('mpm', term, 'nphase', constants['nphase'], _COUNT, shape=(), field=field)
    _per_particle_constants(term, field, options, constants, {'specific_heat': (attach.FINITE_NONNEGATIVE, ())})
    if 'impulse_limit' in constants:
        grid = options.state.get('grid_position') if isinstance(options.state, Mapping) else None
        shape = (sim._data.nenv, np.shape(grid)[1]) if np.ndim(grid) == 3 else None
        attach.constant('mpm', term, 'impulse_limit', constants['impulse_limit'], _LIMIT, shape=shape, env=True,
                        field=field)


# {stage operator: check(sim, options, constants)}: the constant checks of the stage inserts (force_terms,
# velocity_terms, particle_terms) whose operators state their rules; Options.attach runs them before anything is
# built. Solver.CONSTANT_CHECKS holds the terms; a stage insert is not a term, and Sim.configure does not change it.
STAGE_CHECKS = MappingProxyType({
    'mpm_volume_plastic': _volume_plastic,
    'mpm_viscous_stress': _viscous_stress,
    'mpm_return_energy_limit': _return_energy_limit,
    'mpm_pressure_work': _pressure_work,
    'mpm_spatial_load': _spatial_load,
    'mpm_porous_region': _porous_region,
    'mpm_surface_traction': _surface_traction,
    'mpm_velocity_constraints': _velocity_constraints,
    'mpm_plastic_heat': _plastic_heat,
    'mpm_interface_dissipation': _interface_dissipation,
})


def _check_stage_constants(sim, options, plan):
    """Run :data:`STAGE_CHECKS` on every selected stage insert of ``plan``; the OptionsError names the operator and
    the constant (and, for a value given per environment, the row)."""
    for item in plan.inserts:
        check = STAGE_CHECKS.get(item.name)
        if check is not None:
            check(sim, options, item.constants)


# Per-particle inputs an active particle needs finite and not negative; lame_lambda only finite (it may be
# negative for a material that widens under tension).
_NONNEGATIVE = ('particle_mass', 'reference_volume', 'shear_modulus', 'bulk_modulus', 'viscosity')
_FINITE = ('lame_lambda',)


def _check_inputs(values, where, error=ValueError):
    """Refuse active particles (``particle_valid`` True) whose mass, reference volume or moduli are negative or
    not finite (``lame_lambda``: not finite). Inactive slots are not checked. ``values`` holds
    ``particle_valid`` and any of the checked fields, environment axis first; a field of another shape or a
    non-real dtype is left to the shape and dtype checks."""
    valid = np.asarray(values['particle_valid'])
    if valid.dtype != np.bool_ or valid.ndim != 2:
        return
    wrong, names = np.zeros(valid.shape[0], bool), []
    for name in (*_NONNEGATIVE, *_FINITE):
        if name not in values:
            continue
        value = np.asarray(values[name])
        if value.shape[:2] != valid.shape or value.dtype.kind != 'f':
            continue
        value = value.reshape(*valid.shape, -1)
        bad = ~np.isfinite(value).all(axis=-1)
        if name in _NONNEGATIVE:
            bad |= (value < 0).any(axis=-1)
        bad &= valid
        if bad.any():
            names.append(name)
            wrong |= bad.any(axis=1)
    if names:
        raise error(f'{where}: active particles (particle_valid) with a negative or non-finite '
                         f'{", ".join(names)} in environments {np.flatnonzero(wrong).tolist()}; a negative mass '
                         'would empty the grid nodes it reaches (lame_lambda only needs to be finite)')


def _host_only(names):
    return NotImplementedError(f'mpm options: {", ".join(names)} run in the host MPM advance (devices '
                               '"cpu" and "simulator"); the trainium advance is the fused elastic PIC '
                               'program')


def _unavailable(names):
    def build(model, G=1):
        raise _host_only(names)

    return build


def _host_advance(base, plan, specs, device):
    """The advance as the host composition of ``plan``, on the ports of ``base`` plus those the glue needs.

    Every added field of the attach (``specs``: those of the step operators and of the terms) is a
    port, so a step operator that reads an optional field (``material_id``) sees it whenever the
    frame carries it, also when only a term attached it. ``device`` (the Sim's) is ``Step.device``.
    """
    added = tuple(spec.name for spec in specs)
    reads = (*base.binding.reads, *(port for item in plan.inserts for port in INSERTS[item.name].READS), *added)
    binding = Binding(base.binding.segment, tuple(dict.fromkeys(reads)),
                      tuple(dict.fromkeys((*base.binding.writes, *added))))
    implementation = Implementation(binding, partial(advance.run, plan=plan, device=device),
                                    _unavailable(plan.operators), host=True)
    return StepExtension(binding, 'advance', base.state + specs, implementation=implementation)


@dataclass(frozen=True)
class Options:
    """MPM advance over a complete frame.

    state           every MPM field, by name, with the shapes and dtypes that ``ns.mpm.layout(sim)`` gives.
    axes            axis labels of ``state``; the layout's own labels when omitted.
    fibers          the fiber advance (``mpm_ngroup`` and ``mpm_fiber_materials`` declared) instead of
                    the elastic one.
    terms           operator names (or ``ops.Use`` values) of the ``before``, ``after`` and ``reset``
                    rows of ``OPERATORS`` to run with every step or after a reset (every device);
                    after every step:
                    ``mpm_heat_transfer``, ``mpm_directional_heat``, ``mpm_gap_conductance``,
                    ``mpm_contact_heat_network``, ``mpm_radiative_boundary``, ``mpm_phase_enthalpy``,
                    ``mpm_combined_heat_boundary``, ``mpm_convective_heat``, ``mpm_moving_heat``,
                    ``mpm_source_boundary_path``, ``mpm_thermal_subcycle``, ``mpm_thermal_boundary``,
                    ``mpm_species_transport``, ``mpm_species_partition``, ``mpm_inlet_spawn``,
                    ``mpm_thermal_inlet``, ``mpm_open_port`` or ``mpm_recirculation`` (not with
                    ``fibers``), ``ops.Use('mpm_volume_projection', strength=...)``.
    transfer        particle-grid transfer: ``'pic'`` (trilinear PIC), ``'mpm_affine_transfer'``,
                    ``ops.Use('mpm_flip_transfer', flip_ratio=...)``, ``'mpm_adaptive_transfer'``; or
                    one that advances the whole step force-free (no other step field, no boundary
                    plane), with the ``mpm_nneighbor`` it needs: ``'mpm_domain_transfer'`` (27),
                    ``ops.Use('mpm_mixed_boundary', periodic=...)`` (27),
                    ``ops.Use('mpm_periodic_transfer', periodic=...)`` (27),
                    ``ops.Use('mpm_moving_grid', velocity=..., omega=...)`` (27),
                    ``ops.Use('mpm_moving_domain', velocity=..., omega=...)`` (any that holds the
                    boxes), ``'mpm_grid_recenter'`` (27), ``ops.Use('mpm_active_grid', capacity=...)``
                    (27); or one whose stencil and deposit replace the trilinear ones under the other
                    stages: ``'mpm_particle_domain'`` (finite particle boxes; any ``mpm_nneighbor`` that
                    holds the boxes), ``'mpm_convected_domain'`` (domains convected by F; 216).
    stress          stress model: ``'mpm_stress_scatter'`` (StVK), ``'mpm_fluid_stress'``,
                    ``ops.Use('mpm_thermoelastic', reference_temperature=..., expansion_coefficient=...)``,
                    ``ops.Use('mpm_aniso_expansion', reference_temperature=...,
                    expansion_coefficient=...)``, ``ops.Use('mpm_yield_fluid', yield_stress=...,
                    plastic_viscosity=..., regularization=..., heat_capacity=...)``,
                    ``ops.Use('mpm_phase_stress', specific_heat=..., solidus=..., liquidus=...,
                    latent_heat=..., liquid_bulk=...)``, ``ops.Use('mpm_gas_energy', specific_heat=...,
                    gamma=...)``, ``ops.Use('mpm_deviatoric_plasticity', yield_stress=...,
                    hardening_modulus=...)``, ``ops.Use('mpm_damage', onset=..., failure=...)``,
                    ``ops.Use('mpm_cyclic_material', reference_direction=..., modulus=..., rate=...)``,
                    ``ops.Use('mpm_frictional_yield', shear_modulus=..., friction=...)``,
                    ``ops.Use('mpm_viscoelastic_history', branch_modulus=..., relaxation_time=...)``,
                    ``ops.Use('mpm_thermo_relaxation', branch_modulus=..., relaxation_time=...,
                    temperature_knots=..., shift_factors=...)``, ``ops.Use('mpm_thermo_visco',
                    branch_modulus=..., relaxation_time=..., temperature_knots=..., shift_factors=...,
                    reference_temperature=..., expansion_coefficient=...)``,
                    ``ops.Use('mpm_solutal_strain', reference_concentration=...,
                    expansion_coefficient=...)``.
    force_terms     operators that run after the stress model, before the grid solve, in order, each
                    an ``ops.Use`` with its constants: ``ops.Use('mpm_volume_plastic',
                    compression_limit=..., expansion_limit=...)``, ``ops.Use('mpm_spatial_load',
                    center=..., half_extent=..., region_velocity=..., acceleration=..., gradient=...,
                    region_material=..., enabled=...)``, ``ops.Use('mpm_pressure_work',
                    specific_heat=..., thermal_pressure_coefficient=...)``,
                    ``ops.Use('mpm_surface_traction', pressure=..., traction=...)`` (add to the grid
                    force), ``ops.Use('mpm_plastic_heat', heat_fraction=..., specific_heat=...)`` (only
                    with ``mpm_deviatoric_plasticity``), ``ops.Use('mpm_interface_dissipation',
                    nphase=..., specific_heat=..., impulse_limit=...)`` (heat the particles; only with
                    the PIC transfer).
    grid_solve      grid velocity solve: ``'mpm_grid_update'``, ``ops.Use('mpm_multimaterial',
                    normal=..., friction=...)``, ``ops.Use('mpm_phase_exchange', nphase=...,
                    friction=...)``, ``ops.Use('mpm_porosity_evolution', reference_porosity=...,
                    reference_permeability=..., porosity_min=..., porosity_max=..., viscosity=...)``
                    (one velocity field per phase of ``material_id``; only with the PIC transfer, no
                    velocity terms and the default gradient).
    velocity_terms  operators that change the grid velocity after the boundary, in order:
                    ``'mpm_viscous_stress'``, ``ops.Use('mpm_velocity_constraints', direction=...,
                    wall_velocity=..., enabled=...)``, ``ops.Use('mpm_porous_region', center=...,
                    half_extent=..., rotation=..., region_velocity=..., drag=..., enabled=...)``.
    particle_terms  operators that change the gathered particle velocity before the advection, in
                    order: ``ops.Use('mpm_return_energy_limit', budget=...)``.
    gradient        velocity gradient and F update: ``'mpm_deformation_update'``, ``'mpm_gradient_fit'``.
    added           initial arrays of the added state fields the selected operators need, by name;
                    fields not given start at their documented initial value:
                    ``material_id`` (int32, 0), ``temperature`` (K, 0), ``reference_axes`` (identity),
                    ``contact_heat_history`` (0; materials = last axis of the ``resistance`` constant),
                    ``enthalpy`` (J, 0), ``liquid_fraction`` (0), ``specific_energy`` (J/kg, 0),
                    ``subcycle_history`` (J, 0), ``reference_gradient`` (identity), ``has_reference``
                    (False), ``previous_volume_ratio`` (the state's ``volume_ratio``),
                    ``plastic_strain`` (0), ``equivalent_plastic_strain`` (0), ``damage_energy`` (Pa,
                    0), ``cyclic_previous``, ``cyclic_direction`` (int32), ``cyclic_reversal``,
                    ``cyclic_last_amplitude``, ``cyclic_sum_squared``, ``cyclic_damage`` (0),
                    ``plastic_shear`` (0), ``trial_stress`` (Pa, 0), ``elastic_stress`` (Pa, 0),
                    ``internal_strain`` (0), ``branch_strain`` (0; branches = last axis of the
                    ``branch_modulus`` constant), ``reduced_time`` (s, 0), ``species_fraction`` (0),
                    ``reference_area`` (0), ``porosity`` (0), ``inlet_remaining`` (kg, 0),
                    ``inlet_cursor`` (int32, 0; inlets = last axis of ``mass_rate``),
                    ``thermal_inlet_remaining_mass`` (kg, 0), ``thermal_inlet_remaining_enthalpy`` (J,
                    0), ``thermal_inlet_cursor``, ``thermal_inlet_generation``,
                    ``thermal_inlet_stock_material`` (int32, 0), ``port_start_position`` (the state's
                    ``particle_position``), ``port_generation`` (int32, 0), ``port_last_step``
                    (int32 per environment, -1), ``port_remaining`` (int32, 0; requests = last axis
                    of ``count``), ``recirculation_*`` (the return queue, ``capacity`` entries:
                    empty; ``recirculation_history`` has one column per history column of the
                    frame record), ``frame_origin`` (m, the state's ``grid_position`` node 0),
                    ``frame_quat`` (identity), ``half_axes`` (m, 0: give it), ``reference_half_axes``
                    (m, 0: give it), ``origin_cell`` (int32 per environment, 0), ``crossings``
                    (int32, 0), ``half_width`` (m, 0: the point limit), ``active_key`` (int32, -1;
                    rows = ``capacity``), ``active_count`` (int32 per environment, 0),
                    ``active_revoked`` (False).

    The constants of an operator (its tables and parameters) are given with ``ops.Use``. A value
    other than the default of ``transfer``, ``stress``, ``grid_solve`` or ``gradient``, or any term,
    makes the advance the host composition of ``neuron_sim.mpm.wiring.advance``: devices
    ``'cpu'`` and ``'simulator'``, not with ``fibers``.

    Partitions per environment: a model that declares the numeric ``mpm_partitions`` above 1 runs the
    wide elastic step (``mpm_wide_step``) on the simulator and trainium, one environment spread over
    that many SBUF partitions. ``scene.build`` declares 128 for a scene whose step does not fit one
    partition; a scene that fits declares nothing and keeps today's step. The attach stores the frame
    with that P (``step_mpm.prepare``). The wide step needs the default elastic advance: no stage,
    term or fibers. cpu ignores the numeric.

    Bricks that keep their order: a model that also declares ``mpm_brick_rows`` and ``mpm_rebucket`` = 1
    (``scene.build`` does, for a scene that fits neither one partition nor one brick) runs the wide step
    with its particles bucketed by brick, and the step moves them between buckets as they travel
    (``mpm_wide_step``). The slots of the frame then do not stay with their particles: ``particle_id``
    says which particle a slot holds. The attach makes it a permutation of ``0 .. nparticle - 1`` in every
    environment: a slot with ``-1`` (empty) gets one of the ids no other slot holds, ascending in slot order;
    an id out of range or held twice is an error. The attach puts the given state in bucket order
    (``mpm_spatial_step.host.repair``);
    :meth:`Solver.read` and :meth:`Solver.write` give and take the per-particle fields in particle
    order (particle ``i`` at index ``i``), so callers never see the slots; a write re-buckets on the
    host. A particle the step could not move is flagged in ``abnormal`` for that step;
    :meth:`Solver.rebucket` re-buckets it on the host. Reset, clone and save/restore carry the slot
    order with the frame, as on every device; cpu runs the same frame in the same slots.

    ``sim.query`` computes ``mpm_grid_transfer``, ``mpm_angular_ledger`` and
    ``mpm_boundary_reactions`` from the last step; ``sim.tool`` runs ``mpm_base_restart``,
    ``mpm_scene_layout``, ``mpm_shard_layout``, ``scene_mpm_boundary``, the resample tools
    (``mpm_cell_resample``, ``mpm_joint_resample``, ``mpm_particle_refine``,
    ``mpm_material_coarsen``, ``mpm_affine_resample``, ``mpm_frame_remesh``, ``mpm_fiber_remesh``)
    and ``mpm_history_remap``. ``mpm_shard_layout`` maps every advance, the host composition and
    the added fields included. With ``mpm_rebucket`` on the simulator and trainium the frame owns
    ``particle_id``: ``mpm_base_restart`` and ``mpm_history_remap`` run, while ``mpm_scene_layout`` and
    the resample tools, which give new identities, raise NotImplementedError. ``mpm_fiber_remesh`` takes exactly one of ``split=`` or ``merge=``.
    The rows marked standalone are parts that other operators call; their reason names the caller.
    """

    state: Mapping
    axes: Mapping | None = None
    fibers: bool = False
    terms: tuple = ()
    transfer: str | ops.Use = 'pic'
    stress: str | ops.Use = 'mpm_stress_scatter'
    force_terms: tuple = ()
    grid_solve: str | ops.Use = 'mpm_grid_update'
    velocity_terms: tuple = ()
    particle_terms: tuple = ()
    gradient: str | ops.Use = 'mpm_deformation_update'
    added: Mapping | None = None

    topic = 'mpm'

    def attach(self, sim):
        """Build the MPM part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The MPM :class:`Solver` handle, the MPM advance (elastic, fiber or host composition) with the
            added state of the selected operators, and the initial frame and added arrays.

        Raises
        ------
        ValueError
            ``state`` or ``axes`` does not match the frame of ``layout(sim)``, a selected operator or its
            constants are invalid, a stage or source is combined with ``fibers``, ``mpm_open_port`` and
            ``mpm_recirculation`` are both selected, an active particle has a negative or non-finite
            ``particle_mass``, ``reference_volume``, ``shear_modulus``, ``bulk_modulus`` or ``viscosity`` or a
            non-finite ``lame_lambda``, the model's ``mpm_nneighbor`` or boundary planes
            do not fit the transfer, or the model declares ``mpm_partitions`` above 1 on the simulator or
            trainium and a stage, term or fibers is selected. ``force_terms``, ``velocity_terms`` or
            ``particle_terms`` given as one name or one ``ops.Use`` (without the comma that makes a tuple), and a
            stage constant outside its operator's range (``mpm_volume_plastic`` ``compression_limit`` in (0, 1]
            and ``expansion_limit`` finite >= 1 on active particles, ``mpm_viscous_stress`` ``bulk_viscosity``
            finite >= 0 on active particles, ``mpm_return_energy_limit`` ``budget`` finite >= 0), raise
            :class:`~neuron_sim.errors.OptionsError`, a ValueError.
        TypeError
            A ``state`` array has the wrong dtype. An item of a stage field, or a stage value, that is not a name
            or an ``ops.Use``, or an ``ops.Use`` whose name is not a string, raises
            :class:`~neuron_sim.errors.InvalidTypeError`, a TypeError.
        NotImplementedError
            A non-default stage on device ``"trainium"``; the host composition runs on devices ``"cpu"``
            and ``"simulator"``.
        """
        # the runtime's terms check, before the terms are read: one name or one ops.Use (no comma) is refused
        # with the comma hint, not read one character at a time; None is no terms
        given = attach.check_terms(self.topic, () if self.terms is None else self.terms)
        frame = layout(sim)
        plan = _plan(self)
        wide = sim._device in ('sim', 'trn') and mpm_wide_step.partitions(sim._model) > 1
        if wide and (self.fibers or plan.operators or given):
            raise OptionsError(f'mpm Options.terms: the model declares {mpm_wide_step.PARTITIONS} = '
                               f'{mpm_wide_step.partitions(sim._model)}, which runs the wide elastic step; it takes '
                               'the default elastic advance, with no stage, term or fibers')
        if self.fibers and plan.operators:
            raise OptionsError(f'mpm Options.fibers: {", ".join(plan.operators)} select stages of the elastic advance; '
                               'not with fibers=True')
        # A selected transfer may need a stencil wider than eight; _check_grid checks the width below.
        base = (step_mpm_fiber.extension(frame) if self.fibers
                else step_mpm.extension(frame, stencil=not plan.operators))
        frame.validate(self.state, frame.axes if self.axes is None else self.axes)
        _check_inputs(self.state, 'mpm Options.state', OptionsError)
        _check_stage_constants(sim, self, plan)
        # Canonical names, so the added state, the source refusals and the constant axes see every spelling.
        terms = tuple((_canonical(name), constants) for name, constants in map(_named, given))
        sources = sorted({name for name, _ in terms} & set(SOURCES))
        if self.fibers and sources:
            raise OptionsError(f'mpm Options.fibers: {", ".join(sources)} fill and empty slots of the elastic frame; '
                               'not with fibers=True')
        if {'mpm_open_port', 'mpm_recirculation'} <= set(sources):
            raise OptionsError("mpm Options.terms: 'mpm_open_port' and 'mpm_recirculation' both settle the box faces; "
                               'select one')
        selected = (*plan.operators, *(name for name, _ in terms))
        constants = {**{item.name: item.constants for item in plan.inserts}, **dict(terms)}
        specs = added_state.specs(selected, constants)
        added = added_state.initial(selected, self.added, sim._model, sim._data.nenv, sim._data.dtype, constants,
                                    frame=self.state)
        solver = Solver(sim, self, frame, added)
        state = self.state
        if solver._bricks is not None:
            state = _bucketed(solver._bricks, frame, state)
        initial = {**state, **added}
        if plan.operators:
            if sim._device == 'trn':
                raise _host_only(plan.operators)
            _check_grid(plan, frame.dimensions)
            return Attachment(solver, extensions=(_host_advance(base, plan, specs, sim._device),), initial=initial)
        if specs:
            base = replace(base, state=base.state + specs)
        if self.fibers:
            return Attachment(solver, extensions=(base,), initial=initial)
        prepare = partial(step_mpm.prepare, device=sim._device) if wide else None
        return Attachment(solver, extensions=(base,), initial=initial, prepare=prepare, finish=_bind_resident)


def _bricks_of(sim):
    """The ``mpm_wide_step.static.Bricks`` of a step that keeps its own bucket order on ``sim``'s device, or None
    (today's step, the wide step without ``mpm_rebucket``, and cpu, which ignores the partitions)."""
    if sim._device in ('sim', 'trn') and mpm_wide_step.rebucketed(sim._model):
        return mpm_wide_step.of(sim._model)
    return None


def _particle_names(frame):
    """The frame fields whose first axis after the environment is the particle."""
    return tuple(name for name, axes in frame.axes.items() if tuple(axes[1:2]) == ('particle',))


def _identities(identity):
    """``identity`` ``(nenv, n)`` as a permutation of ``0 .. n - 1`` in every row, or ValueError.

    A negative id marks an empty slot (the usual frame convention, ``-1``): those slots get the ids no other
    slot of the row holds, in ascending order, in slot order. Every id that is not negative must lie in
    ``0 .. n - 1`` and appear once in its row; those are kept.
    """
    identity = np.asarray(identity)
    out = np.array(identity, dtype=identity.dtype, copy=True)
    expected = np.arange(identity.shape[1])
    for row in out:
        empty = row < 0
        given = row[~empty]
        if given.size != np.unique(given).size or (given.size and given.max() >= row.size):
            raise OptionsError('mpm Options.state: with mpm_rebucket the frame keeps its particles in bucket order, so '
                               'particle_id must hold each of 0 .. nparticle - 1 at most once in every environment '
                               '(-1 for an empty slot)')
        row[empty] = np.setdiff1d(expected, given, assume_unique=True)
    return out


def _bucketed(bricks, frame, state):
    """``state`` with every environment's particles in bucket order (``mpm_spatial_step.host.repair``)."""
    from neuron_sim.mpm.core.mpm_spatial_step import host as spatial

    names = _particle_names(frame)
    out = dict(state)
    out['particle_id'] = _identities(state['particle_id'])
    state = out
    work = {name: np.array(state[name], copy=True) for name in (*names, 'grid_position')}
    repaired, failed = spatial.repair(bricks, work)
    if failed:
        raise OptionsError(f'mpm Options.state: in environments {list(failed)} a brick is home to more active '
                           'particles '
                           f'than a bucket of {bricks.capacity} slots holds; build the scene again (scene.build '
                           'plans the bricks for its particles)')
    if repaired:
        out.update({name: work[name] for name in names})
    return out


class Solver(attach.Solver):
    """Handle of the attached MPM advance: the frame fields and the added state, by name.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('mpm')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The MPM options that were attached.
    layout : StepLayout
        The frame layout (``ns.mpm.layout(sim)``); its shapes and dtypes make up ``fields``.
    added : mapping, optional
        Initial arrays of the added state of the selected operators; their shapes join ``fields``.
    """

    topic = 'mpm'
    OPERATORS = OPERATORS
    OPTION_GLUE = _OPTION_GLUE
    # {term: check(sim, options, constants)}: the constant checks of check_constants (attach and Sim.configure), by
    # the rules of the operators: the face conductance (scalar or xyz) is finite and >= 0.
    CONSTANT_CHECKS = attach.checks('mpm', {
        'mpm_heat_transfer': {'conductance': (attach.FINITE_NONNEGATIVE, {'shape': (3,)})},
    })

    def __init__(self, sim, options, layout, added=None):
        super().__init__(sim, options)
        self.fields = MappingProxyType({
            **{name: (shape[1:], layout.dtypes[name]) for name, shape in layout.shapes.items()},
            **{name: (array.shape[1:], array.dtype) for name, array in (added or {}).items()},
        })
        self._axes = layout.axes if options.axes is None else options.axes
        self._frame = frozenset(layout.shapes)
        # A step that keeps its own bucket order: the slots of the frame move, particle_id says whose they are.
        self._bricks = _bricks_of(sim)
        self._particles = _particle_names(layout) if self._bricks is not None else ()

    def read(self, *fields, env_ids=None):
        """Return a copy of declared MPM fields.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first. With ``mpm_rebucket`` the per-particle fields are in particle
            order (index ``i`` is the particle whose ``particle_id`` is ``i``), whatever slot it sits in.

        Raises
        ------
        ValueError
            A name is not a field.
        """
        names = tuple(dict.fromkeys(fields)) or tuple(self.fields)
        unknown = [name for name in names if name not in self.fields]
        if unknown:
            raise ValueError(f'mpm solver: unknown field {", ".join(unknown)}')
        state = step_extension.read_state(self._sim, self.topic)
        if self._bricks is not None:
            state = self._by_particle(state, names)
        if env_ids is None:
            return {name: state[name] for name in names}
        ids = self._sim._env_ids(env_ids)
        return {name: state[name][ids] for name in names}

    def _by_particle(self, state, names):
        """``state`` with the per-particle fields of ``names`` in particle order: index ``i`` holds the slot whose
        ``particle_id`` is ``i``."""
        identity = np.asarray(state['particle_id'])
        slots = np.argsort(identity, axis=1, kind='stable')
        out = dict(state)
        for name in names:
            if name in self._particles:
                value = np.asarray(state[name])
                out[name] = np.take_along_axis(value, slots.reshape(slots.shape + (1,) * (value.ndim - 2)), axis=1)
        return out

    def _by_slot(self, fields):
        """``fields`` (per-particle fields in particle order) in the current slot order of the frame."""
        identity = np.asarray(step_extension.read_state(self._sim, self.topic)['particle_id'])
        out = dict(fields)
        for name, value in fields.items():
            if name in self._particles:
                out[name] = np.take_along_axis(value, identity.reshape(identity.shape + (1,) * (value.ndim - 2)),
                                               axis=1)
        return out

    def rebucket(self, env_ids=None):
        """Re-bucket on the host the particles the step could not move, for the following steps.

        Only a model whose wide step keeps its own bucket order (``mpm_rebucket``) has buckets; the step moves
        a particle to its new bucket itself, and flags in ``abnormal`` one it could not (it moved farther than
        the step reaches, or its new bucket had no free slot). This puts every such particle in a bucket whose
        bricks reach its stencil, swapping it with an inactive slot (``mpm_spatial_step.host.repair``). A
        no-op for every other model.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to re-bucket; None (default) those with a particle flagged in ``abnormal``.

        Returns
        -------
        tuple of int
            The environments whose slot order changed.

        Raises
        ------
        ValueError
            A brick is home to more active particles than a bucket holds: the scene has outgrown its bricks;
            build it again.
        """
        if self._bricks is None:
            return ()
        from neuron_sim.mpm.core.mpm_spatial_step import host as spatial

        state = step_extension.read_state(self._sim, self.topic)
        if env_ids is None:
            ids = np.flatnonzero(np.asarray(state['abnormal']).reshape(len(state['abnormal']), -1).any(axis=1))
        else:
            ids = self._sim._env_ids(env_ids)
        if not len(ids):
            return ()
        work = {name: np.array(state[name], copy=True) for name in (*self._particles, 'grid_position')}
        repaired, failed = spatial.repair(self._bricks, work, ids)
        if failed:
            raise ValueError(f'mpm solver: in environments {list(failed)} a brick is home to more active particles '
                             f'than a bucket of {self._bricks.capacity} slots holds; build the scene again')
        if repaired:
            attach.write_state(self._sim, **attach.qualified(self._sim, self.topic,
                                                             {name: work[name] for name in self._particles}))
        return repaired

    def write(self, env_ids=None, **fields):
        """Install a new frame for subsequent steps.

        With fibers the frame fields, when any is given, form the complete frame and are exchanged;
        ``env_ids`` are the environments that may receive fresh history. The added state is replaced for
        the whole batch, with or without fibers. Without fibers the given declared fields are replaced
        for the whole batch.

        Parameters
        ----------
        env_ids : sequence of int, optional
            With fibers, the environments that may receive fresh history (only with the frame); without
            fibers it must be None.
        **fields : ndarray
            New values by field name, each of the field's full ``(nenv, ...)`` shape and dtype: with
            fibers the complete frame or none of it, plus any added state; else any declared fields.
            With ``mpm_rebucket`` the per-particle fields are given in particle order, as :meth:`read`
            gives them, ``particle_id`` is not written (the ``particle_id`` :meth:`read` gives,
            ``0 .. nparticle - 1`` in every environment, is accepted and left as it is), and a new position,
            validity or grid re-buckets the particles on the host (as :meth:`rebucket` does) before the frame
            is written.

        Raises
        ------
        ValueError
            A name is not a field, an array has the wrong shape or dtype, an active particle (after the
            write) has a negative or non-finite ``particle_mass``, ``reference_volume``, ``shear_modulus``,
            ``bulk_modulus`` or ``viscosity`` or a non-finite ``lame_lambda``, (with fibers) the frame is
            not a valid exchange, ``env_ids`` is given with fibers but no frame field, or (with
            ``mpm_rebucket``) a ``particle_id`` other than the one :meth:`read` gives is written or the new
            positions would put more active particles in a brick than a bucket holds. Nothing is written then.
        NotImplementedError
            ``env_ids`` is given without fibers.
        """
        sim = self._sim
        unknown = [name for name in fields if name not in self.fields]
        if unknown:
            raise ValueError(f'mpm solver: unknown field {", ".join(unknown)}')
        if fields.keys() & {'particle_valid', *_NONNEGATIVE, *_FINITE}:
            checked = {name: fields[name] for name in ('particle_valid', *_NONNEGATIVE, *_FINITE) if name in fields}
            if 'particle_valid' not in checked:
                checked['particle_valid'] = self.read('particle_valid')['particle_valid']
            elif (fields.keys() & {*_NONNEGATIVE, *_FINITE}) != {*_NONNEGATIVE, *_FINITE}:
                current = self.read(*(name for name in (*_NONNEGATIVE, *_FINITE) if name not in fields))
                checked = {**current, **checked}
            _check_inputs(checked, 'mpm solver')
        if self.options.fibers:
            frame = {name: value for name, value in fields.items() if name in self._frame}
            added = {name: value for name, value in fields.items() if name not in self._frame}
            for name, value in added.items():
                tail, dtype = self.fields[name]
                shape = (sim._data.nenv, *tail)
                if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                    raise ValueError(f'mpm solver: {name}: expected shape {shape} and dtype {dtype}')
            if env_ids is not None and not frame:
                raise ValueError('mpm solver: env_ids selects the environments of a frame exchange; '
                                 'give the complete frame')
            if frame:
                reset = None
                if env_ids is not None:
                    reset = np.zeros(sim._data.nenv, dtype=np.bool_)
                    reset[sim._env_ids(env_ids)] = True
                step_mpm_fiber.exchange(sim, frame, self._axes, reset=reset)
            if added:
                attach.write_state(sim, **attach.qualified(sim, self.topic, added))
            return
        if env_ids is not None:
            raise NotImplementedError('mpm solver: write replaces the whole batch; env_ids is not available '
                                      'without fibers')
        if self._bricks is not None:
            if 'particle_id' in fields:
                # read() gives particle_id in particle order: 0 .. nparticle - 1 in every row. That value passes
                # through unchanged (a frame read, edited and written back); any other is refused.
                identity = fields['particle_id']
                tail, dtype = self.fields['particle_id']
                expected = np.broadcast_to(np.arange(tail[0], dtype=dtype), (sim._data.nenv, *tail))
                if (not isinstance(identity, np.ndarray) or identity.shape != expected.shape
                        or not np.array_equal(identity, expected)):
                    raise ValueError('mpm solver: with mpm_rebucket the step moves particles between slots and '
                                     'particle_id says which particle a slot holds; it is not written (only the '
                                     'particle_id read() gives, 0 .. nparticle - 1 in every environment, is '
                                     'accepted and left as it is)')
                fields = {name: value for name, value in fields.items() if name != 'particle_id'}
            for name in fields.keys() & set(self._particles):
                tail, dtype = self.fields[name]
                shape = (sim._data.nenv, *tail)
                if not isinstance(fields[name], np.ndarray) or fields[name].shape != shape:
                    raise ValueError(f'mpm solver: {name}: expected shape {shape} and dtype {dtype}')
            fields = self._by_slot(fields)
            if fields.keys() & {'particle_position', 'particle_valid', 'grid_position'}:
                fields = self._rebucketed(fields)
        attach.write_state(sim, **attach.qualified(sim, self.topic, fields))

    def _rebucketed(self, fields):
        """``fields`` (in slot order) plus every per-particle field re-bucketed on the host for the new positions.

        The re-bucketing runs on a copy of the current frame with ``fields`` in place, before anything is
        written, so a refused write leaves the frame as it was.

        Raises
        ------
        ValueError
            A brick would be home to more active particles than a bucket holds.
        """
        from neuron_sim.mpm.core.mpm_spatial_step import host as spatial

        state = step_extension.read_state(self._sim, self.topic)
        work = {name: np.array(fields[name] if name in fields else state[name], copy=True)
                for name in (*self._particles, 'grid_position')}
        repaired, failed = spatial.repair(self._bricks, work)
        if failed:
            raise ValueError(f'mpm solver: in environments {list(failed)} a brick is home to more active particles '
                             f'than a bucket of {self._bricks.capacity} slots holds; nothing is written')
        if not repaired:
            return fields
        return {**fields, **{name: work[name] for name in self._particles}}

    def reset(self, env_ids=None):
        """Restore environments to their initial state, the declared MPM frame and added state included.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.
        """
        step_extension.reset(self._sim, env_ids)
