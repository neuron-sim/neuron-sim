"""FEM options and solver handle: the tetrahedral advance with elastic loads or mixed material history.

``Options(mesh, state)`` declares the advance over a shared tetrahedral mesh and an environment-first
FEM state record (``ns.fem.FemData``). ``history=True`` selects the mixed viscoelastic and J2
advance instead of the elastic one with body loads. ``sim.solver('fem')`` reads the declared fields,
writes the body acceleration and other declared fields, and resets environments.

What can be switched on (``Options`` lists the constants of each):

- ``terms``, before every step, each adding its nodal force to ``external_force``:
  ``fem_active_fiber`` (activation toward a control along a fiber), ``fem_cavity_pressure`` (polytropic
  gas in closed cavities), ``fem_fiber`` (passive tension-only fibers), ``fem_foundation`` (spring and
  dashpot support over a surface), ``fem_hydrostatic_face`` (still-liquid pressure),
  ``fem_interface_tie`` (spring and dashpot ties between paired surface points),
  ``fem_pressure_tangent`` (follower pressure), ``fem_rayleigh_loss`` (Rayleigh damping force),
  ``fem_region_pressure`` (volume penalty per region), ``fem_rotating_frame`` (moving-frame loads),
  ``fem_surface_drag`` (quadratic fluid drag), ``fem_surface_energy`` (surface tension),
  ``fem_surface_load`` (pressure and traction).
- ``terms``, after every step, each writing ``temperature``: ``fem_aniso_conduction``,
  ``fem_damping_heat``, ``fem_heat_transfer``, ``fem_implicit_heat``, ``fem_interface_heat``,
  ``fem_open_interface_heat`` (conductance falling as the interface opens or is damaged),
  ``fem_phase_enthalpy`` (melting and freezing through the carried enthalpy), ``fem_relaxation_heat``
  (Maxwell branch relaxation and its heat), ``fem_surface_convection``, ``fem_surface_radiation``,
  ``fem_thermal_boundary``, ``fem_volume_heat`` (sources, conduction and surface convection),
  ``fem_thermoelastic_work`` (its thermal stress force
  goes into ``external_force`` for the next step), ``fem_chamber_heat`` (gas energy, wall heat; the gas
  pressure load goes into ``external_force`` for the next step), ``fem_plastic_heat`` (heat of the J2
  plastic work; ``history=True`` only).
- ``sim.query``: ``fem_stable_step``, ``fem_heat_step_budget``, ``fem_stress_recovery``.
- ``sim.tool``: ``fem_restart``, ``fem_shard_layout``.
- ``stress``, in place of the StVK stress of the elastic advance: ``fem_thermal_strain``,
  ``fem_directional_expansion``, ``fem_prestrain``, ``fem_creep``, ``fem_thermal_creep``.
- ``nodal``, in place of the node update of the elastic advance: ``fem_prescribed_motion``,
  ``fem_consistent_damping``.
- ``advance``, in place of the whole elastic advance: ``fem_budgeted_substeps``,
  ``fem_creep_consistent``, ``fem_linear_implicit``, ``fem_mixed_pressure``, ``fem_nonlinear_step``,
  ``fem_thermal_clock``.

Every ``stress``, ``nodal`` and ``advance`` option has constants, so it is selected as
``ns.ops.Use(name, **constants)`` with all of them, for example
``Options(mesh, state, nodal=ns.ops.Use('fem_consistent_damping', alpha=..., beta=...))``; a bare name
is refused.

A term or option that uses the term state (``external_force`` and the other fields of
``fem_step_state.TERM_FIELDS``) runs on the host advance only: on device cpu, and on device simulator, where the
advance runs on the host and the terms and the ``stress``, ``nodal`` and ``advance`` options launch their kernels
in the simulator (``fem_linear_implicit`` has no array-level kernel entry: its kernel is built for the rest mesh
and the round count and launched port by port); device trainium refuses it. That covers every ``stress``, ``nodal`` and ``advance`` option, every load term (they add to
``external_force``) and the heat terms that keep term state. The heat terms that read and write only the
``FIELDS`` state (``fem_aniso_conduction``, ``fem_damping_heat``, ``fem_heat_transfer``,
``fem_implicit_heat``, ``fem_interface_heat``, ``fem_surface_convection``, ``fem_surface_radiation``,
``fem_thermal_boundary``, ``fem_volume_heat``) run on all three devices. The rest of the host advance (viscous
force, StVK stress, mass load, node update) is the NumPy reference on both cpu and simulator.
"""

from dataclasses import dataclass
from functools import partial
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.fem.core import step_fem
from neuron_sim.fem.core.fem_step_state import AXES, FIELDS, MODEL_FIELDS, TERM_FIELDS, FemData
from neuron_sim.fem.wiring import _advance as _advance_glue
from neuron_sim.fem.wiring import (fem_active_fiber, fem_aniso_conduction, fem_budgeted_substeps, fem_cavity_pressure,
                                   fem_chamber_heat, fem_consistent_damping, fem_creep, fem_creep_consistent,
                                   fem_damping_heat, fem_directional_expansion, fem_fiber, fem_foundation,
                                   fem_heat_step_budget, fem_heat_transfer, fem_hydrostatic_face, fem_implicit_heat,
                                   fem_interface_heat, fem_interface_tie, fem_linear_implicit, fem_mixed_pressure,
                                   fem_nonlinear_step, fem_open_interface_heat, fem_phase_enthalpy, fem_plastic_heat,
                                   fem_prescribed_motion, fem_pressure_tangent, fem_prestrain, fem_rayleigh_loss,
                                   fem_region_pressure, fem_relaxation_heat, fem_restart, fem_rotating_frame,
                                   fem_shard_layout, fem_stable_step, fem_stress_recovery, fem_surface_convection,
                                   fem_surface_drag, fem_surface_energy, fem_surface_load, fem_surface_radiation,
                                   fem_thermal_boundary, fem_thermal_clock, fem_thermal_creep, fem_thermal_strain,
                                   fem_thermoelastic_work, fem_volume_heat)
from neuron_sim.runtime import attach, layout, plan, step_extension
from neuron_sim.runtime.attach import Attachment, Stage

__all__ = ['AXES', 'FIELDS', 'MODEL_FIELDS', 'OPERATORS', 'TERM_FIELDS', 'FemData', 'Options', 'Solver']

OPERATORS = {
    'fem_batch_state': Stage(
        'step', option='history', value=True,
        reason='the step runs its NumPy reference on cpu, and on the simulator when a term keeps term state; '
               'otherwise the simulator history step runs the fem_viscoelastic and fem_plasticity kernels through '
               'fem_step_entry, never this kernel. The kernel is reached only by name: '
               'ns.ops.locate("fem_batch_state", "kernel").build(saved), then run(saved, initial, dt) of the '
               'built kernel'),
    'fem_deformation_gradient': Stage('step', option='history', value=True),
    'fem_elastic_step': Stage('step', option='history', value=False),
    'fem_element_force': Stage('step'),
    'fem_first_piola': Stage('step'),
    'fem_green_strain': Stage('step'),
    'fem_mass_load': Stage('step', option='history', value=False),
    'fem_nodal_step': Stage('step'),
    'fem_piola_transform': Stage('step'),
    'fem_plasticity': Stage('step', option='history', value=True),
    'fem_resident': Stage('step', option='history', value=False),
    'fem_step_entry': Stage('step'),
    'fem_step_state': Stage('step'),
    'fem_stvk_stress': Stage('step'),
    'fem_tet_deformation': Stage('step'),
    'fem_viscoelastic': Stage('step', option='history', value=True),
    'fem_viscous_force': Stage('step', option='history', value=False),
    'step_fem': Stage('step'),
    'fem_active_fiber': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'reference': 'model.reference', 'tets': 'model.tets',
               'position': 'state.position', 'activation': 'state.activation', 'ctrl': 'state.fiber_ctrl',
               'dt': 'state.dt', 'fixed': 'state.fixed', 'valid': 'state.valid', 'device': 'device'},
        writes={'activation': 'state.activation', 'external_force': 'state.external_force'},
        constants=('direction', 'stiffness', 'contraction', 'tau', 'ctrl', 'enabled'), entry=fem_active_fiber.run),
    'fem_aniso_conduction': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'position': 'state.position',
               'temperature': 'state.temperature', 'dt': 'state.dt', 'fixed': 'state.fixed', 'axes': 'const.axes',
               'conductivity': 'const.conductivity', 'nodal_capacity': 'const.nodal_capacity', 'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('axes', 'conductivity', 'nodal_capacity'), entry=fem_aniso_conduction.run),
    'fem_boundary_mesh': Stage(
        'standalone',
        reason='the exterior faces of fem_heat_transfer, fem_interface_heat and fem_phase_enthalpy and of the '
               'FEM couplings of ns.coupling; not a stage of its own'),
    'fem_budgeted_substeps': Stage('step', option='advance', value='fem_budgeted_substeps'),
    'fem_cavity_pressure': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'position': 'state.position', 'fixed': 'state.fixed',
               'faces': 'const.faces', 'cavity': 'const.cavity', 'reference_volume': 'const.reference_volume',
               'reference_pressure': 'const.reference_pressure', 'external_pressure': 'const.external_pressure',
               'gamma': 'const.gamma', 'active': 'const.active', 'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('faces', 'cavity', 'reference_volume', 'reference_pressure', 'external_pressure', 'gamma', 'active'),
        entry=fem_cavity_pressure.run),
    'fem_chamber_heat': Stage(
        'after',
        reads={'external_force': 'state.external_force', 'position': 'state.position',
               'temperature': 'state.temperature', 'gas_energy': 'state.gas_energy', 'gas_volume': 'state.gas_volume',
               'dt': 'state.dt', 'fixed': 'state.fixed', 'device': 'device'},
        writes={'temperature': 'state.temperature', 'gas_energy': 'state.gas_energy',
                'gas_volume': 'state.gas_volume', 'external_force': 'state.external_force'},
        constants=('faces', 'cavity', 'capacity', 'gas_capacity', 'gamma', 'external_pressure', 'coefficient',
                   'insulated', 'active', 'internal_energy', 'previous_volume'),
        entry=fem_chamber_heat.run),
    'fem_consistent_damping': Stage('step', option='nodal', value='fem_consistent_damping'),
    'fem_consistent_mass': Stage(
        'standalone',
        reason="the consistent mass of Options(advance=ns.ops.Use('fem_creep_consistent', ...)) and "
               "Options(nodal=ns.ops.Use('fem_consistent_damping', ...)); not a stage of its own"),
    'fem_creep': Stage('step', option='stress', value='fem_creep'),
    'fem_creep_consistent': Stage('step', option='advance', value='fem_creep_consistent'),
    'fem_damping_heat': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'position': 'state.position',
               'velocity': 'state.velocity', 'bulk': 'model.bulk', 'shear': 'model.shear',
               'material_index': 'model.material_index', 'temperature': 'state.temperature', 'dt': 'state.dt',
               'valid': 'state.valid', 'conversion': 'const.conversion', 'nodal_capacity': 'const.nodal_capacity',
               'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('conversion', 'nodal_capacity'), entry=fem_damping_heat.run),
    'fem_directional_expansion': Stage('step', option='stress', value='fem_directional_expansion'),
    'fem_embedded_surface': Stage(
        'standalone',
        reason='binds surface points for the FEM-rigid link of ns.coupling; the FEM advance never runs it'),
    'fem_fiber': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'reference': 'model.reference', 'tets': 'model.tets',
               'position': 'state.position', 'valid': 'state.valid', 'direction': 'const.direction',
               'stiffness': 'const.stiffness', 'prestretch': 'const.prestretch', 'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('direction', 'stiffness', 'prestretch'), entry=fem_fiber.run),
    'fem_foundation': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'position': 'state.position', 'velocity': 'state.velocity',
               'faces': 'const.faces', 'weights': 'const.weights', 'area': 'const.area',
               'support_reference': 'const.support_reference', 'support_displacement': 'const.support_displacement',
               'support_velocity': 'const.support_velocity', 'stiffness': 'const.stiffness', 'damping': 'const.damping',
               'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('faces', 'weights', 'area', 'support_reference', 'support_displacement', 'support_velocity',
                   'stiffness', 'damping'), entry=fem_foundation.run),
    'fem_heat_step_budget': Stage(
        'query',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'dt': 'state.dt', 'fixed': 'state.fixed',
               'axes': 'const.axes', 'conductivity': 'const.conductivity', 'nodal_capacity': 'const.nodal_capacity',
               'max_substeps': 'const.max_substeps', 'device': 'device'},
        constants=('axes', 'conductivity', 'nodal_capacity', 'max_substeps'), entry=fem_heat_step_budget.run),
    'fem_heat_transfer': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'temperature': 'state.temperature',
               'dt': 'state.dt', 'fixed': 'state.fixed', 'conductivity': 'const.conductivity',
               'heat_capacity': 'const.heat_capacity', 'heat_flux': 'const.heat_flux', 'convection': 'const.convection',
               'ambient': 'const.ambient', 'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('conductivity', 'heat_capacity', 'heat_flux', 'convection', 'ambient'), entry=fem_heat_transfer.run),
    'fem_hydrostatic_face': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'position': 'state.position', 'faces': 'const.faces',
               'plane_point': 'const.plane_point', 'plane_normal': 'const.plane_normal', 'density': 'const.density',
               'gravity': 'const.gravity', 'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('faces', 'plane_point', 'plane_normal', 'density', 'gravity'), entry=fem_hydrostatic_face.run),
    'fem_implicit_heat': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'temperature': 'state.temperature',
               'dt': 'state.dt', 'fixed': 'state.fixed', 'valid': 'state.valid',
               'conductivity': 'const.conductivity', 'heat_capacity': 'const.heat_capacity',
               'iterations': 'const.iterations', 'source': 'const.source', 'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('conductivity', 'heat_capacity', 'iterations', 'source'), entry=fem_implicit_heat.run),
    'fem_interface_heat': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'position': 'state.position',
               'temperature': 'state.temperature', 'dt': 'state.dt', 'points_a': 'const.points_a',
               'face_a': 'const.face_a', 'points_b': 'const.points_b', 'face_b': 'const.face_b',
               'capacity': 'const.capacity', 'fraction': 'const.fraction', 'resistance': 'const.resistance',
               'active': 'const.active', 'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('points_a', 'face_a', 'points_b', 'face_b', 'capacity', 'fraction', 'resistance', 'active'),
        entry=fem_interface_heat.run),
    'fem_interface_tie': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'position': 'state.position', 'velocity': 'state.velocity',
               'nodes_a': 'const.nodes_a', 'weights_a': 'const.weights_a', 'nodes_b': 'const.nodes_b',
               'weights_b': 'const.weights_b', 'area': 'const.area',
               'normal_stiffness': 'const.normal_stiffness', 'tangent_stiffness': 'const.tangent_stiffness',
               'normal_damping': 'const.normal_damping', 'tangent_damping': 'const.tangent_damping',
               'active': 'const.active', 'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('nodes_a', 'weights_a', 'nodes_b', 'weights_b', 'area', 'normal_stiffness', 'tangent_stiffness',
                   'normal_damping', 'tangent_damping', 'active'), entry=fem_interface_tie.run),
    'fem_linear_implicit': Stage('step', option='advance', value='fem_linear_implicit'),
    'fem_mixed_pressure': Stage('step', option='advance', value='fem_mixed_pressure'),
    'fem_nonlinear_step': Stage('step', option='advance', value='fem_nonlinear_step'),
    'fem_open_interface_heat': Stage(
        'after',
        reads={'temperature': 'state.temperature', 'interface_opening': 'state.interface_opening',
               'interface_damage': 'state.interface_damage', 'dt': 'state.dt', 'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('nodes_a', 'weights_a', 'nodes_b', 'weights_b', 'capacity', 'area', 'resistance', 'cutoff',
                   'residual', 'opening', 'damage'), entry=fem_open_interface_heat.run),
    'fem_phase_enthalpy': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'enthalpy': 'state.enthalpy', 'dt': 'state.dt',
               'fixed': 'state.fixed', 'device': 'device'},
        writes={'enthalpy': 'state.enthalpy', 'temperature': 'state.temperature'},
        constants=('solid_capacity', 'liquid_capacity', 'latent_heat', 'solidus', 'liquidus', 'solid_conductivity',
                   'liquid_conductivity', 'heat_flux', 'convection', 'ambient', 'plateau_fraction'),
        entry=fem_phase_enthalpy.run),
    'fem_plastic_heat': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'parameters': 'model.parameters',
               'material_index': 'model.material_index', 'plastic': 'model.plastic',
               'previous_equivalent_plastic_strain': 'state.previous_equivalent_plastic_strain',
               'equivalent_plastic_strain': 'state.equivalent_plastic_strain', 'temperature': 'state.temperature',
               'valid': 'state.valid', 'fixed': 'state.fixed', 'device': 'device'},
        writes={'temperature': 'state.temperature',
                'previous_equivalent_plastic_strain': 'state.previous_equivalent_plastic_strain'},
        constants=('heat_fraction', 'heat_capacity'), entry=fem_plastic_heat.run),
    'fem_prescribed_motion': Stage('step', option='nodal', value='fem_prescribed_motion'),
    'fem_pressure_tangent': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'position': 'state.position', 'faces': 'const.faces',
               'pressure': 'const.pressure', 'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('faces', 'pressure'), entry=fem_pressure_tangent.run),
    'fem_prestrain': Stage('step', option='stress', value='fem_prestrain'),
    'fem_rayleigh_loss': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'reference': 'model.reference', 'tets': 'model.tets',
               'velocity': 'state.velocity', 'density': 'state.density', 'lame_lambda': 'model.lame_lambda',
               'lame_mu': 'model.lame_mu', 'material_index': 'model.material_index', 'alpha': 'const.alpha',
               'beta': 'const.beta', 'valid': 'state.valid', 'fixed': 'state.fixed', 'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('alpha', 'beta'), entry=fem_rayleigh_loss.run),
    'fem_region_pressure': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'reference': 'model.reference', 'tets': 'model.tets',
               'position': 'state.position', 'region': 'const.region', 'bulk': 'const.bulk', 'valid': 'state.valid',
               'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('region', 'bulk'), entry=fem_region_pressure.run),
    'fem_relaxation_heat': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'position': 'state.position',
               'relaxation_strain': 'state.relaxation_strain', 'relaxation_history': 'state.relaxation_history',
               'temperature': 'state.temperature', 'dt': 'state.dt', 'lame_lambda': 'model.lame_lambda',
               'lame_mu': 'model.lame_mu', 'material_index': 'model.material_index', 'valid': 'state.valid',
               'fixed': 'state.fixed', 'device': 'device'},
        writes={'relaxation_strain': 'state.relaxation_strain', 'relaxation_history': 'state.relaxation_history',
                'temperature': 'state.temperature'},
        constants=('branch_lambda', 'branch_mu', 'tau', 'heat_capacity', 'heat_fraction'),
        entry=fem_relaxation_heat.run),
    'fem_restart': Stage(
        'tool',
        reads={'sim': 'sim'},
        constants=('action', 'saved', 'reset'), entry=fem_restart.run),
    'fem_rotating_frame': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'reference': 'model.reference', 'tets': 'model.tets',
               'density': 'state.density', 'position': 'state.position', 'velocity': 'state.velocity',
               'valid': 'state.valid', 'fixed': 'state.fixed', 'origin': 'const.origin',
               'acceleration': 'const.acceleration', 'omega': 'const.omega', 'alpha': 'const.alpha',
               'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('origin', 'acceleration', 'omega', 'alpha'), entry=fem_rotating_frame.run),
    'fem_shard_layout': Stage(
        'tool',
        reads={'sim': 'sim'},
        constants=('groups', 'G'), entry=fem_shard_layout.run),
    'fem_stable_step': Stage(
        'query',
        reads={'position': 'state.position', 'tets': 'model.tets', 'density': 'state.density',
               'lame_lambda': 'model.lame_lambda', 'lame_mu': 'model.lame_mu', 'material_index': 'model.material_index',
               'valid': 'state.valid', 'dt': 'state.dt', 'max_substeps': 'const.max_substeps', 'device': 'device'},
        constants=('max_substeps', 'safety'), entry=fem_stable_step.run),
    'fem_stress_recovery': Stage(
        'query',
        reads={'sim': 'sim', 'reference': 'model.reference', 'tets': 'model.tets', 'material_id': 'model.material_id',
               'material_index': 'model.material_index', 'lame_lambda': 'model.lame_lambda', 'lame_mu': 'model.lame_mu',
               'position': 'state.position', 'valid': 'state.valid', 'device': 'device'},
        constants=('owner', 'weights', 'normal'), entry=fem_stress_recovery.run),
    'fem_surface_convection': Stage(
        'after',
        reads={'tets': 'model.tets', 'position': 'state.position', 'temperature': 'state.temperature', 'dt': 'state.dt',
               'fixed': 'state.fixed', 'faces': 'const.faces', 'capacity': 'const.capacity', 'ambient': 'const.ambient',
               'coefficient': 'const.coefficient', 'insulated': 'const.insulated', 'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('faces', 'capacity', 'ambient', 'coefficient', 'insulated'), entry=fem_surface_convection.run),
    'fem_surface_drag': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'position': 'state.position', 'velocity': 'state.velocity',
               'faces': 'const.faces', 'flow': 'const.flow', 'density': 'const.density',
               'normal_coeff': 'const.normal_coeff', 'tangent_coeff': 'const.tangent_coeff', 'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('faces', 'flow', 'density', 'normal_coeff', 'tangent_coeff'), entry=fem_surface_drag.run),
    'fem_surface_energy': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'tets': 'model.tets', 'position': 'state.position',
               'fixed': 'state.fixed', 'faces': 'const.faces', 'tension': 'const.tension', 'active': 'const.active',
               'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('faces', 'tension', 'active'), entry=fem_surface_energy.run),
    'fem_surface_load': Stage(
        'before',
        reads={'external_force': 'state.external_force', 'tets': 'model.tets', 'position': 'state.position',
               'faces': 'const.faces', 'pressure': 'const.pressure', 'traction': 'const.traction', 'device': 'device'},
        writes={'external_force': 'state.external_force'},
        constants=('faces', 'pressure', 'traction'), entry=fem_surface_load.run),
    'fem_surface_radiation': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'position': 'state.position',
               'temperature': 'state.temperature', 'dt': 'state.dt', 'fixed': 'state.fixed',
               'heat_capacity': 'const.heat_capacity', 'emissivity': 'const.emissivity', 'ambient': 'const.ambient',
               'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('heat_capacity', 'emissivity', 'ambient'), entry=fem_surface_radiation.run),
    'fem_tangent_action': Stage(
        'standalone',
        reason="the tangent of the Newton rounds of Options(advance=ns.ops.Use('fem_nonlinear_step', ...)); "
               'not a stage of its own'),
    'fem_thermal_boundary': Stage(
        'after',
        reads={'tets': 'model.tets', 'position': 'state.position', 'temperature': 'state.temperature', 'dt': 'state.dt',
               'fixed': 'state.fixed', 'faces': 'const.faces', 'heat_flux': 'const.heat_flux',
               'conduction_power': 'const.conduction_power', 'nodal_capacity': 'const.nodal_capacity',
               'target_temperature': 'const.target_temperature', 'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('faces', 'heat_flux', 'conduction_power', 'nodal_capacity', 'target_temperature'),
        entry=fem_thermal_boundary.run),
    'fem_thermal_clock': Stage('step', option='advance', value='fem_thermal_clock'),
    'fem_thermal_creep': Stage('step', option='stress', value='fem_thermal_creep'),
    'fem_thermal_strain': Stage('step', option='stress', value='fem_thermal_strain'),
    'fem_thermoelastic_work': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'position': 'state.position',
               'velocity': 'state.velocity', 'temperature': 'state.temperature', 'dt': 'state.dt',
               'lame_lambda': 'model.lame_lambda', 'lame_mu': 'model.lame_mu', 'material_index': 'model.material_index',
               'valid': 'state.valid', 'external_force': 'state.external_force',
               'reference_temperature': 'const.reference_temperature', 'alpha': 'const.alpha',
               'heat_capacity': 'const.heat_capacity', 'device': 'device'},
        writes={'temperature': 'state.temperature', 'external_force': 'state.external_force'},
        constants=('reference_temperature', 'alpha', 'heat_capacity'), entry=fem_thermoelastic_work.run),
    'fem_volume_heat': Stage(
        'after',
        reads={'reference': 'model.reference', 'tets': 'model.tets', 'position': 'state.position',
               'temperature': 'state.temperature', 'dt': 'state.dt', 'fixed': 'state.fixed', 'valid': 'state.valid',
               'heat_capacity': 'const.heat_capacity', 'source': 'const.source', 'corner_source': 'const.corner_source',
               'conductivity': 'const.conductivity', 'faces': 'const.faces', 'ambient': 'const.ambient',
               'coefficient': 'const.coefficient', 'insulated': 'const.insulated', 'device': 'device'},
        writes={'temperature': 'state.temperature'},
        constants=('heat_capacity', 'source', 'corner_source', 'conductivity', 'faces', 'ambient', 'coefficient',
                   'insulated'), entry=fem_volume_heat.run),
}


_STRESS = MappingProxyType({
    'fem_thermal_strain': fem_thermal_strain, 'fem_directional_expansion': fem_directional_expansion,
    'fem_prestrain': fem_prestrain, 'fem_creep': fem_creep, 'fem_thermal_creep': fem_thermal_creep,
})
_NODAL = MappingProxyType({
    'fem_prescribed_motion': fem_prescribed_motion, 'fem_consistent_damping': fem_consistent_damping,
})
_ADVANCE = MappingProxyType({
    'fem_budgeted_substeps': fem_budgeted_substeps, 'fem_creep_consistent': fem_creep_consistent,
    'fem_linear_implicit': fem_linear_implicit, 'fem_mixed_pressure': fem_mixed_pressure,
    'fem_nonlinear_step': fem_nonlinear_step, 'fem_thermal_clock': fem_thermal_clock,
})
# Step options that select glue by name: a glue with constants is selected with ns.ops.Use(name, **constants).
_OPTION_GLUE = MappingProxyType({'stress': _STRESS, 'nodal': _NODAL, 'advance': _ADVANCE})
_HISTORY_ONLY = ('fem_plastic_heat',)
_TEMPERATURE_OPTIONS = ('fem_thermal_creep', 'fem_thermal_clock')
_TERM_NAMES = frozenset(spec.name for spec in TERM_FIELDS)
# {term: {constant: term field}} of term constants that only give a term field its starting value when the topic
# is attached; the step reads the field, never the constant again. ``Sim.configure`` refuses them and names the
# field to write instead with ``sim.solver('fem').write``.
TERM_SEEDS = MappingProxyType({
    'fem_active_fiber': MappingProxyType({'ctrl': 'fiber_ctrl'}),
    'fem_chamber_heat': MappingProxyType({'internal_energy': 'gas_energy', 'previous_volume': 'gas_volume'}),
    'fem_open_interface_heat': MappingProxyType({'opening': 'interface_opening', 'damage': 'interface_damage'}),
    'fem_phase_enthalpy': MappingProxyType({'plateau_fraction': 'enthalpy'}),
})

# {term: {constant: term model size}} of term constants that also size term fields when the topic is attached
# (see ``_term_sizes``). The size is fixed from then on, so ``Sim.configure`` refuses a new value that changes it
# (``Solver.check_configure``); a new value with the same count is accepted.
TERM_SIZES = MappingProxyType({
    'fem_chamber_heat': MappingProxyType({'cavity': 'nfem_cavity'}),
    'fem_open_interface_heat': MappingProxyType({'nodes_a': 'nfem_pair', 'nodes_b': 'nfem_pair'}),
    'fem_relaxation_heat': MappingProxyType({'branch_lambda': 'nfem_branch', 'branch_mu': 'nfem_branch',
                                             'tau': 'nfem_branch'}),
})


def _pairs(nodes):
    """The pair count of a ``nodes_a`` or ``nodes_b`` table (pair, node), None when it has no pair axis."""
    return np.shape(nodes)[-2] if np.ndim(nodes) >= 2 else None


def _resized(name, current, constants):
    """``[(constant, size, attached, new)]`` for each size-setting constant in ``constants`` whose new value
    would change a term model size of ``name`` from the one set at attach by ``current``."""
    sizing = TERM_SIZES.get(name, {})
    given = sorted(set(constants) & set(sizing))
    if not given:
        return []
    merged = {**current, **constants}
    attached = _term_sizes([(name, None, current)])
    if name == 'fem_open_interface_heat':
        new = {constant: _pairs(merged[constant]) for constant in given}
    else:
        size = _term_sizes([(name, None, merged)])
        new = {constant: size[sizing[constant]] for constant in given}
    return [(constant, sizing[constant], attached[sizing[constant]], new[constant]) for constant in given
            if new[constant] != attached[sizing[constant]]]


def _fem(term, name, value, rule=None, **keywords):
    """``attach.constant`` for a constant of the FEM term ``term``."""
    return attach.constant('fem', term, name, value, rule, **keywords)


def _refuse(term, name, message):
    raise OptionsError(f'fem Options.terms: {term} {name}: {message}')


def _node_ids(term, name, nodes, nnode, *, unbound=False):
    """Refuse a node of the integer table ``nodes`` outside the ``nnode`` mesh nodes; with ``unbound`` a row of
    -1 (no node) is allowed, as the interface operators allow it."""
    bound = ~np.all(nodes == -1, axis=-1, keepdims=True) if unbound and nodes.ndim else True
    bad = ((nodes < 0) & bound) | (nodes >= nnode)
    if bad.any():
        index = tuple(int(i) for i in np.argwhere(bad)[0])
        empty = ' (a row of -1 binds no node)' if unbound else ''
        _refuse(term, name, f'expected node indices 0..{nnode - 1}{empty}; entry {index} is {nodes[index]}')


def _check_sizing(name, constants, nnode=None, nenv=None, pairs=True):
    """Check the constants of ``name`` that size term fields (``TERM_SIZES``) before ``_term_sizes`` reads them.

    The rules are those of the operators: ``fem_chamber_heat`` takes integer faces (face, 3) and one integer
    cavity ID per face, the IDs contiguous from 0; ``fem_open_interface_heat`` takes integer point bindings
    ``nodes_a`` and ``nodes_b`` of shape (pair, k) or (env, pair, k) with a nonempty local axis and the same
    pair count. Node indices are checked against ``nnode`` mesh nodes when it is given, the pair counts of the
    two tables against each other when ``pairs``.
    """
    if name == 'fem_chamber_heat':
        faces = None
        if 'faces' in constants:
            faces = _fem(name, 'faces', constants['faces'], integer=True, ndim=2, width=3)
            if nnode is not None:
                _node_ids(name, 'faces', faces, nnode)
        if 'cavity' in constants:
            cavity = _fem(name, 'cavity', constants['cavity'], integer=True, ndim=1)
            if faces is not None and len(cavity) != len(faces):
                _refuse(name, 'cavity', f'expected one cavity ID per face ({len(faces)} faces), got {len(cavity)}')
            labels = np.unique(cavity)
            if not np.array_equal(labels, np.arange(len(labels))):
                _refuse(name, 'cavity', f'expected integer IDs 0..n-1 with none missing, got the IDs '
                                        f'{labels[:8].tolist()}{"..." if len(labels) > 8 else ""}')
    elif name == 'fem_open_interface_heat':
        counts = {}
        for table in ('nodes_a', 'nodes_b'):
            if table not in constants:
                continue
            nodes = _fem(name, table, constants[table], integer=True, ndim=(2, 3))
            if not nodes.shape[-1]:
                _refuse(name, table, f'expected point bindings with a nonempty local axis, got shape {nodes.shape}')
            if nodes.ndim == 3 and nenv is not None:
                _fem(name, table, nodes, integer=True, shape=(nenv, *nodes.shape[1:]))
            if nnode is not None:
                _node_ids(name, table, nodes, nnode, unbound=True)
            counts[table] = nodes.shape[-2]
        if pairs and len(set(counts.values())) > 1:
            _refuse(name, 'nodes_b', f'expected the pair count of nodes_a ({counts["nodes_a"]}), '
                                     f'got {counts["nodes_b"]}')


def _check_seeds(name, constants, nenv, nelement):
    """Check the constants of ``name`` that seed term fields (``TERM_SEEDS``) against the field's shape and the
    operator's rule, before ``_term_initial`` broadcasts them: the term never reads the constant again, and a
    seed the operator refuses would hold every row of the term on every step (``_rows.held``)."""
    if name == 'fem_chamber_heat' and 'cavity' in constants:
        shape = (nenv, _term_sizes([(name, None, constants)])['nfem_cavity'])
        if 'internal_energy' in constants:
            _fem(name, 'internal_energy', constants['internal_energy'], attach.FINITE_NONNEGATIVE, shape=shape,
                 env=True)
        if 'previous_volume' in constants:       # the operator takes a non-finite one as an invalid volume
            _fem(name, 'previous_volume', constants['previous_volume'], shape=shape, env=True)
    elif name == 'fem_open_interface_heat' and 'nodes_a' in constants:
        shape = (nenv, _term_sizes([(name, None, constants)])['nfem_pair'])
        if 'opening' in constants:
            _fem(name, 'opening', constants['opening'], attach.FINITE, shape=shape, env=True)
        if 'damage' in constants:
            _fem(name, 'damage', constants['damage'], attach.UNIT_INTERVAL, shape=shape, env=True)
    elif name == 'fem_active_fiber' and 'ctrl' in constants:
        # a non-finite control leaves its element inactive in the operator
        _fem(name, 'ctrl', constants['ctrl'], shape=(nenv, nelement), env=True)


def _seeded(name):
    """The constant check of a term with term fields sized or seeded by its constants."""
    def check(sim, options, constants):
        mesh = options.mesh
        _check_sizing(name, constants, len(mesh.reference), sim._data.nenv)
        _check_seeds(name, constants, sim._data.nenv, len(mesh.tets))

    return check


def _rayleigh_loss(sim, options, constants):
    """alpha and beta broadcast to (env, element), finite and >= 0 on the valid elements (the operator zeroes
    the others)."""
    shape = (sim._data.nenv, len(options.mesh.tets))
    for name in ('alpha', 'beta'):
        if name in constants:
            _fem('fem_rayleigh_loss', name, constants[name], attach.FINITE_NONNEGATIVE, shape=shape, env=True,
                 where=options.state.valid)


def _boundary(mesh):
    """``fem_boundary_mesh`` of the reference mesh: the boundary faces in the order the surface constants follow,
    and the degenerate elements."""
    reference, tets = np.asarray(mesh.reference), np.asarray(mesh.tets)
    return ops.reference('fem_boundary_mesh')(reference, tets, reference[None])


def _axes(value):
    """The number of axes of a constant as given; 1 for a value that is not an array (the check refuses it)."""
    try:
        return np.ndim(value)
    except (TypeError, ValueError):
        return 1


def _surface(sim, term, mesh, constants):
    """heat_flux and ambient finite, convection finite and >= 0, each broadcast to (env, face) in
    ``fem_boundary_mesh`` face order, as fem_heat_transfer takes them. The boundary faces are found only when one
    of the three has an axis; a scalar broadcasts to every face."""
    names = [name for name in ('heat_flux', 'convection', 'ambient') if name in constants]
    shape = None
    if any(_axes(constants[name]) for name in names):
        shape = (sim._data.nenv, len(_boundary(mesh).faces))
    for name in names:
        rule = attach.FINITE_NONNEGATIVE if name == 'convection' else attach.FINITE
        _fem(term, name, constants[name], rule, shape=shape, env=True)


def _heat_transfer(sim, options, constants):
    """conductivity (finite, >= 0) and heat_capacity (finite, > 0) broadcast to (env, element) and are checked on
    the elements of nonzero reference volume (the operator leaves the others out); heat_flux and ambient are
    finite, convection finite and >= 0, each broadcast to (env, face) of the boundary faces."""
    term, mesh = 'fem_heat_transfer', options.mesh
    shape = (sim._data.nenv, len(mesh.tets))
    for name, rule in (('conductivity', attach.FINITE_NONNEGATIVE), ('heat_capacity', attach.FINITE_POSITIVE)):
        if name in constants:
            value = _fem(term, name, constants[name], shape=shape, env=True)
            if not np.all(rule[1](value)):
                degenerate = _boundary(mesh).degenerate_tets
                _fem(term, name, constants[name], rule, shape=shape, env=True, where=~np.asarray(degenerate))
    _surface(sim, term, mesh, constants)


def _phase_enthalpy(sim, options, constants):
    """The material constants broadcast to (env, element): solid_capacity and liquid_capacity finite and > 0,
    latent_heat and the two conductivities finite and >= 0 (the operator checks every element, degenerate ones
    too). solidus, liquidus and plateau_fraction broadcast to (env, node): the phase temperatures finite with
    solidus <= liquidus, plateau_fraction in [0, 1]. heat_flux, convection and ambient as in fem_heat_transfer.

    plateau_fraction is read only when the term is attached (the initial enthalpy), so a bad value used to fail
    the attach with a bare message; the others failed every environment at the first step."""
    term, mesh, nenv = 'fem_phase_enthalpy', options.mesh, sim._data.nenv
    element, node = (nenv, len(mesh.tets)), (nenv, len(mesh.reference))
    for name, rule in (('solid_capacity', attach.FINITE_POSITIVE), ('liquid_capacity', attach.FINITE_POSITIVE),
                       ('latent_heat', attach.FINITE_NONNEGATIVE), ('solid_conductivity', attach.FINITE_NONNEGATIVE),
                       ('liquid_conductivity', attach.FINITE_NONNEGATIVE)):
        if name in constants:
            _fem(term, name, constants[name], rule, shape=element, env=True)
    phase = {name: _fem(term, name, constants[name], attach.FINITE, shape=node, env=True)
             for name in ('solidus', 'liquidus') if name in constants}
    if len(phase) == 2:
        crossed = phase['solidus'] > phase['liquidus']
        if crossed.any():
            env, index = (int(i) for i in np.argwhere(crossed)[0])
            _refuse(term, 'solidus', f'expected solidus <= liquidus; row {env} node {index} has solidus '
                                     f'{float(phase["solidus"][env, index])!r} > liquidus '
                                     f'{float(phase["liquidus"][env, index])!r}')
    if 'plateau_fraction' in constants:
        _fem(term, 'plateau_fraction', constants['plateau_fraction'], attach.UNIT_INTERVAL, shape=node, env=True)
    _surface(sim, term, mesh, constants)


def _mask(term, name, value, shape):
    """A boolean constant broadcast to ``shape``."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        _refuse(term, name, f'expected booleans, got {value!r}'[:200])
    if array.dtype != np.bool_:
        given = f'shape {array.shape} ({array.dtype})' if array.ndim else repr(value)
        _refuse(term, name, f'expected booleans, got {given}')
    try:
        return np.broadcast_to(array, shape)
    except ValueError:
        _refuse(term, name, f'expected booleans broadcastable to {shape}, got shape {array.shape}')


def _live_nodes(term, name, nodes, used, nnode):
    """Refuse a node of the rows ``used`` (pair,) of the integer table ``nodes`` (pair, k) outside the mesh."""
    bad = used[:, None] & ((nodes < 0) | (nodes >= nnode))
    if bad.any():
        index = tuple(int(i) for i in np.argwhere(bad)[0])
        _refuse(term, name, f'expected node indices 0..{nnode - 1} on the live ties (active, area != 0); entry '
                            f'{index} is {nodes[index]}')


def _interface_tie(sim, options, constants):
    """nodes_a and nodes_b: integer (pair, 3) tables of one shape, mesh nodes on the live ties. active: booleans
    and area: finite >= 0 on the active ties, both broadcast to (env, pair). The stiffnesses and dampings: finite
    >= 0 on the live ties (active and area != 0). weights_a and weights_b broadcast to (env, pair, 3): on the
    live ties, entries in [0, 1] that sum to 1 within 3 eps of the Sim's precision, as the operator takes them
    (the sum is formed in that precision, so a value is refused here exactly when the operator would refuse
    it)."""
    term = 'fem_interface_tie'
    nodes = {name: _fem(term, name, constants[name], integer=True, ndim=2, width=3)
             for name in ('nodes_a', 'nodes_b') if name in constants}
    if not nodes:
        return
    if len(nodes) == 2 and nodes['nodes_b'].shape != nodes['nodes_a'].shape:
        _refuse(term, 'nodes_b', f'expected the shape of nodes_a {nodes["nodes_a"].shape}, got '
                                 f'{nodes["nodes_b"].shape}')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    shape = (nenv, len(next(iter(nodes.values()))))
    active = _mask(term, 'active', constants.get('active', True), shape)
    live = active
    if 'area' in constants:
        area = _fem(term, 'area', constants['area'], attach.FINITE_NONNEGATIVE, shape=shape, env=True, where=active)
        live = active & (area != 0)
    for name in ('normal_stiffness', 'tangent_stiffness', 'normal_damping', 'tangent_damping'):
        if name in constants:
            _fem(term, name, constants[name], attach.FINITE_NONNEGATIVE, shape=shape, env=True, where=live)
    nnode = len(options.mesh.reference)
    for name, table in nodes.items():
        _live_nodes(term, name, table, live.any(axis=0), nnode)
    eps = np.finfo(dtype).eps
    for name in ('weights_a', 'weights_b'):
        if name not in constants:
            continue
        weights = np.asarray(_fem(term, name, constants[name], shape=(*shape, 3), env=True), dtype)
        bary = weights[live]
        bad = ~np.all((bary >= 0) & (bary <= 1), axis=-1) | (abs(bary.sum(1) - 1) > 3 * eps)
        if bad.any():
            env, pair = (int(i[np.argmax(bad)]) for i in np.nonzero(live))
            _refuse(term, name, f'expected barycentric weights in [0, 1] summing to 1 within 3 eps of {dtype} on '
                                f'the live ties (active, area != 0); row {env} tie {pair} has '
                                f'{weights[env, pair].tolist()}')


# A resistance > 0 (+inf insulates the pair; NaN is refused).
_RESISTANCE = ('values > 0 (inf insulates)', lambda value: value > 0)


def _open_interface_heat(sim, options, constants):
    """The sizing and seed checks (nodes_a, nodes_b, opening, damage), then the other constants by the operator's
    rules: cutoff finite > 0, residual in [0, 1], area finite >= 0 and resistance > 0 (inf insulates), each
    broadcast to (env, pair); capacity finite >= 0, broadcast to (env, node); weights_a and weights_b broadcast to
    (env, pair, k), with entries in [0, 1] that sum to 1 within 4 eps of the Sim's precision on the bound rows
    (rows not all -1), as the operator takes them.

    Stricter than the operator, by choice: capacity must be > 0 on every node a pair can heat (a node of nonzero
    weight on a pair bound on both sides, with area > 0 and a finite resistance). The operator refuses a zero
    capacity only on a step where heat reaches that node, and then for every environment."""
    term = 'fem_open_interface_heat'
    _seeded(term)(sim, options, constants)
    if 'nodes_a' not in constants or 'nodes_b' not in constants:
        return
    nenv, dtype, nnode = sim._data.nenv, np.dtype(sim._data.dtype), len(options.mesh.reference)
    shape = (nenv, _term_sizes([(term, None, constants)])['nfem_pair'])
    values = {}
    for name, rule in (('cutoff', attach.FINITE_POSITIVE), ('residual', attach.UNIT_INTERVAL),
                       ('area', attach.FINITE_NONNEGATIVE), ('resistance', _RESISTANCE)):
        if name in constants:
            values[name] = _fem(term, name, constants[name], rule, shape=shape, env=True)
    eps = np.finfo(dtype).eps
    engaged = np.ones(shape, bool)
    if 'area' in values:
        engaged &= values['area'] > 0
    if 'resistance' in values:
        engaged &= np.isfinite(values['resistance'])
    sides = []
    for side in ('a', 'b'):
        nodes = np.asarray(constants[f'nodes_{side}'])
        nodes = np.broadcast_to(nodes, (nenv, *nodes.shape[-2:]))
        bound = ~np.all(nodes == -1, axis=-1)
        engaged &= bound
        name = f'weights_{side}'
        if name not in constants or not nnode:
            continue
        weights = np.asarray(_fem(term, name, constants[name], shape=nodes.shape, env=True), dtype)
        weights = np.where(bound[..., None], weights, 0)
        bad = ~np.all((weights >= 0) & (weights <= 1), axis=-1) | (abs(weights.sum(-1) - bound) > 4 * eps)
        if bad.any():
            env, pair = (int(i) for i in np.argwhere(bad)[0])
            _refuse(term, name, f'expected barycentric weights in [0, 1] summing to 1 within 4 eps of {dtype} on '
                                f'the bound rows; row {env} pair {pair} has {weights[env, pair].tolist()}')
        sides.append((nodes, weights))
    if 'capacity' in constants:
        capacity = _fem(term, 'capacity', constants['capacity'], attach.FINITE_NONNEGATIVE, shape=(nenv, nnode),
                        env=True)
        heated = np.zeros((nenv, nnode), bool)
        for nodes, weights in sides:
            used = engaged[..., None] & (weights != 0)
            rows = np.broadcast_to(np.arange(nenv)[:, None, None], nodes.shape)
            heated[rows[used], nodes[used]] = True
        empty = heated & (capacity <= 0)
        if empty.any():
            env, node = (int(i) for i in np.argwhere(empty)[0])
            _refuse(term, 'capacity', f'expected capacity > 0 on every node a bound pair heats; row {env} node '
                                      f'{node} is {float(capacity[env, node])!r}')


def _surface_load(sim, options, constants):
    """faces: an integer (face, 3) table of mesh nodes."""
    if 'faces' in constants:
        faces = _fem('fem_surface_load', 'faces', constants['faces'], integer=True, ndim=2, width=3)
        _node_ids('fem_surface_load', 'faces', faces, len(options.mesh.reference))


# {term: check(sim, options, constants)}: the constants checked when the topic is attached and when Sim.configure
# changes them (``Solver.check_constants``), by the rules the operators state.
CONSTANT_CHECKS = MappingProxyType({
    'fem_active_fiber': _seeded('fem_active_fiber'),
    'fem_chamber_heat': _seeded('fem_chamber_heat'),
    'fem_open_interface_heat': _open_interface_heat,
    'fem_rayleigh_loss': _rayleigh_loss,
    'fem_heat_transfer': _heat_transfer,
    'fem_surface_load': _surface_load,
    'fem_phase_enthalpy': _phase_enthalpy,
    'fem_interface_tie': _interface_tie,
})


def _mesh_model(options, base, model, advance, current):
    """The model with the FEM mesh sizes and arrays, prepared on whatever model reaches this topic, with the
    partitions per environment and the stream blocks chosen at attach."""
    if current is base:
        return model
    return step_fem._prepare(current, options.mesh, options.state, options.history, advance,
                             partitions=layout.partitions(model),
                             stream=model.stat.get(step_fem.STREAM_KEY, False))[0]


def carries_enthalpy(model):
    """Whether the FEM terms advance of ``model`` carries the nodal enthalpy of ``fem_phase_enthalpy``.

    That term recovers the temperature from the enthalpy after every step, so a host write of ``temperature``
    alone is refused (``Solver.write``). Topics attached next to the FEM check this once every topic is
    declared, before the first step.
    """
    advance = model.stat.get(step_fem.ADVANCE_KEY)
    return advance is not None and 'enthalpy' in advance.initial


def _term_state(stage):
    """Whether a row reads or writes a field of the term state."""
    ports = (*stage.reads.values(), *stage.writes.values())
    return any(port.startswith('state.') and port[6:] in _TERM_NAMES for port in ports)


def _step_option(field, value, table):
    """``(name, glue, constants)`` of a step option, or None for the default.

    The accepted constants are the glue's ``CONSTANTS`` and the constants its ``INITIAL`` (term field
    -> constant) names as initial values of term fields.
    """
    if value is None:
        return None
    if isinstance(value, ops.Use):
        name, constants = value.name, value.options()
    elif isinstance(value, str):
        name, constants = value, {}
    else:
        raise InvalidTypeError(f'fem Options.{field}: {field} is an operator name or ops.Use, not '
                               f'{type(value).__name__}')
    if name not in table:
        raise OptionsError(f'fem Options.{field}: {field}={name!r}; expected one of {", ".join(table)}')
    glue = table[name]
    accepted = set(glue.CONSTANTS) | set(getattr(glue, 'INITIAL', {}).values())
    missing = sorted(accepted - set(constants))
    unknown = sorted(set(constants) - accepted)
    if isinstance(value, str) and missing:
        listed = ', '.join(f'{key}=...' for key in sorted(accepted))
        raise OptionsError(f'fem Options.{field}: {field}={name!r} needs its constants; '
                           f'pass {field}=ns.ops.Use({name!r}, {listed})')
    if missing or unknown:
        raise OptionsError(f'fem Options.{field}: {field}={name!r} constants: missing {missing}, unknown {unknown}')
    return name, glue, constants


def _term_sizes(selected):
    """The term model sizes the selected terms need."""
    sizes = {}
    for name, _, constants in selected:
        if name == 'fem_chamber_heat':
            cavity = np.asarray(constants['cavity'])
            sizes['nfem_cavity'] = int(cavity.max()) + 1 if cavity.size else 0
        elif name == 'fem_open_interface_heat':
            sizes['nfem_pair'] = np.shape(constants['nodes_a'])[-2]
        elif name == 'fem_relaxation_heat':
            sizes['nfem_branch'] = fem_relaxation_heat.branch_count(
                constants['branch_lambda'], constants['branch_mu'], constants['tau'])
    return sizes


def _term_initial(selected, mesh, state):
    """Initial values of the term fields that do not start at zero."""
    values = {'target_position': state.position}
    for name, _, constants in selected:
        if name == 'fem_chamber_heat':
            values.update(gas_energy=constants['internal_energy'], gas_volume=constants['previous_volume'])
        elif name == 'fem_plastic_heat':
            values['previous_equivalent_plastic_strain'] = state.equivalent_plastic_strain
        elif name == 'fem_open_interface_heat':
            values.update(interface_opening=constants['opening'], interface_damage=constants['damage'])
        elif name == 'fem_active_fiber':
            values['fiber_ctrl'] = constants['ctrl']
        elif name == 'fem_phase_enthalpy':
            values['enthalpy'] = fem_phase_enthalpy.initial(mesh.reference, mesh.tets, state.temperature, **constants)
    return values


def _term_conflicts(options, selected):
    """Refuse selections whose term state or temperature would be overwritten without notice."""
    owned = {f'state.{name}' for name in _TERM_NAMES if name != 'external_force'}
    names = [name for name, stage, _ in selected if owned & {*stage.reads.values(), *stage.writes.values()}]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise OptionsError(f'fem Options.terms: {", ".join(repeated)} selected more than once; its term state holds '
                           'one '
                           'selection')
    if 'fem_phase_enthalpy' in names:
        others = [name for name, stage, _ in selected
                  if name != 'fem_phase_enthalpy' and 'state.temperature' in stage.writes.values()]
        others += [f'{field}={value!r}' for field, value in (('stress', options.stress), ('advance', options.advance))
                   if getattr(value, 'name', value) in _TEMPERATURE_OPTIONS]
        if others:
            raise OptionsError('fem Options.terms: fem_phase_enthalpy carries the temperature in enthalpy and would '
                               f'overwrite the temperature written by {", ".join(others)}')


def _option_settings(field, option):
    """The ``step_fem.Advance`` fields of a nodal or advance option, and the term initial values it sets."""
    if option is None:
        return {}, {}
    name, glue, constants = option
    run = MappingProxyType({key: constants[key] for key in glue.CONSTANTS})
    initial = {term: constants[key] for term, key in getattr(glue, 'INITIAL', {}).items()}
    return {field: name, f'{field}_entry': glue.run, f'{field}_constants': run}, initial


def _advance(options, selected, device):
    """The terms advance the selection needs (``step_fem.Advance``), or None for the plain one."""
    stress = _step_option('stress', options.stress, _STRESS)
    nodal = _step_option('nodal', options.nodal, _NODAL)
    whole = _step_option('advance', options.advance, _ADVANCE)
    chosen = {field: option for field, option in (('stress', stress), ('nodal', nodal), ('advance', whole))
              if option is not None}
    settings = [f'{field}={option[0]!r}' for field, option in chosen.items()]
    if whole is not None and len(chosen) > 1:
        raise OptionsError(f'fem Options.advance: {", ".join(settings)}; advance replaces the whole elastic advance, '
                           'so stress and nodal must be None')
    if whole is not None and not getattr(whole[1], 'EXTERNAL_LOAD', True):
        loads = [name for name, stage, _ in selected if 'state.external_force' in stage.writes.values()]
        if loads:
            raise OptionsError(f'fem Options.advance: advance={whole[0]!r} takes no external_force; '
                               f'remove {", ".join(loads)}')
    history_only = [name for name, _, _ in selected if name in _HISTORY_ONLY]
    if history_only and not options.history:
        raise OptionsError(f'fem Options.history: {", ".join(history_only)} runs after the history advance; '
                           'set history=True')
    if options.history:
        loads = [name for name, stage, _ in selected if 'state.external_force' in stage.writes.values()]
        if loads or settings:
            raise OptionsError(f'fem Options.history: {", ".join(loads + settings)} needs the elastic advance; '
                               'history=True has no external load and no step option')
    _term_conflicts(options, selected)
    names = [name for name, stage, _ in selected if _term_state(stage)]
    if not names and not settings:
        return None
    if device == 'trn':
        raise NotImplementedError(f'{(names + settings)[0]} needs the host FEM advance (devices cpu and simulator)')
    variant = {}
    if stress is not None:
        name, glue, constants = stress
        variant = dict(stress=name, stress_entry=glue.run, stress_constants=MappingProxyType(dict(constants)))
    initial = _term_initial(selected, options.mesh, options.state)
    for field, option in (('nodal', nodal), ('advance', whole)):
        settings_of, values = _option_settings(field, option)
        variant.update(settings_of)
        initial.update(values)
    return step_fem.Advance(sizes=_term_sizes(selected), initial=initial, **variant)


def _check_term_dt(terms, dt):
    """Refuse a ``dt`` that is not uniform within each environment when a selected term reads it.

    The terms take one step per environment (``dt[:, 0]``), while the elastic advance takes a step per node;
    ``_advance.uniform_dt`` says so in the error. The step options and the queries check the same when they run.
    """
    readers = [name for name in (ops.get(getattr(item, 'name', item)).name for item in terms)
               if name in OPERATORS and 'state.dt' in OPERATORS[name].reads.values()]
    if readers:
        _advance_glue.uniform_dt(dt, f'fem Options.state: {", ".join(readers)}')


def _refuse_wide_terms(options, partitions):
    """Refuse terms on the wide path (``partitions`` above 1), naming them and the reason.

    The wide path runs the elastic advance alone. Gravity and the material damping are part of that advance;
    every term is a kernel, or a host advance with kernels, that holds the whole mesh in one SBUF partition.
    The step options are refused by ``step_fem._prepare``.
    """
    if partitions in (None, 1) or isinstance(partitions, (bool, np.bool_)) or not options.terms:
        return
    names = ', '.join(str(getattr(item, 'name', item)) for item in options.terms)
    raise OptionsError(f'fem Options.terms: terms {names}: the wide path (partitions={partitions}, a mesh beyond one '
                       'SBUF '
                       'partition) runs the elastic advance alone. Its body acceleration (gravity) and material '
                       'damping '
                       '(bulk and shear damping) run there, but every term runs a kernel that holds the whole mesh in '
                       'one partition. Leave the terms out, or use device "cpu", which has no size limit')


@dataclass(frozen=True)
class Options:
    """Tetrahedral FEM advance.

    mesh       the shared tetrahedral mesh and material table: any object (``types.SimpleNamespace``
               will do) with the integer sizes ``nnode``, ``ntet`` and ``nmaterial`` and one array per
               spec of ``ns.fem.MODEL_FIELDS``, named ``spec.name``.
    state      the initial batch, with the Sim's ``nenv`` and ``dtype``:
               ``ns.fem.FemData(nenv, dtype, **arrays)`` with one array per spec of ``ns.fem.FIELDS``.
    history    the mixed viscoelastic and J2 advance instead of the elastic one; cpu and simulator only.
    terms      operators of ``OPERATORS`` that run before or after every step or after a reset, each a
               name or ``ns.ops.Use(name, **constants)``:
               Before the step, adding a nodal force to ``external_force``:
               ``fem_active_fiber`` (direction, stiffness, contraction, tau, ctrl, enabled): activation of
               each element (the term field ``activation``, starting at 0) relaxes toward the control in
               the term field ``fiber_ctrl`` (env, element; starts at the constant ``ctrl``; write it
               before each step to actuate) and drives a fiber force; elements that are not valid are
               disabled;
               ``fem_cavity_pressure`` (faces, cavity, reference_volume, reference_pressure,
               external_pressure, gamma, active): polytropic gas pressure on the walls of closed cavities;
               ``fem_fiber`` (direction, stiffness, prestretch): passive tension-only fibers in the valid
               elements;
               ``fem_foundation`` (faces, weights, area, support_reference, support_displacement,
               support_velocity, stiffness, damping): spring and dashpot support over boundary faces;
               ``fem_hydrostatic_face`` (faces, plane_point, plane_normal, density, gravity): still-liquid
               pressure on the submerged faces;
               ``fem_interface_tie`` (nodes_a, weights_a, nodes_b, weights_b, area, normal_stiffness,
               tangent_stiffness, normal_damping, tangent_damping, active): ties between paired surface
               points of the mesh, both sides loaded; the normal of each point is the current normal of its
               side-A triangle;
               ``fem_pressure_tangent`` (faces, pressure): follower pressure on oriented faces;
               ``fem_rayleigh_loss`` (alpha, beta): Rayleigh mass- and stiffness-proportional damping force
               with the mesh's Lame parameters;
               ``fem_region_pressure`` (region, bulk): penalty pressure keeping each region's volume;
               ``fem_rotating_frame`` (origin, acceleration, omega, alpha): translation, centrifugal,
               Coriolis and Euler loads of a moving frame on the free nodes;
               ``fem_surface_drag`` (faces, flow, density, normal_coeff, tangent_coeff): quadratic drag of a
               prescribed flow;
               ``fem_surface_energy`` (faces, tension, active): surface tension on boundary faces;
               ``fem_surface_load`` (faces, pressure, traction): pressure and traction on current faces.
               After the step, writing ``temperature``:
               ``fem_aniso_conduction`` (axes, conductivity, nodal_capacity): conduction in material axes
               that follow the mesh;
               ``fem_damping_heat`` (conversion, nodal_capacity): heat of the viscous damping of the mesh's
               ``bulk`` and ``shear``;
               ``fem_heat_transfer`` (conductivity, heat_capacity, heat_flux, convection, ambient):
               explicit conduction with surface flux and convection;
               ``fem_implicit_heat`` (conductivity, heat_capacity, iterations, source): implicit conduction
               by Jacobi sweeps in the valid elements;
               ``fem_interface_heat`` (points_a, face_a, points_b, face_b, capacity, resistance, active,
               fraction): exchange across a contact resistance between two boundary patches of the mesh;
               ``fraction`` is the share of each face a pair carries: None (the default) for equal shares
               among the samples bound to a face, a scalar or one (pair,) array for both sides, or a tuple
               ``(fraction_a, fraction_b)`` for each side's own;
               ``fem_open_interface_heat`` (nodes_a, weights_a, nodes_b, weights_b, capacity, area,
               resistance, cutoff, residual, opening, damage): exchange between bound point pairs whose
               conductance falls as the pair opens or is damaged; the opening and damage of each pair are
               the term fields ``interface_opening`` and ``interface_damage`` (env, pair; starting at
               ``opening`` and ``damage``; write them before each step);
               ``fem_phase_enthalpy`` (solid_capacity, liquid_capacity, latent_heat, solidus, liquidus,
               solid_conductivity, liquid_conductivity, heat_flux, convection, ambient, plateau_fraction):
               conduction with melting and freezing; the nodal enthalpy is the term field ``enthalpy``
               (starting at the enthalpy of the initial temperature, with ``plateau_fraction`` on a melting
               plateau) and ``temperature`` is recovered from it after every step, so no other term or
               option may write ``temperature`` with it and a written ``temperature`` needs its ``enthalpy``;
               ``fem_relaxation_heat`` (branch_lambda, branch_mu, tau, heat_capacity, heat_fraction):
               Maxwell branches (element, branch) relaxing over each step with the mesh's Lame parameters
               as equilibrium moduli; each branch constant is a scalar (one branch), a (branch,) row or an
               (element, branch) table; the strain and branch history are the term fields
               ``relaxation_strain`` and ``relaxation_history`` (starting at zero, zero again after
               ``sim.reset``), and the dissipated heat raises ``temperature``;
               ``fem_surface_convection`` (faces, capacity, ambient, coefficient, insulated): convection of
               the exterior faces with an ambient fluid;
               ``fem_surface_radiation`` (heat_capacity, emissivity, ambient): radiation of the deformed
               exterior;
               ``fem_thermal_boundary`` (faces, heat_flux, conduction_power, nodal_capacity,
               target_temperature): surface heat flux and prescribed nodal temperatures;
               ``fem_volume_heat`` (heat_capacity, source, corner_source, conductivity, faces, ambient,
               coefficient, insulated): volume sources in the valid elements, then Fourier conduction
               through them and convection of the exterior ``faces`` (those not ``insulated``) with an
               ambient fluid;
               ``fem_thermoelastic_work`` (reference_temperature, alpha, heat_capacity): thermoelastic
               heating and cooling; the nodal force of its thermal stress is added to ``external_force``
               for the next step;
               ``fem_chamber_heat`` (faces, cavity, capacity, gas_capacity, gamma, external_pressure,
               coefficient, insulated, active, internal_energy, previous_volume): the gas energy and volume
               of each cavity are the term fields ``gas_energy`` and ``gas_volume`` (starting at
               ``internal_energy`` and ``previous_volume``); writes ``temperature`` and adds the gas
               pressure load to ``external_force`` for the next step;
               ``fem_plastic_heat`` (heat_fraction, heat_capacity; ``history=True`` only): heats the nodes
               with the plastic work between ``previous_equivalent_plastic_strain`` and
               ``equivalent_plastic_strain``.
               A term that keeps term state (every term field but ``external_force``) is selected once.
               The constants that only give a term field its starting value (``ns.fem.Solver.TERM_SEEDS``:
               ``fem_active_fiber`` ctrl, ``fem_chamber_heat`` internal_energy and previous_volume,
               ``fem_open_interface_heat`` opening and damage, ``fem_phase_enthalpy`` plateau_fraction) are
               read once, when the topic is attached; ``sim.configure`` refuses them. Write the term
               field instead (``fiber_ctrl``, ``gas_energy`` and ``gas_volume``, ``interface_opening`` and
               ``interface_damage``, ``enthalpy``) with ``sim.solver('fem').write``.
               The constants that set the size of a term field (``ns.fem.Solver.TERM_SIZES``:
               ``fem_chamber_heat`` cavity, ``fem_open_interface_heat`` nodes_a and nodes_b,
               ``fem_relaxation_heat`` branch_lambda, branch_mu and tau) fix that size when the topic is
               attached; ``sim.configure`` refuses a new value that changes the cavity, pair or branch count
               (attach the term again with it). A new value with the same count is accepted.
    stress     None for the StVK stress of the elastic advance, or ``ns.ops.Use(name, **constants)``, with
               every constant listed below, that replaces it (the viscous force stays; ``strain``,
               ``second_piola``, ``first_piola`` and ``elastic_force`` hold the replacement's values):
               ``fem_thermal_strain`` (reference_temperature, alpha), isotropic thermal expansion;
               ``fem_directional_expansion`` (reference_temperature, axes, alpha), expansion in material axes;
               ``fem_prestrain`` (prestrain), a stress-free map per element;
               ``fem_creep`` (bulk, shear, mobility, substeps), linear deviatoric creep with the term field
               ``creep_strain``; the mesh's Lame parameters are not used;
               ``fem_thermal_creep`` (capacity, thresholds, parameters, fraction, faces, ambient, coefficient,
               substeps, insulated), temperature-banded creep (``parameters`` indexed by material slot) that
               also writes ``temperature``. The two creep stresses are small-strain: ``second_piola`` and
               ``first_piola`` both hold the stress.
    nodal      None for the node update of the elastic advance (``fem_nodal_step``), or
               ``ns.ops.Use(name, **constants)``, with every constant listed below, that replaces its
               position, velocity and reaction (the assembly of ``internal_force`` and ``total_force``
               stays; ``stress`` may also be set):
               ``fem_prescribed_motion`` (constrained, support_id, nsupport): the axes marked in the term
               field ``constrained`` (env, node, 3; starts at the constant ``constrained``) move to the
               term field ``target_position`` (starts at the initial position; write it before each
               step), the others by semi-implicit Euler with the lumped mass; every node needs mass;
               fixed nodes keep their state; the support wrench is not kept;
               ``fem_consistent_damping`` (alpha, beta): backward Euler velocity with consistent mass
               and Rayleigh damping (alpha mass-, beta stiffness-proportional) under the step's total
               force, then x + dt v' on free nodes; dense, for small meshes; a free node that no valid
               element touches in an environment keeps its velocity, moves by x + dt v and has no
               reaction, as in the plain node update.
    advance    None for the explicit elastic advance (``fem_elastic_step``), or
               ``ns.ops.Use(name, **constants)``, with every constant listed below, that replaces it as a
               whole (``stress`` and ``nodal`` must then be None). The fields it returns are written, the
               others keep their values:
               ``fem_budgeted_substeps`` (max_substeps, safety): wave-limited StVK substeps; each step
               asks for dt plus the time the budget left in the term field ``remaining_dt``;
               ``fem_creep_consistent`` (bulk, shear, mobility, substeps): creep material with
               consistent mass; writes ``creep_strain``, ``strain``, both Piola fields, ``elastic_force``
               and ``reaction``; fixed nodes are stationary;
               ``fem_linear_implicit`` (iterations): small-strain backward Euler by CG rounds; fixed
               nodes are stationary;
               ``fem_mixed_pressure`` (bulk, shear, rounds): near-incompressible rounds with the element
               pressure in the term field ``element_pressure``; takes no body acceleration;
               ``fem_nonlinear_step`` (iterations): backward Euler StVK with Newton rounds; writes
               ``reaction``;
               ``fem_thermal_clock`` (mechanical_dt, thermal_period, max_substeps, faces, capacity,
               ambient, coefficient, thermal_fixed, insulated): mechanics and surface convection on
               their own clocks, in the term fields ``clock_time``, ``pending_heat``, ``pending_dt``,
               ``next_thermal_time`` (starts at ``thermal_period``) and ``remaining_dt``; writes
               ``temperature``; every element must be valid.
               ``fem_budgeted_substeps``, ``fem_mixed_pressure`` and ``fem_thermal_clock`` take no
               ``external_force``: load terms are refused with them, and a nonzero ``external_force``
               written by hand stops the step. The others add it to the consistent body load.
    partitions SBUF partitions per environment of the elastic step on the simulator and trainium (a divisor
               of 128). None (the default) and 1 keep today's kernels, one environment per partition. 128
               runs the wide stages: one environment over the 128 partitions of a launch; a mesh whose wide
               stages do not fit one partition runs the streamed stages instead (the fields stay in device
               memory and pass through SBUF a few rows at a time). ``scene.build`` (``build_fem.build``) sets
               128 for an elastic mesh whose step does not fit one partition.
               P > 1 needs the elastic advance: no history, terms, stress, nodal or advance options, and
               one environment per partition (``ns.envs_per_partition`` 1); the body acceleration (gravity,
               ``sim.solver('fem').write(acceleration=...)``), the material damping (bulk and shear damping)
               and the stress state the advance writes are part of it and run there. cpu checks the value
               and keeps one environment per row.

    Load terms add to ``external_force`` (env, node, 3): the next elastic advance adds it to the body
    load and sets it to zero, so ``internal_force`` excludes it and ``reaction`` includes it. It can
    also be written with ``sim.solver('fem').write(external_force=...)`` for the next step. Terms and
    options that use the term state (``ns.fem.TERM_FIELDS``, whose axes are in ``ns.fem.AXES``) need
    the host advance (device cpu or simulator); with them ``sim.solver('fem')`` reads, writes and resets
    those fields too.

    Every array has the axes ``ns.fem.AXES[spec.name]``, sized env = ``nenv``, node = ``nnode``,
    element = ``ntet``, material = ``nmaterial``, corner = 4, parameter = 5, xyz = row = column = 3,
    cavity = the cavities of ``fem_chamber_heat``, pair = the pairs of ``fem_open_interface_heat``,
    branch = the branches of ``fem_relaxation_heat`` (0 when not selected), and the dtype of
    ``spec.kind``: ``dtype`` for real, an integer type for int, ``bool`` for bool.

    On request: ``sim.query('fem_stable_step', max_substeps=..., safety=...)`` (elastic-wave stable
    step and substep plan), ``sim.query('fem_heat_step_budget', axes=..., conductivity=...,
    nodal_capacity=..., max_substeps=...)`` (stable explicit heat step and substep plan),
    ``sim.query('fem_stress_recovery', owner=..., weights=..., normal=...)`` (Cauchy stress at elements,
    nodes and surface points), ``sim.tool('fem_restart', action=..., saved=..., reset=...)`` (checkpoint
    export and restore by stable IDs of the ``ns.fem.FIELDS`` state; refused when the selected terms or
    options carry term state from step to step), ``sim.tool('fem_shard_layout', groups=..., G=...)``
    (environment shard partition and migration; plain advance only, without term state).

    The operators of ``OPERATORS`` marked standalone are not part of the step; call them by name
    through ``ns.ops``.
    """

    mesh: object
    state: object
    history: bool = False
    terms: tuple = ()
    stress: object = None
    nodal: object = None
    advance: object = None
    partitions: int | None = None

    topic = 'fem'

    def attach(self, sim):
        """Build the FEM part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The FEM :class:`Solver` handle, the elastic or history advance with the selected terms, the
            initial state arrays and the model edit that adds the mesh.

        Raises
        ------
        NotImplementedError
            ``history`` or a host-only term or option on device ``"trainium"``; they run on devices
            ``"cpu"`` and ``"simulator"``.
        ValueError
            The model already declares a step extension, ``state`` does not match the simulation's
            ``nenv`` or dtype, the mesh or state is invalid (``dt`` negative or not finite included), the
            selected terms and options conflict, or a selected term reads a ``dt`` that is not uniform within
            an environment. A term constant that breaks a rule of its operator (``CONSTANT_CHECKS``: the
            tables and starting values of ``fem_chamber_heat``, ``fem_open_interface_heat`` and
            ``fem_active_fiber`` among them) raises an OptionsError (also a ValueError) naming the term and
            the constant.
        """
        if sim._device == 'trn' and self.history:
            raise NotImplementedError('FEM material history requires device cpu or simulator')
        if plan.declarations(sim._model):
            raise ValueError('Sim extensions already enabled')
        if self.state.nenv != sim._data.nenv or self.state.dtype != sim._data.dtype:
            raise OptionsError(f'fem Options.state: the batch holds nenv={self.state.nenv} of dtype '
                               f'{self.state.dtype}; the Sim has nenv={sim._data.nenv} of dtype {sim._data.dtype}')
        given = self.partitions
        if given is not None and (isinstance(given, (bool, np.bool_)) or not isinstance(given, (int, np.integer))
                                  or given < 1 or 128 % given):
            # checked on every device, so a value refused on simulator and trainium is refused on cpu too
            raise OptionsError(f'fem Options.partitions: partitions must be None or a divisor of 128, got {given!r}')
        # only the partitions given here: None keeps P = 1 (no device passed, so step_fem never picks by size)
        partitions = given if sim._device in ('sim', 'trn') else None     # cpu: one environment per row
        _refuse_wide_terms(self, partitions)
        selected = attach.resolve(self.topic, OPERATORS, self.terms, _OPTION_GLUE)
        # the constants that size or seed term fields are checked before _advance reads them (Sim.attach checks
        # every term's constants with Solver.check_constants only after this returns)
        for name, _, constants in selected:
            if name in CONSTANT_CHECKS:
                CONSTANT_CHECKS[name](sim, self, constants)
        advance = _advance(self, selected, sim._device)
        _check_term_dt(self.terms, self.state.dt)
        base = sim._model
        model, initial = step_fem._prepare(base, self.mesh, self.state, self.history, advance, partitions=partitions)
        if advance is None:
            item = step_fem.HISTORY if self.history else step_fem.ELASTIC
        else:
            item = step_fem.HISTORY_TERMS if self.history else step_fem.ELASTIC_TERMS
        if sim._device == 'trn':
            extensions = step_fem._resident_items(model)
        elif sim._device == 'sim' and advance is not None:
            extensions = (step_fem._host(item),)
        else:
            extensions = (item,)
            step_fem._entry(sim._device, item)
        return Attachment(Solver(sim, self, initial), extensions=extensions, initial=initial,
                          prepare=partial(_mesh_model, self, base, model, advance))


class Solver(attach.Solver):
    """Handle of the attached FEM advance: the FEM state fields and the term state, by name.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('fem')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The FEM options that were attached.
    initial : mapping
        The initial arrays of the declared fields; their shapes and dtypes make up ``fields``.
    """

    topic = 'fem'
    OPERATORS = OPERATORS
    OPTION_GLUE = _OPTION_GLUE
    # {term: {constant: term field}}: constants read only at attach; Sim.configure refuses them.
    TERM_SEEDS = TERM_SEEDS
    # {term: {constant: term model size}}: constants that size term fields at attach; see check_configure.
    TERM_SIZES = TERM_SIZES
    # {term: check(sim, options, constants)}: the constant checks of check_constants (attach and Sim.configure).
    CONSTANT_CHECKS = CONSTANT_CHECKS

    def __init__(self, sim, options, initial):
        super().__init__(sim, options)
        self.fields = MappingProxyType({name: (value.shape[1:], value.dtype) for name, value in initial.items()})
        self._enthalpy = any(ops.get(getattr(item, 'name', item)).name == 'fem_phase_enthalpy'
                             for item in options.terms)

    def check_configure(self, name, current, constants):
        """Refuse new constants of an attached term that would change the size of one of its term fields.

        ``Sim.configure`` calls it before it stores the new constants. The term fields of ``TERM_SIZES``
        are sized when the topic is attached, so a new ``cavity``, ``nodes_a``, ``nodes_b`` or branch
        table must keep the cavity, pair or branch count; a new value with the same count is accepted.

        Parameters
        ----------
        name : str
            Operator name of the term.
        current : mapping
            The term's constants in force.
        constants : mapping
            The new values given to ``sim.configure``.

        Raises
        ------
        OptionsError
            A new value changes a term model size, or a new ``cavity``, ``faces``, ``nodes_a`` or ``nodes_b``
            breaks the operator's rule for that table (integer, its shape, IDs contiguous from 0).
        ValueError
            The branch constants of ``fem_relaxation_heat`` do not broadcast to (element, branch).
        """
        if set(constants) & set(TERM_SIZES.get(name, {})):
            # a malformed table is refused by name here, not by the sizing below; a pair count that differs from
            # the other table's is reported by _resized as a change of the attached count
            options, sim = getattr(self, 'options', None), getattr(self, '_sim', None)
            _check_sizing(name, {**current, **constants},
                          None if options is None else len(options.mesh.reference),
                          None if sim is None else sim._data.nenv, pairs=False)
        resized = _resized(name, current, constants)
        if resized:
            changes = '; '.join(f'{constant} gives {size} {new}, attached with {attached}'
                                for constant, size, attached, new in resized)
            raise OptionsError(f'{name}: {changes}. The term fields are sized when the topic is attached; '
                               f'attach the term again with the new value')

    def read(self, *fields, env_ids=None):
        """Return a copy of FEM state fields.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first.

        Raises
        ------
        ValueError
            A name is not a field.
        """
        names = tuple(dict.fromkeys(fields)) or tuple(self.fields)
        unknown = [name for name in names if name not in self.fields]
        if unknown:
            raise ValueError(f'fem solver: unknown field {", ".join(unknown)}')
        state = step_extension.read_state(self._sim, self.topic)
        if env_ids is None:
            return {name: state[name] for name in names}
        ids = self._sim._env_ids(env_ids)
        return {name: state[name][ids] for name in names}

    def write(self, env_ids=None, **fields):
        """Replace declared fields for subsequent steps, whole batch.

        ``acceleration`` goes through ``step_fem.set_acceleration`` (elastic advance only); every other
        declared field through ``attach.write_state``. With ``fem_phase_enthalpy`` selected, ``temperature``
        is written together with ``enthalpy``. Every field is checked before any is stored, so a refused write
        changes nothing.

        Parameters
        ----------
        env_ids : None
            Must be None: a write replaces every environment.
        **fields : ndarray
            New values by field name, each of the field's full ``(nenv, ...)`` shape and dtype.

        Raises
        ------
        NotImplementedError
            ``env_ids`` is given.
        ValueError
            A name is not a field, ``temperature`` is written without ``enthalpy`` under
            ``fem_phase_enthalpy``, ``acceleration`` is written without the elastic advance, ``dt`` is
            written not uniform within an environment while a selected term reads it, or an array has the
            wrong shape or dtype.
        """
        if env_ids is not None:
            raise NotImplementedError('fem solver: write replaces the whole batch; env_ids is not available')
        unknown = [name for name in fields if name not in self.fields]
        if unknown:
            raise ValueError(f'fem solver: unknown field {", ".join(unknown)}')
        if self._enthalpy and 'temperature' in fields and 'enthalpy' not in fields:
            raise ValueError('fem solver: fem_phase_enthalpy recovers temperature from enthalpy after every step; '
                             'write enthalpy with temperature')
        if 'dt' in fields:
            _check_term_dt(self.options.terms, fields['dt'])
        others = attach.qualified(self._sim, self.topic,
                                  {name: value for name, value in fields.items() if name != 'acceleration'})
        # every field is checked before any is stored, so a refused write changes nothing
        attach.check_state(self._sim, **others)
        if 'acceleration' in fields:
            step_fem.set_acceleration(self._sim, fields['acceleration'])
        if others:
            attach.write_state(self._sim, **others)

    def reset(self, env_ids=None):
        """Restore environments to their initial state, the declared FEM state included.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.
        """
        step_extension.reset(self._sim, env_ids)
