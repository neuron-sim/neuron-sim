"""Cable options and solver handle: the resident cable advance and its frames.

``Options(target, materials, controls)`` declares the cable advance over the grid ``target`` with one
material binding per cable (model numerics ``cable_ncable`` and ``cable_capacity``). It runs on
devices ``"simulator"`` and ``"trainium"``. ``sim.solver('cable')`` reads the cable snapshot
after a step and binds the next frame with ``write``. A step that no ``write`` preceded binds the next frame from
the last commit itself (``Solver.before_step``), so ``sim.step(n)`` advances the cable on every device.
``OPERATORS`` says which operators of the topic run inside the step; the others are not part of the
step and are called by name through ``ns.ops``. ``TERM_STATE`` lists, for each row, the ``Options`` fields it
needs besides its own selection.

``Options(terms=...)`` switches on the operators of ``OPERATORS`` marked ``before``, ``after`` or
``reset``; ``sim.query(name, ...)`` and ``sim.tool(name, ...)`` run the rows marked ``query`` and
``tool``. Their host glue is in ``neuron_sim.cable.wiring``: it reads the last committed snapshot with
``Solver.committed``, lays the live chains out with ``Solver.chains`` and adds nodal loads to the bound
frame with ``Solver.load``.

``Options(axial=..., node_step=..., chain=..., bending=...)`` selects another way for the advance to compute one of its
parts; the selected operator is emitted into the cable program in place of the step operator it replaces:
``axial='implicit'`` (cable_axial_implicit instead of cable_axial_step), ``axial='plastic'``
(cable_plastic_stretch) and ``axial='creep'`` (cable_axial_creep) instead of the axial spring-damper,
``node_step='added_mass'`` (cable_added_mass instead of cable_node_step), ``chain='network'``
(cable_network instead of cable_full_step), ``axial='thermal'`` (cable_thermal_strain, a rest length that
follows the node temperatures), ``bending='anisotropic'`` (cable_anisotropic_bending: two section axes)
and ``bending='plastic'`` (cable_bend_plasticity: permanent bends) instead of cable_bending. Their constants
are ``Options.parameters``; they run on ``device="simulator"`` only.

The thermal operators keep node temperatures in the added step field ``cable_node_temperature``
(``Options.state``): ``terms`` after every step ``cable_heat`` (conduction, surface exchange, sources),
``cable_convection``, ``cable_radiation``, ``cable_dissipation_heat`` (heat of the axial damping),
``cable_plastic_heat`` (plastic stretching and its heat) and ``cable_thermal_junction`` (exchange with
lumped junctions, ``cable_junction_temperature``); before every step ``cable_bending_heat`` (viscous
hinges: nodal loads and their heat). Added step fields are kept on the host path; on trainium the resident batch
carries ``cable_node_temperature`` (declared only when a thermal term is selected, which the resident program
neither reads nor writes), so ``cable_heat``, ``cable_convection``, ``cable_radiation``, ``cable_dissipation_heat``
and ``cable_bending_heat`` run there; the other added fields, and ``cable_plastic_heat`` (it writes the committed
plastic stretch), run on the simulator only.

The rotational operators keep what the node positions do not hold in added step fields: material directors
and axial spins of the segments (``cable_material``, ``cable_spin``) and rigid sections
(``cable_section_quat``, ``cable_section_omega``). ``terms`` after every step: ``cable_twist`` (torsion and
spin), ``cable_twist_dissipation`` (viscous twisting and its heat), ``cable_section_motion`` (section
rotation) and ``cable_rotary_support`` (supports at the cable ends, ``cable_support_angle``); before every
step, as nodal loads of the coming step: ``cable_extension_twist`` (stretch-twist coupling),
``cable_shear`` (shear against the sections) and ``cable_thermal_bend`` (bending from a temperature gradient
across the section, ``cable_temperature_gradient``). ``sim.query('cable_bend_twist', stiffness=...)``
evaluates the coupled bending and torsion of the committed chains for those directors.

The slider operators move masses along the cables, kept in the added ``cable_slider_*`` fields (one row per
slider; ``Options.state['cable_slider_arc']`` sets their number). One of them runs before every step, on the
committed chains, and its loads join the nodal loads of the coming step: ``cable_sliding_mass`` (free masses
with hard end stops), ``cable_slider_stop`` (soft buffers at the cable ends), ``cable_slider_train`` (ordered
masses with a minimum spacing), ``cable_reel_slider`` (masses on a reeled cable, ``cable_reel_length``) or
``cable_reel_handoff`` (masses handed between the cable and its end supports as material sweeps past).

The support operators couple the cables to supports whose state the step does not hold. Before every step, as
nodal loads (and node masses) of the coming step: ``cable_end_buffer`` (cable ends on spring-damper carriages
with travel stops, ``cable_buffer_displacement``, ``cable_buffer_speed``), ``cable_capstan`` (stick-slip wraps
around fixed drums, ``cable_wrap_rest_length``, ``cable_wrap_slip``), ``cable_dynamic_pulley`` (two cable ends
over a pulley with rotor inertia, ``cable_pulley_*``), ``cable_guide`` (point guides with a length limit),
``cable_release`` (end bindings that break after sustained overload, ``cable_connected``,
``cable_overload_time``), ``cable_distributed_mass`` (masses attached along the cables, ``cable_attachment``) and
``cable_layered_spool`` (drums at the cable ends loaded by the end tension, ``cable_drum_angle``,
``cable_drum_speed``; the drum payout sets the ``speed`` control of the end segment).

``Options(reel=...)`` selects how the advance pays the cable out in place of cable_winch: ``reel='dual'``
(cable_dual_reel: both ends of every cable from one material budget, ``cable_reel_interval``), ``reel='buffer'``
(cable_reel_buffer: every drum feeds its span over a sprung sliding buffer, ``cable_reel_displacement``,
``cable_reel_speed``) or ``reel='substeps'`` (cable_reel_substeps: a piecewise-linear length command projected in
substeps). ``Options(transport='material')`` remaps segment mass, momentum, markers (``cable_marker``) and a
scalar (``cable_scalar``) with cable_material_transport when ``write`` binds a frame, in place of the mass and
momentum transfer of cable_batch_state. Like the other variants they run on ``device="simulator"`` only.

Fluid and load terms, before every step, as nodal loads (and node masses) of the coming step: ``cable_buoyancy``
(hydrostatic buoyancy below a water level), ``cable_drag`` (linear drag in a uniform flow), ``cable_mass_load``
(lumped mass and distributed loads) and ``cable_tapered_section`` (the same for tapered circular sections, whose
axial stiffness also sets the ``stiffness`` control of each segment).
``sim.query('cable_bending_geometry')`` returns the discrete bending geometry of the committed chains.
``sim.tool(name, ...)``: ``cable_restart`` (export the committed step state, or restore a saved one into the next
frame), ``cable_scene_layout`` (static topology from sampled curves), ``cable_shard_layout`` (row map between a
device batch and its shards) and ``scene_cable_spools`` (static spool path tables).
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_step_state
from neuron_sim.cable.wiring import (_frames, _sliders, _supports, cable_bend_twist, cable_bending_geometry,
                                     cable_bending_heat, cable_buoyancy, cable_capstan, cable_convection,
                                     cable_dissipation_heat, cable_distributed_mass, cable_drag, cable_dynamic_pulley,
                                     cable_end_buffer, cable_extension_twist, cable_guide, cable_heat,
                                     cable_layered_spool, cable_mass_load, cable_material_transport, cable_plastic_heat,
                                     cable_radiation, cable_reel_handoff, cable_reel_slider, cable_release,
                                     cable_restart, cable_rotary_support, cable_scene_layout, cable_section_motion,
                                     cable_shard_layout, cable_shear, cable_slider_stop, cable_slider_train,
                                     cable_sliding_mass, cable_tapered_section, cable_thermal_bend,
                                     cable_thermal_junction, cable_twist, cable_twist_dissipation, scene_cable_spools)
from neuron_sim.errors import OptionsError
from neuron_sim.runtime import attach
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.attach import Attachment, Stage

__all__ = ['OPERATORS', 'TERM_STATE', 'Chains', 'Options', 'Solver', 'chains', 'remap']

_TEMPERATURE = {'sim': 'sim', 'device': 'device', 'temperature': 'state.cable_node_temperature'}
_MATERIAL = {'sim': 'sim', 'device': 'device', 'material': 'state.cable_material'}
_SPIN = {**_MATERIAL, 'spin': 'state.cable_spin'}
_SECTIONS = {'sim': 'sim', 'device': 'device', 'quat': 'state.cable_section_quat',
             'omega': 'state.cable_section_omega'}
_SLIDER = {'sim': 'sim', 'device': 'device', 'arc': 'state.cable_slider_arc', 'mass': 'state.cable_slider_mass',
           'cable': 'state.cable_slider_cable'}
_RIDE = {'arc': 'state.cable_slider_arc', 'speed': 'state.cable_slider_speed',
         'velocity': 'state.cable_slider_velocity'}

OPERATORS = {
    'cable_added_mass': Stage('step', option='node_step', value='added_mass'),
    'cable_axial_creep': Stage('step', option='axial', value='creep'),
    'cable_axial_implicit': Stage('step', option='axial', value='implicit'),
    'cable_axial_step': Stage('step'),
    'cable_batch_state': Stage('step'),
    'cable_bending': Stage('step'),
    'cable_full_step': Stage('step'),
    'cable_network': Stage('step', option='chain', value='network'),
    'cable_node_force': Stage('step'),
    'cable_node_step': Stage('step'),
    'cable_plastic_stretch': Stage('step', option='axial', value='plastic'),
    'cable_resident': Stage('step'),
    'cable_step_entry': Stage('step'),
    'cable_step_state': Stage('step'),
    'cable_tension_limit': Stage('step'),
    'cable_thermal_strain': Stage('step', option='axial', value='thermal'),
    'cable_viscoelastic': Stage('step'),
    'cable_winch': Stage('step'),
    'cable_dual_reel': Stage('step', option='reel', value='dual'),
    'cable_reel_buffer': Stage('step', option='reel', value='buffer'),
    'cable_reel_substeps': Stage('step', option='reel', value='substeps'),
    'cable_material_transport': Stage('step', option='transport', value='material'),
    'step_cable': Stage('step'),
    'cable_anisotropic_bending': Stage('step', option='bending', value='anisotropic'),
    'cable_axial_damping': Stage(
        'standalone', reason='damping is fused into cable_axial_step, which reuses only a helper of this operator'),
    'cable_axial_force': Stage(
        'standalone', reason='the spring force is fused into cable_axial_step, which reuses only its length helper'),
    'cable_bend_plasticity': Stage('step', option='bending', value='plastic'),
    'cable_bend_twist': Stage('query', reads={'sim': 'sim', 'device': 'device'}, entry=cable_bend_twist.run),
    'cable_bending_geometry': Stage(
        'query', reads={'sim': 'sim', 'device': 'device'}, entry=cable_bending_geometry.run),
    'cable_bending_heat': Stage(
        'before', reads=_TEMPERATURE, writes={'temperature': 'state.cable_node_temperature'},
        constants=('damping', 'heat_capacity'), entry=cable_bending_heat.run),
    'cable_buoyancy': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'}, constants=('water_level', 'gravity', 'density', 'area'),
        entry=cable_buoyancy.run),
    'cable_capstan': Stage(
        'before', reads={'sim': 'sim', 'device': 'device', 'rest_length': 'state.cable_wrap_rest_length',
                         'slip': 'state.cable_wrap_slip'},
        writes={'rest_length': 'state.cable_wrap_rest_length', 'slip': 'state.cable_wrap_slip'},
        constants=('wraps', 'center', 'axis', 'radius', 'winding', 'friction', 'stiffness'),
        entry=cable_capstan.run),
    'cable_convection': Stage(
        'after', reads=_TEMPERATURE, writes={'temperature': 'state.cable_node_temperature'},
        constants=('flow', 'radius', 'ambient_temperature', 'heat_capacity', 'axial_transfer', 'transverse_transfer'),
        entry=cable_convection.run),
    'cable_dissipation_heat': Stage(
        'after', reads=_TEMPERATURE, writes={'temperature': 'state.cable_node_temperature'},
        constants=('expansion', 'reference_temperature', 'heat_capacity'), entry=cable_dissipation_heat.run),
    'cable_distributed_mass': Stage(
        'before', reads={'sim': 'sim', 'device': 'device', 'table': 'state.cable_attachment',
                         'cable': 'state.cable_attachment_cable'},
        writes={'table': 'state.cable_attachment'}, constants=('rate', 'velocity_in', 'velocity_out'),
        entry=cable_distributed_mass.run),
    'cable_drag': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'}, constants=('flow', 'axial_drag', 'transverse_drag'),
        entry=cable_drag.run),
    'cable_dynamic_pulley': Stage(
        'before', reads={'sim': 'sim', 'device': 'device', 'angle': 'state.cable_pulley_angle',
                         'angular_velocity': 'state.cable_pulley_speed', 'length': 'state.cable_pulley_length'},
        writes={'angle': 'state.cable_pulley_angle', 'angular_velocity': 'state.cable_pulley_speed',
                'length': 'state.cable_pulley_length'},
        constants=('ends', 'center', 'center_velocity', 'guide_offset', 'radius', 'inertia', 'drive_torque',
                   'min_length', 'max_length'),
        entry=cable_dynamic_pulley.run),
    'cable_end_buffer': Stage(
        'before', reads={'sim': 'sim', 'device': 'device', 'displacement': 'state.cable_buffer_displacement',
                         'speed': 'state.cable_buffer_speed'},
        writes={'displacement': 'state.cable_buffer_displacement', 'speed': 'state.cable_buffer_speed'},
        constants=('ends', 'origin', 'axis', 'mass', 'stiffness', 'damping', 'lower', 'upper'),
        entry=cable_end_buffer.run),
    'cable_extension_twist': Stage(
        'before', reads=_MATERIAL,
        constants=('axial_stiffness', 'torsional_stiffness', 'coupling', 'rest_twist'),
        entry=cable_extension_twist.run),
    'cable_frame_transport': Stage(
        'standalone', reason='no stage of its own: the rotational terms, the bending variants and the cable_bend_twist '
                             'query call it (wiring/_frames.py) for the default directors of cable_material'),
    'cable_guide': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('guides', 'guide_position', 'guide_velocity', 'target_length', 'stiffness', 'damping',
                   'target_rate'),
        entry=cable_guide.run),
    'cable_heat': Stage(
        'after', reads=_TEMPERATURE, writes={'temperature': 'state.cable_node_temperature'},
        constants=('area', 'conductivity', 'heat_capacity', 'transfer', 'ambient', 'edge_source'),
        entry=cable_heat.run),
    'cable_layered_spool': Stage(
        'before', reads={'sim': 'sim', 'device': 'device', 'angle': 'state.cable_drum_angle',
                        'angular_velocity': 'state.cable_drum_speed'},
        writes={'angle': 'state.cable_drum_angle', 'angular_velocity': 'state.cable_drum_speed'},
        constants=('ends', 'drive_torque', 'core_radius', 'width', 'diameter', 'layers', 'inertia'),
        entry=cable_layered_spool.run),
    'cable_mass_load': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('density', 'edge_load', 'endpoint_load', 'acceleration'), entry=cable_mass_load.run),
    'cable_nodal_force': Stage(
        'standalone', reason='host reference of cable_node_force; the cable advance has no reference entry'),
    'cable_plastic_heat': Stage(
        'after', reads=_TEMPERATURE, writes={'temperature': 'state.cable_node_temperature'},
        constants=('yield_tension', 'hardening', 'heat_capacity', 'heat_fraction', 'expansion',
                   'reference_temperature'),
        entry=cable_plastic_heat.run),
    'cable_radiation': Stage(
        'after', reads=_TEMPERATURE, writes={'temperature': 'state.cable_node_temperature'},
        constants=('radius', 'emissivity', 'radiation_temperature', 'visibility', 'heat_capacity'),
        entry=cable_radiation.run),
    'cable_reel_handoff': Stage(
        'before', reads={**_SLIDER, 'speed': 'state.cable_slider_speed', 'position': 'state.cable_slider_position',
                         'velocity': 'state.cable_slider_velocity', 'held': 'state.cable_slider_held'},
        writes={'arc': 'state.cable_slider_arc', 'position': 'state.cable_slider_position',
                'velocity': 'state.cable_slider_velocity', 'held': 'state.cable_slider_held'},
        constants=('end', 'cable_force', 'external_force'), entry=cable_reel_handoff.run),
    'cable_reel_slider': Stage(
        'before', reads={**_SLIDER, 'speed': 'state.cable_slider_speed', 'velocity': 'state.cable_slider_velocity',
                         'length': 'state.cable_reel_length'},
        writes={**_RIDE, 'length': 'state.cable_reel_length'}, constants=('external_force',),
        entry=cable_reel_slider.run),
    'cable_release': Stage(
        'before', reads={'sim': 'sim', 'device': 'device', 'connected': 'state.cable_connected',
                         'overload_time': 'state.cable_overload_time'},
        writes={'connected': 'state.cable_connected', 'overload_time': 'state.cable_overload_time'},
        constants=('binding_force', 'threshold', 'duration'), entry=cable_release.run),
    'cable_remesh': Stage(
        'standalone', reason='the cable advance restores its grid through cable_batch_state and reuses only helpers '
                             'of this operator'),
    'cable_restart': Stage('tool', reads={'sim': 'sim'}, entry=cable_restart.run),
    'cable_rotary_support': Stage(
        'after', reads={**_SPIN, 'angle': 'state.cable_support_angle'},
        writes={'angle': 'state.cable_support_angle'},
        constants=('support', 'support_omega', 'stiffness', 'damping', 'lower', 'upper'),
        entry=cable_rotary_support.run),
    'cable_scene_layout': Stage('tool', reads={'sim': 'sim'}, entry=cable_scene_layout.run),
    'cable_section_motion': Stage(
        'after', reads=_SECTIONS,
        writes={'quat': 'state.cable_section_quat', 'omega': 'state.cable_section_omega'},
        constants=('inertia', 'endpoint_torque', 'offset', 'force'), entry=cable_section_motion.run),
    'cable_shard_layout': Stage('tool', reads={'sim': 'sim'}, entry=cable_shard_layout.run),
    'cable_shear': Stage(
        'before', reads=_SECTIONS, constants=('stiffness', 'damping'), entry=cable_shear.run),
    'cable_slider_stop': Stage(
        'before', reads={**_SLIDER, 'velocity': 'state.cable_slider_velocity',
                         'history': 'state.cable_slider_history'},
        writes={'arc': 'state.cable_slider_arc', 'velocity': 'state.cable_slider_velocity',
                'history': 'state.cable_slider_history'},
        constants=('travel', 'stiffness', 'damping'), entry=cable_slider_stop.run),
    'cable_slider_train': Stage(
        'before', reads={**_SLIDER, 'speed': 'state.cable_slider_speed'}, writes=_RIDE,
        constants=('min_spacing', 'iterations', 'external_force'), entry=cable_slider_train.run),
    'cable_sliding_mass': Stage(
        'before', reads={**_SLIDER, 'speed': 'state.cable_slider_speed'}, writes=_RIDE,
        constants=('external_force',), entry=cable_sliding_mass.run),
    'cable_tapered_section': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('radius', 'density', 'young', 'edge_load', 'endpoint_load', 'acceleration'),
        entry=cable_tapered_section.run),
    'cable_thermal_bend': Stage(
        'before', reads={**_MATERIAL, 'gradient': 'state.cable_temperature_gradient'},
        constants=('stiffness', 'expansion'), entry=cable_thermal_bend.run),
    'cable_thermal_junction': Stage(
        'after', reads={**_TEMPERATURE, 'junction_temperature': 'state.cable_junction_temperature'},
        writes={'temperature': 'state.cable_node_temperature',
                'junction_temperature': 'state.cable_junction_temperature'},
        constants=('branches', 'node_capacity', 'junction_capacity', 'resistance'), entry=cable_thermal_junction.run),
    'cable_twist': Stage(
        'after', reads=_SPIN, writes={'material': 'state.cable_material', 'spin': 'state.cable_spin'},
        constants=('stiffness', 'damping', 'inv_inertia'), entry=cable_twist.run),
    'cable_twist_dissipation': Stage(
        'after', reads={**_SPIN, 'temperature': 'state.cable_node_temperature'},
        writes={'spin': 'state.cable_spin', 'temperature': 'state.cable_node_temperature'},
        constants=('damping', 'inv_inertia', 'heat_capacity'), entry=cable_twist_dissipation.run),
    'scene_cable_spools': Stage('tool', reads={'sim': 'sim'}, entry=scene_cable_spools.run),
}

# Operator -> the Options fields its row needs besides its own selection (the docs catalogue reads this
# table; Options checks the values when it attaches). Every row here reads an added step field that has no
# default, given in ``Options(state=...)``: the slider terms the slider rows (``cable_slider_arc``, which sets
# their number, and ``cable_slider_mass``), cable_capstan its wraps (``cable_wrap_rest_length``),
# cable_dynamic_pulley the pulley spans (``cable_pulley_length``), cable_distributed_mass its attachments
# (``cable_attachment``) and cable_thermal_junction the junctions (``cable_junction_temperature``).
TERM_STATE = {
    'cable_sliding_mass': ('state',),
    'cable_slider_stop': ('state',),
    'cable_slider_train': ('state',),
    'cable_reel_slider': ('state',),
    'cable_reel_handoff': ('state',),
    'cable_capstan': ('state',),
    'cable_dynamic_pulley': ('state',),
    'cable_distributed_mass': ('state',),
    'cable_thermal_junction': ('state',),
}

_VARIANT_FIELDS = (('axial', 'spring'), ('node_step', 'plain'), ('chain', 'full'), ('bending', 'isotropic'),
                   ('reel', 'winch'), ('transport', 'batch'))


def _insert(name):
    """The wiring module of the variant operator ``name``, an ``OPERATORS`` row selected by an ``Options`` field.

    Imported on use: the emitters import the device toolchain, which a core install does not have."""
    from neuron_sim.cable.wiring import (cable_added_mass, cable_anisotropic_bending, cable_axial_creep,
                                         cable_axial_implicit, cable_bend_plasticity, cable_dual_reel, cable_network,
                                         cable_plastic_stretch, cable_reel_buffer, cable_reel_substeps,
                                         cable_thermal_strain)
    modules = {
        'cable_added_mass': cable_added_mass,
        'cable_anisotropic_bending': cable_anisotropic_bending,
        'cable_bend_plasticity': cable_bend_plasticity,
        'cable_axial_creep': cable_axial_creep,
        'cable_axial_implicit': cable_axial_implicit,
        'cable_network': cable_network,
        'cable_plastic_stretch': cable_plastic_stretch,
        'cable_thermal_strain': cable_thermal_strain,
        'cable_dual_reel': cable_dual_reel,
        'cable_reel_buffer': cable_reel_buffer,
        'cable_reel_substeps': cable_reel_substeps,
        'cable_material_transport': cable_material_transport,
    }
    return modules[name]


def _reel_interval(target, groups, dtype):
    """Default ``cable_reel_interval`` of ``reel='dual'`` (``cable_dual_reel.interval``)."""
    return _insert('cable_dual_reel').interval(target, groups, dtype)


_THERMAL = frozenset({'cable_bending_heat', 'cable_convection', 'cable_dissipation_heat', 'cable_heat',
                      'cable_plastic_heat', 'cable_radiation', 'cable_thermal_junction', 'cable_thermal_strain',
                      'cable_twist_dissipation'})
_DIRECTORS = frozenset({'cable_twist', 'cable_twist_dissipation', 'cable_extension_twist', 'cable_rotary_support',
                        'cable_thermal_bend'})
_SPINS = frozenset({'cable_twist', 'cable_twist_dissipation', 'cable_rotary_support'})
_SECTION_USERS = frozenset({'cable_shear', 'cable_section_motion'})
_BENDING = frozenset({'cable_anisotropic_bending', 'cable_bend_plasticity'})
_SLIDERS = frozenset({'cable_sliding_mass', 'cable_slider_stop', 'cable_slider_train', 'cable_reel_slider',
                      'cable_reel_handoff'})
_SPEEDS = _SLIDERS - {'cable_slider_stop'}
_REQUIRED = 'required'
_COUNTED = {'slider': 'cable_slider_arc', 'wrap': 'cable_wrap_rest_length', 'attachment': 'cable_attachment'}
_TRANSPORT = frozenset({'cable_material_transport'})


class _Added(NamedTuple):
    """An added field of the cable step: ``node`` (one value per cable node slot, carried by node identity
    when ``write`` binds a new grid), ``cable`` (one value per cable), ``env`` (one value per environment),
    ``slider``, ``wrap`` or ``attachment`` (one value per slider, capstan wrap or attachment slot, as many as
    the ``Options.state`` array of ``cable_slider_arc``, ``cable_wrap_rest_length`` or ``cable_attachment`` has)
    or ``given`` (sized by its ``Options.state`` array); the operators that need it, the trailing axes of a
    value (None: one column per label, as many as the ``Options.state`` array has, else one) and its default:
    the function ``(target, chains of target, dtype) -> array``, the name of an earlier field of ``_STATE``
    whose initial array it copies, zero when None, no default when ``'required'``."""

    axes: str
    users: frozenset
    tail: tuple = ()
    default: object = None


_STATE = {
    'cable_node_temperature': _Added('node', _THERMAL),
    'cable_previous_temperature': _Added('node', frozenset({'cable_thermal_strain'}), (),
                                         'cable_node_temperature'),
    'cable_junction_temperature': _Added('given', frozenset({'cable_thermal_junction'})),
    'cable_material': _Added('node', _DIRECTORS | _BENDING, (3,), _frames.directors),
    'cable_spin': _Added('node', _SPINS),
    'cable_section_quat': _Added('node', _SECTION_USERS, (4,), _frames.sections),
    'cable_section_omega': _Added('node', _SECTION_USERS, (3,)),
    'cable_temperature_gradient': _Added('node', frozenset({'cable_thermal_bend'}), (3,)),
    'cable_support_angle': _Added('cable', frozenset({'cable_rotary_support'}), (2, 3)),
    'cable_plastic_curvature': _Added('node', frozenset({'cable_bend_plasticity'}), (2,)),
    'cable_bend_history': _Added('node', frozenset({'cable_bend_plasticity'})),
    'cable_slider_arc': _Added('slider', _SLIDERS, (), _REQUIRED),
    'cable_slider_cable': _Added('slider', _SLIDERS),
    'cable_slider_mass': _Added('slider', _SLIDERS, (), _REQUIRED),
    'cable_slider_speed': _Added('slider', _SPEEDS),
    'cable_slider_velocity': _Added('slider', _SLIDERS, (3,)),
    'cable_slider_position': _Added('slider', frozenset({'cable_reel_handoff'}), (3,)),
    'cable_slider_history': _Added('slider', frozenset({'cable_slider_stop'}), (2,)),
    'cable_slider_held': _Added('slider', frozenset({'cable_reel_handoff'})),
    'cable_reel_length': _Added('cable', frozenset({'cable_reel_slider'}), (), _sliders.spans),
    'cable_buffer_displacement': _Added('cable', frozenset({'cable_end_buffer'}), (2,)),
    'cable_buffer_speed': _Added('cable', frozenset({'cable_end_buffer'}), (2,)),
    'cable_wrap_rest_length': _Added('wrap', frozenset({'cable_capstan'}), (2,), _REQUIRED),
    'cable_wrap_slip': _Added('wrap', frozenset({'cable_capstan'})),
    'cable_pulley_angle': _Added('env', frozenset({'cable_dynamic_pulley'})),
    'cable_pulley_speed': _Added('env', frozenset({'cable_dynamic_pulley'})),
    'cable_pulley_length': _Added('env', frozenset({'cable_dynamic_pulley'}), (2,), _REQUIRED),
    'cable_drum_angle': _Added('cable', frozenset({'cable_layered_spool'}), (2,)),
    'cable_drum_speed': _Added('cable', frozenset({'cable_layered_spool'}), (2,)),
    'cable_connected': _Added('cable', frozenset({'cable_release'}), (2,), _supports.connected),
    'cable_overload_time': _Added('cable', frozenset({'cable_release'}), (2,)),
    'cable_attachment': _Added('attachment', frozenset({'cable_distributed_mass'}), (4,), _REQUIRED),
    'cable_attachment_cable': _Added('attachment', frozenset({'cable_distributed_mass'})),
    'cable_reel_interval': _Added('cable', frozenset({'cable_dual_reel'}), (2,), _reel_interval),
    'cable_reel_displacement': _Added('node', frozenset({'cable_reel_buffer'})),
    'cable_reel_speed': _Added('node', frozenset({'cable_reel_buffer'})),
    'cable_transported': _Added('node', _TRANSPORT, (4,)),
    'cable_marker': _Added('node', _TRANSPORT, None),
    'cable_scalar': _Added('node', _TRANSPORT),
}
_HISTORY_OWNERS = ('cable_plastic_stretch', 'cable_axial_creep')
# snapshot fields whose live values cable_step_state.nonfinite_rows looks at
_VALUES = frozenset(('arc', *cable_step_state.BATCH[5:], 'length', 'node_id'))
# added state fields the resident (trainium) cable batch carries: fields the step does not read, which only host
# terms read and write between steps, so the resident program is unchanged; a term needing another added field is
# refused on trainium
_RESIDENT_ADDED = frozenset({'cable_node_temperature'})
# variant options the resident cable program takes (cable_resident.VARIANTS), and the added fields of
# transport='material' on trainium: the program reads cable_transported, which the host bind before each step
# writes with the markers and scalar (Solver._bind)
_RESIDENT_VARIANTS = frozenset({'transport'})
_TRANSPORTED = frozenset({'cable_transported', 'cable_marker', 'cable_scalar'})
# terms refused on trainium for what they write, with the reason
_HOST_ONLY = MappingProxyType({
    'cable_plastic_heat': 'writes the committed plastic stretch (the restored frame of the last step), which the '
                          'resident cable program owns on trainium',
})
# axes of the added state fields whose values Solver.diverged looks at
_CHECKED = frozenset(('node', 'slider', 'cable', 'env', 'wrap'))
# terms that advance cable state (sliders, added step state, plastic stretch): each may be listed only once
_ADVANCING = _SLIDERS | frozenset({'cable_plastic_heat'}).union(*(added.users for added in _STATE.values()))


@dataclass(frozen=True)
class Options:
    """Cable advance over a grid of cables.

    target     every cable step field, by name, as ``cable_step_state`` validates it; its environment
               count is the Sim's.
    materials  material binding per cable identity (``cable_ncable`` entries, at least one).
    controls   keyword arguments of ``cable_step_entry.bind`` (``inv_mass``, ``external_force``,
               ``rest_position``, ``stiffness``, ``damping``, ``bending_stiffness``, ``speed``,
               ``min_length``, ``max_length``); later frames keep them unless ``write`` changes them.
    terms      operators that run on every step (before or after it) or after a reset: names, or
               ``ns.ops.Use(name, constant=value, ...)`` for the constants their row names. A term that
               advances cable state (a slider, support, thermal or rotational term) is listed at most once.
    axial      law of the axial step: ``'spring'`` (the spring-damper of cable_axial_step), ``'implicit'``
               (cable_axial_implicit: backward Euler axial solve that also integrates the nodes),
               ``'plastic'`` (cable_plastic_stretch: tension only, yield and hardening; history in the
               segment ``plastic_stretch``), ``'creep'`` (cable_axial_creep: tension-driven permanent
               extension, kept in the segment ``plastic_stretch``) or ``'thermal'`` (cable_thermal_strain:
               the rest length grows with the mean temperature of the segment's nodes,
               ``cable_node_temperature``, and its rate since ``cable_previous_temperature`` enters the
               damping; the program then stores the temperatures it used as ``cable_previous_temperature``).
               ``'plastic'`` and ``'creep'`` have no damping term.
    node_step  node integration: ``'plain'`` (cable_node_step) or ``'added_mass'`` (cable_added_mass:
               transverse added mass of a surrounding fluid).
    chain      ``'full'`` (cable_full_step: bending, axial step and node step) or ``'network'``
               (cable_network over the chain's segments: unilateral spring-dampers, no bending).
    bending    hinge bending law: ``'isotropic'`` (cable_bending towards the ``rest_position`` pose),
               ``'anisotropic'`` (cable_anisotropic_bending: stiffness ``bending_stiffness`` about the mean
               material director of each hinge (``cable_material``) in the plane normal to its tangent
               bisector, ``ratio`` times it about the axis completing that frame, signed rest curvatures
               ``rest_director`` and ``rest_binormal``) or ``'plastic'`` (cable_bend_plasticity: elastoplastic
               hinges about the averaged directors of ``cable_material`` with stiffness ``bending_stiffness``,
               yield curvature and hardening; the permanent curvature ``cable_plastic_curvature`` and the
               plastic history ``cable_bend_history`` are read and written by the advance). Neither uses the
               ``rest_position`` control. The directors stay as they are unless ``cable_twist`` advances them.
    reel       payout of the advance: ``'winch'`` (cable_winch: every segment's drum length moves with its
               ``speed`` control within ``min_length`` and ``max_length`` and the nodes are projected onto it),
               ``'dual'`` (cable_dual_reel: both ends of every cable request ``speed`` times ``dt`` of their end
               segment from one material budget ``capacity`` with a stroke limit ``travel``; the span, the sum of
               the ``length`` controls, is shared among the segments in proportion to them; the material interval
               of the span is ``cable_reel_interval``; every cable fills all its node slots), ``'buffer'``
               (cable_reel_buffer: every drum feeds its span over a sliding buffer of ``mass``, ``stiffness``,
               ``damping`` and stops ``lower``, ``upper``, kept in ``cable_reel_displacement`` and
               ``cable_reel_speed``; the nodes are projected onto drum length plus displacement) or ``'substeps'``
               (cable_reel_substeps: the drum length follows the knots ``length + knots[k] * speed * dt`` at the
               step fractions ``knot_times`` in ``substeps`` projected substeps).
    transport  material transfer when a frame is bound (by ``write`` or by the bind ``sim.step`` makes before each
               step): ``'batch'`` (cable_batch_state) or ``'material'``
               (cable_material_transport: segment mass and momentum, the markers ``cable_marker`` and the
               mass-specific ``cable_scalar`` are remapped in material order between the committed and the bound
               grid of each cable, fed at the ends with ``density``, ``velocity``, ``marker`` and ``scalar``; the
               advance takes the result, ``cable_transported``, except in a reset environment).
    parameters scalar constants of the selected variants, ``{operator name: {keyword: value}}``:
               cable_plastic_stretch ``yield_tension``, ``hardening``; cable_axial_creep ``creep_rate``;
               cable_axial_implicit ``iterations``, ``tension_only``; cable_added_mass ``fluid_density``,
               ``area``, ``immersion``, ``fluid_acceleration``; cable_thermal_strain ``expansion``,
               ``reference_temperature`` (default 0), ``tension_only`` (default False);
               cable_anisotropic_bending ``ratio``, ``rest_director``, ``rest_binormal`` (default 0);
               cable_bend_plasticity ``yield_curvature``, ``hardening`` (Nm, default 0); cable_dual_reel
               ``capacity``, ``travel``; cable_reel_buffer ``mass``, ``stiffness``, ``damping`` (default 0),
               ``lower``, ``upper`` (default 0); cable_reel_substeps ``substeps``, ``knots`` (default (1.0,)),
               ``knot_times`` (default uniform); cable_material_transport ``density``, ``velocity`` (3,),
               ``marker`` (label,), ``scalar`` (default 0; each also one per end, start then end).
    state      initial values of the added step fields, ``{field name: array}`` with the Sim's environments
               first; a field is added when a selected operator needs it:
               ``cable_node_temperature`` (env, cable, node slot; default 0) for every thermal operator,
               ``cable_previous_temperature`` (env, cable, node slot; default: the initial
               ``cable_node_temperature``, so the first step has no thermal rate) for ``axial='thermal'``,
               ``cable_junction_temperature`` (env, junction; required) for cable_thermal_junction;
               ``cable_material`` (env, cable, node slot, 3; a segment's value on its lower live slot;
               default: the transported directors of the target pose, cable_frame_transport) for the
               rotational terms but shear and section motion, ``cable_spin`` (env, cable, node slot; default
               0) for twist, twist dissipation and rotary support, ``cable_section_quat`` (env, cable, node
               slot, 4, wxyz material to world; default: local z along each segment of the target) and
               ``cable_section_omega`` (env, cable, node slot, 3, world; default 0) for shear and section
               motion, ``cable_temperature_gradient`` (env, cable, node slot, 3, world K/m; default 0) for
               thermal bend, ``cable_support_angle`` (env, cable, end, 3; default 0) for rotary support;
               ``cable_material`` also for ``bending='anisotropic'`` and ``'plastic'``,
               ``cable_plastic_curvature`` (env, cable, node slot, 2; default 0) and ``cable_bend_history``
               (env, cable, node slot; default 0) for ``bending='plastic'``;
               for the slider terms (one row per slider): ``cable_slider_arc`` (env, slider; required: arc length
               from the first live node, or the material address for the reel terms), ``cable_slider_mass``
               (env, slider; required, positive), ``cable_slider_cable`` (env, slider; the cable index the slider
               rides, -1 none; default 0), ``cable_slider_speed`` (env, slider; speed relative to the cable;
               default 0), ``cable_slider_velocity`` (env, slider, 3; world; default 0),
               ``cable_slider_history`` (env, slider, 2; default 0) for slider stop, ``cable_slider_position``
               (env, slider, 3; world; default 0) and ``cable_slider_held`` (env, slider; 1 held; default 0) for
               reel handoff, ``cable_reel_length`` (env, cable; default the material span of the target chain)
               for reel slider;
               for the support terms: ``cable_buffer_displacement`` and ``cable_buffer_speed`` (env, cable, end;
               default 0) for end buffer, ``cable_wrap_rest_length`` (env, wrap, side; required, one row per
               capstan wrap) and ``cable_wrap_slip`` (env, wrap; default 0) for capstan, ``cable_pulley_angle``,
               ``cable_pulley_speed`` (env; default 0) and ``cable_pulley_length`` (env, side; required) for
               dynamic pulley, ``cable_drum_angle`` and ``cable_drum_speed`` (env, cable, end; default 0, an
               empty drum at rest) for layered spool, ``cable_connected`` (env, cable, end; 1 bound; default 1)
               and ``cable_overload_time`` (env, cable, end; default 0) for release, ``cable_attachment`` (env,
               slot, 4; required: start, end, density at start, density at end in the material coordinate
               ``arc``) and ``cable_attachment_cable`` (env, slot; the cable index, -1 none; default 0) for
               distributed mass; a cable end is first or last in material order;
               ``cable_reel_interval`` (env, cable, 2; default the ``arc`` of the first and last node slot) for
               ``reel='dual'``, ``cable_reel_displacement`` and ``cable_reel_speed`` (env, cable, node slot; a
               segment's value on its lower live slot; default 0) for ``reel='buffer'``, ``cable_marker`` (env,
               cable, node slot, label; default one label of 0), ``cable_scalar`` (env, cable, node slot; default
               0) and ``cable_transported`` (env, cable, node slot, 4: mass and momentum of the bound grid;
               written by ``write``) for ``transport='material'``.
               ``sim.solver('cable')`` reads them by name. When ``write`` binds a new grid, node values
               follow their node identity; a node the last grid did not hold takes the initial value of
               its slot. Added fields need ``device="simulator"``; on ``"trainium"`` only
               ``cable_node_temperature`` and those of ``transport='material'`` attach.

    Thermal terms (constants scalars shared by all cables; per-node capacities in J/K; ``dt`` is the
    model timestep; temperatures advance on the live chains of the committed snapshot):

    ``cable_heat`` (after; area, conductivity, heat_capacity per volume, transfer, ambient, edge_source):
    axial conduction, surface exchange and heat sources.
    ``cable_convection`` (after; flow (3,), radius, ambient_temperature, heat_capacity, axial_transfer,
    transverse_transfer): forced convection from the motion relative to the flow.
    ``cable_radiation`` (after; radius, emissivity, radiation_temperature (zone,), visibility (zone,),
    heat_capacity): grey-body exchange with surrounding zones.
    ``cable_dissipation_heat`` (after; expansion, reference_temperature, heat_capacity): heat of the axial
    damping of each segment (stiffness and damping controls, reference length as rest length).
    ``cable_plastic_heat`` (after; yield_tension, hardening, heat_capacity, heat_fraction, expansion,
    reference_temperature): advances the segment ``plastic_stretch`` with the stiffness control and heats
    the nodes with the plastic work; the new ``plastic_stretch`` is the committed one of the next frame.
    Not with ``axial='plastic'`` or ``'creep'``, which own ``plastic_stretch``.
    ``cable_thermal_junction`` (after; branches (branch, 3) of cable, end (0 first, 1 last live node) and
    junction, node_capacity, junction_capacity, resistance): implicit exchange between cable ends and lumped
    junctions; a branch whose cable has no live node is disconnected.
    ``cable_bending_heat`` (before; damping, heat_capacity per segment): viscous hinge moments, added to the
    nodal loads of the coming step, and their heat.

    Rotational terms (constants shared by all cables; per-segment state on the lower live slot of the
    segment; the step itself has no rotational degree of freedom):

    ``cable_twist`` (after; stiffness, damping, inv_inertia): hinge torsion and axial spin; advances
    ``cable_material`` and ``cable_spin``.
    ``cable_twist_dissipation`` (after; damping, inv_inertia, heat_capacity per node): viscous twisting;
    advances ``cable_spin`` (the tangent component of the section's angular velocity) and heats
    ``cable_node_temperature``.
    ``cable_extension_twist`` (before; axial_stiffness, torsional_stiffness, coupling, rest_twist):
    stretch-twist coupling between the directors of consecutive segments; nodal loads of the coming step,
    in addition to the axial spring of the advance.
    ``cable_shear`` (before; stiffness (2,), damping (2,)): shear of each segment against its section
    (``cable_section_quat``, node angular velocity the mean of the adjacent ``cable_section_omega``); nodal
    loads of the coming step.
    ``cable_section_motion`` (after; inertia (3,), endpoint_torque, offset, force broadcast to (2, 3)):
    rigid rotation of the sections; advances ``cable_section_quat`` and ``cable_section_omega``.
    ``cable_rotary_support`` (after; support (3, 3), support_omega (3,), stiffness, damping, lower, upper per
    axis, each broadcast to (2, ...) over start and end): compliant supports of the end segments' frames;
    keeps the angle history ``cable_support_angle`` and returns the support torques.
    ``cable_thermal_bend`` (before; stiffness (2,), expansion): bending from ``cable_temperature_gradient``
    across the sections of the director frames; nodal loads of the coming step, in addition to the bending
    of the advance.

    Slider terms (before every step, on the committed chains frozen for the step; their loads are added to the
    nodal loads of the coming step; each advances the sliders itself, so at most one of them is switched on;
    constants shared by all environments; ``dt`` is the model timestep):

    ``cable_sliding_mass`` (external_force (3,) or (slider, 3)): frictionless masses with hard end stops;
    advances arc and speed and writes the world velocity.
    ``cable_slider_stop`` (travel, stiffness, damping, each (2,) or (slider, 2) over the first and last end):
    spring-damper buffers at both cable ends acting on the world velocities; advances arc, velocity and the
    damper history.
    ``cable_slider_train`` (min_spacing, iterations, external_force): the sliders of a cable as one train
    ordered by arc with a minimum spacing; advances arc and speed and writes the world velocity; the node
    impulse over ``dt`` is the nodal load.
    ``cable_reel_slider`` (external_force): every cable with sliders pays out at its high material end with
    the ``speed`` control of its last segment; the node ``arc`` marks are the material grid, the sliders'
    arcs are material addresses; advances them with speed, velocity and ``cable_reel_length``.
    ``cable_reel_handoff`` (end (slider,) 0 low or 1 high, cable_force, external_force): the sweep of the
    committed step at both ends (``actual_change`` of the end segments) captures free sliders at their end;
    held sliders follow the end node; the support reaction of each end is loaded on its end node.

    Support terms (constants shared by all environments; ``dt`` is the model timestep; a cable end is end 0
    (lowest node ``arc``) or end 1 of its live chain; node indices of ``wraps`` and ``guides`` are local
    indices along the live chain in slot order, negative ones from its end):

    ``cable_end_buffer`` (before; ends (bool), origin, axis (3,), mass, stiffness, damping, lower, upper, each
    broadcast to (cable, end, ...)): the end segment pulls its carriage; the end node takes the carriage mass
    and the support reaction (guide, spring, damper, stops) as its load. The end node should start at
    ``origin + displacement * axis``.
    ``cable_capstan`` (before; wraps (wrap, 3) of cable and two nodes, center, axis (3,), radius, winding (+1
    or -1), friction per wrap, stiffness (wrap, side)): stick-slip wrap around a fixed drum between the two
    nodes, the side spans straight from each node to the drum center; the side tensions load the two nodes, in
    addition to the cable's own segment springs between them.
    ``cable_dynamic_pulley`` (before; ends (side, 2) of cable and end, center, center_velocity (3,),
    guide_offset (side, 3), radius, inertia, drive_torque, min_length (None: 0), max_length (None: unbounded)): one
    pulley per environment; each span tension pulls its end node towards its guide.
    ``cable_guide`` (before; guides (guide, 3) of cable and two nodes, guide_position, guide_velocity (guide,
    3), target_length, stiffness, damping, target_rate per guide): frictionless point guides with a unilateral
    length limit on the path between the two nodes; returns the guide loads.
    ``cable_release`` (before; binding_force (3,), threshold, duration, each broadcast to (cable, end, ...)):
    the binding load of every bound end; a binding whose end segment tension stays above ``threshold`` for
    ``duration`` breaks (``cable_connected`` 0) and stays broken.
    ``cable_distributed_mass`` (before; rate (slot, 4), velocity_in, velocity_out (slot, 3)): the attachment
    table moves by ``rate * dt``; the node masses of the coming step are the bare masses (``inv_mass`` control)
    plus the attached ones, and the momentum brought or taken by the moving attachments is a nodal load.
    ``cable_layered_spool`` (before; ends (bool), drive_torque, core_radius, width, diameter, layers, inertia,
    each broadcast to (cable, end)): drums whose winding radius grows layer by layer, loaded by the committed
    end segment tension; the cable a drum pays out over the step, divided by ``dt``, replaces the ``speed``
    control of its end segment for the coming step, so the reel moves that segment's length with the drum.

    Fluid and load terms (before every step, on the committed chains; constants shared by all cables):

    ``cable_buoyancy`` (water_level, gravity (3,), density, area): hydrostatic buoyancy of the submerged part
    of every segment, a nodal load.
    ``cable_drag`` (flow (3,), axial_drag, transverse_drag): anisotropic linear drag, a nodal load.
    ``cable_mass_load`` (density, edge_load (3,), endpoint_load (2, 3), acceleration (3,)): the mass per
    reference length lumped to the nodes replaces their inverse mass; the consistent nodal force of the loads.
    ``cable_tapered_section`` (radius, density, young, each a scalar or a start and end pair, edge_load,
    endpoint_load, acceleration): the same for linearly tapered circular sections; the axial stiffness of each
    tapered segment also replaces its ``stiffness`` control for the coming step.

    Not switched on through ``Options`` but run on request on the attached cable:
    ``sim.query('cable_bending_geometry')`` (segment lengths, tangents and their validity, turning angles
    and bend axes of the committed chains), ``sim.query('cable_bend_twist', stiffness=..., rest_strain=...)``
    (coupled bending and torsion of the committed chains on the ``cable_material`` directors);
    ``sim.tool('cable_restart', ...)`` (export the committed step state, or restore a saved one into the next frame),
    ``sim.tool('cable_scene_layout', curves=..., connections=..., fixed=...)``,
    ``sim.tool('cable_shard_layout', before=..., after=..., new_ids=..., reset_ids=...)`` and
    ``sim.tool('scene_cable_spools', spools=...)``.
    """

    target: Mapping
    materials: Mapping
    controls: Mapping = field(default_factory=dict)
    terms: tuple = ()
    axial: str = 'spring'
    node_step: str = 'plain'
    chain: str = 'full'
    bending: str = 'isotropic'
    reel: str = 'winch'
    transport: str = 'batch'
    parameters: Mapping = field(default_factory=dict)
    state: Mapping = field(default_factory=dict)

    topic = 'cable'

    def _selected(self):
        chosen = {}
        for option, default in _VARIANT_FIELDS:
            value = getattr(self, option)
            if value == default:
                continue
            names = [name for name, stage in OPERATORS.items() if stage.option == option and stage.value == value]
            if not names:
                known = ', '.join(repr(stage.value) for stage in OPERATORS.values() if stage.option == option)
                raise OptionsError(f'cable Options.{option}: {option}={value!r}; expected {default!r} or one of '
                                   f'{known}')
            chosen[option] = names[0]
        if not isinstance(self.parameters, Mapping):
            raise OptionsError('cable Options.parameters: parameters is a mapping {operator name: {keyword: value}}, '
                               'got '
                               f'{type(self.parameters).__name__}')
        for name, entry in self.parameters.items():
            if not isinstance(entry, Mapping):
                raise OptionsError(f'cable Options.parameters: parameters[{name!r}] is a mapping of keyword to value, '
                                   'got '
                                   f'{type(entry).__name__} {entry!r}')
            keywords = [key for key in entry if not isinstance(key, str)]
            if keywords:
                raise OptionsError(f'cable Options.parameters: parameters[{name!r}] keywords are strings, got '
                                   + ', '.join(map(repr, keywords)))
        extra = set(self.parameters) - set(chosen.values())
        if extra:
            raise OptionsError(f'cable Options.parameters: parameters for {", ".join(sorted(extra))}, which no option '
                               'selects')
        hooks = {_insert(name).HOOK for name in chosen.values()}
        if 'chain' in hooks and hooks & {'advance', 'axial', 'node_step', 'bending'}:
            raise OptionsError("cable Options.chain: chain='network' replaces the whole chain step; "
                               'axial, node_step and bending keep their defaults')
        if {'advance', 'node_step'} <= hooks:
            raise OptionsError("cable Options.axial: axial='implicit' integrates the nodes itself; "
                               'node_step keeps its default')
        return chosen

    def _inserts(self, selected, timestep):
        inserts = {}
        for name in selected.values():
            module = _insert(name)
            parameters = dict(self.parameters.get(name, {}))
            emitter = partial(module.emitter, float(timestep)) if getattr(module, 'TIMESTEP', False) else module.emitter
            inserts[module.HOOK] = emitter(**parameters)
            inserts['history'] = inserts.get('history', False) or module.HISTORY
            inserts['thermal'] = inserts.get('thermal', False) or getattr(module, 'THERMAL', False)
            inserts['reads'] = inserts.get('reads', ()) + tuple(getattr(module, 'READS', ()))
            inserts['writes'] = inserts.get('writes', ()) + tuple(getattr(module, 'WRITES', ()))
        return inserts

    def _added(self, sim, names):
        """Declared fields and initial arrays of the added step state that the operators ``names`` need."""
        unknown = sorted(set(self.state) - set(_STATE))
        if unknown:
            raise OptionsError(f'cable Options.state: unknown state {", ".join(unknown)}; expected one of '
                               f'{", ".join(_STATE)}')
        dims = cable_step_state.dimensions(sim._model)
        nenv, dtype = sim._data.nenv, sim._data.dtype
        specs, initial = [], {}
        for name, added in _STATE.items():
            users = sorted(added.users & names)
            if not users:
                continue
            value = self.state.get(name)
            tail = added.tail
            if tail is None:
                tail = (int(np.shape(value)[3]),) if np.ndim(value) == 4 else (1,)
            if added.axes == 'node':
                shape = (int(dims.ncable), int(dims.capacity), *tail)
            elif added.axes == 'cable':
                shape = (int(dims.ncable), *tail)
            elif added.axes == 'env':
                shape = tuple(tail)
            elif added.axes in _COUNTED:
                source = self.state.get(_COUNTED[added.axes])
                if np.ndim(source) < 2:
                    raise OptionsError(f'cable Options.state: {users[0]} needs Options.state[{_COUNTED[added.axes]!r}] '
                                       f'(env, {added.axes}, ...)')
                shape = (int(np.shape(source)[1]), *tail)
            elif value is None:
                raise OptionsError(f'cable Options.state: {users[0]} needs Options.state[{name!r}]')
            else:
                shape = np.shape(value)[1:]
            if value is not None:
                try:
                    array = np.array(value, dtype)
                except (TypeError, ValueError):
                    raise OptionsError(f'cable Options.state: {name} must be finite real values with shape '
                                       f'{(nenv, *shape)}, got {value!r}') from None
            elif added.default == _REQUIRED:
                raise OptionsError(f'cable Options.state: {users[0]} needs Options.state[{name!r}]')
            elif isinstance(added.default, str):
                array = initial[added.default].copy()
            elif added.default is not None:
                array = np.asarray(added.default(self.target, chains(self.target), dtype), dtype)
            else:
                array = np.zeros((nenv, *shape), dtype)
            if array.shape != (nenv, *shape) or not np.isfinite(array).all():
                raise OptionsError(f'cable Options.state: state {name} must be finite with shape {(nenv, *shape)}')
            specs.append(FieldSpec(name, shape, 'real', 'advance', name))
            initial[name] = array
        unused = sorted(set(self.state) - set(initial))
        if unused:
            raise OptionsError(f'cable Options.state: state {", ".join(unused)} is not used by the selected operators')
        return tuple(specs), initial

    def attach(self, sim):
        """Build the cable part of ``sim``; ``Sim.attach`` calls this.

        The cable advance runs on devices ``"simulator"`` and ``"trainium"``.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The cable :class:`Solver` handle, the cable advance with the selected variants and added state,
            and the initial frame arrays.

        Raises
        ------
        OptionsError
            (also a ValueError; the message starts ``cable Options.<field>:``) Two slider terms are selected,
            a term that advances cable state is listed more than once, ``cable_plastic_heat`` meets an axial
            law that owns the plastic stretch, a term, a parameter, a control or its state is invalid,
            ``controls`` is not a mapping, the target does not match the simulation's ``nenv``, or the material
            table size does not match ``cable_ncable``.
        NotImplementedError
            Device ``"cpu"``, or on device ``"trainium"`` a selected variant other than ``transport='material'``,
            an operator that needs added step state other than ``cable_node_temperature`` and those of the
            transport, or ``cable_plastic_heat``.
        """
        if getattr(sim, '_adapter', None) is None and sim._device != 'sim':
            raise NotImplementedError('cable runs on devices "simulator" and "trainium" only')
        # imported here, after the device check: the cable advance imports the device toolchain
        from neuron_sim.cable.core import cable_resident, cable_step_entry, step_cable

        if not isinstance(self.controls, Mapping):
            raise OptionsError(f'cable Options.controls: a mapping of control name to value, got '
                               f'{type(self.controls).__name__}')
        target, bindings, controls = self.target, self.materials, dict(self.controls)
        if not isinstance(target, Mapping) or 'arc' not in target:
            raise OptionsError('cable Options.target: target must hold every cable step field by name, arc among them')
        # one check on both devices: the resident frames and the host bind take the same controls
        cable_step_entry.check_controls(target, controls)
        selected = self._selected()
        variants = self._inserts(selected, sim._model.opt.timestep)
        resolved = [name for name, _, _ in attach.resolve(self.topic, OPERATORS, self.terms)]
        repeated = sorted({name for name in resolved if resolved.count(name) > 1} & _ADVANCING)
        if repeated:
            raise OptionsError(f'cable Options.terms: {", ".join(repeated)} is listed more than once in terms; it '
                               'advances '
                               'cable state, so a second copy would advance it twice per step; list it once')
        names = set(selected.values()) | set(resolved)
        riding = sorted(names & _SLIDERS)
        if len(riding) > 1:
            raise OptionsError(f'cable Options.terms: {", ".join(riding)} each advance the sliders; switch on one of '
                               'them')
        owner = names & set(_HISTORY_OWNERS)
        if 'cable_plastic_heat' in names and owner:
            raise OptionsError(f'cable Options.terms: cable_plastic_heat advances plastic_stretch, which {owner.pop()} '
                               'owns; select the default axial law')
        if getattr(sim, '_adapter', None) is not None:
            refused = [name for option, name in selected.items() if option not in _RESIDENT_VARIANTS]
            if refused:
                raise NotImplementedError(f'cable: {refused[0]} is not in the resident cable program')
            refused = sorted(names & _HOST_ONLY.keys())
            if refused:
                raise NotImplementedError(f'cable: {refused[0]} {_HOST_ONLY[refused[0]]}')
            kept = _RESIDENT_ADDED | _TRANSPORTED
            missing = sorted((name, field) for field, added in _STATE.items() if field not in kept
                             for name in added.users & names)
            if missing:
                name, field = missing[0]
                raise NotImplementedError(f'cable: {name} needs the added step state {field}, which the resident '
                                          'cable program does not keep (it keeps '
                                          f'{", ".join(sorted(kept))})')
            if len(target['arc']) != sim._data.nenv:
                raise OptionsError(f'cable Options.target: target arc holds {len(target["arc"])} environments; '
                                   f'the Sim has {sim._data.nenv}')
            specs, added = self._added(sim, names)
            if 'cable_material_transport' in names:
                cable_material_transport.check_feed(self.parameters.get('cable_material_transport', {}),
                                                    int(np.shape(added['cable_marker'])[-1]))
            frames = cable_resident.Frames(sim._model, target, bindings, **controls)
            advance = step_cable.extension(sim._model, device=sim._device, variants=variants, state=specs)
            solver = Solver(sim, self, added)

            def finish(sim):
                solver._cable = step_cable.Cable(sim, target, bindings, controls, frames)
                # the transport runs at every bind, the one before each step included, as on the host path
                solver._cable.binds_every_step = self.transport == 'material'

            return Attachment(solver, extensions=(advance,), initial=frames.seed | added, finish=finish)
        if 'cable_dual_reel' in names:
            _insert('cable_dual_reel').check(target)
        specs, added = self._added(sim, names)
        if 'cable_material_transport' in names:
            # the feed is broadcast at every bind (also the one before each step): its shapes are checked here
            cable_material_transport.check_feed(self.parameters.get('cable_material_transport', {}),
                                                int(np.shape(added['cable_marker'])[-1]))
        item = step_cable.extension(sim._model, variants=variants, state=specs)
        if max(1, len(bindings)) != cable_step_state.dimensions(sim._model).ncable:
            raise OptionsError(f'cable Options.materials: the material table has {max(1, len(bindings))} rows; '
                               f'it must match cable_ncable, {cable_step_state.dimensions(sim._model).ncable}')
        fields = step_cable._inputs(sim, target, bindings, None, controls) | added
        solver = Solver(sim, self, added)

        def finish(sim):
            solver._cable = step_cable.Cable(sim, target, deepcopy(dict(bindings)), controls)

        return Attachment(solver, extensions=(item,), initial=fields, finish=finish)


class Chains(NamedTuple):
    """Live cable chains of one node count, in slot order.

    Parameters
    ----------
    env, cable : ndarray of intp
        ``(chain,)`` environment and cable of each row.
    slots : ndarray of intp
        ``(chain, node)`` the live node slots of each row.
    edges : ndarray of int32
        ``(node - 1, 2)`` the local edges ``(i, i + 1)`` an operator takes.
    """

    env: np.ndarray
    cable: np.ndarray
    slots: np.ndarray
    edges: np.ndarray

    def nodes(self, array):
        """Rows of a node field ``(env, cable, node, ...)`` as ``(chain, node, ...)``.

        Parameters
        ----------
        array : ndarray
            A node field ``(env, cable, node, ...)``.

        Returns
        -------
        ndarray
            ``(chain, node, ...)``, a copy.
        """
        return array[self.env[:, None], self.cable[:, None], self.slots]

    def segments(self, array):
        """Rows of a segment field ``(env, cable, segment, ...)`` as ``(chain, edge, ...)``.

        An edge is stored on the lower of its two live slots.

        Parameters
        ----------
        array : ndarray
            A segment field ``(env, cable, segment, ...)``.

        Returns
        -------
        ndarray
            ``(chain, edge, ...)``, a copy.
        """
        return array[self.env[:, None], self.cable[:, None], self.slots[:, :-1]]

    def place(self, out, values, *, segment=False):
        """Write ``(chain, node or edge, ...)`` values into the grid array ``out`` and return it.

        Parameters
        ----------
        out : ndarray
            Grid array ``(env, cable, node or segment, ...)``, changed in place.
        values : ndarray
            ``(chain, node, ...)`` values, or ``(chain, edge, ...)`` with ``segment``.
        segment : bool, optional
            True writes segment values on the lower slot of each edge (default False).

        Returns
        -------
        ndarray
            ``out``.
        """
        slots = self.slots[:, :-1] if segment else self.slots
        out[self.env[:, None], self.cable[:, None], slots] = values
        return out


def chains(snapshot):
    """Group the live chains of a cable snapshot by node count, one :class:`Chains` per count.

    Parameters
    ----------
    snapshot : mapping
        A cable snapshot with ``node_id`` ``(env, cable, node)``; -1 marks an empty slot.

    Returns
    -------
    tuple of Chains
        One :class:`Chains` per node count, in increasing count.
    """
    live = np.asarray(snapshot['node_id']) >= 0
    groups = {}
    for env, cable in np.ndindex(live.shape[:2]):
        slots = np.flatnonzero(live[env, cable])
        if slots.size:
            groups.setdefault(slots.size, []).append((env, cable, slots))
    result = []
    for count, rows in sorted(groups.items()):
        env, cable, slots = zip(*rows, strict=True)
        edges = np.stack((np.arange(count - 1), np.arange(1, count)), axis=1).astype(np.int32)
        result.append(Chains(np.array(env, np.intp), np.array(cable, np.intp), np.stack(slots), edges))
    return tuple(result)


def _pairs(source, target):
    """``(env, cable, target slots, source slots)`` of the node identities both node-id grids hold."""
    for env, row in np.ndindex(target.shape[:2]):
        known = {int(key): slot for slot, key in enumerate(source[env, row]) if key >= 0}
        pairs = [(slot, known[int(key)]) for slot, key in enumerate(target[env, row]) if int(key) in known]
        if pairs:
            new, old = (np.array(column, np.intp) for column in zip(*pairs, strict=True))
            yield env, row, new, old


def _segment_pairs(source, target):
    """``(env, cable, target slots, source slots)`` of the segments (each on the lower of its two live slots)
    whose two node identities both node-id grids hold as neighbours, in either order."""
    for env, row in np.ndindex(target.shape[:2]):
        ends = {}
        live = np.flatnonzero(source[env, row] >= 0)
        for lower, upper in zip(live[:-1], live[1:], strict=True):
            first, second = int(source[env, row, lower]), int(source[env, row, upper])
            ends[(first, second)] = ends[(second, first)] = lower
        live = np.flatnonzero(target[env, row] >= 0)
        pairs = [(lower, ends[key]) for lower, upper in zip(live[:-1], live[1:], strict=True)
                 if (key := (int(target[env, row, lower]), int(target[env, row, upper]))) in ends]
        if pairs:
            new, old = (np.array(column, np.intp) for column in zip(*pairs, strict=True))
            yield env, row, new, old


def remap(values, source_ids, target_ids, out):
    """Copy node values from the slots of ``source_ids`` into ``out`` on the slots of ``target_ids`` that hold
    the same node identity and return ``out``; other slots of ``out`` keep their values.

    Parameters
    ----------
    values : ndarray
        Node values ``(env, cable, node, ...)`` on the grid of ``source_ids``.
    source_ids, target_ids : array_like
        ``(env, cable, node)`` node identities of the two grids; -1 marks an empty slot.
    out : ndarray
        Node array on the grid of ``target_ids``, changed in place.

    Returns
    -------
    ndarray
        ``out``.
    """
    for env, row, new, old in _pairs(np.asarray(source_ids), np.asarray(target_ids)):
        out[env, row, new] = values[env, row, old]
    return out


# Term constants of the cable terms (Solver.CONSTANT_CHECKS). The wirings run the operators once per chain group, a
# group mixing environments, so a constant is shared by all environments: a scalar (shape ()), a vector of fixed
# length, or one row per cable end, slider, wrap, guide or attachment slot, as each wiring broadcasts it. An axis
# named here is counted from Options: 'cable' and 'slot' from the target grid, 'slider', 'attachment' and
# 'junction' from Options.state, 'wrap' and 'guide' from the term's own table. A per-environment array does not
# broadcast to those shapes, so it is refused at attach instead of being spread over the chains of a group.
_SCALAR, _VECTOR, _PAIR = (), (3,), (2,)
_ONE_OR_MINUS_ONE = ('values +1 or -1', lambda value: np.abs(value) == 1)
_ZERO_OR_ONE = ('values 0 or 1', lambda value: (value == 0) | (value == 1))
_WHOLE_POSITIVE = ('whole numbers >= 1', lambda value: np.isfinite(value) & (value >= 1) & (value == np.floor(value)))
_POSITIVE_OR_INF = ('values > 0 (inf insulates)', lambda value: value > 0)


def _refuse_cable(term, name, message):
    raise OptionsError(f'cable Options.terms: {term} {name}: {message}')


def _cable_counts(options):
    """``{axis: count}`` of the axes the cable term constants broadcast over that ``options`` gives; an axis it does
    not give is left out, and the shape check of a constant along it is left to the wiring."""
    counts = {}
    target = getattr(options, 'target', None)
    if isinstance(target, Mapping) and np.ndim(target.get('node_id')) == 3:
        counts['cable'], counts['slot'] = (int(size) for size in np.shape(target['node_id'])[1:])
    state = getattr(options, 'state', None)
    if isinstance(state, Mapping):
        for axis, name in (('slider', 'cable_slider_arc'), ('attachment', 'cable_attachment'),
                           ('junction', 'cable_junction_temperature'), ('wrap_state', 'cable_wrap_rest_length')):
            if np.ndim(state.get(name)) >= 2:
                counts[axis] = int(np.shape(state[name])[1])
    return counts


def _cable_rules(term, constants, counts, rules, where=None):
    """Check the constants of ``term`` by ``rules`` ``{name: (rule, axes)}`` with ``attach.constant``. ``axes`` is
    the shape the wiring broadcasts the value to: ints, or axis names counted in ``counts`` (when one is not
    there, the value is checked for its entries only). ``where`` masks the rule over the leading axes. Returns the
    checked values by name."""
    values = {}
    for name, (rule, axes) in rules.items():
        if name not in constants or constants[name] is None:
            continue
        shape = None
        if all(not isinstance(axis, str) or axis in counts for axis in axes):
            shape = tuple(counts[axis] if isinstance(axis, str) else axis for axis in axes)
        mask = None
        if where is not None and shape is not None:
            mask = np.reshape(where, np.shape(where) + (1,) * (len(shape) - np.ndim(where)))
        values[name] = attach.constant('cable', term, name, constants[name], rule, shape=shape, where=mask)
    return values


def _cable_table(term, name, value, width, columns, counts):
    """An index table of ``width`` columns as (row, width); one row may be given flat. The entries are whole
    numbers (the wiring casts them to integers); ``columns`` ``{column: (what, upper)}`` bounds a column to
    0..upper-1, ``upper`` an int or an axis of ``counts`` (unknown: no upper bound)."""
    table = attach.constant('cable', term, name, value, ndim=(1, 2), width=width)
    if not np.all(np.isfinite(table) & (table == np.floor(table))):
        _refuse_cable(term, name, f'expected whole-number indices, got {table.tolist()}'[:240])
    table = table.reshape(-1, width).astype(np.int64)
    for column, (what, upper) in columns.items():
        upper = counts.get(upper) if isinstance(upper, str) else upper
        entries = table[:, column]
        bad = (entries < 0) | (entries >= upper if upper is not None else False)
        if np.any(bad):
            row = int(np.argmax(bad))
            limit = f'0..{upper - 1}' if upper is not None else '>= 0'
            _refuse_cable(term, name, f'expected {what} {limit} in column {column}; row {row} has {entries[row]}')
    return table


def _cable_ends(term, constants, counts):
    """The buffered (or wound) cable ends: ``ends`` as booleans broadcast to (cable, end), None when not given."""
    if 'ends' not in constants:
        return None
    shape = (counts['cable'], 2) if 'cable' in counts else None
    return attach.constant('cable', term, 'ends', constants['ends'], shape=shape) != 0


def _cable_order(term, low, high, values, strict=False, where=None):
    """Refuse ``values[low] > values[high]`` (``>=`` when ``strict``) on the entries ``where`` selects."""
    if low not in values or high not in values:
        return
    first, second = np.broadcast_arrays(values[low], values[high])
    bad = (first >= second) if strict else (first > second)
    if where is not None:
        bad = bad & np.reshape(where, np.shape(where) + (1,) * (bad.ndim - np.ndim(where)))
    if np.any(bad):
        index = tuple(int(i) for i in np.argwhere(bad)[0])
        relation = '<' if strict else '<='
        _refuse_cable(term, low, f'expected {low} {relation} {high}; entry {index} has {first[index]!r} and '
                                 f'{second[index]!r}')


def _cable_simple(rules, extra=None):
    """The check of a term whose constants follow ``rules`` (see ``_cable_rules``), then ``extra(term, constants,
    counts, values)``."""
    def build(term):
        def check(sim, options, constants):
            counts = _cable_counts(options)
            values = _cable_rules(term, constants, counts, rules)
            if extra is not None:
                extra(term, constants, counts, values)
        return check
    return build


def _cable_extension(term, constants, counts, values):
    if {'axial_stiffness', 'torsional_stiffness', 'coupling'} <= set(values):
        axial, torsional, coupling = (values[name] for name in ('axial_stiffness', 'torsional_stiffness', 'coupling'))
        if not coupling ** 2 < axial * torsional:
            _refuse_cable(term, 'coupling', f'expected coupling**2 < axial_stiffness * torsional_stiffness (a positive '
                                            f'definite stiffness), got {float(coupling)!r} with {float(axial)!r} and '
                                            f'{float(torsional)!r}')


def _axes_of(value):
    """The number of axes of a constant as given; 0 for a value that is not an array (the check refuses it)."""
    try:
        return np.ndim(value)
    except (TypeError, ValueError):
        return 0


def _cable_radiation(sim, options, constants):
    """radius and heat_capacity finite >= 0 scalars; radiation_temperature finite >= 0, a scalar (one zone) or
    (zone,); visibility finite >= 0 broadcast to (zone,), summing to at most 1; emissivity in [0, 1], a scalar or
    (1, 1, zone) for one value per zone."""
    term = 'cable_radiation'
    counts = _cable_counts(options)
    _cable_rules(term, constants, counts, {'radius': (attach.FINITE_NONNEGATIVE, _SCALAR),
                                           'heat_capacity': (attach.FINITE_NONNEGATIVE, _SCALAR)})
    zones = None
    if 'radiation_temperature' in constants:
        ambient = attach.constant('cable', term, 'radiation_temperature', constants['radiation_temperature'],
                                  attach.FINITE_NONNEGATIVE, ndim=(0, 1))
        zones = int(np.atleast_1d(ambient).shape[-1])
    if 'visibility' in constants:
        visibility = attach.constant('cable', term, 'visibility', constants['visibility'], attach.FINITE_NONNEGATIVE,
                                     ndim=(0, 1), shape=None if zones is None else (zones,))
        if zones is not None and visibility.sum() > 1:
            _refuse_cable(term, 'visibility', f'expected visible fractions summing to at most 1, got '
                                              f'{float(visibility.sum())!r}')
    if 'emissivity' in constants:
        if _axes_of(constants['emissivity']) == 3:
            shape = None if zones is None else (1, 1, zones)
            attach.constant('cable', term, 'emissivity', constants['emissivity'], attach.UNIT_INTERVAL, shape=shape)
        else:
            attach.constant('cable', term, 'emissivity', constants['emissivity'], attach.UNIT_INTERVAL, shape=())


_LOADS = {'edge_load': (attach.FINITE, _VECTOR), 'endpoint_load': (attach.FINITE, (2, 3)),
          'acceleration': (attach.FINITE, _VECTOR)}


def _cable_mass_load(sim, options, constants):
    """density finite >= 0, a scalar or (1, 1, 2) for linear start and end densities; edge_load (3,),
    endpoint_load (2, 3) and acceleration (3,) finite. The acceleration is shared by every environment."""
    term = 'cable_mass_load'
    counts = _cable_counts(options)
    if 'density' in constants:
        shape = (1, 1, 2) if _axes_of(constants['density']) == 3 else ()
        attach.constant('cable', term, 'density', constants['density'], attach.FINITE_NONNEGATIVE, shape=shape)
    _cable_rules(term, constants, counts, _LOADS)


def _cable_capstan(sim, options, constants):
    """wraps: (wrap, 3) whole numbers, the cable 0..ncable-1 first, one row per row of
    Options.state['cable_wrap_rest_length']; center and axis finite (wrap, 3); radius > 0, winding +1 or -1 and
    friction >= 0, finite, (wrap,); stiffness finite > 0, (wrap, side)."""
    term = 'cable_capstan'
    counts = _cable_counts(options)
    if 'wraps' in constants:
        table = _cable_table(term, 'wraps', constants['wraps'], 3, {0: ('a cable index', 'cable')}, counts)
        counts['wrap'] = len(table)
        if 'wrap_state' in counts and counts['wrap'] != counts['wrap_state']:
            _refuse_cable(term, 'wraps', f'expected one row per wrap of Options.state[\'cable_wrap_rest_length\'] '
                                         f'({counts["wrap_state"]}), got {counts["wrap"]}')
    _cable_rules(term, constants, counts, {
        'center': (attach.FINITE, ('wrap', 3)), 'axis': (attach.FINITE, ('wrap', 3)),
        'radius': (attach.FINITE_POSITIVE, ('wrap',)), 'winding': (_ONE_OR_MINUS_ONE, ('wrap',)),
        'friction': (attach.FINITE_NONNEGATIVE, ('wrap',)), 'stiffness': (attach.FINITE_POSITIVE, ('wrap', 2))})


def _cable_guide(sim, options, constants):
    """guides: (guide, 3) whole numbers, the cable 0..ncable-1 first; guide_position and guide_velocity finite
    (guide, 3); target_length, stiffness and damping finite >= 0 and target_rate finite, (guide,)."""
    term = 'cable_guide'
    counts = _cable_counts(options)
    if 'guides' in constants:
        counts['guide'] = len(_cable_table(term, 'guides', constants['guides'], 3, {0: ('a cable index', 'cable')},
                                           counts))
    _cable_rules(term, constants, counts, {
        'guide_position': (attach.FINITE, ('guide', 3)), 'guide_velocity': (attach.FINITE, ('guide', 3)),
        'target_length': (attach.FINITE_NONNEGATIVE, ('guide',)), 'stiffness': (attach.FINITE_NONNEGATIVE, ('guide',)),
        'damping': (attach.FINITE_NONNEGATIVE, ('guide',)), 'target_rate': (attach.FINITE, ('guide',))})


def _cable_pulley(sim, options, constants):
    """ends: four whole numbers (side, 2), a cable 0..ncable-1 and an end 0 or 1 per side; center, center_velocity
    (3,) and guide_offset (side, 3) finite; radius and inertia finite > 0 and drive_torque finite scalars;
    min_length (None: 0) finite >= 0 and max_length (None: unbounded) finite, (side,), with min <= max."""
    term = 'cable_dynamic_pulley'
    counts = _cable_counts(options)
    if 'ends' in constants:
        ends = attach.constant('cable', term, 'ends', constants['ends'])
        if ends.size != 4:
            _refuse_cable(term, 'ends', f'expected (side, 2): a cable and an end for each of the two sides, got shape '
                                        f'{ends.shape}')
        _cable_table(term, 'ends', ends.reshape(2, 2), 2, {0: ('a cable index', 'cable'), 1: ('an end', 2)}, counts)
    values = _cable_rules(term, constants, counts, {
        'center': (attach.FINITE, _VECTOR), 'center_velocity': (attach.FINITE, _VECTOR),
        'guide_offset': (attach.FINITE, (2, 3)), 'radius': (attach.FINITE_POSITIVE, _SCALAR),
        'inertia': (attach.FINITE_POSITIVE, _SCALAR), 'drive_torque': (attach.FINITE, _SCALAR),
        'min_length': (attach.FINITE_NONNEGATIVE, _PAIR), 'max_length': (attach.FINITE, _PAIR)})
    _cable_order(term, 'min_length', 'max_length', values)


def _cable_end_buffer(sim, options, constants):
    """ends: the buffered ends, broadcast to (cable, end); on those ends origin and axis (cable, end, 3) finite,
    axis nonzero; mass > 0, stiffness and damping >= 0, lower < upper, all finite, broadcast to (cable, end)."""
    term = 'cable_end_buffer'
    counts = _cable_counts(options)
    active = _cable_ends(term, constants, counts)
    values = _cable_rules(term, constants, counts, {
        'origin': (attach.FINITE, ('cable', 2, 3)), 'axis': (attach.FINITE, ('cable', 2, 3)),
        'mass': (attach.FINITE_POSITIVE, ('cable', 2)), 'stiffness': (attach.FINITE_NONNEGATIVE, ('cable', 2)),
        'damping': (attach.FINITE_NONNEGATIVE, ('cable', 2)), 'lower': (attach.FINITE, ('cable', 2)),
        'upper': (attach.FINITE, ('cable', 2))}, where=active)
    if 'axis' in values and values['axis'].ndim == 3:
        zero = ~np.any(values['axis'] != 0, axis=-1)
        if active is not None:
            zero &= np.broadcast_to(active, zero.shape)
        if zero.any():
            index = tuple(int(i) for i in np.argwhere(zero)[0])
            _refuse_cable(term, 'axis', f'expected a nonzero axis on every buffered end; cable {index[0]} end '
                                        f'{index[1]} has a zero axis')
    _cable_order(term, 'lower', 'upper', values, strict=True, where=active)


def _cable_spool(sim, options, constants):
    """ends: the wound ends, broadcast to (cable, end); on those ends, broadcast to (cable, end): drive_torque
    finite, core_radius, diameter and inertia finite > 0, width finite >= diameter, layers a whole number >= 1."""
    term = 'cable_layered_spool'
    counts = _cable_counts(options)
    active = _cable_ends(term, constants, counts)
    values = _cable_rules(term, constants, counts, {
        'drive_torque': (attach.FINITE, ('cable', 2)), 'core_radius': (attach.FINITE_POSITIVE, ('cable', 2)),
        'width': (attach.FINITE_POSITIVE, ('cable', 2)), 'diameter': (attach.FINITE_POSITIVE, ('cable', 2)),
        'layers': (_WHOLE_POSITIVE, ('cable', 2)), 'inertia': (attach.FINITE_POSITIVE, ('cable', 2))}, where=active)
    _cable_order(term, 'diameter', 'width', values, where=active)


def _cable_rotary(term, constants, counts, values):
    _cable_order(term, 'lower', 'upper', values)


def _cable_junction(sim, options, constants):
    """branches: an integer (branch, 3) table of cable 0..ncable-1, end 0 or 1 and junction
    0..njunction-1; node_capacity finite > 0 broadcast to (env, cable * slot), junction_capacity finite > 0
    broadcast to (env, junction) and resistance > 0 (inf insulates) broadcast to (env, branch): these are applied
    over all environments at once, so a per-environment row is taken."""
    term = 'cable_thermal_junction'
    counts = _cable_counts(options)
    nenv = sim._data.nenv
    branches = None
    if 'branches' in constants:
        branches = attach.constant('cable', term, 'branches', constants['branches'], integer=True, ndim=2, width=3)
        _cable_table(term, 'branches', branches, 3, {0: ('a cable index', 'cable'), 1: ('an end', 2),
                                                     2: ('a junction index', 'junction')}, counts)
    shapes = {'node_capacity': (nenv, counts['cable'] * counts['slot']) if 'slot' in counts else None,
              'junction_capacity': (nenv, counts['junction']) if 'junction' in counts else None,
              'resistance': None if branches is None else (nenv, len(branches))}
    for name, rule in (('node_capacity', attach.FINITE_POSITIVE), ('junction_capacity', attach.FINITE_POSITIVE),
                       ('resistance', _POSITIVE_OR_INF)):
        if name in constants:
            attach.constant('cable', term, name, constants[name], rule, shape=shapes[name], env=True)


_SLIDER_FORCE = (attach.FINITE, ('slider', 3))
_CABLE_TERMS = {
    'cable_bending_heat': _cable_simple({'damping': (attach.FINITE_NONNEGATIVE, _SCALAR),
                                         'heat_capacity': (attach.FINITE_POSITIVE, _SCALAR)}),
    'cable_convection': _cable_simple({
        'flow': (attach.FINITE, _VECTOR), 'radius': (attach.FINITE_NONNEGATIVE, _SCALAR),
        'ambient_temperature': (attach.FINITE, _SCALAR), 'heat_capacity': (attach.FINITE_NONNEGATIVE, _SCALAR),
        'axial_transfer': (attach.FINITE_NONNEGATIVE, _SCALAR),
        'transverse_transfer': (attach.FINITE_NONNEGATIVE, _SCALAR)}),
    'cable_dissipation_heat': _cable_simple({'expansion': (attach.FINITE, _SCALAR),
                                             'reference_temperature': (attach.FINITE, _SCALAR),
                                             'heat_capacity': (attach.FINITE_POSITIVE, _SCALAR)}),
    'cable_plastic_heat': _cable_simple({
        'yield_tension': (attach.FINITE_NONNEGATIVE, _SCALAR), 'hardening': (attach.FINITE_NONNEGATIVE, _SCALAR),
        'heat_capacity': (attach.FINITE_POSITIVE, _SCALAR), 'heat_fraction': (attach.UNIT_INTERVAL, _SCALAR),
        'expansion': (attach.FINITE, _SCALAR), 'reference_temperature': (attach.FINITE, _SCALAR)}),
    'cable_twist': _cable_simple({name: (attach.FINITE_NONNEGATIVE, _SCALAR)
                                  for name in ('stiffness', 'damping', 'inv_inertia')}),
    'cable_twist_dissipation': _cable_simple({'damping': (attach.FINITE_NONNEGATIVE, _SCALAR),
                                              'inv_inertia': (attach.FINITE_NONNEGATIVE, _SCALAR),
                                              'heat_capacity': (attach.FINITE_POSITIVE, _SCALAR)}),
    'cable_extension_twist': _cable_simple({
        'axial_stiffness': (attach.FINITE_POSITIVE, _SCALAR), 'torsional_stiffness': (attach.FINITE_POSITIVE, _SCALAR),
        'coupling': (attach.FINITE, _SCALAR), 'rest_twist': (attach.FINITE, _SCALAR)}, _cable_extension),
    'cable_shear': _cable_simple({'stiffness': (attach.FINITE, _PAIR), 'damping': (attach.FINITE, _PAIR)}),
    'cable_section_motion': _cable_simple({
        'inertia': (attach.FINITE_POSITIVE, _VECTOR), 'endpoint_torque': (attach.FINITE, (2, 3)),
        'offset': (attach.FINITE, (2, 3)), 'force': (attach.FINITE, (2, 3))}),
    'cable_thermal_bend': _cable_simple({'stiffness': (attach.FINITE, _PAIR), 'expansion': (attach.FINITE, _SCALAR)}),
    'cable_tapered_section': _cable_simple({
        'radius': (attach.FINITE_POSITIVE, _PAIR), 'density': (attach.FINITE_NONNEGATIVE, _PAIR),
        'young': (attach.FINITE_POSITIVE, _PAIR), **_LOADS}),
    'cable_rotary_support': _cable_simple({
        'support': (attach.FINITE, (2, 3, 3)), 'support_omega': (attach.FINITE, (2, 3)),
        'stiffness': (attach.FINITE_NONNEGATIVE, (2, 3)), 'damping': (attach.FINITE_NONNEGATIVE, (2, 3)),
        'lower': (attach.FINITE, (2, 3)), 'upper': (attach.FINITE, (2, 3))}, _cable_rotary),
    'cable_release': _cable_simple({
        'binding_force': (attach.FINITE, ('cable', 2, 3)), 'threshold': (attach.FINITE_NONNEGATIVE, ('cable', 2)),
        'duration': (attach.FINITE_NONNEGATIVE, ('cable', 2))}),
    'cable_distributed_mass': _cable_simple({
        'rate': (attach.FINITE, ('attachment', 4)), 'velocity_in': (attach.FINITE, ('attachment', 3)),
        'velocity_out': (attach.FINITE, ('attachment', 3))}),
    'cable_sliding_mass': _cable_simple({'external_force': _SLIDER_FORCE}),
    'cable_reel_slider': _cable_simple({'external_force': _SLIDER_FORCE}),
    'cable_reel_handoff': _cable_simple({'end': (_ZERO_OR_ONE, ('slider',)), 'cable_force': _SLIDER_FORCE,
                                         'external_force': _SLIDER_FORCE}),
    'cable_slider_stop': _cable_simple({name: (attach.FINITE_NONNEGATIVE, ('slider', 2))
                                        for name in ('travel', 'stiffness', 'damping')}),
    'cable_slider_train': _cable_simple({'min_spacing': (attach.FINITE_NONNEGATIVE, _SCALAR),
                                         'iterations': (_WHOLE_POSITIVE, _SCALAR), 'external_force': _SLIDER_FORCE}),
}
_CABLE_CHECKS = {
    **{term: build(term) for term, build in _CABLE_TERMS.items()},
    'cable_radiation': _cable_radiation, 'cable_mass_load': _cable_mass_load, 'cable_capstan': _cable_capstan,
    'cable_guide': _cable_guide, 'cable_dynamic_pulley': _cable_pulley, 'cable_end_buffer': _cable_end_buffer,
    'cable_layered_spool': _cable_spool, 'cable_thermal_junction': _cable_junction,
}
del _CABLE_TERMS


class Solver(attach.Solver):
    """Handle of the attached cable advance: the frame owner ``step_cable.Cable``.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('cable')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The cable options that were attached; ``options.target`` gives the snapshot fields.
    added : mapping, optional
        Initial arrays of the added step state of the selected operators; their shapes join ``fields``.
    """

    topic = 'cable'
    OPERATORS = OPERATORS
    # {term: check(sim, options, constants)}: the constant checks of check_constants (attach and Sim.configure), by
    # the rules of the operators: drag coefficients, buoyancy parameters and thermal material finite and >= 0, the
    # drag flow finite. The wirings run the operators once per chain group, so the operators broadcast these values
    # over the chains of a group, not over environments: they are scalars shared by all cables (shape ()) and the
    # flow and gravity are (3,) vectors. A per-environment or per-edge array is refused here, not at the first step.
    # Every other cable term with constants follows _CABLE_CHECKS (the same rule, with the shapes each wiring
    # broadcasts to and the ranges its operator states).
    _SCALAR, _VECTOR = {'shape': ()}, {'shape': (3,)}
    CONSTANT_CHECKS = MappingProxyType({**attach.checks('cable', {
        'cable_drag': {'flow': (attach.FINITE, _VECTOR),
                       'axial_drag': (attach.FINITE_NONNEGATIVE, _SCALAR),
                       'transverse_drag': (attach.FINITE_NONNEGATIVE, _SCALAR)},
        'cable_buoyancy': {'water_level': (attach.FINITE, _SCALAR), 'gravity': (attach.FINITE, _VECTOR),
                           'density': (attach.FINITE_NONNEGATIVE, _SCALAR),
                           'area': (attach.FINITE_NONNEGATIVE, _SCALAR)},
        'cable_heat': {'area': (attach.FINITE_NONNEGATIVE, _SCALAR),
                       'conductivity': (attach.FINITE_NONNEGATIVE, _SCALAR),
                       'heat_capacity': (attach.FINITE_NONNEGATIVE, _SCALAR),
                       'transfer': (attach.FINITE_NONNEGATIVE, _SCALAR),
                       'ambient': (attach.FINITE, _SCALAR), 'edge_source': (attach.FINITE, _SCALAR)},
    }), **_CABLE_CHECKS})
    del _SCALAR, _VECTOR

    def __init__(self, sim, options, added=None):
        super().__init__(sim, options)
        added = dict(added or {})
        self.fields = MappingProxyType({
            **{spec.name: (options.target[spec.name].shape[1:], options.target[spec.name].dtype)
               for spec in cable_step_state.FIELDS},
            **{name: (value.shape[1:], value.dtype) for name, value in added.items()},
        })
        self._cable = None
        self._initial = {name: np.array(value, copy=True) for name, value in options.target.items()}
        self._last = {name: value.copy() for name, value in self._initial.items()}
        self._added = added
        self._carried = {name: value for name, value in added.items() if _STATE[name].axes == 'node'}
        self._seen = None
        self._loaded = False     # load() changed the bound frame since the last bind

    def _note_resets(self):
        """Take in the rows reset (``Sim.reset``) since the handle last looked.

        A reset puts a row's bound frame and committed state back to the target of ``Options`` in place.
        For those rows the last committed snapshot and the bound grid become that target again, so
        ``committed`` and ``read`` give the reset state, not the one from before the reset.
        """
        counts = np.asarray(self._sim._counts())
        seen, self._seen = self._seen, counts.copy()
        if seen is None or seen.shape != counts.shape:
            return
        rows = np.flatnonzero(counts != seen)
        if not rows.size:
            return

        def restart(snapshot):
            result = dict(snapshot)
            for name, value in self._initial.items():
                if name in result and np.shape(result[name]) == value.shape:
                    result[name] = np.array(result[name], copy=True)
                    result[name][rows] = value[rows]
            return result

        self._last = restart(self._last)
        cable = self._cable
        if cable is None:
            return
        if cable._frames is not None:
            if cable._frames._target is not None:
                cable._frames._target = restart(cable._frames._target)
        else:
            cable._target = restart(cable._target)

    def cloned(self, src, dst, previous):
        """Take in a ``Sim.clone``: rows ``dst`` became copies of rows ``src``.

        The batch rows (the bound frame, the commit, the added fields) are copied by ``Sim.clone``. The values
        this handle keeps on the host follow them here: the last committed snapshot, which ``committed`` gives
        until the next step, and the controls and target of the frame owner, which bind the next frames. So a
        destination row goes on exactly like its source. Resets taken in before the copy stay taken in.

        Parameters
        ----------
        src, dst : ndarray of intp
            ``(n,)`` source and destination rows, sharing no row.
        previous : object
            The batch before the copy.
        """
        from neuron_sim.cable.core import cable_resident     # the device toolchain; attach already loaded it

        self._note_resets()
        self._last = cable_resident._copy_rows(self._last, src, dst)
        if self._cable is not None:
            self._cable.cloned(src, dst, previous)

    def read(self, *fields, env_ids=None):
        """Cable snapshot after a step (every field when none is named), for all or the given environments.

        Added step fields are read from the bound frame at any time. An environment whose cable diverged
        (:meth:`diverged`) is returned with its NaN or Inf values; the other environments read as usual.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``; none reads them all.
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
        RuntimeError
            A snapshot field is read before the bound frame has advanced.
        """
        names = tuple(dict.fromkeys(fields)) or tuple(self.fields)
        unknown = [name for name in names if name not in self.fields]
        if unknown:
            raise ValueError(f'cable solver: unknown field {", ".join(unknown)}')
        self._note_resets()
        snapshot = {} if set(names) <= set(self._added) else self._cable.read()
        values = {name: snapshot[name] if name in snapshot else self._batch(name) for name in names}
        if env_ids is None:
            return values
        ids = self._sim._env_ids(env_ids)
        return {name: value[ids] for name, value in values.items()}

    def write(self, env_ids=None, **fields):
        """Bind the next frame: ``target=`` a new grid, other names are controls; unnamed controls are kept.

        Called with no arguments it binds the next frame from the last committed one. Added node fields
        follow their node identities into the new grid.

        Parameters
        ----------
        env_ids : None
            Must be None: a write binds the whole batch.
        **fields : object
            ``target``, a new cable grid (snapshot fields by name), and controls by name.

        Notes
        -----
        An environment whose last commit diverged (NaN or Inf in a live node or segment of the commit) does not
        stop the batch: it keeps its frame, its controls, its commit and its added fields until ``Sim.reset``
        recovers it. A ``target`` may hold that row as it is (a grid from :meth:`read`); the row's part of it is
        not used. On trainium the row is bound again from the frame it had, with the controls given, and the
        resident program, which reads the commit as the next step's previous state, goes on stepping it from its
        diverged commit, so it stays diverged. A ``target`` row that holds a NaN or an Inf while that
        environment's commit is finite is refused on every device, and nothing is bound. An environment that
        diverged only in an added state field (see :meth:`diverged`) has a finite commit, so it is bound to the
        new frame like a healthy one, with that field carried as it is.

        The controls are checked as ``Options.attach`` checks them (``cable_step_entry.check_controls``), on every
        device and before anything is bound; a ``min_length`` or ``max_length`` given alone is compared with the
        bound other one.

        Raises
        ------
        NotImplementedError
            ``env_ids`` is given.
        OptionsError
            A control is unknown (``previous`` among them), does not broadcast to its grid shape, or is not finite,
            is negative where it must be nonnegative, or has ``min_length > max_length``; nothing is bound.
        RuntimeError
            The bound frame has not advanced since the last write.
        ValueError
            A ``target`` row holds a NaN or an Inf while its last commit is finite; the message names the
            environments.
        """
        if env_ids is not None:
            raise NotImplementedError('cable solver: write binds the whole batch; env_ids is not available')
        target = fields.pop('target', None)
        if target is not None and self.options.reel == 'dual':
            _insert('cable_dual_reel').check(target)
        self._bind(target, fields)

    @property
    def needs_before_step(self):
        """True when :meth:`before_step` may bind a frame before a step, so ``Sim.step`` runs one step at a time.

        Always on the host path (``"simulator"``), whose step reads the previous state the frame was bound with.
        On trainium the resident program reads its own last commit, so only a frame that :meth:`load` changed
        for one step, or a restore (:meth:`restored_rows`), needs the host bind; with ``transport='material'``
        every step does, as on the host path (``Cable.binds_every_step``).
        """
        cable = self._cable
        return cable is not None and (cable.needs_before_step or self._loaded)

    def restored_rows(self, rows):
        """Take in a ``Sim.restore``, ``Sim.set_state``, ``Sim.fork`` or ``ns.load`` of the rows ``rows`` ((env,)
        bool, or None for every row): the next step binds them with this handle's controls, on every device
        (``Cable.restored_rows``)."""
        if self._cable is not None:
            self._cable.restored_rows(rows)

    def reset_rows(self, ids):
        """Take in a ``Sim.reset`` of the rows ``ids``: the next step binds them with this handle's controls, on
        every device, as after a restore (``Cable.reset_rows``)."""
        if self._cable is not None:
            self._cable.reset_rows(ids)

    def before_step(self):
        """Bind the next frame from the last commit when no ``write`` did since the last step; ``Sim.step`` calls
        this before every step (and before the ``before`` terms), so ``sim.step(n)`` advances the cable on every
        device as ``scene.step(n)`` does.

        On the host path the environments that stepped since their frame was bound (``Cable.stepped``) get the
        bind of ``write()``; the others keep their bound frame. On trainium the resident program goes on from its
        last commit by itself, which equals that bind, so the bind runs only when :meth:`load` changed the frame
        that stepped (its loads are for one step), or with ``transport='material'`` after every step, as on the
        host path: that bind runs the transport, whose ``cable_transported`` the resident program reads; the rows
        that have not stepped since a reset keep their frame there too. After a restore, ``set_state``, fork or load
        the restored rows are bound with this handle's controls on every device, not with the batch controls of the
        saved state, and after ``Sim.reset`` the reset rows, not with the controls of ``Options`` their reset frame
        was packed with (``Cable.before_step``).

        Returns
        -------
        bool
            True when a frame was bound.
        """
        cable = self._cable
        if cable is None:
            return False
        if (cable._frames is not None and self._loaded and not cable.binds_every_step
                and cable._pending is not cable._commit()):
            self._bind(None, {})
            return True
        return cable.before_step(self._bind)

    def _bind(self, target, fields, keep=None):
        """:meth:`write` of ``target`` and the controls ``fields``; the rows ``keep`` ((env,) bool, host path)
        keep their bound frame, controls, commit and added fields."""
        options = self.options
        self._note_resets()
        last = self._cable.read()
        bad = cable_step_state.nonfinite_rows(last)
        previous = {name: self._batch(name) for name in self._added}
        self._cable.bind(target, fields, keep)
        self._loaded = False
        self._last = last
        updates = {}
        if self._carried:
            bound = self.bound_ids()
            updates = {name: remap(previous[name], last['node_id'], bound, initial.copy())
                       for name, initial in self._carried.items()}
        if options.transport == 'material':
            frame = self._cable._bound()
            # a diverged row keeps its frame (step_cable.Cable.prepare): transport it from that frame
            source = cable_step_state.with_rows(last, frame, bad) if bad.any() else last
            updates |= cable_material_transport.transfer(
                source, frame, previous['cable_marker'], previous['cable_scalar'], updates,
                self._sim._device, options.parameters.get('cable_material_transport', {}))
        held = bad if keep is None else bad | keep
        if updates and held.any():
            updates = cable_step_state.with_rows(updates, previous, held)
        if updates:
            attach.write_state(self._sim, **attach.qualified(self._sim, self.topic, updates))

    def committed(self, *fields):
        """Last committed cable snapshot, also after ``write`` bound the next frame.

        Before the first step it is the target of ``Options``; after ``Sim.reset`` it is that target for
        the reset environments until their next step. After ``Sim.restore``, ``Sim.set_state``, ``Sim.fork``
        or ``ns.load``, a row saved before its first step, or between a ``write`` and the next step, gives the
        frame bound in it. After ``Sim.clone`` a destination row gives what its source gives.

        Parameters
        ----------
        *fields : str
            Snapshot field names; none returns every field.

        Returns
        -------
        dict of str to ndarray
            Each field, a copy.
        """
        self._note_resets()
        snapshot = self._cable.committed()
        if snapshot is None:
            snapshot = self._last
        names = tuple(dict.fromkeys(fields)) or tuple(snapshot)
        return {name: snapshot[name].copy() for name in names}

    def chains(self, snapshot=None):
        """:func:`chains` of ``snapshot``: the live chains grouped by node count, without the environments that
        diverged (:meth:`diverged`), so the terms built on them pass those environments through unchanged.

        Parameters
        ----------
        snapshot : mapping, optional
            A cable snapshot with ``node_id``; None (default) uses :meth:`committed`. A snapshot with only
            some of the fields is not looked at for divergence.

        Returns
        -------
        tuple of Chains
            One :class:`Chains` per node count, in increasing count.
        """
        snapshot = self.committed() if snapshot is None else snapshot
        groups = chains(snapshot)
        if not _VALUES <= set(snapshot):
            return groups
        bad = self._nonfinite(snapshot)
        if not bad.any():
            return groups
        kept = []
        for group in groups:
            rows = ~bad[group.env]
            if rows.any():
                kept.append(group._replace(env=group.env[rows], cable=group.cable[rows], slots=group.slots[rows]))
        return tuple(kept)

    def diverged(self):
        """Environments whose cable diverged: a live node or segment of the last committed snapshot, or an added
        state field (such as ``cable_node_temperature`` or ``cable_slider_arc``), holds a NaN or an Inf.

        Such an environment does not stop the others: :meth:`read` and :meth:`committed` return its values as
        they are, :meth:`load` adds nothing to it, and the cable terms and the terms of the coupling links that join the
        cable to another attached topic pass it through unchanged: the other topic of that environment keeps its
        values and takes no load from the link. ``Sim.reset`` of those environments recovers them.

        :meth:`write` looks at the commit only. An environment whose commit diverged keeps its frame (also for
        a ``target`` that holds the row as it is, on every device). An environment that diverged only in an
        added state field has a finite commit: it gets the new frame, and that field is carried into it by node
        identity like any other (still non-finite), so it stays diverged until ``Sim.reset``. A ``target`` row
        that holds a NaN or an Inf while the commit of that environment is finite is refused on every device.

        Returns
        -------
        ndarray of bool
            ``(nenv,)``, True for a diverged environment.
        """
        return self._nonfinite(self.committed())

    def _nonfinite(self, snapshot):
        """``(env,)`` bool: :func:`cable_step_state.nonfinite_rows` of ``snapshot`` or a non-finite value in an
        added state field (per node, slider, cable, environment or capstan wrap) of the batch."""
        bad = cable_step_state.nonfinite_rows(snapshot)
        for name in self._added:
            if _STATE[name].axes in _CHECKED:
                value = self._batch(name)
                bad = bad | ~np.isfinite(value).reshape(len(value), -1).all(axis=1)
        return bad

    def _batch(self, name):
        """A copy of the added state field ``name`` from the batch: the host arrays, or on trainium the resident
        batch (``sim.read``)."""
        stored = attach.field(self._sim, self.topic, name)
        if getattr(self._sim, '_adapter', None):
            return self._sim.read(stored)[stored]
        return np.array(getattr(self._sim._data, stored), copy=True)

    def bound_ids(self):
        """Node identities of the bound frame, the grid the coming step and the added node fields use.

        Read from the batch rows, so rows that ``Sim.clone``, ``Sim.set_state``, ``Sim.restore`` or ``ns.load``
        replaced give the grid they carry.

        Returns
        -------
        ndarray
            ``node_id`` ``(nenv, ncable, nnode)`` of the bound frame; -1 marks an empty slot.
        """
        self._note_resets()
        return self._cable._bound(identities=True)['node_id']

    remap = staticmethod(remap)

    def load(self, node_id, force=None, mass=None, stiffness=None, speed=None):
        """Add nodal ``force`` and set lumped node ``mass``, segment ``stiffness`` and segment ``speed`` in the
        bound frame, for the coming step only.

        All are given on the grid of the snapshot whose ``node_id`` is passed (from ``committed``); each node
        goes to the slot that holds the same node identity in the bound frame, each segment (on its lower
        slot) to the bound segment between the same two nodes, and what the frame does not hold is dropped.
        A positive ``mass`` replaces the ``inv_mass`` control of its node; a finite ``stiffness`` or ``speed``
        replaces the ``stiffness`` or ``speed`` control of its segment (NaN keeps the control). An environment
        whose cable diverged (:meth:`diverged`) takes nothing: it keeps its bound frame and its controls as they
        are, so loads do not pile up in it from step to step until ``Sim.reset`` recovers it.

        Parameters
        ----------
        node_id : array_like
            ``(nenv, ncable, nnode)`` node identities of the grid the values are given on.
        force : ndarray, optional
            ``(nenv, ncable, nnode, 3)`` nodal force to add.
        mass : ndarray, optional
            ``(nenv, ncable, nnode)`` lumped node masses; nonpositive entries are ignored.
        stiffness, speed : ndarray, optional
            ``(nenv, ncable, nnode)`` segment values on the lower slot of each segment.
        """
        sim = self._sim
        bound = self.bound_ids()
        node_id = np.asarray(node_id)
        kept = self.diverged()
        name = attach.field(sim, self.topic, 'controls')
        controls = sim.read(name)[name] if sim._adapter else getattr(sim._data, name).copy()
        for env, row, new, old in _pairs(node_id, bound):
            if kept[env]:
                continue
            if force is not None:
                controls[env, row, new, 1:4] += force[env, row, old]
            if mass is not None:
                weight = np.asarray(mass[env, row, old])
                positive = weight > 0
                controls[env, row, new[positive], 0] = 1 / weight[positive]
        for column, values in ((8, stiffness), (11, speed)):
            if values is None:
                continue
            for env, row, new, old in _segment_pairs(node_id, bound):
                if kept[env]:
                    continue
                value = np.asarray(values[env, row, old])
                given = np.isfinite(value)
                controls[env, row, new[given], column] = value[given]
        attach.write_state(sim, **{name: controls})
        self._loaded = True
