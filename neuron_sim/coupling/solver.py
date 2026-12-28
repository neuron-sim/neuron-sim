"""Coupling options and solver handle: two topics advanced together in one step.

``Options(Link(first, second, **arrays))`` attaches one coupled pair. Twelve pairs have a coupling
step: ``("mpm", "rigid")``, ``("sph", "rigid")``, ``("pbd", "rigid")``, ``("fem", "rigid")``,
``("cloth", "rigid")``, ``("cable", "rigid")``, ``("fem", "cloth")``, ``("cloth", "pbd")`` (cloth_pbd_binding),
``("cable", "pbd")`` (cable_pbd_binding), ``("sph", "cloth")`` (sph_cloth_coupling), ``("sph", "fem")``
(sph_fem_coupling) and ``("sph", "pbd")`` (sph_pbd_exchange); seven triples have one, given as
``Link(first, second, third, **arrays)``: ``("fem", "cloth", "cable")`` (fem_cloth_cable), ``("mpm", "cable",
"rigid")`` (mpm_cable_body), ``("mpm", "cloth", "rigid")`` (mpm_cloth_body), ``("sph", "cable", "rigid")``
(sph_cable_body), ``("sph", "cloth", "rigid")`` (sph_cloth_body), ``("sph", "fem", "rigid")`` (sph_fem_body) and
``("sph", "mpm", "rigid")`` (sph_mpm_body). The coupling step replaces the plain advance of the deformable side,
so that topic is not attached on its own; the link carries its arrays. The cloth-pbd, cable-pbd, sph-cloth,
sph-fem, sph-pbd and fem-cloth-cable steps and the deformable side of the six triples with rigid bodies are
their operators alone: they advance the node sets the link carries and nothing else acts on them; the triples
with rigid bodies commit their loads on the model's bodies through ``qfrc_coupling``, not through the operators'
own body motion. Next to per-environment body records (``ns.randomize.Options``,
``ns.rigid.Options(body_override=True)``) the operators take each environment's record mass and inertia: the
attachment gives the triple's step in its ``compose``, which adds the record ports (``_rigid.with_records``).
The pbd-rigid link does the same on ``"cpu"`` and ``"simulator"`` (``pbd_rigid_step.with_records``): each body
turns about its record centre of mass with the record mass and inertia, the anchors stay where they were placed
on the body, and on ``"simulator"`` its step then runs its host form; on ``"trainium"`` it is refused next to the
records.
``sim.solver('coupling')`` reads the declared fields of the link, writes through the pair's own write function
and resets environments.

``Options(Link("fem", "pbd"), Link("sph", "fem"), ...)`` joins two deformable topics that are attached
in the same Sim (``sim.attach(ns.fem.Options(...), ns.pbd.Options(...), ns.coupling.Options(...))``):
each topic advances in the step as it does alone, and the link's terms exchange between them before or
after the step. Such a link takes no arrays (``Link("cloth", "pbd")``, ``Link("cable", "pbd")``, ``Link("sph",
"cloth")``, ``Link("sph", "fem")`` and ``Link("sph", "pbd")`` without arrays join the attached topics) and keeps
no state but what its terms carry; it goes with at most one link that has a coupling step.

``Options(link, terms=(...), temperature={...})`` switches on further operators of the link:

    after each step     cable_rigid_heat (cable-rigid), cloth_rigid_heat (cloth-rigid), fem_rigid_heat
                        (fem-rigid), mpm_rigid_heat (mpm-rigid), pbd_rigid_heat (pbd-rigid), sph_rigid_heat
                        (sph-rigid), fem_cloth_heat (fem-cloth); on joined links fem_pbd_binding and
                        fem_pbd_heat (pbd-fem), sph_fem_heat_exchange and sph_fem_permeation (sph-fem),
                        cable_pbd_heat (pbd-cable), cloth_pbd_heat (pbd-cloth), cloth_cable_heat (cloth-cable),
                        fem_cable_heat (fem-cable), mpm_cable_heat (mpm-cable), mpm_cloth_heat (mpm-cloth),
                        mpm_fem_heat_exchange and mpm_fem_surface_heat (mpm-fem), mpm_pbd_heat and
                        mpm_pbd_attachment (mpm-pbd), mpm_sph_heat and sph_mpm_heat_exchange (mpm-sph),
                        pbd_fem_interface (pbd-fem), rigid_cloth_cable_heat (cloth-cable), sph_cable_heat
                        (sph-cable), sph_cloth_heat and sph_porous_cloth (sph-cloth) and sph_pbd_heat (sph-pbd)
    before each step    fem_cloth_coupling (fem-cloth); on joined links cable_fem_attachment,
                        fem_cable_coupling and rigid_fem_cable_joint (fem-cable), cloth_cable_coupling,
                        cloth_cable_eyelet and rigid_cloth_cable_joint (cloth-cable), mpm_cable_exchange
                        (mpm-cable), mpm_cloth_exchange (mpm-cloth), mpm_fem_coupling (mpm-fem),
                        mpm_pbd_exchange (mpm-pbd), sph_mpm_drag (mpm-sph), sph_cable_exchange and
                        sph_cable_load (sph-cable), sph_cloth_pressure (sph-cloth), sph_cloth_cable_step
                        (sph-cloth and cloth-cable together) and wet_cloth_cable (cloth-cable)

The heat terms of links with a coupling step need the link's thermal state, given as initial temperatures in
``temperature``; FEM, SPH and cable keep their own temperature field, which the terms read and write. The
heat terms of joined links use the topics' own temperatures: FEM and SPH ``temperature``, the cable's
``cable_node_temperature``, the cloth's ``cloth_temperature``, the PBD carried ``thermal_temperature`` and the
MPM added ``temperature``. The joined-link terms with cable read the last committed cable snapshot and add their
cable loads to the cable's bound frame; their cloth loads go to the cloth's ``cloth_applied_force``; the MPM
exchanges with cable and cloth replace the MPM ``particle_velocity`` with the velocities their transfer gathers,
and mpm_fem_coupling, mpm_pbd_exchange and sph_mpm_drag add the gathered grid velocity changes to it. The MPM
terms that take grid nodes or stencils use the trilinear stencil of the MPM grid at the current particle
positions and the grid the particles deposit at the start of the MPM step. The SPH terms with cable or cloth take the SPH density
of the last SPH step (a row with no SPH step since it was attached or reset takes the fluid-only density at the
current positions); their particle loads change the SPH ``vel``. sph_porous_cloth takes the SPH density and
pressure of the step just taken and replaces the SPH ``mass``, ``vel`` and ``valid``. sph_mpm_heat_exchange
exchanges with the nodes of the grid the MPM particles' capacities and temperatures form, and gathers the heat of
the nodes back to the particles. sph_fem_permeation keeps the fluid mass its faces hold as link state
(``permeation_inventory``). The joined-link terms with rigid bodies act on the model's bodies: the joints take
them as the coming step starts and put their body impulses into ``xfrc_applied``, and rigid_cloth_cable_heat
keeps the body and junction temperatures as link state. pbd_fem_interface keeps the FEM positions of the start
of each step as link state (``fem_start_position``).

``Options(link, variant=...)`` computes part of the link's step with another operator:

    cloth_rigid_coupling    cloth-rigid; replaces the exchange
    cloth_wet_anchor        cloth-rigid; replaces the cloth advance and the exchange (wet membrane), with the
                            per-face ``moisture`` state
    fem_rigid_attachment    fem-rigid; replaces the exchange of every substep
    mpm_rigid_coupling      mpm-rigid; replaces the exchange stage between grid rebuild and gather
    pbd_cable_anchor        cable-pbd; replaces the link's step (cable_pbd_binding) with PBD nodes anchored at
                            material coordinates of the cable
    pbd_cloth_anchor        cloth-pbd; replaces the link's step (cloth_pbd_binding) with PBD nodes anchored at
                            material points of cloth triangles
    sph_fem_wall            sph-fem; replaces the link's step (sph_fem_coupling) with the pressure and viscous
                            exchange at material points of a triangle wall

``Options(link, slider={...})`` runs cable_rigid_slider inside every cable-rigid step.

``sim.tool(name, **kw)`` runs a host operator on the attached link (``scene_fem_rigid_links`` needs no link):

    cloth_attachment_binding    cloth-rigid; compiles anchors and attachments into the link's attachments
    cloth_coupling_shard        cloth-rigid; maps seams and attachments by identity across cores
    fem_coupling_shard          fem-rigid; the identity and settlement ledger of one rigid step
    mpm_coupling_shard          mpm-rigid; moves environments between Sims at completed steps
    mpm_rigid_restore           mpm-rigid; restores the committed exchange from another Sim
    pbd_coupling_shard          pbd-rigid; matches settled attachments to destination shards
    pbd_rigid_restore           pbd-rigid; rebinds a committed ledger to the current frame and makes it the
                                link's committed history and claims
    sph_coupling_shard          sph-rigid; gathers environments into a new shard with rebound ports
    sph_wall_binding            sph-rigid; resolves static wall attachments and writes their body offsets
    scene_fem_rigid_links       builds the fem-rigid link's ``declaration`` from the FEM-to-rigid attachments of
                                a world-space FEM scene (bodies matched by name)

``sim.query('fluid_reaction_sources', ...)`` returns the contributing particles of each rigid reaction slot of
the last exchange (sph-rigid or mpm-rigid).
"""

import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType, ModuleType, SimpleNamespace
from typing import NamedTuple

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import (_joined, _rigid, cable_fem_attachment, cable_pbd_binding, cable_pbd_heat,
                                        cable_rigid_heat, cable_rigid_slider, cloth_attachment_binding,
                                        cloth_cable_coupling, cloth_cable_eyelet, cloth_cable_heat,
                                        cloth_coupling_shard, cloth_pbd_binding, cloth_pbd_heat, cloth_rigid_heat,
                                        cloth_wet_anchor, fem_cable_coupling, fem_cable_heat, fem_cloth_cable,
                                        fem_cloth_coupling, fem_cloth_heat, fem_coupling_shard, fem_pbd_binding,
                                        fem_pbd_heat, fem_rigid_heat, fluid_reaction_sources, mpm_cable_body,
                                        mpm_cable_exchange, mpm_cable_heat, mpm_cloth_body, mpm_cloth_exchange,
                                        mpm_cloth_heat, mpm_coupling_shard, mpm_fem_coupling, mpm_fem_heat_exchange,
                                        mpm_fem_surface_heat, mpm_pbd_attachment, mpm_pbd_exchange, mpm_pbd_heat,
                                        mpm_rigid_heat, mpm_rigid_restore, mpm_sph_heat, pbd_cable_anchor,
                                        pbd_cloth_anchor, pbd_coupling_shard, pbd_fem_interface, pbd_rigid_heat,
                                        pbd_rigid_restore, rigid_cloth_cable_heat, rigid_cloth_cable_joint,
                                        rigid_fem_cable_joint, scene_fem_rigid_links, sph_cable_body,
                                        sph_cable_exchange, sph_cable_heat, sph_cable_load, sph_cloth_body,
                                        sph_cloth_cable_step, sph_cloth_coupling, sph_cloth_heat, sph_cloth_pressure,
                                        sph_coupling_shard, sph_fem_body, sph_fem_coupling, sph_fem_heat_exchange,
                                        sph_fem_permeation, sph_fem_wall, sph_mpm_body, sph_mpm_drag,
                                        sph_mpm_heat_exchange, sph_pbd_exchange, sph_pbd_heat, sph_porous_cloth,
                                        sph_rigid_heat, sph_wall_binding, wet_cloth_cable)
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.runtime import attach, step_extension
from neuron_sim.runtime.attach import Attachment, Stage
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.runtime.plan import CarriedState, Implementation, StepExtension, declarations

__all__ = ['OPERATORS', 'Link', 'Options', 'Solver']

_DOMAINS = {'mpm': 'MPM', 'sph': 'SPH', 'pbd': 'PBD', 'fem': 'FEM', 'cloth': 'cloth', 'cable': 'cable',
            'rigid': 'rigid bodies'}


OPERATORS = {
    'cable_endpoint_binding': Stage('step', option='links', value=('cable', 'rigid')),
    'cable_rigid_coupling': Stage('step', option='links', value=('cable', 'rigid')),
    'cable_rigid_exchange': Stage('step', option='links', value=('cable', 'rigid')),
    'cable_rigid_ports': Stage('step', option='links', value=('cable', 'rigid')),
    'cable_rigid_resident': Stage('step', option='links', value=('cable', 'rigid')),
    'cable_rigid_step': Stage('step', option='links', value=('cable', 'rigid')),
    'cloth_rigid_exchange': Stage('step', option='links', value=('cloth', 'rigid')),
    'cloth_rigid_ports': Stage('step', option='links', value=('cloth', 'rigid')),
    'cloth_rigid_resident': Stage('step', option='links', value=('cloth', 'rigid')),
    'cloth_rigid_step': Stage('step', option='links', value=('cloth', 'rigid')),
    'coupling_generalized_load': Stage('step'),
    'coupling_history_reset': Stage('step'),
    'coupling_point_motion': Stage('step'),
    'coupling_wrench_merge': Stage('step'),
    'fem_cloth_advance': Stage('step', option='links', value=('fem', 'cloth')),
    'fem_rigid_exchange': Stage('step', option='links', value=('fem', 'rigid')),
    'fem_rigid_ports': Stage('step', option='links', value=('fem', 'rigid')),
    'fem_rigid_resident': Stage('step', option='links', value=('fem', 'rigid')),
    'fem_rigid_step': Stage('step', option='links', value=('fem', 'rigid')),
    'fem_rigid_substep_windows': Stage('step', option='links', value=('fem', 'rigid')),
    'mpm_rigid_exchange': Stage('step', option='links', value=('mpm', 'rigid')),
    'mpm_rigid_ports': Stage('step', option='links', value=('mpm', 'rigid')),
    'mpm_rigid_resident': Stage('step', option='links', value=('mpm', 'rigid')),
    'mpm_rigid_step': Stage('step', option='links', value=('mpm', 'rigid')),
    'pbd_rigid_attachment': Stage('step', option='links', value=('pbd', 'rigid')),
    'pbd_rigid_exchange': Stage('step', option='links', value=('pbd', 'rigid')),
    'pbd_rigid_ports': Stage('step', option='links', value=('pbd', 'rigid')),
    'pbd_rigid_resident': Stage('step', option='links', value=('pbd', 'rigid')),
    'pbd_rigid_step': Stage('step', option='links', value=('pbd', 'rigid')),
    'sph_rigid_coupling': Stage('step', option='links', value=('sph', 'rigid')),
    'sph_rigid_exchange': Stage('step', option='links', value=('sph', 'rigid')),
    'sph_rigid_ports': Stage('step', option='links', value=('sph', 'rigid')),
    'sph_rigid_resident': Stage('step', option='links', value=('sph', 'rigid')),
    'sph_rigid_step': Stage('step', option='links', value=('sph', 'rigid')),
    'step_fem_cloth': Stage('step', option='links', value=('fem', 'cloth')),
    'cable_fem_attachment': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('faces', 'weights', 'arc_length', 'stiffness', 'damping', 'cable', 'active'),
        entry=cable_fem_attachment.entry),
    'cable_pbd_binding': Stage('step', option='links', value=('cable', 'pbd')),
    'cable_pbd_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('edges', 'faces', 'intervals', 'weights', 'resistance', 'cable_capacity', 'pbd_capacity',
                   'cable_fixed', 'pbd_fixed', 'edge_valid', 'contact_valid'),
        entry=cable_pbd_heat.entry),
    'cable_rigid_heat': Stage(
        'after', reads={'temperature': 'state.temperature', 'node_id': 'state.node_id',
                        'body_temperature': 'state.temperature_body', 'old': 'state.old_temperature',
                        'opt': 'model.opt', 'device': 'device'},
        writes={'grid_temperature': 'state.grid_temperature', 'old_temperature': 'state.old_temperature',
                'temperature_body': 'state.temperature_body'},
        constants=('node_capacity', 'body_capacity', 'joints', 'contact_length', 'resistance'),
        entry=cable_rigid_heat.entry),
    'cable_rigid_slider': Stage('step', option='slider'),
    'cloth_attachment_binding': Stage('tool', reads={'sim': 'sim'}, entry=cloth_attachment_binding.run),
    'cloth_cable_coupling': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('bindings', 'weights', 'coordinate', 'stiffness', 'damping', 'active'),
        entry=cloth_cable_coupling.entry),
    'cloth_cable_eyelet': Stage(
        'before', reads={'sim': 'sim', 'current': 'state.eyelet_coordinate', 'device': 'device'},
        writes={'coordinate': 'state.eyelet_coordinate'},
        constants=('coordinate', 'faces', 'weights', 'stiffness', 'cable', 'max_slip', 'iterations'),
        entry=cloth_cable_eyelet.entry),
    'cloth_cable_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('bindings', 'weights', 'coordinate', 'length', 'conductivity', 'cloth_capacity',
                   'cable_capacity', 'active'),
        entry=cloth_cable_heat.entry),
    'cloth_coupling_shard': Stage('tool', reads={'sim': 'sim'}, entry=cloth_coupling_shard.run),
    'cloth_pbd_binding': Stage('step', option='links', value=('cloth', 'pbd')),
    'cloth_pbd_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('bindings', 'weights', 'fraction', 'resistance', 'valid', 'cloth_capacity', 'pbd_capacity',
                   'cloth_fixed', 'pbd_fixed'),
        entry=cloth_pbd_heat.entry),
    'cloth_rigid_coupling': Stage('step', option='variant', value='cloth_rigid_coupling'),
    'cloth_rigid_heat': Stage(
        'after', reads={'position': 'state.cloth_position', 'temperature': 'state.temperature_cloth',
                        'body_temperature': 'state.temperature_body', 'opt': 'model.opt', 'device': 'device'},
        writes={'temperature_cloth': 'state.temperature_cloth', 'temperature_body': 'state.temperature_body'},
        constants=('capacity', 'body_capacity', 'bindings', 'weight', 'resistance'), entry=cloth_rigid_heat.entry),
    'cloth_wet_anchor': Stage('step', option='variant', value='cloth_wet_anchor'),
    'fem_cable_coupling': Stage(
        'before', reads={'sim': 'sim', 'tets': 'model.tets', 'device': 'device'},
        constants=('owner', 'weights', 'cable_node', 'rest_length', 'stiffness', 'damping'),
        entry=fem_cable_coupling.entry),
    'fem_cable_heat': Stage(
        'after', reads={'sim': 'sim', 'tets': 'model.tets', 'device': 'device'},
        constants=('owner', 'weights', 'edges', 'segment', 'fraction', 'resistance', 'fem_capacity', 'cable_capacity',
                   'connected', 'fem_fixed', 'cable_fixed'),
        entry=fem_cable_heat.entry),
    'fem_cloth_cable': Stage('step', option='links', value=('fem', 'cloth', 'cable')),
    'fem_cloth_coupling': Stage(
        'before', reads={'fem_position': 'state.fem_position', 'fem_velocity': 'state.fem_velocity',
                         'fem_inv_mass': 'state.fem_inv_mass', 'fem_fixed': 'state.fem_fixed',
                         'cloth_position': 'state.cloth_position', 'cloth_velocity': 'state.cloth_velocity',
                         'cloth_mass': 'state.cloth_mass', 'cloth_fixed': 'state.cloth_fixed', 'sim': 'sim',
                         'device': 'device'},
        constants=('fem_nodes', 'fem_weights', 'cloth_nodes', 'cloth_weights', 'normal_stiffness',
                   'tangent_stiffness', 'normal_damping', 'tangent_damping'),
        entry=fem_cloth_coupling.entry),
    'fem_cloth_heat': Stage(
        'after', reads={'fem_position': 'state.fem_position', 'fem_temperature': 'state.fem_temperature',
                        'cloth_position': 'state.cloth_position', 'cloth_temperature': 'state.temperature_cloth',
                        'opt': 'model.opt', 'device': 'device'},
        writes={'fem_temperature': 'state.fem_temperature', 'temperature_cloth': 'state.temperature_cloth'},
        constants=('fem_nodes', 'fem_weights', 'cloth_nodes', 'cloth_weights', 'fem_capacity', 'cloth_capacity',
                   'conductance'),
        entry=fem_cloth_heat.entry),
    'fem_coupling_shard': Stage('tool', reads={'sim': 'sim'}, entry=fem_coupling_shard.run),
    'fem_pbd_binding': Stage(
        'after', reads={'sim': 'sim', 'opt': 'model.opt', 'tets': 'model.tets', 'device': 'device'},
        constants=('owner', 'fem_weights', 'particles', 'pbd_weights', 'compliance', 'constraint_valid',
                   'iterations'),
        entry=fem_pbd_binding.entry),
    'fem_pbd_heat': Stage(
        'after', reads={'sim': 'sim', 'tets': 'model.tets', 'device': 'device'},
        constants=('fem_capacity', 'pbd_capacity', 'owner', 'fem_weights', 'particles', 'pbd_weights', 'resistance',
                   'connection_valid', 'fem_fixed', 'pbd_fixed', 'fem_heat_limit', 'pbd_heat_limit'),
        entry=fem_pbd_heat.entry),
    'fem_rigid_attachment': Stage('step', option='variant', value='fem_rigid_attachment'),
    'fem_rigid_heat': Stage(
        'after', reads={'current': 'state.position', 'temperature': 'state.temperature',
                        'body_temperature': 'state.temperature_body', 'sim': 'sim', 'device': 'device'},
        writes={'temperature': 'state.temperature', 'temperature_body': 'state.temperature_body'},
        constants=('nodal_capacity', 'body_capacity', 'face_id', 'weights', 'body_id', 'resistance'),
        entry=fem_rigid_heat.entry),
    'fluid_reaction_sources': Stage('query', reads={'sim': 'sim'}, entry=fluid_reaction_sources.run),
    'mpm_cable_body': Stage('step', option='links', value=('mpm', 'cable', 'rigid')),
    'mpm_cable_exchange': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('edges', 'sample_edge', 'coordinate', 'coefficient', 'sample_valid'),
        entry=mpm_cable_exchange.entry),
    'mpm_cable_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('specific_heat', 'cable_capacity', 'edges', 'sample_edge', 'coordinate', 'length_fraction',
                   'resistance', 'sample_valid'),
        entry=mpm_cable_heat.entry),
    'mpm_cloth_body': Stage('step', option='links', value=('mpm', 'cloth', 'rigid')),
    'mpm_cloth_exchange': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('face', 'sample_face', 'barycentric', 'friction', 'normal_limit'),
        entry=mpm_cloth_exchange.entry),
    'mpm_cloth_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('face', 'specific_heat', 'cloth_capacity', 'conductance', 'face_active', 'barycentric'),
        entry=mpm_cloth_heat.entry),
    'mpm_coupling_shard': Stage('tool', reads={'sim': 'sim'}, entry=mpm_coupling_shard.run),
    'mpm_fem_coupling': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('faces', 'face_index', 'barycentric', 'friction', 'distance'), entry=mpm_fem_coupling.entry),
    'mpm_fem_heat_exchange': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('specific_heat', 'faces', 'face_index', 'barycentric', 'fem_capacity', 'conductance', 'spacing',
                   'fixed'),
        entry=mpm_fem_heat_exchange.entry),
    'mpm_fem_surface_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('knot_temperature', 'specific_heat', 'reference_temperature', 'reference_enthalpy', 'capacity',
                   'faces', 'samples', 'barycentric', 'area_fraction', 'conductance', 'sample_active',
                   'node_fixed', 'particle_fixed'),
        entry=mpm_fem_surface_heat.entry),
    'mpm_pbd_attachment': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('target_id', 'bindings', 'weights', 'compliance', 'constraint_valid', 'iterations',
                   'constraint_id'),
        entry=mpm_pbd_attachment.entry),
    'mpm_pbd_exchange': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('bindings', 'weights', 'compliance', 'point_valid'), entry=mpm_pbd_exchange.entry),
    'mpm_pbd_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('specific_heat', 'pbd_capacity', 'bindings', 'weights', 'resistance', 'point_valid'),
        entry=mpm_pbd_heat.entry),
    'mpm_rigid_coupling': Stage('step', option='variant', value='mpm_rigid_coupling'),
    'mpm_rigid_heat': Stage(
        'after', reads={'position': 'state.particle_position', 'mass': 'state.particle_mass',
                        'valid': 'state.particle_valid', 'temperature': 'state.temperature_mpm',
                        'origin': 'state.grid_origin', 'spacing': 'state.grid_spacing', 'xpos': 'data.xpos',
                        'xquat': 'data.xquat', 'body_temperature': 'state.temperature_body', 'sim': 'sim',
                        'device': 'device'},
        writes={'temperature_mpm': 'state.temperature_mpm', 'temperature_body': 'state.temperature_body'},
        constants=('specific_heat', 'body_capacity', 'body_id', 'local_point', 'conductance'),
        entry=mpm_rigid_heat.entry),
    'mpm_rigid_restore': Stage('tool', reads={'sim': 'sim'}, entry=mpm_rigid_restore.run),
    'mpm_sph_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('sph_capacity', 'mpm_conductivity', 'sph_conductivity', 'knot_temperature', 'specific_heat',
                   'reference_temperature', 'reference_enthalpy', 'smoothing_length', 'substeps', 'sph_material',
                   'mpm_fixed', 'sph_fixed'),
        entry=mpm_sph_heat.entry),
    'pbd_cable_anchor': Stage('step', option='variant', value='pbd_cable_anchor'),
    'pbd_cloth_anchor': Stage('step', option='variant', value='pbd_cloth_anchor'),
    'pbd_coupling_shard': Stage('tool', reads={'sim': 'sim'}, entry=pbd_coupling_shard.run),
    'pbd_fem_interface': Stage(
        'after', reads={'sim': 'sim', 'opt': 'model.opt', 'start': 'state.fem_start_position',
                        'multiplier': 'state.interface_multiplier',
                        'history_valid': 'state.interface_history_valid', 'device': 'device'},
        writes={'multiplier': 'state.interface_multiplier', 'history_valid': 'state.interface_history_valid'},
        constants=('pbd_nodes', 'pbd_weights', 'fem_nodes', 'fem_weights', 'compliance', 'interface_valid',
                   'iterations', 'warm_start'),
        entry=pbd_fem_interface.entry),
    'pbd_rigid_heat': Stage(
        'after', reads={'temperature': 'state.temperature_pbd', 'valid': 'state.valid', 'fixed': 'state.fixed',
                        'body_temperature': 'state.temperature_body', 'link_nodes': 'state.joint_pbd_link_nodes',
                        'link_bodies': 'state.joint_pbd_link_bodies', 'weights': 'state.joint_pbd_weights',
                        'constraint_valid': 'state.joint_pbd_constraint_valid',
                        'body_valid': 'state.joint_pbd_body_valid', 'sim': 'sim', 'device': 'device'},
        writes={'temperature_pbd': 'state.temperature_pbd', 'temperature_body': 'state.temperature_body'},
        constants=('capacity', 'body_capacity', 'body_fixed', 'resistance'), entry=pbd_rigid_heat.entry),
    'pbd_rigid_restore': Stage('tool', reads={'sim': 'sim'}, entry=pbd_rigid_restore.run),
    'rigid_cloth_cable_heat': Stage(
        'after', reads={'sim': 'sim', 'body': 'state.junction_body_temperature',
                        'junction': 'state.junction_temperature', 'device': 'device'},
        writes={'body': 'state.junction_body_temperature', 'junction': 'state.junction_temperature'},
        constants=('bindings', 'weights', 'coordinate', 'conductance', 'rigid_capacity', 'cloth_capacity',
                   'cable_capacity', 'junction_capacity', 'body_temperature', 'junction_temperature', 'active',
                   'rigid_fixed', 'cloth_fixed', 'cable_fixed'),
        entry=rigid_cloth_cable_heat.entry),
    'rigid_cloth_cable_joint': Stage(
        'before', reads={'sim': 'sim', 'xfrc_applied': 'data.xfrc_applied',
                         'previous': f'state.{rigid_cloth_cable_joint.LOAD}', 'device': 'device'},
        writes={'xfrc_applied': 'data.xfrc_applied', 'load': f'state.{rigid_cloth_cable_joint.LOAD}'},
        constants=('bindings', 'local_anchor', 'weights', 'coordinate', 'body_inv_mass', 'inv_inertia', 'compliance',
                   'iterations'),
        entry=rigid_cloth_cable_joint.entry),
    'rigid_fem_cable_joint': Stage(
        'before', reads={'sim': 'sim', 'tets': 'model.tets', 'xfrc_applied': 'data.xfrc_applied',
                         'previous': f'state.{rigid_fem_cable_joint.LOAD}', 'device': 'device'},
        writes={'xfrc_applied': 'data.xfrc_applied', 'load': f'state.{rigid_fem_cable_joint.LOAD}'},
        constants=('body_id', 'local_anchor', 'owner', 'weights', 'cable_node', 'body_inv_mass', 'inv_inertia',
                   'compliance', 'beta', 'active'),
        entry=rigid_fem_cable_joint.entry),
    'scene_fem_rigid_links': Stage('tool', reads={'sim': 'sim'}, entry=scene_fem_rigid_links.run),
    'sph_cable_body': Stage('step', option='links', value=('sph', 'cable', 'rigid')),
    'sph_cable_exchange': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('edges', 'smoothing_length', 'axial_drag', 'transverse_drag', 'fraction', 'edge_valid'),
        entry=sph_cable_exchange.entry),
    'sph_cable_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('edges', 'heat_capacity', 'node_heat_capacity', 'smoothing_length', 'conductance', 'fraction',
                   'arc_weight', 'edge_valid'),
        entry=sph_cable_heat.entry),
    'sph_cable_load': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('edges', 'cuts', 'radius', 'smoothing_length', 'reference_density', 'pressure_coefficient',
                   'viscosity', 'edge_valid', 'sample_valid'),
        entry=sph_cable_load.entry),
    'sph_cloth_body': Stage('step', option='links', value=('sph', 'cloth', 'rigid')),
    'sph_cloth_cable_step': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('triangles', 'sample_face', 'barycentric', 'surface_density', 'smoothing_length',
                   'reference_density', 'pressure_coefficient', 'viscosity', 'bindings', 'weights', 'coordinate',
                   'stiffness', 'damping', 'active'),
        entry=sph_cloth_cable_step.entry),
    'sph_cloth_coupling': Stage('step', option='links', value=('sph', 'cloth')),
    'sph_cloth_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('heat_capacity', 'node_heat_capacity', 'triangles', 'sample_face', 'barycentric', 'resistance',
                   'smoothing_length', 'iterations', 'fixed', 'particle_fixed'),
        entry=sph_cloth_heat.entry),
    'sph_cloth_pressure': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('triangles', 'sample_face', 'barycentric', 'surface_density', 'smoothing_length',
                   'reference_density', 'pressure_coefficient', 'viscosity'),
        entry=sph_cloth_pressure.entry),
    'sph_coupling_shard': Stage('tool', reads={'sim': 'sim'}, entry=sph_coupling_shard.run),
    'sph_fem_body': Stage('step', option='links', value=('sph', 'fem', 'rigid')),
    'sph_fem_coupling': Stage('step', option='links', value=('sph', 'fem')),
    'sph_fem_heat_exchange': Stage(
        'after', reads={'sim': 'sim', 'opt': 'model.opt', 'reference': 'model.reference', 'tets': 'model.tets',
                        'device': 'device'},
        constants=('heat_capacity', 'node_capacity', 'faces', 'weights', 'smoothing_length', 'conductance', 'fixed',
                   'node_fixed', 'max_heat_rate'),
        entry=sph_fem_heat_exchange.entry),
    'sph_fem_permeation': Stage(
        'after', reads={'sim': 'sim', 'stored': f'state.{sph_fem_permeation.FIELD}', 'device': 'device'},
        writes={'inventory': f'state.{sph_fem_permeation.FIELD}'},
        constants=('faces', 'inventory', 'permeability', 'smoothing_length', 'solid_pressure', 'face_valid'),
        entry=sph_fem_permeation.entry),
    'sph_fem_wall': Stage('step', option='variant', value='sph_fem_wall'),
    'sph_mpm_body': Stage('step', option='links', value=('sph', 'mpm', 'rigid')),
    'sph_mpm_drag': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'}, constants=('drag', 'region'),
        entry=sph_mpm_drag.entry),
    'sph_mpm_heat_exchange': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'}, constants=('specific_heat', 'heat_capacity', 'conductance'),
        entry=sph_mpm_heat_exchange.entry),
    'sph_pbd_exchange': Stage('step', option='links', value=('sph', 'pbd')),
    'sph_pbd_heat': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('heat_capacity', 'node_heat_capacity', 'smoothing_length', 'conductance', 'fixed', 'node_fixed'),
        entry=sph_pbd_heat.entry),
    'sph_porous_cloth': Stage(
        'after', reads={'sim': 'sim', 'device': 'device'},
        constants=('triangles', 'smoothing_length', 'porosity', 'impedance', 'active'), entry=sph_porous_cloth.entry),
    'sph_rigid_heat': Stage(
        'after', reads={'pos': 'state.pos', 'temperature': 'state.temperature', 'valid': 'state.valid',
                        'boundary_local': 'state.sph_local', 'boundary_valid': 'state.boundary_valid',
                        'wall_id': 'state.wall_id', 'owner': 'state.sph_owner', 'pair': 'state.boundary_pair',
                        'pair_valid': 'state.boundary_pair_valid', 'xpos': 'data.xipos', 'xquat': 'data.xquat',
                        'body_temperature': 'state.temperature_body', 'sim': 'sim', 'device': 'device'},
        writes={'temperature_body': 'state.temperature_body'},
        constants=('volume', 'conductivity', 'heat_capacity', 'boundary_volume', 'body_conductivity',
                   'body_heat_capacity', 'smoothing_length'),
        entry=sph_rigid_heat.entry),
    'sph_wall_binding': Stage('tool', reads={'sim': 'sim'}, entry=sph_wall_binding.run),
    'wet_cloth_cable': Stage(
        'before', reads={'sim': 'sim', 'device': 'device'},
        constants=('reference', 'faces', 'bindings', 'moisture', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear',
                   'cloth_interval', 'cable_interval', 'stiffness', 'damping', 'enabled', 'active'),
        entry=wet_cloth_cable.entry),
}


# Link state fields that name the environment of a row (see Solver.IDENTITY).
_IDENTITY_FIELDS = ('cloth_env_id', 'fem_env_id')
# the names a cloth-rigid write takes: the arguments of cloth_rigid_step.update and the link's moisture state
_CLOTH_RIGID_WRITE = ('attachments', 'snapshot', 'face_active', 'moisture')


class _Declared(NamedTuple):
    extensions: tuple
    initial: dict
    cable: object = None
    finish: object = None
    prepare: object = None


# term -> (the link it runs on, the temperatures it needs)
_TERMS = {
    'cable_rigid_heat': (('cable', 'rigid'), ('body',)),
    'cloth_rigid_heat': (('cloth', 'rigid'), ('cloth', 'body')),
    'fem_rigid_heat': (('fem', 'rigid'), ('body',)),
    'mpm_rigid_heat': (('mpm', 'rigid'), ('mpm', 'body')),
    'pbd_rigid_heat': (('pbd', 'rigid'), ('pbd', 'body')),
    'sph_rigid_heat': (('sph', 'rigid'), ('body',)),
    'fem_cloth_heat': (('fem', 'cloth'), ('cloth',)),
    'fem_cloth_coupling': (('fem', 'cloth'), ()),
    'fem_pbd_binding': (('pbd', 'fem'), ()),
    'sph_fem_heat_exchange': (('sph', 'fem'), ()),
    'cable_fem_attachment': (('fem', 'cable'), ()),
    'cable_pbd_heat': (('pbd', 'cable'), ()),
    'cloth_cable_coupling': (('cloth', 'cable'), ()),
    'cloth_cable_eyelet': (('cloth', 'cable'), ()),
    'cloth_cable_heat': (('cloth', 'cable'), ()),
    'cloth_pbd_heat': (('pbd', 'cloth'), ()),
    'fem_cable_coupling': (('fem', 'cable'), ()),
    'fem_cable_heat': (('fem', 'cable'), ()),
    'fem_pbd_heat': (('pbd', 'fem'), ()),
    'mpm_cable_exchange': (('mpm', 'cable'), ()),
    'mpm_cable_heat': (('mpm', 'cable'), ()),
    'mpm_cloth_exchange': (('mpm', 'cloth'), ()),
    'mpm_cloth_heat': (('mpm', 'cloth'), ()),
    'mpm_fem_coupling': (('mpm', 'fem'), ()),
    'mpm_fem_heat_exchange': (('mpm', 'fem'), ()),
    'mpm_fem_surface_heat': (('mpm', 'fem'), ()),
    'mpm_pbd_attachment': (('mpm', 'pbd'), ()),
    'mpm_pbd_exchange': (('mpm', 'pbd'), ()),
    'mpm_pbd_heat': (('mpm', 'pbd'), ()),
    'mpm_sph_heat': (('mpm', 'sph'), ()),
    'pbd_fem_interface': (('pbd', 'fem'), ()),
    'rigid_cloth_cable_heat': (('cloth', 'cable'), ()),
    'rigid_cloth_cable_joint': (('cloth', 'cable'), ()),
    'rigid_fem_cable_joint': (('fem', 'cable'), ()),
    'sph_cable_exchange': (('sph', 'cable'), ()),
    'sph_cable_heat': (('sph', 'cable'), ()),
    'sph_cable_load': (('sph', 'cable'), ()),
    'sph_cloth_cable_step': ((('sph', 'cloth'), ('cloth', 'cable')), ()),
    'sph_cloth_heat': (('sph', 'cloth'), ()),
    'sph_cloth_pressure': (('sph', 'cloth'), ()),
    'sph_fem_permeation': (('sph', 'fem'), ()),
    'sph_mpm_drag': (('mpm', 'sph'), ()),
    'sph_mpm_heat_exchange': (('mpm', 'sph'), ()),
    'sph_pbd_heat': (('sph', 'pbd'), ()),
    'sph_porous_cloth': (('sph', 'cloth'), ()),
    'wet_cloth_cable': (('cloth', 'cable'), ()),
}
# joined-link terms that write fields of the MPM frame through sim.solver('mpm').write; the fiber advance takes
# only complete frames there, so these terms need the elastic advance
_MPM_FRAME_WRITERS = ('mpm_cable_exchange', 'mpm_cloth_exchange', 'mpm_fem_coupling', 'mpm_pbd_attachment',
                      'mpm_pbd_exchange', 'sph_mpm_drag')
# links whose step state already holds the temperature of one domain, and the field that holds it
_KEPT = {('fem', 'rigid'): ('fem', 'temperature'), ('sph', 'rigid'): ('sph', 'temperature'),
         ('cable', 'rigid'): ('cable', 'temperature'), ('fem', 'cloth'): ('fem', 'fem_temperature')}
# variant -> (the link it runs on, the constants it takes)
_VARIANTS = {
    'cloth_rigid_coupling': (('cloth', 'rigid'), ()),
    'cloth_wet_anchor': (('cloth', 'rigid'), cloth_wet_anchor.CONSTANTS),
    'fem_rigid_attachment': (('fem', 'rigid'), ()),
    'mpm_rigid_coupling': (('mpm', 'rigid'), ()),
    'pbd_cable_anchor': (('cable', 'pbd'), ()),
    'pbd_cloth_anchor': (('cloth', 'pbd'), ()),
    'sph_fem_wall': (('sph', 'fem'), ()),
}
# Step options that select glue by name: a glue with constants is selected with ns.ops.Use(name, **constants).
# Only the variant with constants is listed; the others are selected by name.
_VARIANT_GLUE = MappingProxyType({'cloth_wet_anchor': cloth_wet_anchor})
_OPTION_GLUE = MappingProxyType({'variant': _VARIANT_GLUE})
# Operator -> the Options fields its row needs besides its own selection: each heat term on a link with a
# coupling step needs ``temperature`` (the keys of ``_TERMS``), the cloth_wet_anchor variant ``moisture``.
TERM_STATE = {
    'cable_rigid_heat': ('temperature',),
    'cloth_rigid_heat': ('temperature',),
    'fem_rigid_heat': ('temperature',),
    'mpm_rigid_heat': ('temperature',),
    'pbd_rigid_heat': ('temperature',),
    'sph_rigid_heat': ('temperature',),
    'fem_cloth_heat': ('temperature',),
    'cloth_wet_anchor': ('moisture',),
}


def _name(pair):
    return '-'.join(pair)


def _links(name):
    """The links term ``name`` runs on: one pair, or each pair of a term that spans three topics."""
    link = _TERMS[name][0]
    return link if isinstance(link[0], tuple) else (link,)


def _terms(pairs, terms, temperature):
    """Check the terms against the links and the temperatures they need; return the coupling terms named."""
    selected = []
    for item in terms:
        name = item.name if isinstance(item, ops.Use) else item
        if name not in _TERMS:
            continue
        needed = _TERMS[name][1]
        if not set(_links(name)) <= set(pairs):
            raise OptionsError(f'coupling Options.terms: {name!r} runs on the {" and ".join(map(_name, _links(name)))} '
                               f'link{"s" if len(_links(name)) > 1 else ""}, not on {", ".join(map(_name, pairs))}')
        missing = [key for key in needed if key not in temperature]
        if missing:
            keys = ', '.join(f'temperature[{key!r}]' for key in missing)
            raise OptionsError(f'coupling Options.temperature: {name!r} needs {keys}')
        selected.append(name)
    return selected


def _columns(sim, pair, key, arrays):
    """The column count of ``temperature[key]`` on the link ``pair`` with ``arrays``, or None when unknown."""
    if key == 'body':
        return sim._model.nbody
    if key == 'mpm' and pair == ('mpm', 'rigid'):
        from neuron_sim.mpm.core import mpm_step_state

        return mpm_step_state.build(sim._model, sim._data.nenv, sim._data.dtype).dimensions.nparticle
    if key == 'cloth' and pair in (('cloth', 'rigid'), ('fem', 'cloth')):
        mesh = arrays.get('mesh' if pair == ('cloth', 'rigid') else 'panel')
        return getattr(mesh, 'nnode', None)
    if key == 'pbd' and pair == ('pbd', 'rigid'):
        node_id = getattr(arrays.get('plan'), 'node_id', None)
        return None if node_id is None else len(node_id)
    # the links of three topics take each node set as a mapping of (nenv, n, 3) positions
    nodes = arrays.get(key)
    position = nodes.get('position') if isinstance(nodes, Mapping) else None
    shape = np.shape(position) if position is not None else ()
    return shape[1] if len(shape) == 3 and shape[0] == sim._data.nenv else None


def _temperature(sim, pair, temperature, arrays=MappingProxyType({})):
    """Initial arrays of the thermal state the link carries for its terms, by field name."""
    kept, field_name = _KEPT.get(pair, (None, None))
    allowed = {domain for domain in pair if domain not in ('rigid', kept)} | ({'body'} if 'rigid' in pair else set())
    nenv, dtype = sim._data.nenv, sim._data.dtype
    initial = {}
    for key, value in temperature.items():
        if key == kept:
            raise OptionsError(f'coupling Options.temperature: the {_name(pair)} link already holds the '
                               f'{_DOMAINS[key]} temperature '
                               f'in its field {field_name!r}; give it with the link arrays, not as '
                               f'temperature[{key!r}]')
        if key not in allowed:
            raise OptionsError(f'coupling Options.temperature: temperature[{key!r}] is not part of the {_name(pair)} '
                               'link; '
                               f'it takes {sorted(allowed)}')
        if not isinstance(value, np.ndarray) or value.dtype != dtype or value.ndim != 2 or len(value) != nenv:
            raise OptionsError(f'coupling Options.temperature: temperature[{key!r}] must be a ({nenv}, n) array of '
                               f'dtype {dtype}')
        columns = _columns(sim, pair, key, arrays)
        if columns is not None and value.shape[1] != columns:
            what = 'model body' if key == 'body' else ('node' if key in ('cloth', 'cable') else 'particle')
            raise OptionsError(f'coupling Options.temperature: temperature[{key!r}] must have {columns} columns (one '
                               'per '
                               f'{what}), got {value.shape[1]}')
        initial['temperature_' + key] = value.copy()
    return initial


def _variant(pair, variant, moisture, slider):
    """Check the variant, moisture and slider against the link; return the builder's keyword arguments."""
    selected = {}
    if slider is not None:
        if pair != ('cable', 'rigid'):
            raise OptionsError(f'coupling Options.slider: slider runs on the cable-rigid link, not on {_name(pair)}')
        selected['slider'] = slider
    if variant is None:
        if moisture is not None:
            raise OptionsError("coupling Options.moisture: moisture is the state of variant 'cloth_wet_anchor'")
        return selected
    name, constants = (variant.name, variant.options()) if isinstance(variant, ops.Use) else (variant, {})
    if name not in _VARIANTS:
        raise OptionsError(f'coupling Options.variant: no variant {name!r}; variants: {", ".join(_VARIANTS)}')
    link, needed = _VARIANTS[name]
    if link != pair:
        raise OptionsError(f'coupling Options.variant: variant {name!r} runs on the {_name(link)} link, not on '
                           f'{_name(pair)}')
    missing, unknown = sorted(set(needed) - set(constants)), sorted(set(constants) - set(needed))
    if missing or unknown:
        raise OptionsError(f'coupling Options.variant: variant {name!r} constants: missing {missing}, unknown '
                           f'{unknown}')
    if (moisture is None) != (name != 'cloth_wet_anchor'):
        raise OptionsError("coupling Options.moisture: moisture goes with variant 'cloth_wet_anchor', and that "
                           "variant needs it")
    if pair == ('cloth', 'rigid'):
        selected['variant'] = name, MappingProxyType(constants)
        if moisture is not None:
            selected['moisture'] = moisture
    else:
        selected['variant'] = name
    return selected


def _with_state(declared, initial):
    """Carry further real fields in the state of the link's step extension."""
    item, *rest = declared.extensions
    stage = item.state[0].stage if item.state else item.phase
    specs = tuple(FieldSpec(name, value.shape[1:], 'real', stage, name) for name, value in initial.items())
    return declared._replace(extensions=(replace(item, state=item.state + specs), *rest),
                             initial={**declared.initial, **initial})


def _mpm_rigid(sim, values, axes, *, local_anchor, variant=None):
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_step
    from neuron_sim.mpm.core import mpm_step_state

    model = sim._model
    item = mpm_rigid_step.extension(model)
    if variant is not None:
        item = replace(item, static_config=((mpm_rigid_step._VARIANT, variant),))
    plan = mpm_step_state.build(model, sim._data.nenv, sim._data.dtype)
    if not isinstance(values, Mapping) or not isinstance(axes, Mapping):
        raise OptionsError('coupling Options.links: the mpm-rigid link takes values and axes as mappings by field name')
    absent = sorted(set(plan.shapes) - values.keys())
    if absent:
        raise OptionsError(f'coupling Options.links: the mpm-rigid link values miss the MPM frame fields {absent}')
    plan.validate({name: values[name] for name in plan.shapes}, axes)
    missing = set(mpm_rigid_step._BASE) - values.keys()
    if missing:
        raise ValueError(f'missing exchange inputs: {sorted(missing)}')
    if not np.all(values['dt'] == sim._data.dtype.type(model.opt.timestep)):
        raise ValueError('MPM dt must match the rigid timestep')
    if sim._device == 'trn':
        from neuron_sim.coupling.mpm_rigid.mpm_rigid_resident import validate_frame

        validate_frame(SimpleNamespace(**values))
        if np.any(values['contact_version'] == np.iinfo(np.int32).max):
            raise ValueError('contact version exhausted')
    return _Declared((item,), dict(local_anchor=local_anchor, **values))


def _sph_rigid(sim, config, initial, *, boundary_local, wall_body_id, boundary_id=None):
    from neuron_sim.coupling.sph_rigid import sph_rigid_step

    solve, values = sph_rigid_step.prepare(sim, config, initial, boundary_local=boundary_local,
                                           wall_body_id=wall_body_id, boundary_id=boundary_id)
    # once every topic is declared: a centre-of-mass pass (any ns.randomize.Options) may come from another topic
    return _Declared((solve,), values, finish=sph_rigid_step._refuse_com_pass)


def _pbd_rigid(sim, plan, *, bodies, rigid_id, iterations, body_inv_mass, inv_inertia, body_valid,
               links, enabled=None, old_outputs=None, **nodes):
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_ports, pbd_rigid_step
    from neuron_sim.pbd.core import pbd_step_state, step_pbd
    from neuron_sim.types import IntegratorType, JointType

    model, count = sim._model, sim._data.nenv
    if sim._data.dtype != np.float32 or not count:
        raise ValueError('expected a nonempty float32 batch')
    if model.opt.integrator != IntegratorType.EULER or model.na:
        raise ValueError('expected Euler without activation state')
    if enabled is not None and (enabled.dtype != np.bool_ or enabled.shape != (count,)):
        raise ValueError('expected a boolean enabled mask per environment')
    bodies = tuple(map(int, pbd_rigid_step._ids(bodies)))
    rigid_id = pbd_rigid_step._ids(rigid_id)
    if not bodies or len(set(bodies)) != len(bodies) or len(bodies) != len(rigid_id):
        raise ValueError('expected distinct body slots with persistent IDs')
    for slot, body in enumerate(bodies):
        if body >= model.nbody or model.body_parentid[body] or np.any(model.body_ipos[body]):
            raise ValueError('expected COM-centered world children')
        joint = model.body_jntadr[body]
        if joint < 0:
            if model.body_mocapid[body] >= 0 or body_inv_mass[:, slot].any() or inv_inertia[:, slot].any():
                raise ValueError('stationary supports require zero mobility')
        elif model.jnt_type[joint] != JointType.FREE:
            raise ValueError('expected a free joint')
    state = pbd_step_state.bind(plan, sim._data.dtype.type(model.opt.timestep), **nodes)
    values = pbd_rigid_step._pack_links(count, links)
    values.update(body_inv_mass=body_inv_mass, inv_inertia=inv_inertia, body_valid=body_valid)
    if sim._device == 'trn':
        if bodies != (1,) or model.nq != 7:
            raise ValueError('expected one free body')
        pose = sim.read('qpos')['qpos'][:, None]
        center, quat = pose[..., :3], pose[..., 3:]
    else:
        center = sim._data.xpos[:, bodies]
        quat = sim._data.xquat[:, bodies]
    ports = pbd_rigid_ports.bind_joint(state, state.data['position'], rigid_id=rigid_id, iterations=iterations,
                                       xpos=center, xquat=quat, predicted_xpos=center, predicted_xquat=quat,
                                       **{name: value[0] if name in pbd_rigid_step._SHARED else value
                                          for name, value in values.items()})
    if sim._device == 'trn':
        item, initial = pbd_rigid_step.resident_extension(
            state, ports, np.ones(count, bool) if enabled is None else enabled, old_outputs=old_outputs)
        # the trainium program packs the model's body constants: refused next to a centre-of-mass pass
        return _Declared((item,), initial, finish=pbd_rigid_step._refuse_com_pass)
    if old_outputs is not None:
        raise ValueError('old_outputs requires the resident step')
    key = pbd_rigid_step._key
    spec = ports.spec
    initial = {'pbd_' + name: step_pbd._pack(name, value) for name, value in state.data.items()}
    initial['pbd_groups'] = step_pbd._groups(plan, plan.schedule, count)
    initial['pbd_enabled'] = np.ones(count, bool) if enabled is None else enabled
    for name, value in values.items():
        initial[key(name)] = value
    # the kept link history starts as the links themselves, in the node order the exchange writes it
    initial.update(pbd_rigid_step._history_start(values))
    kinds = {'f': 'real', 'i': 'int', 'b': 'bool', 'u': 'uint64'}
    fields = [FieldSpec(name, value.shape[1:], kinds[value.dtype.kind], 'pbd', name)
              for name, value in initial.items()]
    sizes = pbd_rigid_step._sizes(spec.particles, spec.bodies, spec.links, spec.width, iterations, model.nv)
    for name, shape in sizes.items():
        kind = 'real'
        if name in ('claimed_slot', 'source_body_id', 'projected_source_id'):
            kind = 'int'
        elif name in ('active', 'no_response', 'point_valid', 'source_valid', 'dof_valid', 'projected'):
            kind = 'bool'
        fields.append(FieldSpec(key(name), shape, kind, 'pbd', key(name), zero=-1 if kind == 'int' else 0))
    item = pbd_rigid_step._Coupled(pbd_rigid_step.BINDING, 'integrated', tuple(fields), topology=plan,
                                   bodies=bodies, rigid_id=tuple(rigid_id), iterations=int(iterations))
    role = 'reference' if sim._device == 'reference' else 'kernel'
    this = ops.own_module(pbd_rigid_step.__name__)
    if ops.provide(pbd_rigid_step.BINDING.segment, role, this) is not this:
        raise ImportError(f'conflicting adapter: {ops.label(pbd_rigid_step.BINDING.segment, role)}')
    # the step reads the body records of a centre-of-mass pass in compose (pbd_rigid_step.with_records, called
    # by _with_records); once every topic is declared a pass it does not read is refused
    return _Declared((item,), initial, finish=pbd_rigid_step._refuse_com_pass)


def _fem_rigid(sim, mesh, data, declaration, controls, *, edges=(0, 1), history=False,
               declared_body_id=None, body_id=None, link_id=None, variant=None, partitions=None):
    from neuron_sim.coupling.fem_rigid import fem_rigid_step

    if variant is not None and fem_rigid_step._link_partitions(sim, partitions, history) > 1:
        raise OptionsError(f'coupling Options.variant: variant={variant!r} runs a fused one-partition kernel; the '
                           'wide path '
                           '(partitions=128) of the fem-rigid link takes the default exchange')
    item, initial = fem_rigid_step.extension(sim, mesh, data, declaration, controls, edges=edges, history=history,
                                             declared_body_id=declared_body_id, body_id=body_id, link_id=link_id,
                                             partitions=partitions)
    if variant is not None:
        item = replace(item, static_config=item.static_config + ((fem_rigid_step._VARIANT, variant),))
    # The coupling phase and the coupled acceleration keep the FEM load in qfrc_coupling: the model needs no
    # actuators, and qfrc_actuator (and the actuator force sensors) carry the drives alone.
    return _Declared(_rigid.items(item), initial, finish=fem_rigid_step._refuse_com_pass)


def _fem_rigid_wide_extras(sim, arrays, terms, thermal, inside):
    """Refuse terms, ``temperature`` and variants of a fem-rigid link on the wide path (``partitions=128``).

    The wide path keeps the mesh over 128 partitions per environment; the link's terms (``fem_rigid_heat``), its
    carried temperature and its variants run kernels that hold the whole mesh in one partition.
    """
    from neuron_sim.coupling.fem_rigid import fem_rigid_step

    extras = [*terms, *(['temperature'] if thermal else [])]
    if 'variant' in inside:
        extras.append(f'variant={inside["variant"]!r}')
    if extras and fem_rigid_step._link_partitions(sim, arrays.get('partitions'), arrays.get('history', False)) > 1:
        raise OptionsError(f'coupling Options.links: {", ".join(extras)}: the wide path of the fem-rigid link '
                           '(partitions=128, a mesh beyond one SBUF partition) runs the elastic advance and the '
                           'default '
                           'exchange only; these run kernels that hold the whole mesh in one partition. Use device '
                           '"cpu", or a mesh whose step fits one partition')


def _cloth_rigid(sim, mesh, snapshot, attachments, *, face_active=True, variant=None, moisture=None, **parameters):
    from neuron_sim.cloth.core.cloth_step_entry import host as entry_host
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_ports, cloth_rigid_step

    if sim._device not in ('reference', 'sim', 'trn'):
        raise NotImplementedError('cloth coupling requires device cpu, simulator or trainium')
    if not mesh.nnode or not snapshot.nenv or snapshot.nenv != sim._data.nenv or any(
            data.dtype != np.float32 for data in (snapshot, sim._data)):
        raise ValueError('expected matching nonempty float32 batches')
    dt = np.float32(sim._model.opt.timestep)
    if np.float32(parameters.pop('dt', dt)) != dt:
        raise ValueError('cloth and rigid timesteps must match')
    if sim._device == 'trn':
        item, initial = cloth_rigid_step.resident_extension(mesh, snapshot, attachments, nbody=sim._model.nbody,
                                                            dt=dt, face_active=face_active, **parameters)
        return _Declared(cloth_rigid_step._items(item), initial)
    binding = cloth_rigid_step.BINDING
    material = entry_host.bind_material(mesh, dt=dt, **parameters)
    initial = cloth_rigid_step._pack(mesh, snapshot, sim._model.nbody, attachments, face_active)
    links = initial['exchange_active'].shape[1]
    fields = cloth_rigid_ports.extension(mesh, sim._model.nbody, links, segment=binding.segment).state
    force = FieldSpec('qfrc_coupling', ('nv',), 'real', cloth_rigid_step._PHASE, 'qfrc_coupling')
    static = ((cloth_rigid_step._KEY, material),)
    if variant is not None:
        static += ((cloth_rigid_step._VARIANT, variant),)
    if moisture is not None:
        if (not isinstance(moisture, np.ndarray) or moisture.dtype != np.float32
                or moisture.shape != (snapshot.nenv, mesh.nface)):
            raise OptionsError(f'coupling Options.moisture: moisture must be a ({snapshot.nenv}, {mesh.nface}) '
                               'float32 array')
        binding = replace(binding, reads=binding.reads + ('moisture',))
        state = FieldSpec('moisture', (mesh.nface,), 'real', cloth_rigid_step._PHASE, 'moisture')
        initial['moisture'] = moisture.copy()
        item = StepExtension(binding, cloth_rigid_step._PHASE, (*fields, force, state), exclusive='cloth',
                             static_config=static, implementation=Implementation(
                                 binding, cloth_rigid_step._step, cloth_rigid_step._build))
        return _Declared(cloth_rigid_step._items(item), initial)
    # The coupling phase and the coupled acceleration keep the cloth's load in qfrc_coupling: the model needs
    # no actuators, and qfrc_actuator (and the actuator force sensors) carry the drives alone.
    item = StepExtension(binding, cloth_rigid_step._PHASE, (*fields, force), exclusive='cloth',
                         static_config=static)
    role = 'reference' if sim._device == 'reference' else 'kernel'
    module = ModuleType(ops.label(binding.segment, role))
    module.BINDING = binding
    if role == 'reference':
        module.run = cloth_rigid_step._step
    else:
        module.build = cloth_rigid_step._build
    if ops.provide(binding.segment, role, module).BINDING != binding:
        raise ValueError(f'conflicting segment: {module.__name__}')
    return _Declared(cloth_rigid_step._items(item), initial)


def _slider(sim, slider, ncable):
    """The slider table of the cable-rigid link, checked, and the initial material coordinates."""
    model, nenv = sim._model, sim._data.nenv
    keys = set(slider)
    missing = sorted(set(cable_rigid_slider.KEYS) - keys)
    unknown = sorted(keys - set(cable_rigid_slider.KEYS) - set(cable_rigid_slider.OPTIONAL))
    if missing or unknown:
        raise OptionsError(f'coupling Options.slider: slider: missing {missing}, unknown {unknown}')
    arc = slider['arc_length']
    if not isinstance(arc, np.ndarray) or arc.dtype != np.float32 or arc.ndim != 2 or len(arc) != nenv:
        raise OptionsError(f'coupling Options.slider: slider arc_length must be a ({nenv}, slot) float32 array')
    if not np.isfinite(arc).all():
        raise OptionsError('coupling Options.slider: slider arc_length must be finite')
    shape = arc.shape

    def broadcast(key, value, target, dtype=None):
        try:
            with np.errstate(over='ignore'):
                return np.broadcast_to(np.asarray(value, dtype), target)
        except (TypeError, ValueError):
            raise OptionsError(f'coupling Options.slider: slider {key} must broadcast to {target}'
                               f'{"" if dtype is None else " as " + np.dtype(dtype).name}, got '
                               f'{np.shape(value)}') from None

    table = dict(slider)
    table['body_id'] = broadcast('body_id', slider['body_id'], shape)
    if table['body_id'].dtype.kind not in 'iu' or np.any((table['body_id'] < -1) | (table['body_id'] >= model.nbody)):
        raise OptionsError('coupling Options.slider: slider body_id must be model body slots or -1')
    table['anchor'] = broadcast('anchor', slider['anchor'], (*shape, 3), np.float32)
    table['body_inv_mass'] = broadcast('body_inv_mass', slider['body_inv_mass'], (nenv, model.nbody), np.float32)
    table['inv_inertia'] = broadcast('inv_inertia', slider['inv_inertia'], (nenv, model.nbody, 3, 3), np.float32)
    for key in ('anchor', 'body_inv_mass', 'inv_inertia'):
        bad = ~np.isfinite(table[key])
        if key == 'body_inv_mass':
            bad |= table[key] < 0
        if bad.any():
            raise OptionsError(f'coupling Options.slider: slider {key} must be finite'
                               f'{" and nonnegative" if key == "body_inv_mass" else ""} in float32, got '
                               f'{table[key][bad].flat[0]!r}')
    table['active'] = broadcast('active', slider.get('active', True), shape)
    if table['active'].dtype != np.bool_:
        raise OptionsError('coupling Options.slider: slider active must be boolean')
    cable = slider.get('cable', 0)
    if isinstance(cable, (bool, np.bool_)) or not isinstance(cable, (int, np.integer)) or not 0 <= cable < ncable:
        raise OptionsError(f'coupling Options.slider: slider cable must be an int cable slot below {ncable}, got '
                           f'{cable!r}')
    table.pop('arc_length')
    return MappingProxyType(table), arc.copy()


def _cable_rigid(sim, target, bindings, endpoints, *, rigid_ids=None, slider=None, **controls):
    from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as cable_rigid_step
    from neuron_sim.coupling.cable_rigid.cable_rigid_step import static as contract
    from neuron_sim.runtime.extension import step_physics_hooks

    # the link's controls are checked first, the same on every device (cable_rigid_step.Cable.check_controls)
    if sim._device == 'trn':
        cable = cable_rigid_step.Cable(sim, tuple(endpoints))
        cable.check_controls(target, controls, initial=True)
        cable.resident = cable_rigid_step.ResidentFrames(sim._model, target, bindings, cable.endpoints,
                                                         rigid_ids=rigid_ids, **controls)
        return _Declared(tuple(cable.resident.extensions), cable.resident.seed, cable)
    if sim._device not in ('sim', 'reference') or sim._data.dtype != np.float32:
        raise NotImplementedError('requires float32 on device cpu or simulator')
    model = sim._model
    endpoints = tuple(endpoints)
    rigid_ids = tuple(range(model.nbody) if rigid_ids is None else rigid_ids)
    if not endpoints or not bindings or len({item.connection_id for item in endpoints}) != len(endpoints):
        raise ValueError('expected materials and distinct connections')
    cable = cable_rigid_step.Cable(sim, endpoints)
    cable.check_controls(target, controls, initial=True)
    defaults = {'inv_mass': 1, 'max_length': np.finfo(np.float32).max, 'link_rest_length': 1}
    initial = cable._inputs(target, endpoints, defaults | controls)
    initial.update({'old_' + name: initial['grid_' + name] for name in contract.INPUT})
    options = (tuple(bindings.items()), endpoints, rigid_ids)
    item = StepExtension(contract.BINDING, 'coupling', tuple(contract.fields(model, len(endpoints))),
                         static_config=((contract.CONFIG, options),))
    if slider is not None:
        from neuron_sim.cable.core import cable_step_state as grid
        from neuron_sim.coupling.cable_rigid.cable_rigid_step import reference

        table, initial['slider_arc_length'] = _slider(sim, slider, grid.dimensions(model).ncable)
        # cinert gives the record masses and inertias of a centre-of-mass pass (host._record_slider)
        binding = replace(contract.BINDING, reads=contract.BINDING.reads + ('slider_arc_length', 'cinert'),
                          writes=contract.BINDING.writes + ('slider_arc_length',))
        state = FieldSpec('slider_arc_length', table['body_id'].shape[1:], 'real', 'coupling', 'slider_arc_length')
        item = StepExtension(binding, 'coupling', item.state + (state,),
                             static_config=item.static_config + ((cable_rigid_step._SLIDER, table),),
                             implementation=Implementation(binding, reference.run, _cable_kernel))
    return _Declared((item, step_physics_hooks.coupled_acceleration()), initial, cable)


def _cable_kernel(model, G=1):
    """The cable-rigid step program, from the step's kernel role."""
    return ops.locate('cable_rigid_step', 'kernel').build(model, G)


def _fem_cloth(sim, mesh, data, panel, snapshot, *, history=False, order=('fem', 'cloth'), **parameters):
    from neuron_sim.coupling.deformable import step_fem_cloth

    stat, items, initial, ports = step_fem_cloth.declare(sim, mesh, data, panel, snapshot, history=history,
                                                         order=order, **parameters)

    def prepare(model):
        return replace(model, stat={**model.stat, **stat})

    def finish(sim):
        step_fem_cloth._register(sim._device, ports)

    return _Declared(items, initial, finish=finish, prepare=prepare)


def _cloth_pbd(sim, variant=None, **arrays):
    step = pbd_cloth_anchor if variant == 'pbd_cloth_anchor' else cloth_pbd_binding
    item, initial = step.declare(sim, **arrays)
    return _Declared((item,), initial)


def _cable_pbd(sim, variant=None, **arrays):
    step = pbd_cable_anchor if variant == 'pbd_cable_anchor' else cable_pbd_binding
    item, initial = step.declare(sim, **arrays)
    return _Declared((item,), initial)


def _fem_cloth_cable(sim, **arrays):
    item, initial = fem_cloth_cable.declare(sim, **arrays)
    return _Declared((item,), initial)


def _mpm_cable_rigid(sim, **arrays):
    item, initial = mpm_cable_body.declare(sim, **arrays)
    return _Declared(_rigid.items(item), initial)


def _mpm_cloth_rigid(sim, **arrays):
    item, initial = mpm_cloth_body.declare(sim, **arrays)
    return _Declared(_rigid.items(item), initial)


def _sph_cable_rigid(sim, **arrays):
    item, initial = sph_cable_body.declare(sim, **arrays)
    return _Declared(_rigid.items(item), initial)


def _sph_cloth_rigid(sim, **arrays):
    item, initial = sph_cloth_body.declare(sim, **arrays)
    return _Declared(_rigid.items(item), initial)


def _sph_cloth(sim, **arrays):
    item, initial = sph_cloth_coupling.declare(sim, **arrays)
    return _Declared((item,), initial)


def _sph_fem(sim, variant=None, **arrays):
    step = sph_fem_wall if variant == 'sph_fem_wall' else sph_fem_coupling
    item, initial = step.declare(sim, **arrays)
    return _Declared((item,), initial)


def _sph_pbd(sim, **arrays):
    item, initial = sph_pbd_exchange.declare(sim, **arrays)
    return _Declared((item,), initial)


def _sph_fem_rigid(sim, **arrays):
    item, initial = sph_fem_body.declare(sim, **arrays)
    return _Declared(_rigid.items(item), initial)


def _sph_mpm_rigid(sim, **arrays):
    item, initial = sph_mpm_body.declare(sim, **arrays)
    return _Declared(_rigid.items(item), initial)


def _eyelet(sim, constants):
    """The link state of cloth_cable_eyelet: its material coordinates, seeded by the constant ``coordinate``."""
    if 'coordinate' not in constants or 'faces' not in constants:
        raise OptionsError("coupling Options.terms: 'cloth_cable_eyelet' needs the constants coordinate and faces")
    nenv, dtype = sim._data.nenv, sim._data.dtype
    ring = len(attach.constant('coupling', 'cloth_cable_eyelet', 'faces', constants['faces'], integer=True, ndim=2,
                               width=3))
    # the operator takes coordinates >= 0 (on the cable) in threading order
    value = attach.constant('coupling', 'cloth_cable_eyelet', 'coordinate', constants['coordinate'],
                            attach.FINITE_NONNEGATIVE, shape=(nenv, ring), env=True)
    unordered = np.argwhere(np.diff(value, axis=1) < 0)
    if len(unordered):
        row, eyelet = (int(i) for i in unordered[0])
        raise OptionsError(f'coupling Options.terms: cloth_cable_eyelet coordinate: expected coordinates that do not '
                           f'decrease along the ring; row {row} goes from {float(value[row, eyelet])!r} to '
                           f'{float(value[row, eyelet + 1])!r} at eyelet {eyelet + 1}')
    return (FieldSpec('eyelet_coordinate', (ring,), 'real', 'coupling', 'eyelet_coordinate'),), \
        {'eyelet_coordinate': np.array(value, dtype)}


# terms of joined links that carry state of the link: name -> builder (sim, constants) -> (specs, initial)
_JOINED_STATE = {'cloth_cable_eyelet': _eyelet, 'pbd_fem_interface': pbd_fem_interface.history,
                 'rigid_cloth_cable_heat': rigid_cloth_cable_heat.state,
                 'rigid_cloth_cable_joint': rigid_cloth_cable_joint.state,
                 'rigid_fem_cable_joint': rigid_fem_cable_joint.state,
                 'sph_fem_permeation': sph_fem_permeation.state}
# terms of joined links that need a stage inside the step: name -> builder () -> StepExtension
_JOINED_STAGES = {'pbd_fem_interface': pbd_fem_interface.start_stage}
# terms of joined links that need state of the attached topics: name -> checks (sim, name) -> None, run once
# every topic is declared (the ``finish`` of ``Sim.attach``), so the term is refused at attach, not at a step
_JOINED_CHECKS = {
    'fem_pbd_heat': (_joined.check_fem_temperature, _joined.check_pbd_temperature),
    'fem_cable_heat': (_joined.check_fem_temperature, _joined.check_cable_temperature),
    'mpm_fem_heat_exchange': (_joined.check_fem_temperature, _joined.check_mpm_temperature),
    'mpm_fem_surface_heat': (_joined.check_fem_temperature, _joined.check_mpm_temperature),
    'sph_fem_heat_exchange': (_joined.check_fem_temperature,),
    'cable_pbd_heat': (_joined.check_pbd_temperature, _joined.check_cable_temperature),
    'cloth_pbd_heat': (_joined.check_pbd_temperature, _joined.check_cloth_temperature),
    'mpm_pbd_heat': (_joined.check_pbd_temperature, _joined.check_mpm_temperature),
    'sph_pbd_heat': (_joined.check_pbd_temperature,),
    # cable node temperatures, cloth temperatures and added forces, MPM particle temperatures
    'cloth_cable_heat': (_joined.check_cloth_temperature, _joined.check_cable_temperature),
    'rigid_cloth_cable_heat': (_joined.check_cloth_temperature, _joined.check_cable_temperature),
    'sph_cable_heat': (_joined.check_cable_temperature,),
    'mpm_cable_heat': (_joined.check_mpm_temperature, _joined.check_cable_temperature),
    'mpm_cloth_heat': (_joined.check_mpm_temperature, _joined.check_cloth_temperature),
    'sph_cloth_heat': (_joined.check_cloth_temperature,),
    'mpm_sph_heat': (_joined.check_mpm_temperature,),
    'sph_mpm_heat_exchange': (_joined.check_mpm_temperature,),
    'cloth_cable_coupling': (_joined.check_cloth_force,),
    'cloth_cable_eyelet': (_joined.check_cloth_force,),
    'wet_cloth_cable': (_joined.check_cloth_force,),
    'rigid_cloth_cable_joint': (_joined.check_cloth_force,),
    'sph_cloth_cable_step': (_joined.check_cloth_force,),
    'sph_cloth_pressure': (_joined.check_cloth_force,),
    'sph_porous_cloth': (_joined.check_cloth_force,),
    'mpm_cloth_exchange': (_joined.check_cloth_force,),
}


def _joined_state(sim, terms, names):
    """The items the joined-link terms ``names`` add to the step (their carried state as one ``CarriedState``,
    and their stages inside the step) and the initial arrays of the carried state."""
    given = {item.name if isinstance(item, ops.Use) else item: item.options() if isinstance(item, ops.Use) else {}
             for item in terms}
    specs, initial = (), {}
    for name in names:
        if name in _JOINED_STATE:
            more, values = _JOINED_STATE[name](sim, given.get(name, {}))
            specs, initial = specs + more, {**initial, **values}
    stages = tuple(_JOINED_STAGES[name]() for name in names if name in _JOINED_STAGES)
    if not specs:
        return stages, {}
    return (step_extension.carried('coupling_joined', specs), *stages), initial


# Why a joined-link term cannot run on device "trainium". Every other joined-link term runs there as on the
# simulator: before or after each step on the host, reading and writing the state of the joined topics through
# their handles (which copy it from and into the resident batch, as each topic's own after terms do) and launching
# its kernels on the NeuronCore. The refusals below are what the trainium programs lack, by the state a term needs
# (its _JOINED_CHECKS), by a stage inside the step (_JOINED_STAGES) or by name.
_TRAINIUM_STATE = {
    _joined.check_cloth_force: 'needs the cloth added node forces (cloth_applied_force), which only the cloth load '
                               'terms keep; those run on the cpu and simulator devices, and the trainium cloth '
                               'program has a fixed layout without them',
    _joined.check_cloth_temperature: 'needs the cloth temperatures (cloth_temperature), which only the cloth thermal '
                                     'terms keep; those run on the cpu and simulator devices, and the trainium cloth '
                                     'program has a fixed layout without them',
    _joined.check_cable_temperature: 'needs the cable node temperatures (cable_node_temperature), added state that '
                                     'the resident cable program does not keep',
}
_TRAINIUM_STAGE = ('runs a stage inside the step on the host (it keeps the FEM positions of the start of the step); '
                   'the trainium step program runs only stages that have a kernel, and this one has none')
_TRAINIUM_NAMED = {
    'rigid_fem_cable_joint': 'takes the bodies as the coming step starts from a forward pass on a copy of the state, '
                             'and the resident trainium batch cannot be copied (kernels write into its published '
                             'tensors), as for the rigid load terms',
}


def _trainium_refusals(names):
    """``{term: reason}`` for the joined-link terms ``names`` that cannot run on device ``"trainium"``, in order;
    a term that runs there is left out."""
    refused = {}
    for name in names:
        reasons = [_TRAINIUM_NAMED[name]] if name in _TRAINIUM_NAMED else []
        if name in _JOINED_STAGES:
            reasons.append(_TRAINIUM_STAGE)
        reasons += [_TRAINIUM_STATE[check] for check in _JOINED_CHECKS.get(name, ()) if check in _TRAINIUM_STATE]
        if reasons:
            refused[name] = ' and '.join(dict.fromkeys(reasons))
    return refused


# terms of joined links whose constants are checked against the state of the attached topics: name -> check
# (sim, name, **constants) -> None, run with the checks above
_JOINED_CONSTANT_CHECKS = {'mpm_pbd_attachment': mpm_pbd_attachment.check}


def _joined_finish(names, finish, terms=()):
    """``finish`` (or nothing) preceded by the attach checks of the joined-link terms ``names``; ``terms`` are the
    ``Options.terms`` the constants of :data:`_JOINED_CONSTANT_CHECKS` come from."""
    given = {item.name if isinstance(item, ops.Use) else item: item.options() if isinstance(item, ops.Use) else {}
             for item in terms}
    checks = [(name, check, {}) for name in names for check in _JOINED_CHECKS.get(name, ())]
    checks += [(name, _JOINED_CONSTANT_CHECKS[name], given.get(name, {})) for name in names
               if name in _JOINED_CONSTANT_CHECKS]
    if not checks:
        return finish

    def run(sim):
        for name, check, constants in checks:
            check(sim, name, **constants)
        if finish is not None:
            finish(sim)

    return run


_DEFORMABLE = ('mpm', 'sph', 'pbd', 'fem', 'cloth', 'cable')
_DECLARE = {
    ('mpm', 'rigid'): _mpm_rigid,
    ('sph', 'rigid'): _sph_rigid,
    ('pbd', 'rigid'): _pbd_rigid,
    ('fem', 'rigid'): _fem_rigid,
    ('cloth', 'rigid'): _cloth_rigid,
    ('cable', 'rigid'): _cable_rigid,
    ('fem', 'cloth'): _fem_cloth,
    ('cloth', 'pbd'): _cloth_pbd,
    ('cable', 'pbd'): _cable_pbd,
    ('fem', 'cloth', 'cable'): _fem_cloth_cable,
    ('mpm', 'cable', 'rigid'): _mpm_cable_rigid,
    ('mpm', 'cloth', 'rigid'): _mpm_cloth_rigid,
    ('sph', 'cable', 'rigid'): _sph_cable_rigid,
    ('sph', 'cloth', 'rigid'): _sph_cloth_rigid,
    ('sph', 'cloth'): _sph_cloth,
    ('sph', 'fem'): _sph_fem,
    ('sph', 'pbd'): _sph_pbd,
    ('sph', 'fem', 'rigid'): _sph_fem_rigid,
    ('sph', 'mpm', 'rigid'): _sph_mpm_rigid,
}
# the links whose builder forwards its arrays to a wiring module's declare: pair -> (module, {variant: module})
_FORWARD = {
    ('cloth', 'pbd'): (cloth_pbd_binding, {'pbd_cloth_anchor': pbd_cloth_anchor}),
    ('cable', 'pbd'): (cable_pbd_binding, {'pbd_cable_anchor': pbd_cable_anchor}),
    ('sph', 'fem'): (sph_fem_coupling, {'sph_fem_wall': sph_fem_wall}),
    ('fem', 'cloth', 'cable'): (fem_cloth_cable, {}),
    ('mpm', 'cable', 'rigid'): (mpm_cable_body, {}),
    ('mpm', 'cloth', 'rigid'): (mpm_cloth_body, {}),
    ('sph', 'cable', 'rigid'): (sph_cable_body, {}),
    ('sph', 'cloth', 'rigid'): (sph_cloth_body, {}),
    ('sph', 'cloth'): (sph_cloth_coupling, {}),
    ('sph', 'pbd'): (sph_pbd_exchange, {}),
    ('sph', 'fem', 'rigid'): (sph_fem_body, {}),
    ('sph', 'mpm', 'rigid'): (sph_mpm_body, {}),
}
# Options fields the builders take as keywords: never Link arrays
_OPTION_FIELDS = ('variant', 'moisture', 'slider', 'extra_state')


def _check_arrays(pair, arrays, inside):
    """Refuse Link arrays that are Options fields, and missing or unknown array names of the link's builder."""
    given = [name for name in _OPTION_FIELDS if name in arrays]
    if given:
        what = 'is an Options field, not a Link array' if len(given) == 1 else 'are Options fields, not Link arrays'
        raise OptionsError(f'coupling Options.links: {", ".join(given)} {what}')
    module, variants = _FORWARD.get(pair, (None, {}))
    variant = inside.get('variant')
    variant = variant[0] if isinstance(variant, tuple) else variant
    module = variants.get(variant, module)
    function = _DECLARE[pair] if module is None else module.declare
    parameters = list(inspect.signature(function).parameters.values())[1:]  # past ``sim``
    named = [item for item in parameters if item.kind in (item.POSITIONAL_OR_KEYWORD, item.KEYWORD_ONLY)
             and item.name not in _OPTION_FIELDS]
    required = {item.name for item in named if item.default is item.empty}
    missing = sorted(required - set(arrays))
    unknown = [] if any(item.kind is item.VAR_KEYWORD for item in parameters) else \
        sorted(set(arrays) - {item.name for item in named})
    if missing or unknown:
        raise OptionsError(f'coupling Options.links: the {_name(pair)} link arrays: missing {missing}, unknown '
                           f'{unknown}; '
                           f'it takes {", ".join(item.name for item in named)}')


# pairs whose Link joins the two attached topics without arrays and runs its coupling step with them
_EITHER = (frozenset(('cloth', 'pbd')), frozenset(('cable', 'pbd')), frozenset(('sph', 'cloth')),
           frozenset(('sph', 'fem')), frozenset(('sph', 'pbd')))


def _joined_only(name):
    """True when term ``name`` runs on the joined link of attached topics only (not on a link with arrays)."""
    return any(frozenset(pair) in _EITHER or pair not in _DECLARE for pair in _links(name))


@dataclass(frozen=True, init=False, eq=False)
class Link:
    """One coupled pair (or triple) and the arrays of its coupling step.

    first, second  topic names, in any order: ``Link("pbd", "rigid")`` is ``Link("rigid", "pbd")``.
    third          a third topic name, for the links of three topics.
    arrays         the arguments of the link's coupling step, by name:

        ("mpm", "rigid")    values, axes, local_anchor
        ("sph", "rigid")    config, initial, boundary_local, wall_body_id, boundary_id=None
        ("pbd", "rigid")    plan, bodies, rigid_id, iterations, body_inv_mass, inv_inertia, body_valid,
                            links, enabled=None, old_outputs=None, **nodes
        ("fem", "rigid")    mesh, data, declaration, controls, edges=(0, 1), history=False,
                            declared_body_id=None, body_id=None, link_id=None, partitions=None (128: the wide
                            path of a mesh beyond one SBUF partition, simulator only; ``scene.build`` sets it)
        ("cloth", "rigid")  mesh, snapshot, attachments, face_active=True, **parameters
        ("cable", "rigid")  target, bindings, endpoints, rigid_ids=None, **controls
        ("fem", "cloth")    mesh, data, panel, snapshot, history=False, order=("fem", "cloth"), **parameters
        ("cloth", "pbd")    cloth, pbd (position, velocity, inv_mass, valid each), bindings (C, 2, 3),
                            weights, rest_gap, compliance, constraint_valid, iterations=1; with
                            ``variant="pbd_cloth_anchor"``: cloth, pbd (as above, optional acceleration),
                            constraint_valid (E, A), particle, face_id, constraint_id ((A,) or (E, A) each),
                            face_nodes, weights ((A, 3) or (E, A, 3) each), compliance, iterations
        ("cable", "pbd")    cable, pbd (position, velocity, inv_mass, force, valid each), bindings (C, 5),
                            fraction, weights, compliance, constraint_valid, iterations; with
                            ``variant="pbd_cable_anchor"``: cable, pbd (as above), material (E, cable node),
                            particle (A,), arc_length, compliance, constraint_valid (E, A each), iterations
        ("fem", "cloth", "cable")
                            fem, cloth, cable (position, velocity, inv_mass, fixed, optional internal_force,
                            external_force each), segments, fem_cable, cloth_cable, fem_cloth=None
        ("mpm", "cable", "rigid")
                            mpm (position, velocity, mass, valid), cable (position, velocity, inv_mass, fixed),
                            origin, spacing, grid_shape, edges, rest_length, stiffness, damping, sample_edge,
                            coordinate, axial_gain, transverse_gain, body_id, anchor, axial_limit=inf,
                            transverse_limit=inf, sample_valid=True
        ("mpm", "cloth", "rigid")
                            mpm (position, velocity, mass, valid), cloth (position, velocity, mass, fixed),
                            origin, spacing, grid_shape, face, sample_face, barycentric, friction, bindings,
                            weights, local_offset, stiffness, damping, normal_limit=inf, active=True
        ("sph", "cable", "rigid")
                            sph (position, velocity, mass, valid; a given density is checked and ignored),
                            cable (position, velocity, inv_mass, fixed), edges, rest_length, stiffness, damping,
                            smoothing_length, axial_drag, transverse_drag, body_id, anchor, fraction=0.5,
                            edge_valid=True, node_valid=True
        ("sph", "cloth", "rigid")
                            sph (position, velocity, mass, valid; a given density is checked and ignored),
                            cloth (position, velocity, mass, fixed), triangles, sample_face, barycentric,
                            surface_density, smoothing_length, reference_density, pressure_coefficient, viscosity,
                            bindings, weights, local_offset, stiffness, damping, active=True
        ("sph", "cloth")    sph (position, velocity, mass, valid; a given density is checked and ignored),
                            cloth (position, velocity, mass, fixed), triangles, sample_face, barycentric,
                            surface_density, smoothing_length, reference_density, pressure_coefficient, viscosity
        ("sph", "fem")      sph (position, velocity, mass, valid), fem (position, velocity, inv_mass, fixed),
                            reference, tets, faces, weights, boundary_mass, smoothing_length, reference_density,
                            pressure_coefficient, viscosity, external_force=0, node_force=0, element_force=None,
                            element_valid=True; with ``variant="sph_fem_wall"``: sph, fem (as above), faces,
                            weights, surface_density, smoothing_length, reference_density, pressure_coefficient,
                            viscosity, origin=(0, 0, 0)
        ("sph", "pbd")      sph (position, velocity, mass, valid), pbd (position, velocity, inv_mass, valid),
                            bindings (B, 3), weights (E, B, 3), boundary_mass, boundary_valid (E, B each),
                            smoothing_length, reference_density, pressure_coefficient, viscosity, endpoints
                            (C, 2), rest_length, compliance, constraint_valid (E, C each), iterations
        ("sph", "fem", "rigid")
                            sph, fem (as for ("sph", "fem")), reference, tets, faces, weights, boundary_mass,
                            smoothing_length, reference_density, pressure_coefficient, viscosity, points,
                            candidates, body_id (link,), local_anchor, stiffness, damping, active=True,
                            external_force=0, node_force=0, element_force=None, element_valid=True
        ("sph", "mpm", "rigid")
                            sph, mpm (position, velocity, mass, valid each), origin, spacing, grid_shape,
                            smoothing_length, reference_density, pressure_coefficient, viscosity, drag, body_id
                            (env, sample), boundary_local, boundary_mass, normal_local, boundary_valid,
                            plane_enabled=True, friction=0, distance=0

    Two deformable topics without a coupling step of their own (``Link("fem", "pbd")``, ``Link("mpm",
    "sph")``, ...), and ``Link("cloth", "pbd")``, ``Link("cable", "pbd")``, ``Link("sph", "cloth")``,
    ``Link("sph", "fem")`` or ``Link("sph", "pbd")`` given without arrays, take no arrays: the link joins the two
    attached topics, which advance in the same step as they do alone, and its terms exchange between them before
    or after each step.
    """

    first: str
    second: str
    arrays: Mapping = field(default_factory=dict)
    third: str | None = None

    def __init__(self, first, second, third=None, **arrays):
        object.__setattr__(self, 'first', first)
        object.__setattr__(self, 'second', second)
        object.__setattr__(self, 'third', third)
        object.__setattr__(self, 'arrays', MappingProxyType(dict(arrays)))

    @property
    def topics(self):
        """The topic names as given."""
        return (self.first, self.second) + (() if self.third is None else (self.third,))

    @property
    def pair(self):
        """The pair (or triple) as the coupling table names it."""
        if self.joined:
            return tuple(sorted((self.first, self.second), key=_DEFORMABLE.index))
        topics = self.topics
        for pair in _DECLARE:
            if len(set(topics)) == len(topics) and set(topics) == set(pair):
                return pair
        known = ', '.join('-'.join(pair) for pair in _DECLARE)
        raise OptionsError(f'coupling Options.links: no coupling step for {", ".join(map(repr, topics))}; '
                           f'coupled topics: {known}, or two of {", ".join(_DEFORMABLE)} attached together')

    @property
    def joined(self):
        """True when the link joins two attached deformable topics instead of running a coupling step."""
        both = {self.first, self.second}
        if self.third is not None or self.first == self.second or not both <= set(_DEFORMABLE):
            return False
        stepped = any(both == set(pair) for pair in _DECLARE)
        return not stepped or (frozenset(both) in _EITHER and not self.arrays)


@dataclass(frozen=True, init=False)
class Options:
    """Coupling options.

    links        the coupled pairs and triples, as :class:`Link`: at most one with a coupling step, and any
                 number that join two attached deformable topics.
    terms        operators that run on every step (before or after it) or after a reset, by name or as
                 ``ops.Use(name, **constants)``:

        cable_rigid_heat    after each step, cable-rigid; constants node_capacity, body_capacity, joints
                            ((slot, 2) flat cable node slot, a live cable end, and model body),
                            contact_length, resistance; the end exchanges the temperature of the segment it
                            bounds (the cable's own ``temperature``, which its thermal expansion reads)
        cloth_rigid_heat    after each step, cloth-rigid; constants capacity, body_capacity, bindings, weight,
                            resistance
        fem_rigid_heat      after each step, fem-rigid; constants nodal_capacity, body_capacity, face_id,
                            weights, body_id, resistance
        mpm_rigid_heat      after each step, mpm-rigid; constants specific_heat, body_capacity, body_id,
                            local_point, conductance
        pbd_rigid_heat      after each step, pbd-rigid; constants capacity, body_capacity, body_fixed,
                            resistance (the link's bindings, weights and bodies are used)
        sph_rigid_heat      after each step, sph-rigid; constants volume, conductivity, heat_capacity,
                            boundary_volume, body_conductivity, body_heat_capacity, smoothing_length
        fem_cloth_heat      after each step, fem-cloth; constants fem_nodes, fem_weights, cloth_nodes,
                            cloth_weights, fem_capacity, cloth_capacity, conductance
        fem_pbd_binding     after each step, joined pbd-fem; constants owner, fem_weights, particles,
                            pbd_weights, compliance, constraint_valid, iterations; projects the ties on the
                            positions both topics just advanced and adds the displacement over the step to
                            their velocities (fixed FEM nodes and fixed or invalid PBD nodes do not move)
        sph_fem_heat_exchange
                            after each step, joined sph-fem; constants heat_capacity, node_capacity, faces,
                            weights, smoothing_length, conductance, optional fixed, node_fixed, max_heat_rate;
                            exchanges heat between the SPH ``temperature`` and the FEM ``temperature``
        fem_cloth_coupling  before each step, fem-cloth; constants fem_nodes, fem_weights, cloth_nodes,
                            cloth_weights, normal_stiffness, tangent_stiffness, normal_damping,
                            tangent_damping; the ties change both velocities. Each tie's normal is the
                            normal of its cloth triangle at the current positions, and the cloth inverse
                            masses come from the link's ``cloth_mass`` (zero where fixed)

      Terms of joined links that name cable nodes read the last committed cable snapshot; a flat cable
      node slot is cable * capacity + node. Cloth nodes are slots of the cloth state.

        cable_pbd_heat      after each step, joined pbd-cable; constants edges ((S, 2) flat cable slots along
                            one path of live nodes), faces, intervals (arc along that path), weights,
                            resistance, cable_capacity, pbd_capacity, optional cable_fixed, pbd_fixed,
                            edge_valid, contact_valid; exchanges heat between ``cable_node_temperature`` and
                            the PBD ``thermal_temperature``
        cloth_pbd_heat      after each step, joined pbd-cloth; constants bindings ((C, 2, 3) cloth slots and PBD
                            nodes), weights, fraction, resistance, valid, cloth_capacity, pbd_capacity,
                            optional cloth_fixed, pbd_fixed; between ``cloth_temperature`` and the PBD
                            ``thermal_temperature``
        cloth_cable_heat    after each step, joined cloth-cable; constants bindings ((link, 5): three cloth slots,
                            two flat cable slots), weights, coordinate, length, conductivity, cloth_capacity,
                            cable_capacity, optional active; between ``cloth_temperature`` and
                            ``cable_node_temperature``
        cable_fem_attachment
                            before each step, joined fem-cable; constants faces (FEM nodes), weights,
                            arc_length, stiffness, damping, optional cable (slot, default 0), active; the cable
                            is that slot's live nodes in slot order. The FEM velocities are updated and the
                            cable node forces are loads of the coming cable step; the FEM ``dt`` must be the
                            model timestep
        cloth_cable_coupling
                            before each step, joined cloth-cable; constants bindings ((link, 5) as for
                            cloth_cable_heat), weights, coordinate, stiffness, damping, optional active; the
                            link forces are loads of the coming step (``cloth_applied_force`` and the cable's
                            nodal loads)
        cloth_cable_eyelet  before each step, joined cloth-cable; constants coordinate (initial material
                            coordinate of each eyelet, carried as the link's ``eyelet_coordinate``), faces
                            (cloth slots in threading order), weights, stiffness, optional cable (slot, default
                            0), max_slip, iterations; the eyelet loads are loads of the coming step as above
        wet_cloth_cable     before each step, joined cloth-cable; constants reference (dry UVs), faces ((F, 3)
                            cloth slots), bindings ((link, 5): face, two local corners, two flat cable slots),
                            moisture, alpha_warp, alpha_weft, warp, weft, shear, cloth_interval, cable_interval,
                            stiffness, damping, optional enabled, active; distributed seams: the cloth seam
                            forces go to ``cloth_applied_force`` and the cable node forces to the cable's nodal
                            loads; the operator's swollen membrane force is not added (the cloth's own membrane
                            acts in its step)
        fem_cable_coupling  before each step, joined fem-cable; constants owner (tetrahedron of each link), weights
                            ((link, 4) in it), cable_node (flat cable slot), rest_length, stiffness, damping;
                            tension-only links. The FEM velocities are updated and the cable node forces are
                            loads of the coming cable step; the FEM ``dt`` must be the model timestep
        fem_cable_heat      after each step, joined fem-cable; constants owner, weights (as for
                            fem_cable_coupling), edges ((edge, 2) flat cable slots), segment (edge of each
                            link), fraction, resistance, fem_capacity, cable_capacity, optional connected,
                            fem_fixed, cable_fixed; between the FEM ``temperature`` and ``cable_node_temperature``
        fem_pbd_heat        after each step, joined pbd-fem; constants fem_capacity, pbd_capacity, owner,
                            fem_weights, particles, pbd_weights, resistance, connection_valid, optional
                            fem_fixed, pbd_fixed, fem_heat_limit, pbd_heat_limit; between the FEM
                            ``temperature`` and the PBD ``thermal_temperature`` (invalid PBD nodes keep theirs)

      Terms of joined links with MPM pass the environments whose grids share an origin and a spacing to the
      operator together; the grid is the MPM frame's ``grid_position``. Stencils are trilinear at the current
      positions; a grid of the particles is the one they deposit at the start of the MPM step. The MPM material
      is the frame's added ``material_id``, or 0 when it keeps none. The terms that write
      ``particle_velocity`` or ``particle_position`` need the elastic MPM advance; with
      ``ns.mpm.Options(fibers=True)`` attach refuses them.

        mpm_cable_exchange  before each step, joined mpm-cable; constants edges ((edge, 2) flat cable slots),
                            sample_edge, coordinate, coefficient, optional sample_valid; the gathered particle
                            velocities replace ``particle_velocity`` and the cable node impulses over the
                            model timestep are loads of the coming cable step
        mpm_cable_heat      after each step, joined mpm-cable; constants specific_heat, cable_capacity, edges,
                            sample_edge, coordinate, length_fraction, resistance, optional sample_valid; between
                            the MPM ``temperature`` (an added field) and ``cable_node_temperature``, on the
                            trilinear stencils of the grid at the positions after the step
        mpm_cloth_exchange  before each step, joined mpm-cloth; constants face ((triangle, 3) cloth slots),
                            sample_face, barycentric, friction, optional normal_limit; the gathered particle
                            velocities replace ``particle_velocity`` and the cloth node impulses over the model
                            timestep are added to ``cloth_applied_force``
        mpm_cloth_heat      after each step, joined mpm-cloth; constants face ((triangle, 3) cloth slots),
                            specific_heat, cloth_capacity, conductance, optional face_active, barycentric;
                            between the MPM ``temperature`` and ``cloth_temperature`` through the quadratic grid
                            the operator forms from the particles
        mpm_fem_coupling    before each step, joined mpm-fem; constants faces ((triangle, 3) FEM nodes),
                            face_index (one triangle or -1 per grid node), barycentric, friction, distance;
                            contact impulses between the grid of the particles and the FEM triangles: the FEM
                            velocities are updated, the grid velocity changes gathered to the particles are
                            added to ``particle_velocity`` of those with grid support
        mpm_fem_heat_exchange
                            after each step, joined mpm-fem; constants specific_heat, faces, face_index
                            ((sample,) triangle or -1), barycentric, fem_capacity, conductance, optional spacing
                            (tent half width, default the grid spacing), fixed; between the MPM ``temperature``
                            and the FEM ``temperature``
        mpm_fem_surface_heat
                            after each step, joined mpm-fem; constants knot_temperature, specific_heat,
                            reference_temperature, reference_enthalpy (heat-capacity curves per MPM material),
                            capacity, faces, samples ((sample, 2) particle slot and triangle), barycentric,
                            area_fraction, conductance, optional sample_active, node_fixed, particle_fixed;
                            between the MPM ``temperature`` and the FEM ``temperature``
        mpm_pbd_exchange    before each step, joined mpm-pbd; constants bindings ((point, B) PBD nodes), weights,
                            compliance, optional point_valid; compliant impulses between the grid of the
                            particles and the material points: the PBD velocities are updated, the grid
                            velocity changes gathered to the particles are added to ``particle_velocity`` of
                            those with grid support
        mpm_pbd_heat        after each step, joined mpm-pbd; constants specific_heat, pbd_capacity, bindings,
                            weights, resistance, optional point_valid; between the MPM ``temperature`` and the
                            PBD ``thermal_temperature``
        mpm_pbd_attachment  after each step, joined mpm-pbd; constants target_id (MPM ``particle_id`` per link),
                            bindings ((link, K) PBD nodes), weights, compliance, constraint_valid, iterations,
                            optional constraint_id; projects the ties on the positions both topics just
                            advanced and adds the displacement over the step to their velocities; attach
                            refuses bindings that are not distinct PBD node slots, and the first step a
                            valid link whose target_id names no active particle of the frame then (a
                            remesh or write between attach and that step counts)
        mpm_sph_heat        after each step, joined mpm-sph; constants sph_capacity, mpm_conductivity,
                            sph_conductivity (per material), knot_temperature, specific_heat,
                            reference_temperature, reference_enthalpy, smoothing_length, substeps, optional
                            sph_material, mpm_fixed, sph_fixed; between the MPM ``temperature`` and the SPH
                            ``temperature``

      Terms of joined links with SPH take the SPH state and the density of its last step; the cable is the
      committed snapshot, its edges flat cable node slots, and the cloth is its current state, its triangles
      cloth node slots.

        sph_cable_exchange  before each step, joined sph-cable; constants edges ((edge, 2)), smoothing_length,
                            axial_drag, transverse_drag, optional fraction, edge_valid; drag sampled once per
                            edge: the particle velocities after the drag replace the SPH ``vel`` and the cable
                            node forces are loads of the coming cable step
        sph_cable_load      before each step, joined sph-cable; constants edges, cuts (material quadrature per
                            edge), radius, smoothing_length, reference_density, pressure_coefficient, viscosity,
                            optional edge_valid, sample_valid; SPH boundary loads on the cable samples: the
                            particle forces change the SPH ``vel`` over the model timestep, the cable node
                            forces are loads of the coming cable step
        sph_cable_heat      after each step, joined sph-cable; constants edges, heat_capacity, node_heat_capacity,
                            smoothing_length, conductance, optional fraction, arc_weight, edge_valid; between the
                            SPH ``temperature`` and ``cable_node_temperature``
        sph_cloth_pressure  before each step, joined sph-cloth; constants triangles ((F, 3) cloth slots),
                            sample_face, barycentric, surface_density, smoothing_length, reference_density,
                            pressure_coefficient, viscosity; two-sided boundary loads at the cloth samples: the
                            particle velocities after them replace the SPH ``vel``, the cloth node forces are
                            added to ``cloth_applied_force``
        sph_cloth_cable_step
                            before each step, joined sph-cloth and cloth-cable together; constants as for
                            sph_cloth_pressure, and bindings ((link, 5) as for cloth_cable_heat), weights,
                            coordinate, stiffness, damping, optional active; the surface loads, then the
                            cloth-cable links on the predicted cloth velocities: the particle velocities replace
                            the SPH ``vel``, the cloth node forces are added to ``cloth_applied_force`` and the
                            cable node forces are loads of the coming cable step
        sph_cloth_heat      after each step, joined sph-cloth; constants heat_capacity, node_heat_capacity,
                            triangles (live cloth slots), sample_face, barycentric, resistance, smoothing_length,
                            optional iterations, fixed, particle_fixed; between the SPH ``temperature`` and
                            ``cloth_temperature``
        sph_fem_permeation  after each step, joined sph-fem; constants faces ((F, 3) FEM nodes, wound from fluid
                            to solid), inventory (initial fluid mass held by each face, carried as the link's
                            ``permeation_inventory``), permeability, smoothing_length, optional solid_pressure,
                            face_valid; fluid mass through the porous faces: the particle masses replace the SPH
                            ``mass``, the node forces change the FEM ``velocity`` over the model timestep
        sph_mpm_drag        before each step, joined mpm-sph; constants drag, optional region; drag between the
                            particles and the grid the MPM particles deposit: the particle impulses change the
                            SPH ``vel``, the grid velocity changes are gathered to ``particle_velocity``
        sph_mpm_heat_exchange
                            after each step, joined mpm-sph; constants specific_heat (MPM), heat_capacity (J/K per
                            SPH particle), conductance (W/K per SPH particle, split over its trilinear stencil by
                            the weights); between the SPH ``temperature`` and the nodes of the MPM grid, whose
                            capacities and temperatures the MPM particles form; the heat of the nodes is gathered
                            to the MPM ``temperature``
        sph_porous_cloth    after each step, joined sph-cloth; constants triangles ((F, 3) cloth slots, from side
                            0 to side 1), smoothing_length, porosity, impedance, optional active; mass and momentum
                            through the porous triangles, with the SPH density and pressure of the step: the
                            particle masses, velocities and validity replace the SPH ``mass``, ``vel`` and
                            ``valid``, the cloth node forces are added to ``cloth_applied_force``
        sph_pbd_heat        after each step, joined sph-pbd; constants heat_capacity, node_heat_capacity,
                            smoothing_length, conductance, optional fixed, node_fixed; between the SPH
                            ``temperature`` and the PBD ``thermal_temperature``

      Terms of joined links with rigid bodies act on the model's bodies, taken as the coming step starts; body
      inverse masses ``body_inv_mass`` (nbody,) and world inverse inertias ``inv_inertia`` (nbody, 3, 3) are
      constants, zero for bodies without a degree of freedom. Their body impulses over the model timestep are
      force and torque at the centres of mass in ``xfrc_applied``, replacing the term's load of the previous
      step (carried as ``cloth_cable_joint_load`` or ``fem_cable_joint_load``). Next to per-environment body
      records (``ns.randomize.Options``, ``ns.rigid.Options(body_override=True)``) the anchors stay where they
      were placed on the bodies (measured from the model's centre of mass) and the inverse masses and inertias
      are each environment's records; the two constants are then not used.

        rigid_cloth_cable_joint
                            before each step, joined cloth-cable; constants bindings ((joint, 6): model body,
                            three cloth slots, two flat cable slots), local_anchor (body frame, from the centre
                            of mass), weights, coordinate, body_inv_mass, inv_inertia, optional compliance,
                            iterations; velocity joints: the cloth impulses go to ``cloth_applied_force``, the
                            cable impulses to the cable's nodal loads, each over the model timestep
        rigid_fem_cable_joint
                            before each step, joined fem-cable; constants body_id, local_anchor, owner
                            (tetrahedron), weights ((joint, 4)), cable_node (flat cable slot), body_inv_mass,
                            inv_inertia, optional compliance, beta, active; velocity joints: the FEM velocities
                            are written, the cable impulses over the model timestep are loads of the coming
                            cable step; the FEM ``dt`` must be the model timestep
        rigid_cloth_cable_heat
                            after each step, joined cloth-cable; constants bindings ((junction, 6) as for
                            rigid_cloth_cable_joint), weights, coordinate, conductance, rigid_capacity,
                            cloth_capacity, cable_capacity, junction_capacity, body_temperature and
                            junction_temperature (initial body and junction temperatures, carried as the
                            link's ``junction_body_temperature`` and ``junction_temperature``), optional
                            active, rigid_fixed, cloth_fixed, cable_fixed; between those, ``cloth_temperature``
                            and ``cable_node_temperature``

        pbd_fem_interface   after each step, joined pbd-fem; constants pbd_nodes ((tie, K) PBD nodes),
                            pbd_weights, fem_nodes ((tie, 3) FEM face nodes), fem_weights, compliance,
                            interface_valid, iterations, optional warm_start; projects the ties from the
                            positions of the start of the step (PBD ``original_position``, the link's
                            ``fem_start_position``) to the advanced ones and writes positions and recovered
                            velocities of both; the last multipliers are carried as ``interface_multiplier`` and
                            ``interface_history_valid``; the FEM ``dt`` must be the model timestep

      The cloth loads need the cloth's ``cloth_applied_force`` and the cloth and cable temperatures their own
      fields, which those topics declare only with one of their own load or thermal terms switched on.

    temperature  initial temperatures of the link's thermal state, (nenv, n) arrays in the Sim dtype by key:
                 the deformable domain of the link (``'cloth'`` per node, ``'mpm'``, ``'pbd'`` per particle)
                 and ``'body'`` (nenv, nbody) on the links with rigid bodies. They are carried as
                 ``temperature_<key>`` fields of the link and restored by reset. FEM, SPH and cable keep their
                 own ``temperature`` field (the cable per segment, given with the target grid). Each heat term
                 needs the keys of its link.
    variant      an operator that computes part of the link's step, by name or as ``ops.Use(name, **constants)``;
                 its loads are committed through the link's own commit (cloth or FEM node loads, MPM grid, and
                 the generalized rigid load), never through its own free-body motion:

        cloth_rigid_coupling    cloth-rigid; replaces the exchange
        cloth_wet_anchor        cloth-rigid; replaces the cloth advance and the exchange with a wet membrane
                                and moving attachments; constants reference (dry UV per node, or per face
                                corner), alpha_warp, alpha_weft, warp, weft, shear; needs ``moisture``. The
                                link's seams, bending and material history are not evaluated under it
        fem_rigid_attachment    fem-rigid; replaces the exchange of every substep
        mpm_rigid_coupling      mpm-rigid; replaces the exchange stage between grid rebuild and gather
        pbd_cable_anchor        cable-pbd; replaces the link's step with the anchor step (the link takes the
                                arrays of ``Link`` for this variant); it carries the anchor history
        pbd_cloth_anchor        cloth-pbd; replaces the link's step with the anchor step on cloth triangles (the
                                link takes the arrays of ``Link`` for this variant); it carries the anchor history
        sph_fem_wall            sph-fem; replaces the link's step with the wall exchange at material points of
                                FEM triangles (the link takes the arrays of ``Link`` for this variant)

    moisture     the (nenv, nface) float32 initial moisture of ``variant='cloth_wet_anchor'``, carried as the
                 link's ``moisture`` field (write it with ``sim.solver('coupling').write(moisture=...)``).
    slider       rigid sliders on one cable of the cable-rigid link, projected by cable_rigid_slider in every
                 step after the exchange: a mapping with ``arc_length`` ((nenv, slot) float32 initial material
                 coordinates, carried as the link's ``slider_arc_length`` field), ``body_id`` (model body slot
                 per slot, -1 for none), ``anchor`` (body-local offset from the model's COM), ``body_inv_mass``
                 (nbody,) and ``inv_inertia`` (nbody, 3, 3) world inverse inertia, held constant (unlike the
                 pbd-rigid link, which takes body-frame inverse inertias and rotates them each step), optional
                 ``active`` and ``cable`` (cable slot, default 0). With per-environment body records (any
                 ``ns.randomize.Options``, ``ns.rigid.Options(body_override=True)``) the anchors keep their
                 tie points on the bodies, and inverse masses and inertias given for the model's bodies are
                 carried to the record ones each step.

    Terms, temperatures, variants and sliders of a link with a coupling step run on the cpu and simulator
    devices; on trainium they are refused. The terms of joined links run on every device, on trainium with the
    joined topics' state copied from and into the resident batch, except those ``_trainium_refusals`` names
    (the ones that need cloth load or thermal fields or cable node temperatures, pbd_fem_interface and
    rigid_fem_cable_joint); the refusal gives the reason. Beyond these options, ``sim.tool`` runs cloth_attachment_binding, cloth_coupling_shard,
    fem_coupling_shard, mpm_coupling_shard, mpm_rigid_restore, pbd_coupling_shard, pbd_rigid_restore,
    sph_coupling_shard, sph_wall_binding and scene_fem_rigid_links, and ``sim.query`` runs
    fluid_reaction_sources (see the module docstring). The operators of ``OPERATORS`` marked standalone
    cannot run on what a Sim builds; their row gives the reason.

    A diverged environment (a NaN or an Inf in the state of one of its topics) stops only itself on the links
    that ``Solver.diverged`` names and in the joined terms, which hold such a row as their docstrings say. The
    steps of the cloth-rigid and fem-rigid links hold such a row on cpu and simulator: it keeps its cloth or FEM
    state and puts no load on its bodies. On trainium their resident programs go on stepping it and put no load on
    its bodies whenever that load is not finite. A body pose that is not finite holds a cloth-rigid or fem-rigid
    row on every device. Their heat terms (cloth_rigid_heat, fem_rigid_heat) hold such a
    row too. The steps of the sph-rigid, mpm-rigid and pbd-rigid links hold such a row on cpu and simulator too: it
    keeps its SPH, MPM or PBD state and puts no load on its bodies, which take the step without it. On trainium the
    pbd-rigid program holds it as a disabled row. The sph-rigid and mpm-rigid programs commit, under a per-row
    flag, its SPH or MPM state as it was at the start of the step and its sample, contact and load outputs as zero,
    as cpu does.
    """

    links: tuple
    terms: tuple = ()
    temperature: Mapping = field(default_factory=lambda: MappingProxyType({}))
    variant: object = None
    moisture: object = None
    slider: Mapping | None = None

    topic = 'coupling'

    def __init__(self, *links, terms=(), temperature=None, variant=None, moisture=None, slider=None):
        for link in links:
            if not isinstance(link, Link):
                raise InvalidTypeError(f'coupling Options.links: expected Link, not {type(link).__name__}')
        if variant is not None and not isinstance(variant, (str, ops.Use)):
            raise InvalidTypeError('coupling Options.variant: variant is an operator name or ops.Use')
        object.__setattr__(self, 'links', links)
        # one name, one ops.Use or a one-pass iterator: refused, not split or used up
        object.__setattr__(self, 'terms', attach.check_terms('coupling', terms))
        object.__setattr__(self, 'temperature', MappingProxyType(dict(temperature or {})))
        object.__setattr__(self, 'variant', variant)
        object.__setattr__(self, 'moisture', moisture)
        object.__setattr__(self, 'slider', None if slider is None else MappingProxyType(dict(slider)))

    def attach(self, sim):
        """Build the coupling part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The coupling :class:`Solver` handle, the coupling step of the link that has one (with its
            variant, temperature and terms) and the state the terms of joining links carry, with their
            initial arrays.

        Raises
        ------
        ValueError
            There is no link, more than one link with a coupling step, a joining link with arrays, two
            links for one pair, a term on a link that does not fit it, link options without a link that
            has a coupling step, or invalid link arrays.
        OptionsError
            Once every topic is declared: a joining heat term without the state it reads or writes on an
            attached topic (fem_pbd_heat and the other PBD heat terms without the carried PBD
            ``thermal_temperature``; fem_pbd_heat, fem_cable_heat, mpm_fem_heat_exchange,
            mpm_fem_surface_heat and sph_fem_heat_exchange next to an FEM that runs ``fem_phase_enthalpy``),
            and a joining term without the added field it reads on the cable (``cable_node_temperature``), the
            cloth (``cloth_temperature``, ``cloth_applied_force``) or the MPM frame (``temperature``); the
            table ``_JOINED_CHECKS`` names the terms. Also a ValueError.
        NotImplementedError
            On device ``"trainium"``, extra state, terms or variants of the stepped link, and the terms of
            joining links that the trainium programs cannot run (``_trainium_refusals``, which says why); a
            joining term that writes MPM particle fields with the MPM fiber advance.
        UnsupportedSettingError
            Once every topic is declared: the sph-rigid link on device ``"trainium"`` next to
            per-environment body records (any ``ns.randomize.Options``, which declares them even with material
            ranges only, or ``ns.rigid.Options(body_override=True)``). On ``"cpu"`` and ``"simulator"`` the
            link keeps its samples on the bodies and the bodies respond with the drawn mass and inertia.
            The pbd-rigid link on device ``"trainium"`` next to such records, or on any device next to a
            centre-of-mass pass whose records its step does not read. Also a NotImplementedError.
        """
        stepped = [link for link in self.links if not link.joined]
        if not self.links or len(stepped) > 1:
            raise OptionsError('coupling Options.links: expected one link with a coupling step and any links that '
                               'join '
                               f'two attached topics, got {len(stepped)} with a coupling step')
        joined = [link.pair for link in self.links if link.joined]
        for link in self.links:
            if link.joined and link.arrays:
                raise OptionsError(f'coupling Options.links: the {_name(link.pair)} link joins two attached topics '
                                   'and takes '
                                   'no arrays; give them to the topics\' Options')
        if len(set(joined)) != len(joined):
            raise OptionsError('coupling Options.links: one link per pair')
        pairs = [*(link.pair for link in stepped), *joined]
        selected = _terms(pairs, self.terms, self.temperature)
        shared = [name for name in selected if set(_links(name)) <= set(joined)]
        stray = [name for name in selected if name not in shared and _joined_only(name)]
        if stray:
            raise OptionsError(f'coupling Options.terms: {", ".join(stray)} run on links that join attached topics; '
                               'give '
                               'those links without arrays and attach their topics')
        refused = _trainium_refusals(shared) if sim._device == 'trn' else {}
        if refused:
            raise NotImplementedError('coupling Options.terms: '
                                      + '; '.join(f'{name} {reason}' for name, reason in refused.items())
                                      + '. Such terms run on devices "cpu" and "simulator"')
        writers = [name for name in shared if name in _MPM_FRAME_WRITERS]
        if writers:
            from neuron_sim.mpm.core import mpm_step_state

            if mpm_step_state.build(sim._model, sim._data.nenv, sim._data.dtype).materials is not None:
                raise NotImplementedError(f'coupling Options.terms: {", ".join(writers)} write MPM particle fields '
                                          'between steps; they need the elastic MPM advance, not '
                                          'ns.mpm.Options(fibers=True)')
        joined_items, kept = _joined_state(sim, self.terms, shared)
        if not stepped:
            given = [name for name in ('variant', 'moisture', 'slider') if getattr(self, name) is not None]
            if self.temperature or given:
                raise OptionsError(f'coupling Options.{(given or ["temperature"])[0]}: '
                                   f'{", ".join(given or ["temperature"])} belong to a link with a '
                                   'coupling step')
            declared = _Declared(joined_items, kept)
            return Attachment(Solver(sim, self, None, declared), extensions=declared.extensions,
                              initial=declared.initial, finish=_joined_finish(shared, None, self.terms))
        link, = stepped
        pair = link.pair
        selected = [name for name in selected if name not in shared]
        inside = _variant(pair, self.variant, self.moisture, self.slider)
        _check_arrays(pair, link.arrays, inside)
        thermal = _temperature(sim, pair, self.temperature, link.arrays)
        if sim._device == 'trn' and (selected or thermal or inside):
            if 'variant' in inside:
                selected.append(inside['variant'][0] if pair == ('cloth', 'rigid') else inside['variant'])
            if 'slider' in inside:
                selected.append('cable_rigid_slider')
            raise NotImplementedError(f'coupling Options.links: {", ".join(selected) or "temperature"}: the trainium '
                                      f'program of the {_name(pair)} link cannot carry the extra state, terms '
                                      'or operators')
        if pair == ('fem', 'rigid'):
            _fem_rigid_wide_extras(sim, link.arrays, selected, thermal, inside)
        if thermal and pair == ('fem', 'cloth'):
            inside['extra_state'] = thermal
        declared = _DECLARE[pair](sim, **link.arrays, **inside)
        if thermal and pair != ('fem', 'cloth'):
            declared = _with_state(declared, thermal)
        if joined_items:
            declared = declared._replace(extensions=(*declared.extensions, *joined_items),
                                         initial={**declared.initial, **kept})
        solver = Solver(sim, self, pair, declared)
        finish = _joined_finish(shared, declared.finish, self.terms)
        if pair in _RIGID_TRIPLES or (pair == ('pbd', 'rigid') and sim._device != 'trn'):
            # The step of a triple or of the pbd-rigid link reads the body records of a centre-of-mass pass
            # another topic declares (_rigid.with_records, pbd_rigid_step.with_records), so its items are
            # given in compose, where those items are seen.
            return Attachment(solver, compose=partial(_with_records, solver, declared.extensions),
                              initial=declared.initial, finish=finish, prepare=declared.prepare)
        return Attachment(solver, extensions=declared.extensions, initial=declared.initial, finish=finish,
                          prepare=declared.prepare)


# the links whose step moves deformable nodes against the model's bodies (_rigid.bodies), by step segment
_RIGID_TRIPLES = {('mpm', 'cable', 'rigid'): 'mpm_cable_body', ('mpm', 'cloth', 'rigid'): 'mpm_cloth_body',
                  ('sph', 'cable', 'rigid'): 'sph_cable_body', ('sph', 'cloth', 'rigid'): 'sph_cloth_body',
                  ('sph', 'fem', 'rigid'): 'sph_fem_body', ('sph', 'mpm', 'rigid'): 'sph_mpm_body'}

# the links that carry node sets of their own in the link state, by step segment: the wiring module whose
# ``diverged(state)`` names the environments that diverged (Solver.diverged)
_CARRIED = {module.__name__.rpartition('.')[2]: module
            for module in (cable_pbd_binding, pbd_cable_anchor, fem_cloth_cable, mpm_cable_body, sph_cable_body,
                           cloth_pbd_binding, pbd_cloth_anchor, sph_cloth_coupling, sph_cloth_body, sph_fem_coupling,
                           sph_fem_wall, sph_fem_body, sph_mpm_body, mpm_cloth_body, sph_pbd_exchange)}


def _with_records(solver, extensions, items):
    """``extensions`` of a triple or of the pbd-rigid link, its step reading the body records of the
    centre-of-mass pass among ``items`` (``Attachment.compose``); the handle keeps the items it declares."""
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_step

    steps = set(_RIGID_TRIPLES.values())

    def read(item):
        if isinstance(item, pbd_rigid_step._Coupled):
            return pbd_rigid_step.with_records(item, items)
        if isinstance(item, StepExtension) and item.binding.segment in steps:
            return _rigid.with_records(item, items)
        return item

    result = tuple(map(read, extensions))
    solver._items = tuple(item for item in result if isinstance(item, StepExtension))
    return result


# {term: {constant: link field}} of joined-link term constants that only seed the link state at attach (the
# builders of _JOINED_STATE read them; the entries read the field). Sim.configure refuses them and names the
# field to write with sim.solver('coupling').write instead.
TERM_SEEDS = MappingProxyType({
    'cloth_cable_eyelet': MappingProxyType({'coordinate': 'eyelet_coordinate'}),
    'rigid_cloth_cable_heat': MappingProxyType({'body_temperature': 'junction_body_temperature',
                                                'junction_temperature': 'junction_temperature'}),
    'sph_fem_permeation': MappingProxyType({'inventory': sph_fem_permeation.FIELD}),
})
# {term: (constant, unit, width)} of the integer tables (n, width) whose length sizes the term's link state at
# attach; Solver.check_configure refuses a new table of another length.
_JOINED_SIZES = MappingProxyType({
    'cloth_cable_eyelet': ('faces', 'eyelets', 3),
    'pbd_fem_interface': ('fem_nodes', 'ties', 3),
    'rigid_cloth_cable_heat': ('bindings', 'junctions', 6),
    'sph_fem_permeation': ('faces', 'faces', 3),
})


def _table(name, constants):
    """The sizing table of the joined-link term ``name`` (``_JOINED_SIZES``), checked: integer (n, width)."""
    constant, _, width = _JOINED_SIZES[name]
    return attach.constant('coupling', name, constant, constants[constant], integer=True, ndim=2, width=width)


def _fem_rigid_heat(sim, options, constants):
    """face_id and body_id: integer (contact,) of one length; weights: (contact, 3), finite, >= 0 and summing to
    one per contact (within the operator's tolerance in single precision, so no value it takes is refused)."""
    term, ids = 'fem_rigid_heat', {}
    for name in ('face_id', 'body_id'):
        if name in constants:
            ids[name] = attach.constant('coupling', term, name, constants[name], integer=True, ndim=1)
    if len(ids) == 2 and len(ids['face_id']) != len(ids['body_id']):
        raise OptionsError(f'coupling Options.terms: {term} body_id: expected one body per contact '
                           f'({len(ids["face_id"])} face_id entries), got {len(ids["body_id"])}')
    if 'weights' in constants:
        weights = attach.constant('coupling', term, 'weights', constants['weights'], attach.FINITE_NONNEGATIVE,
                                  ndim=2, width=3)
        if 'face_id' in ids and len(weights) != len(ids['face_id']):
            raise OptionsError(f'coupling Options.terms: {term} weights: expected one row per contact '
                               f'({len(ids["face_id"])} face_id entries), got {len(weights)}')
        off = np.flatnonzero(np.abs(weights.sum(axis=1) - 1) > 16 * np.finfo(np.float32).eps)
        if len(off):
            raise OptionsError(f'coupling Options.terms: {term} weights: expected face weights summing to one per '
                               f'contact; contact {int(off[0])} sums to {float(weights[off[0]].sum())!r}')


def _sized(name):
    """The constant check of a joined-link term whose table sizes its link state: the table (``_table``)."""
    def check(sim, options, constants):
        if _JOINED_SIZES[name][0] in constants:
            _table(name, constants)

    return check


def _permeation(sim, options, constants):
    """sph_fem_permeation: the faces table (``_table``); permeability finite >= 0 and solid_pressure finite, both
    broadcastable to (env, face) and checked where ``face_valid`` is set (the operator uses no other face);
    smoothing_length finite > 0, a scalar or one value per environment. The operator refuses the first two
    rules for the whole batch only after the step has advanced, with a message that names neither the term nor
    the constant; a NaN solid_pressure would make every flux of its face NaN."""
    term = 'sph_fem_permeation'
    faces = _table(term, constants) if 'faces' in constants else None
    nenv = sim._data.nenv
    surface = None if faces is None else (nenv, len(faces))
    where = constants.get('face_valid', True)
    for name, rule in (('permeability', attach.FINITE_NONNEGATIVE), ('solid_pressure', attach.FINITE)):
        if name in constants:
            attach.constant('coupling', term, name, constants[name], rule, shape=surface, env=True, where=where)
    if 'smoothing_length' in constants:
        attach.constant('coupling', term, 'smoothing_length', constants['smoothing_length'], attach.FINITE_POSITIVE,
                        shape=(nenv,), env=True)


# {term: check(sim, options, constants)}: the constants checked when the topic is attached and when Sim.configure
# changes them (Solver.check_constants). The link-state builders check their seeds and tables at attach too.
CONSTANT_CHECKS = MappingProxyType({
    'fem_rigid_heat': _fem_rigid_heat,
    **{name: _sized(name) for name in _JOINED_SIZES},
    'sph_fem_permeation': _permeation,
})


class Solver(attach.Solver):
    """Handle of the attached coupling.

    ``read`` returns the fields of the link. SPH state (sph-rigid), PBD node state and exchange outputs
    (pbd-rigid) and the cable grid (cable-rigid) come from the pair's own reader, without the batch prefix
    and with 64-bit identities whole; every other declared field keeps its batch name. ``write`` forwards
    to the pair's write function: link inputs (pbd-rigid), attachments and ``moisture`` (cloth-rigid), cable
    controls and ``slider_arc_length`` (cable-rigid), SPH state and inputs (sph-rigid), ``fem_<field>`` /
    ``cloth_<field>`` loads
    (fem-cloth), or a whole-batch replacement of declared fields (mpm-rigid, fem-rigid, cloth-pbd,
    cable-pbd, sph-cloth, sph-fem, sph-pbd and the triples). ``reset`` restores the selected environments; the
    fem-cloth link keeps no initial snapshot to restore. Links that join attached topics keep no state of
    their own but what their terms carry (``eyelet_coordinate`` of cloth_cable_eyelet, the multipliers of
    pbd_fem_interface, the loads of the rigid joints, the temperatures of rigid_cloth_cable_heat,
    ``permeation_inventory`` of sph_fem_permeation), which ``read`` and ``write`` take, and
    the ``fem_start_position`` of pbd_fem_interface, which ``read`` takes; their topics' handles read, write
    and reset the rest, and without a link with a coupling step ``reset`` is refused.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('coupling')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The coupling options that were attached.
    pair : tuple of str or None
        The topics of the link with a coupling step, such as ``('sph', 'rigid')``; None when every link
        joins attached topics. Kept as ``self.pair``.
    declared : object
        What the link declared: its step extensions, initial arrays and, for cable-rigid, the cable frame
        owner.
    """

    topic = 'coupling'
    OPERATORS = OPERATORS
    OPTION_GLUE = _OPTION_GLUE
    # {term: {constant: link field}}: constants that only seed the link state at attach; Sim.configure refuses them.
    TERM_SEEDS = TERM_SEEDS
    # {term: check(sim, options, constants)}: the constant checks of check_constants (attach and Sim.configure).
    CONSTANT_CHECKS = CONSTANT_CHECKS

    def __init__(self, sim, options, pair, declared):
        super().__init__(sim, options)
        self.pair = pair
        self._items = tuple(item for item in declared.extensions if isinstance(item, StepExtension))
        self._cable = declared.cable
        # The environment identity the link's state carries (the cloth ``env_id`` of cloth-rigid, the FEM and
        # cloth ``env_id`` of fem-cloth): a clone, a partial restore or a fork keeps each row's own, as for a
        # cloth or FEM body attached alone (checkpoint_step_extension.identity_fields).
        declared_names = {spec.name for item in self._items for spec in item.state}
        self.IDENTITY = tuple(name for name in _IDENTITY_FIELDS if name in declared_names)

    def check_configure(self, name, current, constants):
        """Refuse new constants of a joined-link term that would change the size of its link state.

        ``Sim.configure`` calls it before it stores the new constants. The link state of ``cloth_cable_eyelet``
        (one coordinate per eyelet face), ``sph_fem_permeation`` (one inventory per face),
        ``rigid_cloth_cable_heat`` (one temperature per junction) and ``pbd_fem_interface`` (one multiplier per
        tie) is sized by the length of ``faces``, ``bindings`` or ``fem_nodes`` when the topic is attached; a
        new table must keep that length.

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
            The new table is not an integer (n, width) table, or has another length than the attached one.
        """
        sized = _JOINED_SIZES.get(name)
        if sized is None or sized[0] not in constants or sized[0] not in current:
            return
        constant, unit, _ = sized
        new, attached = len(_table(name, constants)), len(np.asarray(current[constant]))
        if new != attached:
            raise OptionsError(f'{name}: {constant} gives {new} {unit}, attached with {attached}. The link state is '
                               'sized when the topic is attached; attach the term again with the new value')

    def cloned(self, src, dst, previous):
        """Take in a ``Sim.clone``: the cable frame owner of the cable-rigid link copies the per-row controls,
        settings and target it keeps on the host (trainium) from rows ``src`` onto rows ``dst``.

        Parameters
        ----------
        src, dst : ndarray of intp
            ``(n,)`` source and destination rows, sharing no row.
        previous : object
            The batch before the copy.
        """
        if self._cable is not None:
            self._cable.cloned(src, dst, previous)

    def _declared(self):
        if self.pair != ('fem', 'cloth'):
            return self._items
        from neuron_sim.coupling.deformable import step_fem_cloth

        bindings = [ports.binding for ports in (step_fem_cloth.ELASTIC, step_fem_cloth.HISTORY, step_fem_cloth.CLOTH)]
        return tuple(item for item in declarations(self._sim._model)
                     if isinstance(item, StepExtension) and item.binding in bindings) + tuple(
            item for item in self._items if isinstance(item, CarriedState))

    def _layout(self):
        """name -> (shape, dtype, True when the pair's reader returns it, False for the batch field)."""
        sim, pair = self._sim, self.pair
        kinds = {'real': np.dtype(sim._data.dtype), 'int': np.dtype(np.int32), 'bool': np.dtype(np.bool_),
                 'uint32': np.dtype(np.uint32), 'uint64': np.dtype(np.uint64)}
        wide = np.dtype(np.int64)
        layout = {spec.name: (field_shapes(spec, sim._model)[0], kinds[spec.kind], False)
                  for item in self._declared() for spec in item.state}
        if pair == ('sph', 'rigid'):
            from neuron_sim.sph.core.step_sph import host as step_sph

            for spec in step_sph._SPECS:
                shape, dtype, _ = layout.pop('sph_' + spec.name)
                if spec.name in step_sph._WIDE:
                    shape, dtype = shape[:-1], wide
                layout[spec.name] = shape, dtype, True
        elif pair == ('pbd', 'rigid') and sim._device != 'trn':
            from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
            from neuron_sim.pbd.core import pbd_step_state

            for name in pbd_step_state.AXES:
                shape, dtype, _ = layout.pop('pbd_' + name)
                if name.endswith('_id'):
                    shape, dtype = shape[:-1], wide
                elif name.endswith('_slot'):
                    dtype = wide
                layout[name] = shape, dtype, True
            for name in pbd_rigid_step._OUTPUT:
                shape, dtype, _ = layout[pbd_rigid_step._key(name)]
                layout[pbd_rigid_step._key(name)] = shape, dtype, True
        elif pair == ('cable', 'rigid'):
            from neuron_sim.cable.core import cable_step_state as grid

            for spec in grid.FIELDS:
                layout.pop('grid_' + spec.name, None)
                layout[spec.name] = field_shapes(spec, sim._model)[0], kinds[spec.kind], True
        return layout

    def _own(self):
        """Fields from the pair's own reader, by the names ``fields`` gives them."""
        sim, pair = self._sim, self.pair
        if pair == ('sph', 'rigid'):
            from neuron_sim.coupling.sph_rigid import sph_rigid_step
            from neuron_sim.sph.core.step_sph import host as step_sph

            snapshot = sph_rigid_step.read_state(sim)
            return {spec.name: getattr(snapshot, spec.name) for spec in step_sph._SPECS}
        if pair == ('pbd', 'rigid'):
            from neuron_sim.coupling.pbd_rigid import pbd_rigid_step

            state = pbd_rigid_step.read_state(sim)
            nodes = state.pop('nodes')
            return {**nodes, **{pbd_rigid_step._key(name): value for name, value in state.items()}}
        return self._cable.read()

    @property
    def fields(self):
        """``{name: (shape, dtype)}`` of the fields ``read`` takes, by the names ``read`` gives them."""
        return MappingProxyType({name: (shape, dtype) for name, (shape, dtype, _) in self._layout().items()})

    def read(self, *fields, env_ids=None):
        """Return a copy of fields of the link.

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
        layout = self._layout()
        names = tuple(dict.fromkeys(fields)) or tuple(layout)
        unknown = [name for name in names if name not in layout]
        if unknown:
            raise ValueError(f'coupling solver: unknown field {", ".join(unknown)}')
        state = {}
        if any(layout[name][2] for name in names):
            state.update(self._own())
        if not all(layout[name][2] for name in names):
            batch = step_extension.read_state(self._sim, self.topic)
            state.update((name, batch[name]) for name in names if not layout[name][2])
        if env_ids is None:
            return {name: state[name] for name in names}
        ids = self._sim._env_ids(env_ids)
        return {name: state[name][ids] for name in names}

    def write(self, env_ids=None, **fields):
        """Update the link for subsequent steps, whole batch, through the pair's write function.

        Parameters
        ----------
        env_ids : None
            Must be None: a write replaces every environment.
        **fields : ndarray
            New values by name; which names a link takes is listed in the class docstring.

        Notes
        -----
        The cloth-rigid ``moisture`` and the cable-rigid ``slider_arc_length`` are checked before the pair's write
        runs and stored after it, so a call the pair refuses (a cable-rigid control out of its range, a ``target``
        row that holds a NaN or an Inf while its environment did not diverge, a bad attachment table) leaves them as
        they were.

        Raises
        ------
        NotImplementedError
            ``env_ids`` is given.
        OptionsError
            A cable-rigid control is unknown, does not broadcast to its shape or breaks its rule; nothing is
            written.
        ValueError
            Without a link with a coupling step, a name is not state the joining terms carry; for the
            fem-cloth link, a name is not ``fem_<field>`` or ``cloth_<field>``; for the cloth-rigid link, a name
            is not ``attachments``, ``snapshot``, ``face_active`` or ``moisture``, or ``snapshot`` or
            ``face_active`` is given without ``attachments`` (a FieldError); or the pair's write function
            refuses a name, shape or dtype. A refused cloth-rigid name stores nothing.
        """
        if env_ids is not None:
            raise NotImplementedError('coupling solver: write replaces the whole batch; env_ids is not available')
        sim, pair = self._sim, self.pair
        own = {spec.name for item in self._items if isinstance(item, CarriedState) for spec in item.state}
        if pair is None or (own and set(fields) <= own):
            if not own or not set(fields) <= own:
                raise ValueError("coupling solver: the links join attached topics and keep no state of their own "
                                 f"beyond {sorted(own)}; write their topics through sim.solver(<topic>)")
            attach.write_state(sim, **attach.qualified(sim, self.topic, fields))
            return
        if pair == ('pbd', 'rigid'):
            from neuron_sim.coupling.pbd_rigid import pbd_rigid_step

            pbd_rigid_step.set_links(sim, **fields)
        elif pair == ('cloth', 'rigid'):
            from neuron_sim.coupling.cloth_rigid import cloth_rigid_step
            from neuron_sim.errors import FieldError, unknown as unknown_name

            # the names are checked before anything runs, so a refused call changes nothing
            extra = [name for name in fields if name not in _CLOTH_RIGID_WRITE]
            if extra:
                raise FieldError(f'coupling solver: cloth-rigid write: '
                                 f'{unknown_name("field", extra[0], _CLOTH_RIGID_WRITE)}')
            if 'attachments' not in fields and {'snapshot', 'face_active'} & set(fields):
                raise FieldError('coupling solver: a cloth-rigid write takes attachments; snapshot and face_active '
                                 'go with them')
            # the side field is checked first and stored last, after the pair's write took the rest of the call,
            # so a call the pair refuses changes nothing
            side = {'moisture': fields.pop('moisture')} if 'moisture' in fields else {}
            side = attach.qualified(sim, self.topic, side)
            attach.check_state(sim, **side)
            if fields:
                cloth_rigid_step.update(sim, **fields)
            if side:
                attach.write_state(sim, **side)
        elif pair == ('cable', 'rigid'):
            # as above: prepare checks the controls and the target before it binds anything
            side = {'slider_arc_length': fields.pop('slider_arc_length')} if 'slider_arc_length' in fields else {}
            side = attach.qualified(sim, self.topic, side)
            attach.check_state(sim, **side)
            if fields:
                self._cable.prepare(**fields)
            if side:
                attach.write_state(sim, **side)
        elif pair == ('sph', 'rigid'):
            from neuron_sim.sph.core.step_sph import host as step_sph

            step_sph.write(sim, **fields)
        elif pair == ('fem', 'cloth'):
            from neuron_sim.coupling.deformable import step_fem_cloth

            loads = {}
            for name, value in fields.items():
                domain, _, key = name.partition('_')
                if domain not in pair or not key:
                    raise ValueError(f'coupling solver: {name!r} is not fem_<field> or cloth_<field>')
                loads.setdefault(domain, {})[key] = value
            for domain, values in loads.items():
                step_fem_cloth.set_load(sim, domain, **values)
        else:
            attach.write_state(sim, **attach.qualified(sim, self.topic, fields))

    def diverged(self):
        """Return the environments whose link diverged.

        The cable-rigid link keeps a cable grid of its own; the cloth-rigid and fem-rigid links keep the cloth
        and the FEM nodes in the link state, and the sph-rigid, mpm-rigid and pbd-rigid links the SPH particles,
        the MPM particles and the PBD nodes. The links with a coupling step that carry node sets in the link
        state (table ``_CARRIED``) are: cable-pbd (``cable_pbd_binding`` and its variant ``pbd_cable_anchor``),
        fem-cloth-cable, mpm-cable-rigid, sph-cable-rigid, cloth-pbd (``cloth_pbd_binding`` and its variant
        ``pbd_cloth_anchor``), sph-cloth, sph-cloth-rigid, sph-fem (and its variant ``sph_fem_wall``),
        sph-fem-rigid, sph-mpm-rigid, mpm-cloth-rigid and sph-pbd. The ``pbd_fem_interface`` term of joined
        pbd-fem reads the PBD and FEM states and its own carried multipliers.

        Returns
        -------
        ndarray of bool
            ``(env,)``. For the cable-rigid link: True where the link's cable holds a NaN or an Inf on a live
            cable; on cpu and simulator a body pose that is not finite holds a cable-rigid row too (it keeps its
            grid, ledger and slider coordinates and puts no load on its bodies), but is not named here. For a
            link with carried node sets: True where a node of one of its sets holds a NaN or an Inf in its
            position, velocity or carried load (padding nodes, whose ``valid`` is False, do not count), or, for
            ``pbd_cable_anchor`` and ``pbd_cloth_anchor``, where the kept anchor history holds a non-finite
            multiplier on a valid anchor, or, for ``cloth_pbd_binding``, where a valid node holds a
            non-finite inverse mass or a valid binding a non-finite multiplier. For the cloth-rigid link: True
            where a live cloth node (below the environment's ``cloth_count``) holds a NaN or an Inf in its
            position or velocity; for the fem-rigid link: where an FEM node does. These two links hold such an
            environment on cpu and simulator (it keeps its cloth or FEM state and puts no load on its bodies);
            on trainium their resident programs go on stepping it and put no load on its bodies whenever that
            load is not finite. A body pose that is not finite also holds the row in the step, but is not named
            here: it is the rigid state, not the link's. Such an environment does not stop the others: its link
            keeps its state as it is and puts no load on its bodies or its cable, and ``sim.reset`` of it
            recovers it. On trainium the cable-rigid link goes on stepping a diverged environment, so the bodies
            of that environment may take non-finite loads; the rigid step keeps one environment per partition
            there, so they stay in that environment, except through the matrix-engine transposes of a few
            contact kernels, which the chip has still to confirm. For the ``pbd_fem_interface`` term of joined
            pbd-fem: True where a valid PBD node holds a NaN or an Inf in its start position, position or
            velocity, an FEM node holds one in its position, velocity or start position, or a kept interface
            multiplier is not finite; the term holds such an environment (no tie, both sides kept as their
            advances left them) and ``sim.reset`` of it recovers it. For the sph-rigid link: True where a valid
            particle holds a NaN or an Inf in its position or velocity; for the mpm-rigid link: where a valid
            particle with a positive mass does; for the pbd-rigid link: where a valid PBD node holds one in its
            position, velocity or inverse mass, the PBD distance history a non-finite multiplier on a valid slot,
            or the kept link history a non-finite multiplier, weight, anchor or compliance on a valid link (on
            trainium: the same rule over the program's ``pr_*`` state). These three links hold such an
            environment on every device (it keeps its SPH, MPM or PBD state and puts no load on its bodies,
            which take the step without it), and so does a body pose that is not finite. On trainium the
            pbd-rigid program steps it as a disabled environment, keeps its nodes and histories, and shows its
            other outputs as a disabled row on cpu does (no load, -1 for ``pr_claimed_slot``). The sph-rigid
            and mpm-rigid programs commit, under a per-row flag, its SPH or MPM state as it was at the start of
            the step and its sample, contact and load outputs as zero (``contact_version`` does not advance),
            as cpu does.

        Raises
        ------
        NotImplementedError
            The coupling has no cable-rigid, cloth-rigid, fem-rigid, sph-rigid, mpm-rigid or pbd-rigid link, no
            link that carries node sets of its own and no ``pbd_fem_interface`` term.
        """
        if self._cable is not None:
            return self._cable.diverged()
        module = next((_CARRIED[item.binding.segment] for item in self._items if item.binding.segment in _CARRIED),
                      None)
        if self.pair in (('cloth', 'rigid'), ('fem', 'rigid')):
            # the cloth or FEM nodes of the link step (cloth_rigid_step.diverged, fem_rigid_step.diverged)
            from neuron_sim.coupling.cloth_rigid import cloth_rigid_step
            from neuron_sim.coupling.fem_rigid import fem_rigid_step

            module = cloth_rigid_step if self.pair == ('cloth', 'rigid') else fem_rigid_step
        elif self.pair in (('sph', 'rigid'), ('mpm', 'rigid'), ('pbd', 'rigid')):
            # the particles or nodes of the link step (sph_rigid_step.diverged, mpm_rigid_step.diverged,
            # pbd_rigid_step.diverged, which also reads the trainium program's pr_* state)
            from neuron_sim.coupling.mpm_rigid import mpm_rigid_step
            from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
            from neuron_sim.coupling.sph_rigid import sph_rigid_step

            module = {'sph': sph_rigid_step, 'mpm': mpm_rigid_step, 'pbd': pbd_rigid_step}[self.pair[0]]
        interface = any(item.binding.segment == 'pbd_fem_interface_start' for item in self._items)
        if module is None and not interface:
            raise NotImplementedError('coupling solver: diverged() is kept by the cable-rigid, cloth-rigid, '
                                      'fem-rigid, sph-rigid, mpm-rigid and pbd-rigid links, by the links that '
                                      'carry node sets of their own: cable-pbd '
                                      '(and pbd_cable_anchor), fem-cloth-cable, mpm-cable-rigid, sph-cable-rigid, '
                                      'cloth-pbd (and pbd_cloth_anchor), sph-cloth, sph-cloth-rigid, sph-fem (and '
                                      'sph_fem_wall), sph-fem-rigid, sph-mpm-rigid, mpm-cloth-rigid and sph-pbd, and '
                                      'by the pbd_fem_interface term of joined pbd-fem')
        state = step_extension.read_state(self._sim, self.topic)
        result = np.zeros(self._sim._data.nenv, bool)
        if module is not None:
            result |= np.asarray(module.diverged(state), bool)
        if interface:
            result |= np.asarray(pbd_fem_interface.diverged(self._sim, state), bool)
        return result

    def reset(self, env_ids=None):
        """Restore environments to their initial state, the declared link state included.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.

        Raises
        ------
        ValueError
            No link has a coupling step; reset the joined topics instead.
        NotImplementedError
            The link is fem-cloth, whose fields have no initial snapshot.
        """
        if self.pair is None:
            raise ValueError("coupling solver: the links join attached topics; reset through sim.solver(<topic>) "
                             "or sim.reset, which also restores the state of their terms")
        if self.pair == ('fem', 'cloth'):
            raise NotImplementedError('coupling solver: reset is not available for the fem-cloth link; '
                                      'its fields have no initial snapshot')
        step_extension.reset(self._sim, env_ids)
