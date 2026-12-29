"""Cloth options and solver handle: the float32 cloth advance over a packed snapshot.

``Options(panel, state, **material)`` declares the advance of a cloth model over a matching snapshot;
``material`` takes the parameters of ``cloth_step_entry.host.bind_material`` and ``dt`` defaults to the rigid
timestep. ``sim.solver('cloth')`` reads the declared fields, writes the optional state fields and, on
Trainium, writes positions and resets environments.

What can be switched on (``cpu`` and ``simulator`` devices; the glue is in ``neuron_sim/cloth/wiring``). The
operators of the terms and variants run on the Sim's device: on ``cpu`` their NumPy references, on ``simulator`` and
``trainium`` their kernels. A step variant runs the wired cloth step on the host. Without one, the step that takes
the force the terms add to ``cloth_applied_force`` runs the kernels of the resident cloth program: on ``trainium``
in the resident batch, on ``simulator`` launched on the step's host arrays, so the two give the same bits. On
``trainium`` the terms that only add force to ``cloth_applied_force`` or write the optional fields run too (the load
terms, the thermal terms, the chamber and seam terms that write optional fields only): the resident cloth program
takes the added force and carries the optional fields, both allocated only when a selected term needs them. The
step variants and the terms that write the cloth state the step owns are refused there:

- ``Options(membrane=...)``: ``'orthotropic'`` (cloth_orthotropic), ``'tension_field'`` (cloth_orthotropic
  through cloth_tension_field), ``'prestress'`` (cloth_prestress), ``'plastic_metric'``
  (cloth_plastic_metric, writes ``plastic_stretch``), ``'cyclic_damage'`` (cloth_cyclic_damage, writes
  ``previous``, ``direction``, ``reversal``, ``damage``), ``'laminate'`` (cloth_laminate, also replaces the
  crease force), ``'thermal_metric'`` (cloth_thermal_metric, reads ``cloth_temperature``),
  ``'thermal_relaxation'`` (cloth_thermal_relaxation, reads ``cloth_temperature``, writes
  ``cloth_relaxation_history``), ``'hygrostrain'`` (cloth_hygrostrain, reads ``cloth_face_water``),
  ``'hygro_seam'`` (cloth_hygro_seam, reads ``cloth_face_water``, adds seam bending springs) in place of
  the SVK membrane.
- ``Options(bending=...)``: ``'directional'`` (cloth_directional_bend) or ``'thermal'`` (cloth_thermal_bend,
  reads ``cloth_temperature`` and ``cloth_temperature_back``) in place of the crease hinge force.
- ``Options(terms=(ops.Use('cloth_membrane_damping', stretch=..., shear=...),))``: viscous membrane
  damping added to the node force before each step.
- Thermal terms, run after each step on the advanced state and written to ``cloth_temperature``:
  ``cloth_dissipation_heat`` (membrane damping work), ``cloth_forced_convection`` (wind),
  ``cloth_heat_diffusion`` (in-plane conduction), ``cloth_radiative_heat`` (grey-body radiation),
  ``cloth_porous_heat`` (air through the fabric) and ``cloth_plastic_heat`` (plastic work; also writes
  ``cloth_plastic_strain``). They need the initial ``cloth_temperature`` and, except heat diffusion,
  ``cloth_heat_capacity`` in ``Options(fields=...)``; they also run on the ``sim`` device.
- Moisture terms: ``cloth_evaporation`` (after; dries ``cloth_water`` and cools ``cloth_temperature``),
  ``cloth_moisture_enthalpy`` (after; wicks ``cloth_water`` along the edges with its heat),
  ``cloth_seam_water`` (before; water across breakable stitches, ``cloth_stitch_damage``, swelling force),
  ``cloth_moisture_mass`` (before; ``cloth_face_water`` between faces, wet node ``mass`` and its weight),
  ``cloth_moisture_transport`` (before; ``cloth_face_water`` across edges, swelling force). The before
  terms add their force to ``cloth_applied_force``; all of them run on the ``cpu`` and ``simulator`` devices.
- ``Options(stitch=...)``: ``'mixed'`` (cloth_mixed_seam_damage: opening, slip and fold damage the
  stitches, history in ``seam_damage``) or ``'sliding'`` (cloth_sliding_seam: stitches slide with
  friction along a rail, writes ``cloth_slip``) in place of the stitch damage advance.
- ``Options(stitch='sliding', friction_heat=True)``: cloth_seam_friction_heat, the friction work of the
  sliding stitches in each step added to ``cloth_temperature`` (needs ``cloth_temperature`` and
  ``cloth_heat_capacity`` in ``Options(fields=...)``).
- Chamber and seam terms (``cpu`` and ``simulator`` devices; their force goes to ``cloth_applied_force``):
  ``cloth_chamber_exchange`` (before; isothermal gas ``cloth_gas`` between closed chambers),
  ``cloth_chamber_energy`` (before; gas mass ``cloth_gas`` and energy ``cloth_gas_energy`` of an ideal gas
  with constants ``gas_constant`` and ``cv``, volume work since the last step from
  ``cloth_previous_position``), ``cloth_seam_vent`` (after; gas through failed stitches),
  ``cloth_seam_rotation`` (before; twist springs across seams, ``cloth_seam_angle``) and
  ``cloth_zip_seam`` (before; zipper stitches closed by ``cloth_zip_progress``, ``cloth_zip_closure``).
  The chamber terms need the initial ``cloth_gas`` (and ``cloth_gas_energy``) in ``Options(fields=...)``.
  ``cloth_chamber_energy`` keeps a gas mass in ``cloth_gas`` where the other two keep the amount pV, so it
  is not combined with ``cloth_chamber_exchange`` or ``cloth_seam_vent``. With ``cloth_chamber_exchange``
  and ``cloth_seam_vent`` together, the vent writes ``cloth_gas`` only and the exchange adds the pressure
  load of the gas before each step, so the shell carries one pressure load per step.
- ``cloth_seam_heat`` (after): conduction across the stitched seams, written to ``cloth_temperature``; needs
  ``cloth_temperature`` and ``cloth_heat_capacity``; also runs on the ``sim`` device.
- ``cloth_strain_limit`` (after): projects the advanced positions to warp and weft stretch bounds and
  corrects the velocities; no optional field, runs on the ``cpu`` and ``simulator`` devices. On trainium the step owns
  ``position`` and ``velocity``, so attach raises ``NotImplementedError``.
- ``Options(integrator='implicit')``: cloth_membrane_implicit, a linearly implicit membrane step, in place
  of the SVK membrane and the explicit node update.
- Load terms, run before each step and added to ``cloth_applied_force`` (``cpu`` and ``simulator`` devices):
  ``cloth_bend_damping`` (viscous damping of the hinge angle rate), ``cloth_edge_band`` (springs, dampers
  and preload along the boundary loops), ``cloth_hydrostatic`` (liquid pressure on either side),
  ``cloth_mass_load`` (body force of a lumped areal density and traction; the node ``mass`` is unchanged),
  ``cloth_permeability`` (airflow through porous cloth) and ``cloth_pressure`` (internal pressure of closed
  shells).
- Tools: ``sim.tool('cloth_restart')`` saves the cloth step state and ``sim.tool('cloth_restart',
  saved=...)`` restores it (on every device; on trainium the restored rows are stored as ``reset`` stores them);
  ``sim.tool('cloth_shard_layout', shards=...)`` plans byte copies of the cloth
  state between resident batches; ``sim.tool('scene_cloth_chambers', chambers=...)`` compiles chamber
  declarations against the cloth model (the constants of the chamber terms). The first two cover the base
  cloth state only.

Variants and terms that use warp/weft coordinates need ``Options(uv=...)``; variant parameters go in
``Options(parameters={operator: {...}})``. ``TERM_STATE`` lists, for each row, the ``Options`` fields it needs
besides its own selection.
"""

from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.core import cloth_step_state, step_cloth
from neuron_sim.cloth.core.cloth_step_entry import reference as cloth_step_entry_reference
from neuron_sim.cloth.wiring import (_glue, cloth_bend_damping, cloth_chamber_energy, cloth_chamber_exchange,
                                     cloth_cyclic_damage, cloth_directional_bend, cloth_dissipation_heat,
                                     cloth_edge_band, cloth_evaporation, cloth_forced_convection,
                                     cloth_heat_diffusion, cloth_hydrostatic, cloth_hygro_seam, cloth_hygrostrain,
                                     cloth_laminate, cloth_mass_load, cloth_membrane_damping,
                                     cloth_membrane_implicit, cloth_mixed_seam_damage, cloth_moisture_enthalpy,
                                     cloth_moisture_mass, cloth_moisture_transport, cloth_orthotropic,
                                     cloth_permeability, cloth_plastic_heat, cloth_plastic_metric, cloth_porous_heat,
                                     cloth_pressure, cloth_prestress, cloth_radiative_heat, cloth_restart,
                                     cloth_seam_friction_heat, cloth_seam_heat, cloth_seam_rotation,
                                     cloth_seam_vent, cloth_seam_water,
                                     cloth_shard_layout, cloth_sliding_seam, cloth_strain_limit, cloth_tension_field,
                                     cloth_thermal_bend, cloth_thermal_metric, cloth_thermal_relaxation,
                                     cloth_zip_seam, scene_cloth_chambers)
from neuron_sim.errors import OptionsError
from neuron_sim.runtime import attach, plan, step_extension
from neuron_sim.runtime.attach import Attachment, Stage

__all__ = ['OPERATORS', 'TERM_STATE', 'Options', 'Solver']

_KINDS = {'int': np.int32, 'bool': np.bool_}


def _cast(name, value, dtype):
    """``value`` as an array of ``dtype``; a value an integer or boolean field cannot hold exactly is refused.

    A real value with a fraction, or one that is not finite, is not cut to an integer, and a value outside the
    integer type's range does not wrap: both raise ValueError. A boolean field takes 0 and 1 only.
    """
    dtype = np.dtype(dtype)
    array = np.asarray(value)
    if dtype.kind in 'iub' and array.dtype.kind in 'fc':
        if array.dtype.kind == 'c':
            if np.any(array.imag != 0):
                raise ValueError(f'cloth solver: {name}: expected {dtype} values, got complex values')
            array = array.real
        if not np.all(np.isfinite(array)) or np.any(array != np.trunc(array)):
            raise ValueError(f'cloth solver: {name}: expected {dtype} values, got values with a fraction or not '
                             'finite')
    if dtype.kind in 'iu' and array.dtype.kind in 'iuf' and array.size:
        info = np.iinfo(dtype)
        if array.min() < info.min or array.max() > info.max:
            raise ValueError(f'cloth solver: {name}: values outside the range of {dtype}')
    if dtype.kind == 'b' and array.dtype.kind != 'b' and np.any((array != 0) & (array != 1)):
        raise ValueError(f'cloth solver: {name}: expected 0 or 1 for a {dtype} field')
    return np.asarray(array, dtype)


OPERATORS = {
    'cloth_aero_load': Stage('step'),
    'cloth_batch_state': Stage('step'),
    'cloth_crease_history': Stage('step'),
    'cloth_node_step': Stage('step'),
    'cloth_resident': Stage('step'),
    'cloth_seam': Stage('step'),
    'cloth_seam_damage': Stage('step'),
    'cloth_step_entry': Stage('step'),
    'cloth_step_state': Stage('step'),
    'cloth_tear_topology': Stage('step'),
    'step_cloth': Stage('step'),
    'surface_green_strain': Stage('step'),
    'surface_tangent_green_strain': Stage('step'),
    'surface_triangle_deformation': Stage('step'),
    'cloth_attachment': Stage(
        'standalone', reason='runs inside a step only through the cloth-rigid coupling, not the cloth advance'),
    'cloth_bend_damping': Stage(
        'before', reads={'position': 'state.position', 'velocity': 'state.velocity', 'hinges': 'state.hinges',
                         'hinge_id': 'state.hinge_id', 'active': 'state.active', 'fixed': 'state.fixed',
                         'count': 'state.count', 'total': 'state.cloth_applied_force', 'damping': 'const.damping',
                         'device': 'device'},
        writes={'total': 'state.cloth_applied_force'}, constants=('damping',), entry=cloth_bend_damping.run),
    'cloth_chamber_energy': Stage(
        'before', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'previous': 'state.cloth_previous_position', 'position': 'state.position',
                        'gas': 'state.cloth_gas', 'energy': 'state.cloth_gas_energy',
                        'total': 'state.cloth_applied_force'},
        writes={'gas': 'state.cloth_gas', 'energy': 'state.cloth_gas_energy',
                'previous': 'state.cloth_previous_position', 'total': 'state.cloth_applied_force'},
        constants=('sides', 'openings', 'heat', 'conductance', 'external_pressure', 'external_temperature',
                   'gas_constant', 'cv'),
        entry=cloth_chamber_energy.run),
    'cloth_chamber_exchange': Stage(
        'before', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                         'position': 'state.position', 'gas': 'state.cloth_gas',
                         'total': 'state.cloth_applied_force'},
        writes={'gas': 'state.cloth_gas', 'total': 'state.cloth_applied_force'},
        constants=('sides', 'openings', 'conductance', 'external_pressure'), entry=cloth_chamber_exchange.run),
    'cloth_cyclic_damage': Stage('step', option='membrane', value='cyclic_damage', entry=cloth_cyclic_damage.step),
    'cloth_directional_bend': Stage('step', option='bending', value='directional', entry=cloth_directional_bend.step),
    'cloth_dissipation_heat': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'position': 'state.position', 'velocity': 'state.velocity',
                        'temperature': 'state.cloth_temperature', 'heat_capacity': 'state.cloth_heat_capacity'},
        writes={'temperature': 'state.cloth_temperature'},
        constants=('warp', 'weft', 'shear', 'reference_temperature', 'alpha_warp', 'alpha_weft'),
        entry=cloth_dissipation_heat.run),
    'cloth_edge_band': Stage(
        'before', reads={'sim': 'sim', 'position': 'state.position', 'velocity': 'state.velocity',
                         'faces': 'state.faces', 'node_id': 'state.node_id', 'fixed': 'state.fixed',
                         'count': 'state.count', 'total': 'state.cloth_applied_force',
                         'stiffness': 'const.stiffness', 'damping': 'const.damping',
                         'pretension': 'const.pretension'},
        writes={'total': 'state.cloth_applied_force'}, constants=('stiffness', 'damping', 'pretension'),
        entry=cloth_edge_band.run),
    'cloth_evaporation': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'position': 'state.position', 'water': 'state.cloth_water',
                        'temperature': 'state.cloth_temperature', 'heat_capacity': 'state.cloth_heat_capacity'},
        writes={'water': 'state.cloth_water', 'temperature': 'state.cloth_temperature'},
        constants=('humidity', 'transfer', 'latent_heat'), entry=cloth_evaporation.run),
    'cloth_forced_convection': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'position': 'state.position', 'velocity': 'state.velocity',
                        'temperature': 'state.cloth_temperature', 'heat_capacity': 'state.cloth_heat_capacity'},
        writes={'temperature': 'state.cloth_temperature'},
        constants=('wind', 'ambient', 'still_coeff', 'speed_coeff'), entry=cloth_forced_convection.run),
    'cloth_full_step': Stage(
        'standalone', reason='the cloth advance reuses its membrane term only, never the whole step'),
    'cloth_heat_diffusion': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'temperature': 'state.cloth_temperature'},
        writes={'temperature': 'state.cloth_temperature'},
        constants=('warp', 'weft', 'thickness', 'heat_capacity'), entry=cloth_heat_diffusion.run),
    'cloth_hinge_bending': Stage(
        'standalone', reason='the cloth advance reuses its angle wrap only, never the hinge force'),
    'cloth_hydrostatic': Stage(
        'before', reads={'position': 'state.position', 'faces': 'state.faces', 'face_id': 'state.face_id',
                         'fixed': 'state.fixed', 'count': 'state.count', 'total': 'state.cloth_applied_force',
                         'level_minus': 'const.level_minus', 'level_plus': 'const.level_plus',
                         'density_minus': 'const.density_minus', 'density_plus': 'const.density_plus',
                         'gravity': 'const.gravity', 'device': 'device'},
        writes={'total': 'state.cloth_applied_force'},
        constants=('level_minus', 'level_plus', 'density_minus', 'density_plus', 'gravity'),
        entry=cloth_hydrostatic.run),
    'cloth_hygro_seam': Stage('step', option='membrane', value='hygro_seam', entry=cloth_hygro_seam.step),
    'cloth_hygrostrain': Stage('step', option='membrane', value='hygrostrain', entry=cloth_hygrostrain.step),
    'cloth_laminate': Stage('step', option='membrane', value='laminate', entry=cloth_laminate.step),
    'cloth_mass_load': Stage(
        'before', reads={'sim': 'sim', 'position': 'state.position', 'faces': 'state.faces',
                         'face_id': 'state.face_id', 'node_id': 'state.node_id', 'fixed': 'state.fixed',
                         'count': 'state.count', 'total': 'state.cloth_applied_force', 'density': 'const.density',
                         'acceleration': 'const.acceleration', 'traction': 'const.traction'},
        writes={'total': 'state.cloth_applied_force'}, constants=('density', 'acceleration', 'traction'),
        entry=cloth_mass_load.run),
    'cloth_membrane_damping': Stage(
        'before', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                         'position': 'state.position', 'velocity': 'state.velocity',
                         'total': 'state.cloth_applied_force'},
        writes={'total': 'state.cloth_applied_force'}, constants=('stretch', 'shear'),
        entry=cloth_membrane_damping.run),
    'cloth_membrane_implicit': Stage(
        'step', option='integrator', value='implicit', entry=cloth_membrane_implicit.step),
    'cloth_mixed_seam_damage': Stage('step', option='stitch', value='mixed', entry=cloth_mixed_seam_damage.step),
    'cloth_moisture_enthalpy': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'node_id': 'state.node_id', 'faces': 'state.faces',
                        'water': 'state.cloth_water', 'temperature': 'state.cloth_temperature'},
        writes={'water': 'state.cloth_water', 'temperature': 'state.cloth_temperature'},
        constants=('dry_mass', 'dry_heat_capacity', 'water_specific_heat', 'conductance'),
        entry=cloth_moisture_enthalpy.run),
    'cloth_moisture_mass': Stage(
        'before', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                         'mass': 'state.mass', 'fixed': 'state.fixed', 'water': 'state.cloth_face_water',
                         'total': 'state.cloth_applied_force'},
        writes={'water': 'state.cloth_face_water', 'mass': 'state.mass', 'total': 'state.cloth_applied_force'},
        constants=('adjacency', 'reference_area', 'dry_mass', 'capacity', 'flux', 'conductance', 'gravity'),
        entry=cloth_moisture_mass.run),
    'cloth_moisture_transport': Stage(
        'before', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                         'position': 'state.position', 'fixed': 'state.fixed', 'boundary': 'state.boundary',
                         'water': 'state.cloth_face_water', 'total': 'state.cloth_applied_force'},
        writes={'water': 'state.cloth_face_water', 'total': 'state.cloth_applied_force'},
        constants=('capacity', 'dry_mass', 'conductance', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear'),
        entry=cloth_moisture_transport.run),
    'cloth_orthotropic': Stage('step', option='membrane', value='orthotropic', entry=cloth_orthotropic.step),
    'cloth_permeability': Stage(
        'before', reads={'position': 'state.position', 'velocity': 'state.velocity', 'faces': 'state.faces',
                         'face_id': 'state.face_id', 'fixed': 'state.fixed', 'count': 'state.count',
                         'total': 'state.cloth_applied_force', 'pressure_minus': 'const.pressure_minus',
                         'pressure_plus': 'const.pressure_plus', 'flow_minus': 'const.flow_minus',
                         'flow_plus': 'const.flow_plus', 'porosity': 'const.porosity',
                         'impedance': 'const.impedance', 'device': 'device'},
        writes={'total': 'state.cloth_applied_force'},
        constants=('pressure_minus', 'pressure_plus', 'flow_minus', 'flow_plus', 'porosity', 'impedance'),
        entry=cloth_permeability.run),
    'cloth_plastic_heat': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'position': 'state.position', 'temperature': 'state.cloth_temperature',
                        'heat_capacity': 'state.cloth_heat_capacity', 'plastic_strain': 'state.cloth_plastic_strain'},
        writes={'temperature': 'state.cloth_temperature', 'plastic_strain': 'state.cloth_plastic_strain'},
        constants=('stiffness', 'yield_strain', 'heat_fraction'), entry=cloth_plastic_heat.run),
    'cloth_plastic_metric': Stage('step', option='membrane', value='plastic_metric', entry=cloth_plastic_metric.step),
    'cloth_porous_heat': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'position': 'state.position', 'temperature': 'state.cloth_temperature',
                        'heat_capacity': 'state.cloth_heat_capacity'},
        writes={'temperature': 'state.cloth_temperature'},
        constants=('pressure_minus', 'pressure_plus', 'temperature_minus', 'temperature_plus', 'porosity',
                   'impedance', 'volumetric_heat_capacity', 'effectiveness'), entry=cloth_porous_heat.run),
    'cloth_pressure': Stage(
        'before', reads={'position': 'state.position', 'faces': 'state.faces', 'count': 'state.count',
                         'total': 'state.cloth_applied_force', 'reference_volume': 'const.reference_volume',
                         'coefficient': 'const.coefficient', 'external_pressure': 'const.external_pressure',
                         'device': 'device'},
        writes={'total': 'state.cloth_applied_force'},
        constants=('reference_volume', 'coefficient', 'external_pressure'), entry=cloth_pressure.run),
    'cloth_prestress': Stage('step', option='membrane', value='prestress', entry=cloth_prestress.step),
    'cloth_radiative_heat': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'position': 'state.position', 'temperature': 'state.cloth_temperature',
                        'heat_capacity': 'state.cloth_heat_capacity'},
        writes={'temperature': 'state.cloth_temperature'},
        constants=('emissivity', 'radiation_temperature'), entry=cloth_radiative_heat.run),
    'cloth_restart': Stage('tool', reads={'sim': 'sim'}, entry=cloth_restart.run),
    'cloth_seam_friction_heat': Stage(
        'step', option='friction_heat', value=True, entry=cloth_seam_friction_heat.step),
    'cloth_seam_heat': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'seam_id': 'state.seam_id',
                        'seam_edges': 'state.seam_edges', 'seam_active': 'state.seam_active',
                        'temperature': 'state.cloth_temperature', 'heat_capacity': 'state.cloth_heat_capacity'},
        writes={'temperature': 'state.cloth_temperature'}, constants=('length', 'resistance'),
        entry=cloth_seam_heat.run),
    'cloth_seam_rotation': Stage(
        'before', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                         'seam_id': 'state.seam_id', 'seam_active': 'state.seam_active',
                         'position': 'state.position', 'velocity': 'state.velocity', 'fixed': 'state.fixed',
                         'angle': 'state.cloth_seam_angle', 'total': 'state.cloth_applied_force'},
        writes={'angle': 'state.cloth_seam_angle', 'total': 'state.cloth_applied_force'},
        constants=('stiffness', 'damping'), entry=cloth_seam_rotation.run),
    'cloth_seam_vent': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'seam_id': 'state.seam_id', 'seam_edges': 'state.seam_edges', 'position': 'state.position',
                        'gas': 'state.cloth_gas', 'damage': 'state.seam_damage',
                        'total': 'state.cloth_applied_force'},
        writes={'gas': 'state.cloth_gas', 'total': 'state.cloth_applied_force'},
        constants=('sides', 'openings', 'width', 'permeability', 'external_pressure'), entry=cloth_seam_vent.run),
    'cloth_seam_water': Stage(
        'before', reads={'sim': 'sim', 'count': 'state.count', 'node_id': 'state.node_id', 'face_id': 'state.face_id',
                         'faces': 'state.faces', 'position': 'state.position', 'fixed': 'state.fixed',
                         'water': 'state.cloth_water', 'damage': 'state.cloth_stitch_damage',
                         'total': 'state.cloth_applied_force'},
        writes={'water': 'state.cloth_water', 'damage': 'state.cloth_stitch_damage',
                'total': 'state.cloth_applied_force'},
        constants=('pairs', 'density', 'capacity', 'conductance', 'damage_rate', 'alpha_warp', 'alpha_weft', 'warp',
                   'weft', 'shear'),
        entry=cloth_seam_water.run),
    'cloth_shard_layout': Stage('tool', reads={'sim': 'sim'}, entry=cloth_shard_layout.run),
    'cloth_sliding_seam': Stage('step', option='stitch', value='sliding', entry=cloth_sliding_seam.step),
    'cloth_strain_limit': Stage(
        'after', reads={'sim': 'sim', 'count': 'state.count', 'face_id': 'state.face_id', 'faces': 'state.faces',
                        'position': 'state.position', 'velocity': 'state.velocity', 'mass': 'state.mass',
                        'fixed': 'state.fixed'},
        writes={'position': 'state.position', 'velocity': 'state.velocity'},
        constants=('lower', 'upper', 'iterations'), entry=cloth_strain_limit.run),
    'cloth_tension_field': Stage('step', option='membrane', value='tension_field', entry=cloth_tension_field.step),
    'cloth_thermal_bend': Stage('step', option='bending', value='thermal', entry=cloth_thermal_bend.step),
    'cloth_thermal_metric': Stage('step', option='membrane', value='thermal_metric', entry=cloth_thermal_metric.step),
    'cloth_thermal_relaxation': Stage(
        'step', option='membrane', value='thermal_relaxation', entry=cloth_thermal_relaxation.step),
    'cloth_zip_seam': Stage(
        'before', reads={'sim': 'sim', 'count': 'state.count', 'node_id': 'state.node_id',
                         'position': 'state.position', 'velocity': 'state.velocity', 'fixed': 'state.fixed',
                         'closure': 'state.cloth_zip_closure', 'progress': 'state.cloth_zip_progress',
                         'total': 'state.cloth_applied_force'},
        writes={'closure': 'state.cloth_zip_closure', 'total': 'state.cloth_applied_force'},
        constants=('lines', 'lengths', 'samples', 'bounds', 'stiffness', 'damping'), entry=cloth_zip_seam.run),
    'scene_cloth_chambers': Stage('tool', reads={'sim': 'sim'}, entry=scene_cloth_chambers.run),
}

# Operator -> the Options fields its row needs besides its own selection (the docs catalogue reads this
# table): ``uv`` for the rows of ``_glue.UV``; ``fields`` for the rows that read an optional state field with
# no default (``cloth_temperature``, ``cloth_heat_capacity``, ``cloth_gas``, ``cloth_gas_energy``, given in
# ``Options(fields=...)``); ``parameters`` for every step variant (each declares ``REQUIRED`` parameters); and
# ``stitch`` for the friction heat, which heats sliding stitches only (``stitch='sliding'``).
TERM_STATE = {
    'cloth_chamber_energy': ('fields',),
    'cloth_chamber_exchange': ('fields',),
    'cloth_cyclic_damage': ('uv', 'parameters'),
    'cloth_directional_bend': ('uv', 'parameters'),
    'cloth_dissipation_heat': ('uv', 'fields'),
    'cloth_evaporation': ('fields',),
    'cloth_forced_convection': ('fields',),
    'cloth_heat_diffusion': ('uv', 'fields'),
    'cloth_hygro_seam': ('uv', 'parameters'),
    'cloth_hygrostrain': ('uv', 'parameters'),
    'cloth_laminate': ('parameters',),
    'cloth_membrane_damping': ('uv',),
    'cloth_membrane_implicit': ('uv', 'parameters'),
    'cloth_mixed_seam_damage': ('parameters',),
    'cloth_moisture_enthalpy': ('fields',),
    'cloth_moisture_transport': ('uv',),
    'cloth_orthotropic': ('uv', 'parameters'),
    'cloth_plastic_heat': ('uv', 'fields'),
    'cloth_plastic_metric': ('uv', 'parameters'),
    'cloth_porous_heat': ('fields',),
    'cloth_prestress': ('uv', 'parameters'),
    'cloth_radiative_heat': ('fields',),
    'cloth_seam_friction_heat': ('stitch', 'parameters', 'fields'),
    'cloth_seam_heat': ('fields',),
    'cloth_seam_vent': ('fields',),
    'cloth_seam_water': ('uv',),
    'cloth_sliding_seam': ('parameters',),
    'cloth_strain_limit': ('uv',),
    'cloth_tension_field': ('uv', 'parameters'),
    'cloth_thermal_bend': ('uv', 'parameters', 'fields'),
    'cloth_thermal_metric': ('uv', 'parameters', 'fields'),
    'cloth_thermal_relaxation': ('uv', 'parameters', 'fields'),
}

# Step rows whose TERM_STATE fields take one fixed value: the refusal of such a row in ``terms`` prints it.
_FIXED = MappingProxyType({'cloth_seam_friction_heat': MappingProxyType({'stitch': 'sliding'})})


def _step_call(item):
    """The refusal of a step row given in ``terms``, with the whole ``Options`` call that selects it (its own
    option, the fixed values of ``_FIXED`` and ``<field>=...`` for the other ``TERM_STATE`` fields), or None
    when ``item`` is not such a row."""
    name = item.name if isinstance(item, ops.Use) else item
    if not isinstance(name, str):
        return None
    try:
        name = ops.get(name).name
    except ops.MissingOperator:
        return None
    stage = OPERATORS.get(name)
    if stage is None or stage.mode != 'step' or stage.option is None or stage.option == 'links':
        return None
    fixed = _FIXED.get(name, {})
    settings = [f'{stage.option}={stage.value!r}', *(f'{field}={value!r}' for field, value in fixed.items()),
                *(f'{field}=...' for field in TERM_STATE.get(name, ()) if field not in fixed)]
    return f'cloth Options.terms: {name!r} runs inside the step; select it with Options({", ".join(settings)})'


# Operators that take one timestep for every node (``_glue.timestep``); the second set needs it positive.
_ONE_TIMESTEP = frozenset({
    'cloth_chamber_energy', 'cloth_chamber_exchange', 'cloth_dissipation_heat', 'cloth_evaporation',
    'cloth_forced_convection', 'cloth_heat_diffusion', 'cloth_membrane_implicit', 'cloth_moisture_enthalpy',
    'cloth_moisture_mass', 'cloth_moisture_transport', 'cloth_porous_heat', 'cloth_radiative_heat',
    'cloth_seam_friction_heat', 'cloth_seam_heat', 'cloth_seam_vent', 'cloth_seam_water', 'cloth_strain_limit',
    'cloth_thermal_relaxation',
})
_POSITIVE_TIMESTEP = frozenset({'cloth_membrane_implicit', 'cloth_strain_limit'})


def _check_timestep(selection, rows, dt):
    """Refuse at attach a frozen ``dt`` the selected step variants and terms would refuse in the step: one value
    per node for an operator that takes one timestep, a zero or non-finite one for ``cloth_strain_limit`` and
    ``integrator='implicit'``."""
    users = [name for name in dict.fromkeys((*selection.values(), *(name for name, _, _ in rows)))
             if name in _ONE_TIMESTEP]
    if not users:
        return
    values = np.unique(np.asarray(dt))
    if values.size != 1:
        raise OptionsError(f'cloth Options.material: {", ".join(users)} {"takes" if len(users) == 1 else "take"} one '
                           'timestep '
                           f'for every node; dt has {values.size} different values')
    positive = [name for name in users if name in _POSITIVE_TIMESTEP]
    if positive and not (np.isfinite(values[0]) and values[0] > 0):
        raise OptionsError(f'cloth Options.material: {", ".join(positive)} '
                           f'{"needs" if len(positive) == 1 else "need"} a '
                           f'positive finite timestep; dt = {values[0]!r}')


def _resolve(terms):
    """``attach.resolve`` over ``OPERATORS``; a step row is refused with the whole ``Options`` call that
    selects it (``_step_call``), so following the message attaches."""
    from neuron_sim.errors import OptionsError

    for item in terms:
        try:
            attach.resolve('cloth', OPERATORS, (item,))
        except ValueError:
            message = _step_call(item)
            if message is None:
                raise
            raise OptionsError(message) from None
    return attach.resolve('cloth', OPERATORS, terms)


def _refuse_repeated(rows):
    """Refuse a ``before`` or ``after`` term listed more than once when it keeps state of its own.

    A term that writes only ``cloth_applied_force`` adds a load, so two copies (two loads) are fine. Any other
    term keeps its state in cloth fields that hold one copy: a second copy would share them (one zipper's
    closure overwritten by the other's, the wet weight or the chamber exchange applied twice)."""
    names = [name for name, stage, _ in rows if stage.mode in ('before', 'after') and any(
        target.startswith('state.') and target.partition('.')[2] != _glue.APPLIED for target in stage.writes.values())]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise OptionsError(f'cloth Options.terms: {", ".join(repeated)} {"is" if len(repeated) == 1 else "are"} '
                           'listed more '
                           'than once in terms; the state fields of a term hold one copy, so give one ops.Use per term')


@dataclass(frozen=True, init=False)
class Options:
    """Cloth advance of one material model.

    panel          the cloth model (``cloth_step_state.bind``) with node capacity.
    state          a float32 snapshot of that model with one row per environment.
    material       keyword parameters of ``cloth_step_entry.host.bind_material``; ``dt`` defaults to the rigid timestep.
    terms          operator names (or ``ops.Use`` values) of the ``before``, ``after`` and ``reset`` rows
                   of ``OPERATORS`` that run with the cloth advance: ``cloth_membrane_damping``,
                   ``cloth_seam_water``, ``cloth_moisture_mass``, ``cloth_moisture_transport`` (before);
                   ``cloth_dissipation_heat``, ``cloth_forced_convection``, ``cloth_heat_diffusion``,
                   ``cloth_radiative_heat``, ``cloth_porous_heat``, ``cloth_plastic_heat``,
                   ``cloth_evaporation``, ``cloth_moisture_enthalpy`` (after);
                   ``cloth_chamber_exchange``, ``cloth_chamber_energy``, ``cloth_seam_rotation``,
                   ``cloth_zip_seam`` (before); ``cloth_seam_vent`` (after);
                   ``cloth_seam_heat``, ``cloth_strain_limit`` (after);
                   ``cloth_bend_damping``, ``cloth_edge_band``, ``cloth_hydrostatic``, ``cloth_mass_load``,
                   ``cloth_permeability``, ``cloth_pressure`` (before).
    uv             static warp/weft coordinates, (V, 2) per material vertex or (F, 3, 2) per material face
                   corner; needed by the variants and terms that measure strain along warp and weft.
    membrane       ``'svk'`` (default), ``'orthotropic'``, ``'tension_field'``, ``'prestress'``,
                   ``'plastic_metric'``, ``'cyclic_damage'``, ``'laminate'``, ``'thermal_metric'``,
                   ``'thermal_relaxation'``, ``'hygrostrain'`` or ``'hygro_seam'``: the membrane force of
                   the step.
    bending        ``'crease'`` (default), ``'directional'`` or ``'thermal'``: the hinge force of the step.
    stitch         ``'damage'`` (default), ``'mixed'`` or ``'sliding'``: the stitch force of the step.
    friction_heat  ``True`` adds the friction work of the sliding stitches to ``cloth_temperature``
                   (cloth_seam_friction_heat; needs ``stitch='sliding'``).
    integrator     ``'explicit'`` (default) or ``'implicit'`` (cloth_membrane_implicit, which brings its
                   own membrane: keep ``membrane='svk'``): the node update of the step.
    parameters     keyword parameters of the selected variants, by operator name, e.g.
                   ``{'cloth_orthotropic': dict(warp=..., weft=..., shear=...)}``.
    fields         initial values of the optional state fields the selection declares, by field name:
                   a scalar, an array in material order, or an array with one row per environment.

    A variant other than the default runs in the wired step, on the host, on the cpu and simulator devices. The
    force of a term that adds force (to ``cloth_applied_force``) is taken by the cloth step: without a variant that
    step runs the kernels of the resident cloth program on the simulator and on trainium (which then carries that
    field in the resident batch) and its NumPy reference on cpu; the optional fields of the terms (temperatures,
    water, gas and the like) are carried in the resident batch on trainium, allocated only when a selected term
    needs them. The terms and the variants run their operators on the Sim's device: on cpu the NumPy references,
    on the simulator and trainium the kernels (``cloth_seam_vent`` built per slot topology and launched port by
    port; ``membrane='tension_field'`` runs the ``cloth_orthotropic`` kernel in its tension-field mode).
    ``cloth_restart``, ``cloth_shard_layout`` and ``scene_cloth_chambers`` are tools (``sim.tool``), not
    options. The operators of ``OPERATORS`` marked standalone are not part of the step; call them by name
    through ``ns.ops``.
    """

    panel: object
    state: object
    material: MappingProxyType
    terms: tuple = ()
    uv: object = None
    membrane: str = 'svk'
    bending: str = 'crease'
    stitch: str = 'damage'
    integrator: str = 'explicit'
    friction_heat: bool = False
    parameters: MappingProxyType = MappingProxyType({})
    fields: MappingProxyType = MappingProxyType({})

    topic = 'cloth'

    def __init__(self, panel, state, *, terms=(), uv=None, membrane='svk', bending='crease', stitch='damage',
                 integrator='explicit', friction_heat=False, parameters=None, fields=None, **material):
        object.__setattr__(self, 'panel', panel)
        object.__setattr__(self, 'state', state)
        object.__setattr__(self, 'material', MappingProxyType(dict(material)))
        # one name, one ops.Use or a mapping: refused, not split
        object.__setattr__(self, 'terms', attach.check_terms('cloth', terms))
        object.__setattr__(self, 'uv', uv)
        object.__setattr__(self, 'membrane', membrane)
        object.__setattr__(self, 'bending', bending)
        object.__setattr__(self, 'stitch', stitch)
        object.__setattr__(self, 'integrator', integrator)
        object.__setattr__(self, 'friction_heat', friction_heat)
        object.__setattr__(self, 'parameters', MappingProxyType(dict(parameters or {})))
        object.__setattr__(self, 'fields', MappingProxyType(dict(fields or {})))

    def attach(self, sim):
        """Build the cloth part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The cloth :class:`Solver` handle, the cloth advance (wired with the selected models and terms
            when they need it) and the initial arrays of ``state`` and of the declared optional fields.

        Raises
        ------
        ValueError
            ``state`` is not a nonempty float32 snapshot matching the simulation and the panel, a term
            is not a selectable row of ``OPERATORS``, a term that keeps cloth state is listed twice (its
            state fields hold one copy), ``dt`` has one value per node while a selected
            operator takes one timestep (``cloth_strain_limit``, ``integrator='implicit'``, the thermal,
            moisture, chamber and seam terms), or ``dt`` is zero or not finite with ``cloth_strain_limit``
            or ``integrator='implicit'``.
        NotImplementedError
            On device ``"trainium"``: a step variant (``membrane``, ``bending``, ``stitch``, ``integrator``,
            ``friction_heat`` other than the default), which runs in the wired host step, or a term that writes
            cloth state the trainium step owns (``position``, ``mass`` and the like); these run on devices
            ``"cpu"`` and ``"simulator"``.
        """
        model, snapshot = self.panel, self.state
        if (snapshot.dtype != np.float32 or not snapshot.nenv or not model.nnode
                or snapshot.dtype != sim._data.dtype or snapshot.nenv != sim._data.nenv):
            raise ValueError('cloth advancement requires node capacity and a matching nonempty float32 snapshot')
        cloth_step_state.unpack(model, snapshot)
        parameters = dict(self.material)
        parameters.setdefault('dt', sim._model.opt.timestep)
        advance = step_cloth.extension(model, **parameters)
        rows = _resolve(self.terms)
        _refuse_repeated(rows)
        wiring = _glue.wire(self, model, snapshot, rows, OPERATORS, timestep=advance.material[1]['dt'],
                            device=sim._device)
        _check_timestep(wiring.selection, rows, advance.material[1]['dt'])
        if wiring.selection and sim._device == 'trn':
            selected = [f'{field}={getattr(self, field)!r}' for field in wiring.selection]
            raise NotImplementedError(f'cloth options: {", ".join(selected)} run in the wired cloth step, which '
                                      'runs on the host (cpu and simulator devices); the trainium cloth program '
                                      'does not include it')
        owned = sorted(name for name, stage, _ in rows for target in stage.writes.values()
                       if target.startswith('state.') and target.partition('.')[2] not in _glue.OPTIONAL)
        if owned and sim._device == 'trn':
            raise NotImplementedError(f'cloth Options.terms: {", ".join(dict.fromkeys(owned))} write cloth state that '
                                      'the '
                                      'trainium step owns; attach on the cpu or simulator device')
        if wiring.specs:
            advance = replace(advance, state=advance.state + wiring.specs)
        initial = {name: getattr(snapshot, name) for name in advance.binding.reads}
        initial.update(wiring.initial)
        if wiring.config is not None:
            wired = replace(advance.binding, reads=advance.binding.reads + wiring.step,
                            writes=advance.binding.writes + wiring.step)
            # without a step variant the wired step only takes cloth_applied_force, which the resident cloth
            # program takes too: that program is the trainium form of this step, and its leaves, launched on the
            # host arrays, the simulator form; a step variant runs the wired step on the host
            variant = bool(wiring.selection)
            advance = replace(advance, binding=wired, implementation=plan.Implementation(
                wired, run=cloth_step_entry_reference.run,
                build=_glue.no_kernel if variant else _wired_step(advance.material, advance.binding),
                build_resident=None if variant else _resident_step(advance.material), host=variant))
        binding = advance.binding
        solver = Solver(sim, self, advance, wiring.uv)
        if sim._device == 'reference' or wiring.config is not None:
            stat = {binding.segment: advance.material}
            if wiring.config is not None:
                stat[_glue.CONFIG_KEY] = wiring.config

            def prepare(model):
                return replace(model, stat={**model.stat, **stat})

            return Attachment(solver, extensions=(advance,), initial=initial, prepare=prepare)
        if sim._device == 'trn':
            return Attachment(solver, extensions=(advance,), initial=initial)

        # The kernel modules need the kernel toolchain; only the simulator path below loads them.
        from neuron_sim.cloth.core.cloth_batch_state import kernel as cloth_batch_state
        from neuron_sim.cloth.core.cloth_step_entry import kernel as cloth_step_entry
        from neuron_sim.runtime import conv as _conv

        program = cloth_step_entry.build(cloth_batch_state.Bound(advance.material), G=1)

        def run(ports, launch):
            current = model.data_class(**vars(ports))
            result = program.run(current, launch)
            return ports.replace(**{name: getattr(result, name) for name in binding.writes})

        def finish(sim):
            sim._model.cache((_conv.__name__, binding.segment, 1), lambda: _conv.LocalPlan(run))

        return Attachment(solver, extensions=(advance,), initial=initial, finish=finish)


def _wired_step(material, binding):
    """The ``build`` of the cloth step that takes ``cloth_applied_force`` (a load term, no step variant) on the
    simulator: the leaves of the resident cloth program with that field (``cloth_step_entry.build(...,
    applied=True)``), the kernels the trainium program runs, launched on the step's host arrays. ``binding`` is the
    plain cloth step's; the optional fields of the terms pass through."""

    def build(model, G=1):
        # the kernel modules need the kernel toolchain, which only the device step loads
        from neuron_sim.cloth.core.cloth_batch_state import kernel as cloth_batch_state
        from neuron_sim.cloth.core.cloth_step_entry import kernel as cloth_step_entry
        from neuron_sim.runtime import conv as _conv

        program = cloth_step_entry.build(cloth_batch_state.Bound(material), G, applied=True)
        cloth = material[0]
        names = cloth_step_state.STATE + cloth_step_state.SCRATCH

        def run(ports, launch):
            current = cloth.data_class(ports.nenv, ports.dtype, **{name: getattr(ports, name) for name in names})
            result, applied = program.run(current, launch, applied=getattr(ports, _glue.APPLIED))
            return ports.replace(**{name: getattr(result, name) for name in binding.writes},
                                 **{_glue.APPLIED: applied})

        return _conv.LocalPlan(run)

    return build


def _resident_step(material):
    """The ``build_resident`` of the cloth step that takes ``cloth_applied_force`` (a load term, no step variant):
    the resident cloth program of ``material`` with that field (``cloth_resident.build(..., applied=True)``); with
    ``rows`` (the environments of a Sim of fewer than 128) its leaves move and gather only those partitions
    (``cloth_batch_state.live_rows``), with the same bits."""

    def build_resident(model, G=1, rows=None):
        # the kernel modules need the kernel toolchain, which only the device step loads
        from neuron_sim.cloth.core import cloth_resident
        from neuron_sim.cloth.core.cloth_batch_state import kernel as cloth_batch_state

        with cloth_batch_state.live_rows(rows):
            return cloth_resident.public_plan(cloth_resident.build(cloth_batch_state.Bound(material), G,
                                                                   applied=True))

    return build_resident


def _strain_limit_constants(sim, options, constants):
    """``cloth_strain_limit``: ``iterations`` an integer >= 0, ``upper`` finite, ``lower`` >= 0 and not above
    ``upper`` (the operator's ordered nonnegative stretch limits)."""
    term = 'cloth_strain_limit'
    if 'iterations' in constants:
        attach.count('cloth', term, 'iterations', constants['iterations'])
    upper = lower = None
    if 'upper' in constants:
        upper = attach.constant('cloth', term, 'upper', constants['upper'], attach.FINITE)
    if 'lower' in constants:
        lower = attach.constant('cloth', term, 'lower', constants['lower'], ('values >= 0', lambda value: value >= 0))
    if lower is None or upper is None:
        return
    try:
        low, high = np.broadcast_arrays(lower, upper)
    except ValueError:
        return                                  # the operator refuses the shapes
    above = np.argwhere(low > high)
    if len(above):
        from neuron_sim.errors import OptionsError

        index = tuple(int(i) for i in above[0])
        raise OptionsError(f'cloth Options.terms: {term} lower: expected lower <= upper; entry {index} has lower '
                           f'{float(low[index])!r} above upper {float(high[index])!r}')


# {term: check(sim, options, constants)}: the constant checks of ``Solver.check_constants`` (attach and
# Sim.configure), by the rules of the operators.
CONSTANT_CHECKS = MappingProxyType({
    **attach.checks('cloth', {
        'cloth_mass_load': {'density': (attach.NONNEGATIVE, {})},
        'cloth_membrane_damping': {'stretch': (attach.FINITE_NONNEGATIVE, {}),
                                   'shear': (attach.FINITE_NONNEGATIVE, {})},
    }),
    'cloth_strain_limit': _strain_limit_constants,
})


class Solver(attach.Solver):
    """Handle of the attached cloth advance.

    ``read`` returns the declared cloth fields under their own names; ``model`` is the cloth model and
    ``material`` its frozen step parameters (``cloth_step_entry.host.bind_material``).
    ``write(position=...)`` applies prescribed positions to the selected environments and keeps their
    history. ``reset`` restores the selected rows, history included, from the material model and leaves
    rigid state alone. Both exist on Trainium only.
    ``write`` also replaces the optional state fields the selection declared (``cloth_applied_force``
    and the like), on every device (on trainium in the resident batch).

    ``Options.attach`` builds the handle; reach it with ``sim.solver('cloth')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The cloth options that were attached.
    advance : StepExtension
        The cloth advance the options declared; its state makes up ``fields`` and its material gives
        ``model`` and ``material``.
    uv : ndarray, optional
        The read-only copy (F, 3, 2) of ``Options(uv=...)`` per material face corner, taken at attach;
        the terms and the step variants read these coordinates.
    """

    topic = 'cloth'
    OPERATORS = OPERATORS
    # {term: check(sim, options, constants)}: the constant checks of check_constants (attach and Sim.configure).
    CONSTANT_CHECKS = CONSTANT_CHECKS

    def __init__(self, sim, options, advance, uv=None):
        super().__init__(sim, options)
        self.uv = uv
        kinds = {'real': np.dtype(sim._data.dtype), **{kind: np.dtype(dtype) for kind, dtype in _KINDS.items()}}
        self.fields = MappingProxyType({spec.name: (tuple(spec.shape), kinds[spec.kind]) for spec in advance.state})
        self.model, self.material = advance.material

    def read(self, *fields, env_ids=None):
        """Return a copy of declared cloth fields.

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
            raise ValueError(f'cloth solver: unknown field {", ".join(unknown)}')
        state = step_extension.read_state(self._sim, self.topic)
        if env_ids is None:
            return {name: state[name] for name in names}
        ids = self._sim._env_ids(env_ids)
        return {name: state[name][ids] for name in names}

    def write(self, env_ids=None, **fields):
        """Apply prescribed positions with ``step_cloth.write_position``; replace declared optional fields.

        History is kept.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to write; None (default) writes all.
        **fields : ndarray
            ``position``, float32 ``(len(env_ids), nnode, 3)`` (device ``"trainium"`` only), and the
            optional state fields the selection declared, given for the selected environments.

        Raises
        ------
        NotImplementedError
            A name is neither ``position`` nor a declared optional field, or ``position`` is written on a
            device other than ``"trainium"``.
        ValueError
            The positions are invalid, an optional field is not of shape ``(len(env_ids), ...)`` (all
            environments when ``env_ids`` is None), a value with a fraction (or not finite) is given for an
            integer or boolean field, or a value lies outside the range of its field (``_glue.RANGES``: in [0, 1]
            for ``cloth_zip_progress``, ``cloth_zip_closure`` and ``cloth_stitch_damage``, finite and >= 0 for
            ``cloth_water``, ``cloth_face_water``, ``cloth_gas`` and ``cloth_gas_energy``; the message names the
            environments); nothing is written then.
        """
        optional = {name: _cast(name, value, self.fields[name][1]) for name, value in fields.items()
                    if name in _glue.OPTIONAL and name in self.fields}
        other = set(fields) - set(optional) - {'position'}
        if other:
            raise NotImplementedError(f'cloth solver: write takes position and the declared optional fields; '
                                      f'not {", ".join(sorted(other))}')
        ids = None if env_ids is None or not optional else self._sim._env_ids(env_ids)
        rows = self._sim._data.nenv if ids is None else len(ids)
        for name, value in optional.items():
            shape = (rows, *self.fields[name][0])
            if value.shape != shape:
                raise ValueError(f'cloth solver: {name}: expected shape {shape} (one row per selected '
                                 f'environment), got {value.shape}')
            bad = _glue.out_of_range(name, value)
            if bad.size:
                envs = (bad if ids is None else np.asarray(ids)[bad]).tolist()
                raise ValueError(f'cloth solver: {name}: values must be {_glue.range_text(name)}; bad environments '
                                 f'{envs}')
        if 'position' in fields:
            if self._sim._device != 'trn':
                raise NotImplementedError('cloth solver: write of position is available on device trainium only')
            step_cloth.write_position(self._sim, fields['position'], env_ids=env_ids)
        if optional:
            if ids is not None:
                current = self.read(*optional)
                for name, value in optional.items():
                    current[name][ids] = value
                optional = current
            attach.write_state(self._sim, **attach.qualified(self._sim, self.topic, optional))

    def reset(self, env_ids=None):
        """Restore the selected cloth rows from the material model with ``step_cloth.reset_rows``.

        Rigid state is left as it is. Device ``"trainium"`` only.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.

        Raises
        ------
        NotImplementedError
            The device is not ``"trainium"``.
        """
        if self._sim._device != 'trn':
            raise NotImplementedError('cloth solver: reset is available on device trainium only')
        step_cloth.reset_rows(self._sim, env_ids)
