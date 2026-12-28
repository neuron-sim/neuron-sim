"""Temperature along the lineage of a particle resample (``mpm_thermal_remesh``).

The tools ``mpm_cell_resample``, ``mpm_joint_resample`` and ``mpm_particle_refine`` call
:func:`carry` after the resampled frame is assembled, when ``temperature`` is among the attached MPM
fields. The lineage arrives as slot edges ``(env, edge)``: source slot of the frame before, target slot
of the frame after and the share of the source's mass that the edge moves (``-1`` slots and zero
shares are padding). :func:`carry` turns slots into the particle ids of each snapshot and runs
``mpm_thermal_remesh`` on the Sim's device (its NumPy reference on ``'cpu'``, its kernel on ``'simulator'`` and
``'trainium'``); the target particles get its recovered temperature, every
other slot keeps the temperature of the resampled frame.

The material curves are keyword arguments of those tools, as ``mpm_thermal_remesh`` takes them:
``knot_temperature`` and ``specific_heat`` ``(material, knot)``, ``reference_temperature`` and
``reference_enthalpy`` ``(material,)``.
"""

import numpy as np

from neuron_sim import ops

__all__ = ['CURVE', 'carry', 'curve', 'edges']

CURVE = ('knot_temperature', 'specific_heat', 'reference_temperature', 'reference_enthalpy')


def curve(tool, current, given):
    """The material curves when ``temperature`` is attached (None otherwise); refuses missing ones."""
    if 'temperature' not in current.added:
        unused = sorted(name for name, value in given.items() if value is not None)
        if unused:
            raise ValueError(f'{tool}: {", ".join(unused)} given but no temperature is attached')
        return None
    missing = [name for name in CURVE if given.get(name) is None]
    if missing:
        raise ValueError(f'{tool}: temperature is attached; give the material curves {", ".join(missing)} '
                         'so that mpm_thermal_remesh carries it')
    dtype = current.fields['particle_mass'].dtype
    return tuple(np.asarray(given[name], dtype=dtype) for name in CURVE)


def edges(source, target, share):
    """Flatten slot edges to ``(env, edge)`` arrays, keeping only positive shares."""
    nenv = len(source)
    source = np.asarray(source).reshape(nenv, -1)
    target = np.broadcast_to(np.asarray(target), np.shape(share)).reshape(nenv, -1)
    share = np.asarray(share).reshape(nenv, -1)
    live = (share > 0) & (source >= 0) & (target >= 0)
    return np.where(live, source, -1), np.where(live, target, -1), np.where(live, share, 0)


def carry(before, after, material_before, material_after, source_slot, target_slot, share, curves,
          device='reference'):
    """Return ``(temperature, result)``: the temperature of ``after`` and the ``mpm_thermal_remesh`` result.

    ``before`` and ``after`` are frame fields by name (``particle_id``, ``particle_mass``,
    ``particle_valid``; ``before`` with ``temperature``, ``after`` with the temperature the resample
    carried). ``source_slot``, ``target_slot`` and ``share`` are ``(env, edge)`` slot edges. ``device`` is the
    Sim's device code, on which the operator runs.
    """
    mass = before['particle_mass']
    env = np.arange(len(mass))[:, None]
    live = source_slot >= 0
    source_id = np.where(before['particle_valid'] & (before['particle_id'] >= 0), before['particle_id'], -1)
    source_mass = np.where(source_id >= 0, mass, 0).astype(mass.dtype)
    targets = np.zeros(after['particle_valid'].shape, bool)
    targets[np.nonzero(live)[0], target_slot[live]] = True
    targets &= after['particle_valid'] & (after['particle_id'] >= 0)
    target_id = np.where(targets, after['particle_id'], -1)
    target_mass = np.where(targets, after['particle_mass'], 0).astype(mass.dtype)
    from_id = np.where(live, source_id[env, np.maximum(source_slot, 0)], -1)
    to_id = np.where(live, target_id[env, np.maximum(target_slot, 0)], -1)
    fraction = np.where(live, share, 0).astype(mass.dtype)
    result = ops.run(
        'mpm_thermal_remesh', source_id, material_before.astype(np.int32), source_mass, before['temperature'].astype(mass.dtype),
        target_id, material_after.astype(np.int32), target_mass, from_id, to_id, fraction, *curves, device=device)
    temperature = after['temperature'].copy()
    temperature[targets] = result.target_temperature[targets]
    return temperature, result
