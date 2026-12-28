"""``sim.tool('mpm_history_remap', target_weight=...)``: remap material history between slots of the MPM frame.

``target_weight`` ``(env, target, source)`` gives, for each particle slot of the attached frame, the
relative contributions of the frame's slots to its history, as ``mpm_history_remap`` takes them (for
example the lineage of a resample). Sources are the frame's ``deformation_gradient`` with
``plastic_strain`` and ``equivalent_plastic_strain``: the attached fields when they are attached, else
the keyword arguments of the same names, else zero. The material of a live slot is ``material_id``
when it is attached, else 0; slots that are not live take part with material -1 (disabled). Targets
use the frame's ``reference_volume``, ``lame_lambda`` and ``shear_modulus`` and the stencil of the last
step (``node_index``, ``weight_gradient``, ``neighbor_valid``).

The remapped ``deformation_gradient`` (and the plastic fields, when attached) replace those of the
targets the operator marks valid; the others keep theirs. The stress and force outputs are written to
the frame's ``piola``, ``tau``, ``slot_force`` and ``grid_force``, the scratch of the last step,
until the next step clears them.

The operator runs on the Sim's device: its NumPy reference on ``'cpu'``, its kernel on ``'simulator'`` and
``'trainium'``.

Returns the ``mpm_history_remap`` Result.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _resample

__all__ = ['PLASTIC', 'run']

PLASTIC = ('plastic_strain', 'equivalent_plastic_strain')


def run(sim, target_weight, plastic_strain=None, equivalent_plastic_strain=None):
    current = _resample.frame(sim, 'mpm_history_remap')
    fields = current.fields
    gradient = fields['deformation_gradient']
    dtype = gradient.dtype
    given = {'plastic_strain': plastic_strain, 'equivalent_plastic_strain': equivalent_plastic_strain}
    shapes = {'plastic_strain': gradient.shape, 'equivalent_plastic_strain': gradient.shape[:2]}
    history = {}
    for name in PLASTIC:
        if name in current.added:
            if given[name] is not None:
                raise ValueError(f'mpm_history_remap: {name} is attached; it is read from the frame')
            history[name] = fields[name].astype(dtype)
        elif given[name] is not None:
            history[name] = np.asarray(given[name], dtype)
        else:
            history[name] = np.zeros(shapes[name], dtype)
    valid = fields['particle_valid']
    material = fields['material_id'] if 'material_id' in current.added else np.zeros(valid.shape, np.int32)
    material = np.where(valid, material, -1).astype(np.int32)
    result = ops.run(
        'mpm_history_remap', gradient, history['plastic_strain'], history['equivalent_plastic_strain'], material,
        np.asarray(target_weight, dtype), material, fields['reference_volume'], fields['lame_lambda'],
        fields['shear_modulus'], fields['node_index'], fields['weight_gradient'], fields['neighbor_valid'],
        current.layout.dimensions.nnode, device=current.device)
    remapped = result.valid
    changed = {'deformation_gradient': np.where(remapped[..., None, None], result.deformation_gradient, gradient),
               'piola': result.piola, 'tau': result.kirchhoff, 'slot_force': result.slot_force,
               'grid_force': result.grid_force}
    if 'plastic_strain' in current.added:
        changed['plastic_strain'] = np.where(remapped[..., None, None], result.plastic_strain,
                                             history['plastic_strain'])
    if 'equivalent_plastic_strain' in current.added:
        changed['equivalent_plastic_strain'] = np.where(remapped, result.equivalent_plastic_strain,
                                                        history['equivalent_plastic_strain'])
    _resample.write(current, **changed)
    return result
