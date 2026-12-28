"""Frame packing shared by the MPM resampling tools.

The resampling operators take one ``Particles`` record (``mpm_cell_resample``) per call. :func:`pack`
builds it from the attached MPM frame: ``volume`` is ``reference_volume``, ``material`` is
``material_id`` when that field is attached and zero otherwise, and ``history`` holds the other
per-particle fields a material point carries, one real column per component: ``volume_ratio``,
``plastic_ratio``, the material parameters (``lame_lambda``, ``shear_modulus``, ``bulk_modulus``,
``viscosity``) and every added per-particle field. Integer and boolean fields travel as real
columns and are rounded back. :func:`unpack` turns a resampled record into frame fields.

The operators take one grid origin and spacing per call. :func:`groups` reads them from
``grid_position`` (node ``(0, 0, 0)`` and its three axis neighbours, as the fiber advance does) and
groups the environments that share them; :func:`batched` calls an operator once per group and
places the results back in environment order. The frame is read and written on the host (on ``'trainium'``
from and into the resident batch); the tools run their operators on the Sim's device (``Frame.device``): the
NumPy references on ``'cpu'``, the kernels on ``'simulator'`` and ``'trainium'``. The fiber
frame (group slots) is not resampled. A model whose wide step keeps its bucket order (``mpm_rebucket``,
on the simulator and trainium) owns ``particle_id``, so :func:`write` refuses the tools that give new
identities there (NotImplementedError); ``mpm_history_remap`` writes no identity and runs.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.core import mpm_step_state

__all__ = ['BASE', 'HISTORY', 'Frame', 'batched', 'columns', 'frame', 'fresh_ids', 'groups', 'pack', 'unpack',
           'write']

BASE = frozenset(spec.name for spec in mpm_step_state.FIELDS)
HISTORY = ('volume_ratio', 'plastic_ratio', 'lame_lambda', 'shear_modulus', 'bulk_modulus', 'viscosity')


class Frame(NamedTuple):
    """The attached MPM frame: ``fields`` by name, its ``layout``, the per-particle added fields and the Sim's
    ``device`` code (``'reference'``, ``'sim'`` or ``'trn'``), on which the tool runs its operators."""

    solver: object
    fields: dict
    layout: object
    added: tuple
    tool: str = 'mpm resample'
    device: str = 'reference'


def _particle_axes(name):
    from neuron_sim.mpm.wiring import state

    if name not in state.ADDED:
        return ()
    axes = state.ADDED[name][0]
    axes = tuple(axes.split()) if isinstance(axes, str) else tuple(axes)
    return axes[1:] if axes[:1] == ('env',) else axes


def frame(sim, tool):
    """Read every field of the attached MPM frame; ``tool`` names the caller in refusals."""
    solver = sim.solver('mpm')
    if solver.options.fibers:
        raise NotImplementedError(f'{tool}: the fiber frame (group slots) is not resampled; attach '
                                  'ns.mpm.Options(fibers=False)')
    layout = mpm_step_state.build(sim._model, sim._data.nenv, sim._data.dtype)
    fields = solver.read()
    extra = [name for name in solver.fields if name not in BASE]
    added = tuple(name for name in extra if _particle_axes(name)[:1] == ('particle',))
    return Frame(solver, fields, layout, added, tool, sim._device)


def columns(current, exclude=()):
    """Names carried in ``history``, in column order."""
    return tuple(name for name in (*HISTORY, *current.added) if name != 'material_id' and name not in exclude)


def pack(current, names):
    """``Particles`` of the frame with ``names`` stacked as history columns."""
    Particles = ops.reference('mpm_cell_resample', 'Particles')
    fields = current.fields
    mass = fields['particle_mass']
    nenv, nparticle = mass.shape
    if 'material_id' in current.added:
        material = fields['material_id'].astype(np.int32)
    else:
        material = np.zeros((nenv, nparticle), np.int32)
    blocks = [fields[name].reshape(nenv, nparticle, -1).astype(mass.dtype) for name in names]
    history = np.concatenate(blocks, axis=2) if blocks else np.zeros((nenv, nparticle, 0), mass.dtype)
    return Particles(fields['particle_position'], fields['particle_velocity'], mass, fields['reference_volume'],
                     material, fields['particle_valid'], fields['deformation_gradient'], fields['affine'], history)


def unpack(current, particles, names):
    """Frame fields of a resampled ``Particles`` record (history columns back to their fields)."""
    fields = current.fields
    result = {
        'particle_position': particles.particle_position, 'particle_velocity': particles.particle_velocity,
        'particle_mass': particles.particle_mass, 'reference_volume': particles.volume,
        'particle_valid': particles.particle_valid, 'deformation_gradient': particles.deformation_gradient,
        'affine': particles.affine,
    }
    if 'material_id' in current.added:
        result['material_id'] = particles.material
    start = 0
    for name in names:
        shape = fields[name].shape
        width = int(np.prod(shape[2:], dtype=np.intp))
        value = particles.history[..., start:start + width].reshape(shape)
        start += width
        kind = fields[name].dtype.kind
        if kind == 'b':
            value = value > .5
        elif kind in 'iu':
            value = np.rint(value)
        result[name] = value
    return {name: np.ascontiguousarray(value, dtype=fields[name].dtype) for name, value in result.items()}


def fresh_ids(particle_id, valid, destination):
    """Identity after a resample: new ids above the environment's largest for ``destination`` slots.

    Slots that stay live keep their id, slots that are not live get -1. New ids are given in slot order.
    """
    ids = np.where(valid, particle_id, -1).astype(particle_id.dtype)
    start = np.maximum(particle_id.max(axis=1, initial=-1), -1) + 1
    rank = np.cumsum(destination, axis=1) - 1
    ids[destination] = (start[:, None] + rank)[destination]
    return ids


def groups(current):
    """``[(rows, origin, spacing)]``: environments that share one grid origin and spacing."""
    shape = current.layout.dimensions.grid_shape
    grid = current.fields['grid_position']
    found = {}
    for row in range(len(grid)):
        nodes = grid[row].reshape(*shape, 3)
        origin = nodes[0, 0, 0]
        spacing = np.array([nodes[1, 0, 0, 0], nodes[0, 1, 0, 1], nodes[0, 0, 1, 2]], dtype=grid.dtype) - origin
        key = origin.tobytes() + spacing.tobytes()
        found.setdefault(key, ([], origin, spacing))[0].append(row)
    return [(np.asarray(rows), origin, spacing) for rows, origin, spacing in found.values()]


def _take(value, rows):
    if isinstance(value, tuple) and hasattr(value, '_fields'):
        return type(value)(*(_take(item, rows) for item in value))
    return np.asarray(value)[rows]


def _place(parts, rows, nenv):
    first = parts[0]
    if isinstance(first, tuple) and hasattr(first, '_fields'):
        return type(first)(*(_place([part[index] for part in parts], rows, nenv) for index in range(len(first))))
    first = np.asarray(first)
    result = np.zeros((nenv, *first.shape[1:]), first.dtype)
    for part, index in zip(parts, rows, strict=True):
        result[index] = part
    return result


def batched(current, call, batch, **keywords):
    """Call ``call(*batch, origin=..., spacing=..., **keywords)`` per geometry group, in environment order.

    Every item of ``batch`` (arrays or records of arrays) has the environment as leading axis, and so
    does every array of the result.
    """
    nenv = len(current.fields['particle_mass'])
    found = groups(current)
    if not found:
        return call(*batch, **keywords)
    if len(found) == 1:
        _, origin, spacing = found[0]
        return call(*batch, origin=origin, spacing=spacing, **keywords)
    parts = [call(*(_take(item, rows) for item in batch), origin=origin, spacing=spacing, **keywords)
             for rows, origin, spacing in found]
    return _place(parts, [rows for rows, _, _ in found], nenv)


def write(current, **fields):
    """Install the changed frame fields (whole batch) for subsequent steps.

    A model whose wide step keeps its bucket order (``mpm_rebucket``, on the simulator and trainium) owns
    ``particle_id``: a write that changes it (a resample or a source giving new or retiring identities) is
    refused with NotImplementedError before anything is written.
    """
    if ('particle_id' in fields and getattr(current.solver, '_bricks', None) is not None
            and not np.array_equal(fields['particle_id'], current.fields['particle_id'])):
        raise NotImplementedError(f'{current.tool}: the model keeps its particles in bucket order (mpm_rebucket), '
                                  'where particle_id says which particle a slot holds and is not written; new '
                                  'or retired particles are not available there')
    current.solver.write(**{name: np.ascontiguousarray(value, dtype=current.fields[name].dtype)
                            for name, value in fields.items()})
