"""Split or merge fiber material points: ``sim.tool('mpm_fiber_remesh', split=... | merge=...)``.

Only with ``Options(fibers=True)``. The tool remeshes the committed fiber frame with the operator
(one operation per call, the operator's request arrays), clears the scratch, and installs the result
as the frame for the next step through the solver's frame exchange. The environments where a split
made children or a merge retired particles are passed as the environments that receive fresh
history; elsewhere the history must be unchanged, as the exchange checks.

``material`` is the per-particle material index used by merge buckets, (nenv, nparticle): the added
field ``material_id`` when the frame carries it, else the keyword, else 0. ``particle_fraction``
is carried along the split and merge lineage, (nenv, nparticle[, species]); zero when omitted.
``origin`` and ``spacing`` locate the merge cells; when omitted they are the frame's grid geometry,
which must then be the same in every environment.

The operator runs on the Sim's device: its NumPy reference on ``'cpu'``; on ``'simulator'`` and ``'trainium'``
its kernel, built for the model, the operation and its request sizes.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_fiber_batch import reference as mpm_fiber_batch
from neuron_sim.runtime.attach import qualified, write_state

__all__ = ['run']


def _geometry(plan, grid_position):
    nodes = grid_position.reshape(len(grid_position), *plan.grid_shape, 3)
    origin = nodes[:, 0, 0, 0]
    spacing = np.stack([nodes[:, 1, 0, 0, 0], nodes[:, 0, 1, 0, 1], nodes[:, 0, 0, 1, 2]], axis=-1) - origin
    if not (np.all(origin == origin[0]) and np.all(spacing == spacing[0])):
        raise ValueError('mpm_fiber_remesh: the environments have different grids; pass origin and spacing')
    return origin[0], spacing[0]


def _remesh(sim, plan, data, material, particle_fraction, *, split, merge, origin, spacing):
    """``mpm_fiber_remesh`` on the Sim's device: the NumPy reference on ``'reference'``; on a device the kernel,
    built for the model, the operation and its request sizes, run on the frame and returned as the reference's
    ``Result`` (the frame fields the kernel does not write are those of ``data``)."""
    device = sim._device
    if device == 'reference':
        return ops.reference('mpm_fiber_remesh')(plan, data, material, particle_fraction, split=split, merge=merge,
                                                  origin=origin, spacing=spacing)
    from neuron_sim.runtime import executor

    if (split is None) == (merge is None):
        raise ValueError('expected exactly one remeshing operation')
    mode = 'split' if split is not None else 'merge'
    request = tuple(np.asarray(value) for value in (split if split is not None else merge))
    width = request[2].shape[2] if split is not None else 2
    kernel = ops.build('mpm_fiber_remesh', sim._model, mode=mode, requests=request[0].shape[1], width=width,
                       fraction_shape=particle_fraction.shape[2:], origin=origin, spacing=spacing)
    with executor.using(device) as scope:
        output = kernel.simulate(kernel.prepare(data, material, particle_fraction, **{mode: request}))
    if device == 'trn' and not scope.launches:
        raise ops.DeviceUnavailable('mpm_fiber_remesh: device="trainium" was asked for but no kernel launch reached '
                                    'the device')
    frame = data.replace(**{name: getattr(output, name) for name in kernel.writes if hasattr(data, name)})
    Result = ops.reference('mpm_fiber_remesh', 'Result')
    return Result(frame, *(getattr(output, name) for name in Result._fields[1:]))


def run(sim, split=None, merge=None, material=None, particle_fraction=None, origin=None, spacing=None):
    """Install the remeshed frame and return the operator's ``Result``."""
    solver = sim.solver('mpm')
    if not solver.options.fibers:
        raise ValueError('mpm_fiber_remesh: needs the fiber advance, Options(fibers=True)')
    nenv, dtype = sim._data.nenv, sim._data.dtype
    plan = mpm_fiber_batch.build(sim._model, nenv, dtype)
    values = solver.read(*plan.fields)
    data = plan.load(values)
    if 'material_id' in solver.fields:
        if material is not None:
            raise ValueError('mpm_fiber_remesh: material comes from the attached material_id field')
        material = solver.read('material_id')['material_id']
    elif material is None:
        material = np.zeros(data.particle_valid.shape, np.int32)
    if particle_fraction is None:
        particle_fraction = np.zeros(data.particle_valid.shape, data.particle_mass.dtype)
    if merge is not None and (origin is None or spacing is None):
        default_origin, default_spacing = _geometry(plan, data.grid_position)
        origin = default_origin if origin is None else origin
        spacing = default_spacing if spacing is None else spacing
    result = _remesh(sim, plan, data, np.asarray(material), np.asarray(particle_fraction), split=split, merge=merge,
                     origin=(0, 0, 0) if origin is None else origin, spacing=1 if spacing is None else spacing)
    frame = {name: np.array(getattr(result.data, name)) for name in plan.fields}
    for name in batch.SCRATCH:
        frame[name] = np.zeros_like(frame[name])
    if split is not None:
        changed = (result.child_slot[..., 1:] >= 0).reshape(nenv, -1).any(axis=1)
    else:
        changed = result.retired.any(axis=1)
    solver.write(env_ids=np.flatnonzero(changed), **frame)
    if 'material_id' in solver.fields:
        write_state(sim, **qualified(sim, 'mpm', {
            'material_id': np.asarray(result.material, solver.fields['material_id'][1])}))
    return result
