"""Binds the current FEM configuration and its elastic first Piola stress to Cauchy stress recovery at elements, nodes and surface points."""

import numpy as np

from neuron_sim import ops


def run(sim, reference, tets, material_id, material_index, lame_lambda, lame_mu, position, valid, device,
        owner=None, weights=None, normal=None):
    """Return the ``FemStressRecovery`` record of ``fem_stress_recovery`` on the current positions.

    The deformation gradient comes from ``fem_tet_deformation`` at the current positions, and the first
    Piola stress from the operators of the elastic advance on that gradient (``fem_green_strain``,
    ``fem_stvk_stress``, ``fem_first_piola``): the elastic stress the next step applies, without the
    viscous part. The stored ``first_piola`` field is not used: it belongs to the positions the last step
    started from. Material IDs per tetrahedron select the node patches. ``fem_green_strain``,
    ``fem_stvk_stress`` and ``fem_stress_recovery`` run on ``device`` (the Sim's): on ``'reference'`` their NumPy
    references, on ``'sim'`` and ``'trn'`` their kernels. ``fem_tet_deformation`` and ``fem_first_piola`` have no
    kernel of their own and run their NumPy references on every device.

    Surface points are optional: ``owner`` (point,) tetrahedron indices (-1 for none), ``weights``
    (point, 4) barycentrics and ``normal`` (point, 3) or (env, point, 3) current normals. Without them
    no point is recovered. ``owner`` needs ``weights``; the weights of a point with an owner must each lie in
    [0, 1] and sum to one, else ``ValueError``.

    The history advance and the stress or advance variants compute another stress; the query refuses
    them with ``ValueError``.
    """
    options = sim.solver('fem').options
    if options.history:
        raise ValueError('fem_stress_recovery: the history advance stores mixed stress measures; '
                         'the query recovers the elastic advance (history=False) only')
    for field in ('stress', 'advance'):
        if getattr(options, field, None) is not None:
            raise ValueError(f'fem_stress_recovery: Options({field}=...) replaces the elastic stress; '
                             'the query recovers the StVK elastic advance only')
    dtype = position.dtype
    reference = np.asarray(reference, dtype)
    tets = np.asarray(tets)
    gradient, volume, _ = ops.reference('fem_tet_deformation')(reference, tets, position)
    strain = ops.run('fem_green_strain', gradient, valid, device=device)
    second = ops.run('fem_stvk_stress', strain, np.asarray(lame_lambda, dtype)[material_index],
                     np.asarray(lame_mu, dtype)[material_index], valid, device=device)
    first = ops.reference('fem_first_piola')(gradient, second, valid)
    owner = np.zeros(0, np.int64) if owner is None else np.asarray(owner)
    if weights is None:
        if len(owner):
            raise ValueError('fem_stress_recovery: weights (point, 4) are needed with owner')
        weights = np.zeros((0, 4), dtype)
    weights = np.asarray(weights, dtype)
    if owner.ndim == 1 and weights.shape == (len(owner), 4):
        bound = weights[owner >= 0]
        if not np.all((bound >= 0) & (bound <= 1)) or np.any(abs(bound.sum(-1) - 1) > 8 * np.finfo(dtype).eps):
            raise ValueError('fem_stress_recovery: the weights of a point with an owner must be barycentric: '
                             'each in [0, 1], summing to one')
    shape = (len(position), len(owner), 3)
    normal = np.zeros(shape, dtype) if normal is None else np.array(np.broadcast_to(np.asarray(normal, dtype), shape))
    return ops.run('fem_stress_recovery', len(reference), tets, np.asarray(material_id), volume, gradient, first,
                   valid, owner, weights, normal, device=device)
