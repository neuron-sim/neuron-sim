"""Angular momentum ledger of the last MPM step: ``sim.query('mpm_angular_ledger', reference=..., start=...)``.

The grid side comes from the step just taken: ``grid_before`` is the particle-to-grid momentum
(``grid_momentum``), ``grid_after`` the momentum after the grid solve and the boundary planes
(``grid_mass * grid_velocity``), node positions are ``grid_position``. The particle side needs the
particles the step started from, because the step moves them and replaces their velocity: pass
``start = sim.solver('mpm').read('particle_position', 'particle_velocity', 'affine')`` read before
``sim.step()``. Mass and the active mask are the frame's inputs, which the step does not change.
The step keeps one grid momentum field (``grid_momentum``, ``grid_velocity``) for all particles, and
the operator balances each material against its own grid momenta, so every particle is given
material 0 (the single grid's) even when ``material_id`` is attached: ``by_material`` has one row,
equal to ``total``; the per-particle terms do not depend on the material.
The query is refused after a transfer whose nodes are not at ``grid_position`` or whose stencil wraps
(``mpm_grid_recenter``, ``mpm_moving_grid``, ``mpm_moving_domain``, ``mpm_periodic_transfer``,
``mpm_mixed_boundary`` with a periodic axis): there the node positions and momenta the step used are
not those of the frame's grid. The operator runs on the Sim's device: its NumPy reference on ``'cpu'``; on
``'simulator'`` and ``'trainium'`` its kernel, built for the frame's capacities and one material, launched port by
port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports

__all__ = ['run']

_MOVED = {
    'mpm_grid_recenter': 'its nodes are grid_position + origin_cell * spacing',
    'mpm_moving_grid': 'its grid moves with a rigid frame and holds momentum in the grid axes',
    'mpm_moving_domain': 'its grid moves with a rigid frame and holds momentum in the grid axes',
    'mpm_periodic_transfer': 'its stencil wraps across the periodic faces',
}


def _refuse_transfer(transfer):
    """Refuse a transfer whose grid side the ledger cannot read from ``grid_position``."""
    name, constants = (transfer.name, transfer.options()) if isinstance(transfer, ops.Use) else (transfer, {})
    if name == 'pic':
        return
    name = ops.get(name).name
    reason = _MOVED.get(name)
    if name == 'mpm_mixed_boundary' and np.any(constants.get('periodic', False)):
        reason = 'its stencil wraps across the periodic faces'
    if reason is not None:
        raise NotImplementedError(f'mpm_angular_ledger: not after transfer={name!r}: {reason}, not at the '
                                  'nodes of grid_position')


def run(sim, position, velocity, affine, mass, valid, node_index, weight, neighbor_valid, grid_position, grid_mass,
        grid_momentum, grid_velocity, reference, start, external_impulse=None, reference_after=None):
    """Return the operator's ``Ledger`` (particle terms, by material, total) for the last step.

    ``reference`` is the point the angular momenta are taken about, (3,) or (nenv, 3);
    ``external_impulse`` the known external angular impulse of the step about the same point,
    (nenv, 3), zero when omitted. ``position``, ``velocity`` and ``affine`` are the frame now; they
    are used only to check the shapes of ``start``.
    """
    solver = sim.solver('mpm')
    _refuse_transfer(solver.options.transfer)
    missing = sorted({'particle_position', 'particle_velocity', 'affine'} - set(start))
    if missing:
        raise ValueError(f'mpm_angular_ledger: start lacks {", ".join(missing)}; read it before sim.step()')
    begin = {'particle_position': position, 'particle_velocity': velocity, 'affine': affine}
    for name, now in begin.items():
        value = np.asarray(start[name])
        if value.shape != now.shape or value.dtype != now.dtype:
            raise ValueError(f'mpm_angular_ledger: start {name} must have shape {now.shape} and dtype {now.dtype}')
        begin[name] = value
    dtype = grid_mass.dtype
    if external_impulse is None:
        external_impulse = np.zeros((len(grid_mass), 3), dtype)
    inputs = (begin['particle_position'], mass, begin['particle_velocity'], begin['affine'], valid,
              np.zeros(valid.shape, np.int32), node_index, weight, neighbor_valid, grid_position, grid_momentum,
              grid_mass[..., None] * grid_velocity, reference, external_impulse)
    if sim._device == 'reference':
        return ops.reference('mpm_angular_ledger')(*inputs, reference_after=reference_after)
    return _ledger(sim._device, *inputs, reference if reference_after is None else reference_after)


def _ledger(device, position, mass, velocity, affine, valid, material, node_index, weight, neighbor_valid,
            node_position, grid_before, grid_after, reference, external_impulse, reference_after):
    """The operator's kernel on ``device`` (one material, the frame's capacities), its outputs returned as the
    reference's ``Ledger``."""
    nenv, nparticle, nneighbor = node_index.shape
    nnode = grid_before.shape[1]
    sizes = dict(nparticle=nparticle, nneighbor=nneighbor, nnode=nnode, nmaterial=1)
    names = ('position', 'mass', 'velocity', 'affine', 'valid', 'material', 'node_index', 'weight', 'neighbor_valid',
             'node_position', 'grid_before', 'grid_after', 'reference', 'external_impulse', 'reference_after')
    values = (position, mass, velocity, affine, valid, material, node_index, weight, neighbor_valid, node_position,
              grid_before, grid_after, reference, external_impulse, reference_after)
    outputs = _ports.launch('mpm_angular_ledger', device, nenv, sizes, dict(zip(names, values, strict=True)))
    Ledger = ops.reference('mpm_angular_ledger', 'Ledger')
    records = (ops.reference('mpm_angular_ledger', 'ParticleTerms'), ops.reference('mpm_angular_ledger', 'Balance'),
               ops.reference('mpm_angular_ledger', 'Balance'))
    leading = ((nenv, nparticle), (nenv, 1), (nenv,))
    sections = []
    for name, record, axes in zip(Ledger._fields, records, leading, strict=True):
        tile, start, fields = outputs[name], 0, []
        for field in record._fields:
            tail = (3, 3) if field == 'affine_moment' else (3,)
            width = int(np.prod(tail))
            fields.append(tile[..., start:start + width].reshape(*axes, *tail).astype(mass.dtype, copy=False))
            start += width
        sections.append(record(*fields))
    return Ledger(*sections)
