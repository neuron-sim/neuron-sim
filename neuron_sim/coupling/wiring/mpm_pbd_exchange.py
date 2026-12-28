"""Compliant impulse exchange between the MPM grid and PBD material points before each step of the joined mpm-pbd
link.

``bindings`` (point, B) names distinct PBD nodes of each material point and ``weights`` (env, point, B) its
barycentric weights; the point lies at the weighted PBD positions and takes the trilinear stencil of the MPM grid
there. The grid is formed from the particles as the MPM step forms it at its start. The PBD velocities after the
exchange replace the PBD ``velocity``; the grid impulses, as velocity changes of the grid nodes, are gathered to
the particles by the MPM grid-particle transfer and added to ``particle_velocity`` of the particles that have grid
support, so particles near no exchanged impulse keep their velocity (the operator's own drift of the PBD nodes is
not used: the topics advance in the step). Fixed and invalid PBD nodes, and the PBD nodes of an environment the PBD
advance does not step (``enabled`` false), take inverse mass zero and keep their velocity.

An environment that holds a non-finite position, velocity or inverse mass on a valid PBD node, or a non-finite position,
velocity or mass on an active MPM particle (a row one of the advances let diverge), does not exchange: no point of
the row is valid, the operator sees a finite stand-in for the row, and both topics of the row keep their
velocities, as mpm_pbd_attachment holds such a row. The other environments exchange as usual; when every
environment is such a row the term does not run.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.pbd.wiring.common import finite_rows
from neuron_sim.runtime import attach


def entry(sim, device, *, bindings, weights, compliance, point_valid=True):
    frame = _joined.mpm_frame(sim, 'mpm_pbd_exchange', 'particle_position', 'particle_mass', 'particle_velocity',
                              'particle_valid', 'grid_position')
    pbd = sim.solver('pbd').read('position', 'velocity', 'inv_mass', 'fixed', 'valid', 'enabled')
    enabled = np.asarray(pbd['enabled'], bool)
    dtype = frame['particle_position'].dtype
    bindings = np.asarray(bindings)
    points = (len(frame['particle_mass']), len(bindings))
    weights = _joined.real(weights, (*points, bindings.shape[1]), dtype)
    compliance = _joined.real(compliance, points, dtype)
    point_valid = _joined.mask(point_valid, points)
    inverse = np.where(pbd['valid'] & ~pbd['fixed'] & enabled[:, None], pbd['inv_mass'], 0).astype(dtype)
    bad = ~(finite_rows(pbd['valid'], pbd['position'], pbd['velocity'], inverse)
            & finite_rows(frame['particle_valid'], frame['particle_position'], frame['particle_velocity'],
                          frame['particle_mass']))
    if bad.all():
        return None
    point_valid &= ~bad[:, None]
    inverse = _joined.stand_in(inverse, bad)
    fed = _joined.stand_in({name: frame[name] for name in ('particle_position', 'particle_mass', 'particle_velocity',
                                                           'particle_valid')}, bad)
    dynamic = pbd['valid'] & (inverse > 0) & ~bad[:, None]
    position = _joined.stand_in(pbd['position'], bad).astype(dtype)
    point = (weights[..., None] * position[:, bindings]).sum(axis=2)
    shape, groups = _joined.mpm_grids(sim, frame['grid_position'])
    particle = frame['particle_velocity'].copy()
    velocity = pbd['velocity'].astype(dtype)
    fed_velocity = _joined.stand_in(velocity, bad)
    for rows, origin, spacing in groups:
        mass, momentum = _joined.mpm_grid(fed, rows, origin, spacing, shape)
        node, weight, mask = _joined.mpm_stencil(point[rows], point_valid[rows], origin, spacing, shape)
        result = ops.run('mpm_pbd_exchange', dtype.type(sim._model.opt.timestep), mass, momentum,
                         np.ones(mass.shape, bool), position[rows], fed_velocity[rows], inverse[rows],
                         pbd['valid'][rows], node, weight, mask, bindings, weights[rows], compliance[rows],
                         point_valid[rows], device=device)
        change = np.divide(np.asarray(_joined.output(result, 'grid_impulse'), dtype), mass[..., None],
                           out=np.zeros_like(momentum, dtype=dtype), where=mass[..., None] > 0)
        valid = fed['particle_valid'][rows]
        node, weight, mask = _joined.mpm_stencil(fed['particle_position'][rows], valid, origin, spacing, shape)
        particle[rows] += _joined.mpm_gather(change, node, weight, mask, valid, np.zeros_like(particle[rows]),
                                             device)
        velocity[rows] = np.where(dynamic[rows, :, None], _joined.output(result, 'velocity'), velocity[rows])
    particle = _joined.keep(particle, frame['particle_velocity'], bad)
    sim.solver('mpm').write(particle_velocity=particle)
    attach.write_state(sim, pbd_velocity=velocity.astype(pbd['velocity'].dtype))
    return {'particle_velocity': particle, 'pbd_velocity': velocity}
