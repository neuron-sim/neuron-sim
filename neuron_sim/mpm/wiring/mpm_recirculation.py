"""Box faces that return leaving particles through a paired face after a delay:
``Options(terms=(ops.Use('mpm_recirculation', bounds=..., inlet=..., delay=..., origin=..., basis=...,
velocity=..., capacity=...),))``.

The term runs after every step. ``bounds`` is the box ((2, 3) or (nenv, 2, 3)). Per face (order -x,
+x, -y, +y, -z, +z; each table (6, ...) shared by every environment or (nenv, 6, ...)): ``inlet`` is
the face a particle leaving through it returns through (-1 closes the face), ``delay`` the number of
steps it waits, and ``origin``, ``basis`` (orthonormal local-to-world rows, (6, 3, 3)) and ``velocity``
the face frames that map its leaving pose and velocity onto the returning face. A particle whose step
started inside the box (added field ``port_start_position``) and ended outside through an open face
leaves the frame into the return queue (``capacity`` entries per environment, the added fields
``recirculation_*``; its material history travels with it); queued particles that are due return
into free slots in due order, with the ``particle_id`` they left with. The step index is the
simulation time over the timestep; ``port_last_step`` and ``port_generation`` keep the operator's
state and ``port_start_position`` becomes the position each particle starts the next step from (a
frame written between steps should write it too). Every valid particle needs a ``particle_id``. The
frame is written for the whole batch. Returns the operator's ``Result`` (exits, entries, fluxes,
domain, queue and external balances). The operator runs on the Sim's device: its NumPy reference on ``'cpu'``,
its kernel on ``'simulator'`` and ``'trainium'``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _resample, _sources
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['run']

_QUEUE = ('position', 'velocity', 'mass', 'volume', 'material', 'valid', 'deformation_gradient', 'affine',
          'history')


def run(sim, time, bounds, inlet, delay, origin, basis, velocity, capacity):
    current, names, particles = _sources.frame(sim, 'mpm_recirculation')
    layout = _sources.layout(current)
    nenv, dtype = layout.nenv, layout.dtype
    fields = current.fields
    Particles = ops.reference('mpm_cell_resample', 'Particles')
    queued = Particles(*(fields[f'recirculation_{name}'] for name in _QUEUE))
    if queued.particle_mass.shape[1] != int(capacity):
        raise ValueError(f'mpm_recirculation: the queue holds {queued.particle_mass.shape[1]} entries, capacity '
                         f'is {int(capacity)}')
    port_state = ops.reference('mpm_open_port', 'State')(
        particles, np.zeros((*particles.particle_mass.shape, 0), dtype), fields['port_generation'].astype(np.int64),
        fields['port_last_step'].astype(np.int64))
    identity = np.where(particles.particle_valid, fields['particle_id'], -1).astype(np.int64)
    queue = ops.reference('mpm_recirculation', 'Queue')(
        queued, np.zeros((*queued.particle_mass.shape, 0), dtype), fields['recirculation_identity'].astype(np.int64),
        fields['recirculation_due'].astype(np.int64), fields['recirculation_outlet'], fields['recirculation_inlet'],
        fields['recirculation_momentum'])
    state = ops.reference('mpm_recirculation', 'State')(port_state, identity, queue)
    ports = ops.reference('mpm_recirculation', 'Ports')(
        environment_table(inlet, nenv, np.int32, 2), environment_table(delay, nenv, np.int64, 2),
        environment_table(origin, nenv, dtype, 3), environment_table(basis, nenv, dtype, 4),
        environment_table(velocity, nenv, dtype, 3))
    result = ops.run('mpm_recirculation', layout, state, fields['port_start_position'],
                     environment_table(bounds, nenv, dtype, 3), ports, _sources.step_index(sim, time, dtype),
                     device=sim._device)
    domain, after = result.state.domain, result.state.queue
    written = _sources.commit(current, domain.particles, names, result.entry_face >= 0, identity=result.state.identity)
    written['port_start_position'] = np.ascontiguousarray(domain.particles.particle_position)
    for name, value in zip(_QUEUE, after.particles, strict=True):
        written[f'recirculation_{name}'] = value
    _resample.write(current, **written, port_generation=domain.generation.astype(np.int32),
                    port_last_step=domain.last_step.astype(np.int32),
                    recirculation_identity=after.identity.astype(np.int32),
                    recirculation_due=after.due.astype(np.int32), recirculation_outlet=after.outlet,
                    recirculation_inlet=after.inlet, recirculation_momentum=after.momentum)
    return result
