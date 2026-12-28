"""Open box faces after the MPM advance:
``Options(terms=(ops.Use('mpm_open_port', bounds=..., opened=..., template=..., face=..., count=...),))``.

The term runs after every step. ``bounds`` is the box ((2, 3) lower and upper corner, or (nenv, 2,
3)) and ``opened`` its open faces ((6,) or (nenv, 6), order -x, +x, -y, +y, -z, +z). A particle whose
step started inside the box (added field ``port_start_position``) and ended outside through an open
face first leaves the frame (its slot is emptied); then each request releases ``count`` particles
per step ((request,) or (nenv, request)) of its ``template`` through its open ``face`` ((request,) or
(nenv, request)) into the free slots, in request order and slot order. ``template`` maps frame
fields to the released particles' values per request (:mod:`neuron_sim.mpm.wiring._sources`):
``particle_position``, ``particle_mass``, ``reference_volume`` and ``particle_velocity`` are
required. Requests that find no free slot carry over to the next step (added field
``port_remaining``). The step index is the simulation time over the timestep; ``port_last_step``
and ``port_generation`` (refills per slot) keep the operator's state, ``port_start_position``
becomes the position each particle starts the next step from (a frame written between steps should
write it too). Released particles get a new ``particle_id``; the frame is written for the whole
batch. The operator has no scalar channels here (the per-particle fields travel in the record).
Returns the operator's ``Result`` (exits, entries, outgoing and incoming mass and momentum). The
operator runs on the Sim's device: its NumPy reference on ``'cpu'``, its kernel on ``'simulator'`` and
``'trainium'``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _resample, _sources
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['box', 'run']

REQUIRED = ('particle_position', 'particle_mass', 'reference_volume', 'particle_velocity')


def box(bounds, opened, nenv, dtype):
    """``(bounds, opened)`` as (nenv, 2, 3) and (nenv, 6) tables."""
    return environment_table(bounds, nenv, dtype, 3), environment_table(opened, nenv, np.bool_, 2)


def run(sim, time, bounds, opened, template, face, count):
    current, names, particles = _sources.frame(sim, 'mpm_open_port')
    fields = current.fields
    layout = _sources.layout(current)
    nenv, dtype = layout.nenv, layout.dtype
    face = environment_table(face, nenv, np.int32, 2)
    templates = _sources.template(current, names, template, face.shape[1], 'mpm_open_port', REQUIRED)
    port = partial(ops.run, 'mpm_open_port', device=sim._device)
    scalar = np.zeros((*particles.particle_mass.shape, 0), dtype)
    state = ops.reference('mpm_open_port', 'State')(
        particles, scalar, fields['port_generation'].astype(np.int64), fields['port_last_step'].astype(np.int64))
    requests = ops.reference('mpm_open_port', 'Requests')(
        templates, np.zeros((*face.shape, 0), dtype), face,
        environment_table(count, nenv, np.int64, 2) + fields['port_remaining'].astype(np.int64))
    bounds, opened = box(bounds, opened, nenv, dtype)
    result = port(layout, state, fields['port_start_position'], bounds, opened, requests,
                  _sources.step_index(sim, time, dtype))
    updated = result.state
    written = _sources.commit(current, updated.particles, names, result.entry_request >= 0)
    written['port_start_position'] = np.ascontiguousarray(updated.particles.particle_position)
    _resample.write(current, **written, port_generation=updated.generation.astype(np.int32),
                    port_last_step=updated.last_step.astype(np.int32),
                    port_remaining=result.remaining.astype(np.int32))
    return result
