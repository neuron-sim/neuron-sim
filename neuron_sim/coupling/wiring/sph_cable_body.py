"""sph_cable_body as the step of the sph-cable-rigid link: the operator advances particles and a cable on bodies.

``Link("sph", "cable", "rigid", sph=..., cable=..., edges=..., rest_length=..., stiffness=..., damping=...,
smoothing_length=..., axial_drag=..., transverse_drag=..., body_id=..., anchor=..., fraction=0.5,
edge_valid=True, node_valid=True)`` carries a particle set (``position``, ``velocity``, ``mass``, ``valid``; a
given ``density`` is checked and ignored) and a cable (``position``, ``velocity``, ``inv_mass``, ``fixed``) whose
end nodes with a ``body_id`` other than -1 hang on model bodies at the body-local ``anchor``; the other arrays are
the operator's. Every step forms the fluid-only density of the current particles (``sph_density``) and runs the
operator once with it: the SPH drag on the cable samples, the particle step under the drag, the axial cable step
and the anchors; nothing else acts on the particles or the cable. The bodies are the model's (see ``_rigid``):
the cable's loads on them reach the rigid step through ``qfrc_coupling``, and the operator's own body motion is
not committed. The link state holds ``sph_<field>``, ``cable_<field>``, ``cable_reaction`` and
``qfrc_coupling``; ``sph_density`` is the density the last step used. The step runs on the host (reference and
simulator devices).

An environment in which a valid particle or a cable node holds a NaN or an Inf in its position or velocity
(:func:`diverged`) does not stop the batch and puts no load on its bodies: the operator sees a finite stand-in
for it, the row keeps its particles, density, cable and reaction, its ``qfrc_coupling`` is zero,
``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. A row whose bodies are not finite
at the start of the step is kept the same way (``sim.read`` shows that row of the rigid state), and a row whose
step leaves a non-finite particle, cable node or body load puts no load on its bodies either. When every
environment is kept the step only clears ``qfrc_coupling``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined, _rigid

CABLE = ('position', 'velocity', 'inv_mass', 'fixed')
# the carried sets and their mask fields (_carried.nonfinite_rows): every cable node counts
SIDES = {'sph': 'valid', 'cable': None}
KEPT = ('sph_density', 'cable_reaction')


def diverged(state):
    """(env,) bool: the environments in which a valid particle or a cable node holds a NaN or an Inf in its
    position or velocity; ``state`` is the link state (a mapping or the step batch)."""
    return _carried.nonfinite_rows(state, SIDES)


def _step(model, data, *, parameters, options, device):
    body = _rigid.bodies(model, data)
    dt = data.dtype.type(model.opt.timestep)
    bad = diverged(data) | _carried.nonfinite(body.xpos, body.xquat, body.velocity, body.omega)
    if bad.all():
        return data.replace(qfrc_coupling=np.zeros_like(data.qfrc_coupling))

    def fed(value):
        return _joined.stand_in(value, bad)

    position, velocity, mass, valid = (fed(value) for value in (data.sph_position, data.sph_velocity,
                                                                data.sph_mass, data.sph_valid))
    density = _carried.fluid_density(position, mass, valid, parameters['smoothing_length'], device=device)
    result = ops.run('sph_cable_body', position, velocity, mass, density, valid, fed(data.cable_position),
                     fed(data.cable_velocity), fed(data.cable_inv_mass),
                     parameters['edges'], parameters['rest_length'], parameters['stiffness'], parameters['damping'],
                     parameters['smoothing_length'], parameters['axial_drag'], parameters['transverse_drag'],
                     parameters['body_id'], parameters['anchor'], fed(body.xpos), fed(body.xquat),
                     fed(body.velocity), fed(body.omega), body.mass, body.inertia, dt, fixed=fed(data.cable_fixed),
                     body_fixed=body.fixed, device=device, **options)
    updates = {'sph_position': _joined.output(result, 'pos'), 'sph_velocity': _joined.output(result, 'vel'),
               'cable_position': _joined.output(result, 'position'),
               'cable_velocity': _joined.output(result, 'velocity'),
               'cable_reaction': _joined.output(result, 'reaction')}
    updates = {name: np.asarray(value, data.dtype).reshape(getattr(data, name).shape)
               for name, value in updates.items()}
    shape = data.xipos.shape
    force = np.asarray(_joined.output(result, 'body_force'), data.dtype).reshape(shape)
    torque = np.asarray(_joined.output(result, 'body_torque'), data.dtype).reshape(shape)
    # no load from a kept row, nor from a row whose step left a non-finite particle, cable node or load
    quiet = bad | diverged({'sph_valid': data.sph_valid, **updates}) | _carried.nonfinite(force, torque)
    load = _rigid.commit(model, data, _joined.keep(force, 0, quiet) * dt, _joined.keep(torque, 0, quiet) * dt, dt)
    # a kept row keeps its particles, density, cable and reaction (every output is also read, so the batch holds
    # them)
    updates['sph_density'] = np.asarray(density, data.dtype)
    updates = {name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()}
    return data.replace(**updates, qfrc_coupling=_joined.keep(load['qfrc_coupling'], 0, quiet))


def declare(sim, *, sph, cable, edges, rest_length, stiffness, damping, smoothing_length, axial_drag,
            transverse_drag, body_id, anchor, fraction=0.5, edge_valid=True, node_valid=True):
    """The step extension of the link and its initial arrays."""
    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the sph-cable-rigid step runs on the host; device '
                                  '"trainium" has no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = {**_carried.particles('sph-cable-rigid', sph, nenv, dtype, smoothing_length,
                                           device=sim._device),
               **_carried.nodes('sph-cable-rigid', 'cable', cable, nenv, dtype, CABLE)}
    initial['cable_reaction'] = np.zeros_like(initial['cable_position'])
    spec, initial['qfrc_coupling'] = _rigid.state(nenv, sim._model.nv, dtype)
    parameters = dict(edges=np.asarray(edges), rest_length=rest_length, stiffness=stiffness, damping=damping,
                      smoothing_length=smoothing_length, axial_drag=axial_drag, transverse_drag=transverse_drag,
                      body_id=np.asarray(body_id), anchor=np.asarray(anchor, dtype))
    outputs = ('sph_position', 'sph_velocity', 'sph_density', 'cable_position', 'cable_velocity', 'cable_reaction')
    run = partial(_step, parameters=parameters,
                  options=dict(fraction=fraction, edge_valid=edge_valid, node_valid=node_valid), device=sim._device)
    carried = {name: value for name, value in initial.items() if name != 'qfrc_coupling'}
    item = _carried.extension('sph_cable_body', _rigid.PHASE, carried, outputs, run, reads=(*_rigid.READS, *KEPT),
                              writes=_rigid.WRITES, state=(spec,))
    return item, initial
