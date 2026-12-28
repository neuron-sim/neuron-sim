"""sph_cloth_body as the step of the sph-cloth-rigid link: the operator advances particles and cloth on bodies.

``Link("sph", "cloth", "rigid", sph=..., cloth=..., triangles=..., sample_face=..., barycentric=...,
surface_density=..., smoothing_length=..., reference_density=..., pressure_coefficient=..., viscosity=...,
bindings=..., weights=..., local_offset=..., stiffness=..., damping=..., active=True)`` carries a particle set
(``position``, ``velocity``, ``mass``, ``valid``; a given ``density`` is checked and ignored) and cloth nodes
(``position``, ``velocity``, ``mass``, ``fixed``) whose ``bindings`` rows (node0, node1, node2, body) attach them
to model bodies; the other arrays are the operator's. Every step forms the fluid-only density of the current
particles (``sph_density``) and runs the operator once with it: the SPH boundary exchange with the cloth samples,
the attachments, the cloth node update and the particle step; nothing else acts on the particles or the cloth.
The bodies are the model's (see ``_rigid``): the attachment loads on them reach the rigid step through
``qfrc_coupling``, and the operator's own body motion is not committed. The link state holds ``sph_<field>``,
``cloth_<field>``, ``cloth_reaction`` and ``qfrc_coupling``; ``sph_density`` is the density the last step used.
The step runs on the host (reference and simulator devices).

An environment in which a valid particle or a cloth node holds a NaN or an Inf in its position or velocity
(:func:`diverged`) does not stop the batch and puts no load on its bodies: the operator sees a finite stand-in
for it, the row keeps its particles, density, cloth and reaction, its ``qfrc_coupling`` is zero,
``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. A row whose bodies are not finite
at the start of the step is kept the same way (``sim.read`` shows that row of the rigid state), and a row whose
step leaves a non-finite particle, cloth node or body load puts no load on its bodies either. When every
environment is kept the step only clears ``qfrc_coupling``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined, _rigid

CLOTH = ('position', 'velocity', 'mass', 'fixed')
# the carried sets and their mask fields (_carried.nonfinite_rows): every cloth node counts
SIDES = {'sph': 'valid', 'cloth': None}
# outputs that are not positions or velocities: read too, so that a kept row has its last value
KEPT = ('sph_density', 'cloth_reaction')


def diverged(state):
    """(env,) bool: the environments in which a valid particle or a cloth node holds a NaN or an Inf in its
    position or velocity; ``state`` is the link state (a mapping or the step batch)."""
    return _carried.nonfinite_rows(state, SIDES)


def _step(model, data, *, parameters, device):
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
    result = ops.run('sph_cloth_body', pos=position, vel=velocity, mass=mass, fluid_density=density, valid=valid,
                     node_pos=fed(data.cloth_position), node_vel=fed(data.cloth_velocity),
                     node_mass=fed(data.cloth_mass), fixed=fed(data.cloth_fixed), xpos=fed(body.xpos),
                     xquat=fed(body.xquat), body_velocity=fed(body.velocity), omega=fed(body.omega),
                     body_mass=body.mass, inertia=body.inertia, dt=dt, body_fixed=body.fixed, device=device,
                     **parameters)
    updates = {'sph_position': _joined.output(result, 'pos'), 'sph_velocity': _joined.output(result, 'vel'),
               'cloth_position': _joined.output(result, 'node_pos'),
               'cloth_velocity': _joined.output(result, 'node_vel'),
               'cloth_reaction': _joined.output(result, 'fixed_reaction')}
    updates = {name: np.asarray(value, data.dtype).reshape(getattr(data, name).shape)
               for name, value in updates.items()}
    shape = data.xipos.shape
    force = np.asarray(_joined.output(result, 'body_force'), data.dtype).reshape(shape)
    torque = np.asarray(_joined.output(result, 'body_torque'), data.dtype).reshape(shape)
    # no load from a kept row, nor from a row whose step left a non-finite particle, cloth node or load
    quiet = bad | diverged({'sph_valid': data.sph_valid, **updates}) | _carried.nonfinite(force, torque)
    load = _rigid.commit(model, data, _joined.keep(force, 0, quiet) * dt, _joined.keep(torque, 0, quiet) * dt, dt)
    # a kept row keeps its particles, density, cloth and reaction (every output is also read, so the batch holds
    # them)
    updates['sph_density'] = np.asarray(density, data.dtype)
    updates = {name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()}
    return data.replace(**updates, qfrc_coupling=_joined.keep(load['qfrc_coupling'], 0, quiet))


def declare(sim, *, sph, cloth, triangles, sample_face, barycentric, surface_density, smoothing_length,
            reference_density, pressure_coefficient, viscosity, bindings, weights, local_offset, stiffness, damping,
            active=True):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the sph-cloth-rigid step runs on the host; device '
                                  '"trainium" has no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = {**_carried.particles('sph-cloth-rigid', sph, nenv, dtype, smoothing_length,
                                           device=sim._device),
               **_carried.nodes('sph-cloth-rigid', 'cloth', cloth, nenv, dtype, CLOTH)}
    initial['cloth_reaction'] = np.zeros_like(initial['cloth_position'])
    spec, initial['qfrc_coupling'] = _rigid.state(nenv, sim._model.nv, dtype)
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise OptionsError('coupling Options.links: sph-cloth-rigid bindings must be integer (binding, 4)')
    parameters = dict(triangles=np.asarray(triangles), sample_face=np.asarray(sample_face),
                      barycentric=np.asarray(barycentric, dtype), surface_density=surface_density,
                      smoothing_length=smoothing_length, reference_density=reference_density,
                      pressure_coefficient=pressure_coefficient, viscosity=viscosity, bindings=bindings,
                      weights=weights, local_offset=local_offset, stiffness=stiffness, damping=damping,
                      active=active)
    outputs = ('sph_position', 'sph_velocity', 'sph_density', 'cloth_position', 'cloth_velocity', 'cloth_reaction')
    run = partial(_step, parameters=parameters, device=sim._device)
    carried = {name: value for name, value in initial.items() if name != 'qfrc_coupling'}
    item = _carried.extension('sph_cloth_body', _rigid.PHASE, carried, outputs, run, reads=(*_rigid.READS, *KEPT),
                              writes=_rigid.WRITES, state=(spec,))
    return item, initial
