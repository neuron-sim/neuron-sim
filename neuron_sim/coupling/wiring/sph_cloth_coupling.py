"""sph_cloth_coupling as the step of the sph-cloth link: the operator advances particles and cloth nodes.

``Link("sph", "cloth", sph=..., cloth=..., triangles=..., sample_face=..., barycentric=..., surface_density=...,
smoothing_length=..., reference_density=..., pressure_coefficient=..., viscosity=...)`` carries a particle set
(``position``, ``velocity``, ``mass``, ``valid``; a given ``density`` is checked and ignored) and cloth nodes
(``position``, ``velocity``, ``mass``, ``fixed``); ``triangles`` (F, 3) name cloth nodes and the other arrays are
the operator's. Every step forms the fluid-only density of the current particles (``sph_density``) and runs the
operator once with it: the SPH boundary exchange with the cloth samples, the particle step and the cloth node
update under the coupling forces alone; nothing else acts on the particles or the cloth. The link state holds
``sph_<field>``, ``cloth_<field>`` and ``cloth_reaction``; ``sph_density`` is the density the last step used.
The step runs on the host (reference and simulator devices).

An environment in which a valid particle or a cloth node holds a NaN or an Inf in its position or velocity
(:func:`diverged`) does not stop the batch: the operator sees a finite stand-in for it, the row keeps its
particles, density, cloth and reaction, ``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers
it. When every environment diverged the step does not run.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined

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
    bad = diverged(data)
    if bad.all():
        return data

    def fed(value):
        return _joined.stand_in(value, bad)

    position, velocity, mass, valid = (fed(value) for value in (data.sph_position, data.sph_velocity,
                                                                data.sph_mass, data.sph_valid))
    density = _carried.fluid_density(position, mass, valid, parameters['smoothing_length'], device=device)
    result = ops.run('sph_cloth_coupling', pos=position, vel=velocity, mass=mass, fluid_density=density,
                     valid=valid, node_pos=fed(data.cloth_position), node_vel=fed(data.cloth_velocity),
                     node_mass=fed(data.cloth_mass), fixed=fed(data.cloth_fixed),
                     dt=data.dtype.type(model.opt.timestep), device=device, **parameters)
    keys = {'sph_position': 'pos', 'sph_velocity': 'vel', 'cloth_position': 'node_pos',
            'cloth_velocity': 'node_vel', 'cloth_reaction': 'fixed_reaction'}
    updates = {name: np.asarray(_joined.output(result, key), data.dtype).reshape(getattr(data, name).shape)
               for name, key in keys.items()}
    updates['sph_density'] = np.asarray(density, data.dtype)
    # a diverged row keeps its particles, density, cloth and reaction (every output is also read, so the batch
    # holds them)
    return data.replace(**{name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()})


def declare(sim, *, sph, cloth, triangles, sample_face, barycentric, surface_density, smoothing_length,
            reference_density, pressure_coefficient, viscosity):
    """The step extension of the link and its initial arrays."""
    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the sph-cloth step runs on the host; device "trainium" has '
                                  'no '
                                  'program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = {**_carried.particles('sph-cloth', sph, nenv, dtype, smoothing_length,
                                           device=sim._device),
               **_carried.nodes('sph-cloth', 'cloth', cloth, nenv, dtype, CLOTH)}
    initial['cloth_reaction'] = np.zeros_like(initial['cloth_position'])
    parameters = dict(triangles=np.asarray(triangles), sample_face=np.asarray(sample_face),
                      barycentric=np.asarray(barycentric, dtype), surface_density=surface_density,
                      smoothing_length=smoothing_length, reference_density=reference_density,
                      pressure_coefficient=pressure_coefficient, viscosity=viscosity)
    outputs = ('sph_position', 'sph_velocity', 'sph_density', 'cloth_position', 'cloth_velocity', 'cloth_reaction')
    run = partial(_step, parameters=parameters, device=sim._device)
    return _carried.extension('sph_cloth_coupling', 'advance', initial, outputs, run, reads=KEPT), initial
