"""Ambient heat exchange at the SPH free surface after every step: the ``after`` row of
``sph_surface_exchange``.

Constants: ``ambient_temperature`` (K), ``convection_coefficient`` (W/m²/K) and ``emissivity``, each
a scalar or ``(E,)``, and ``heat_capacity`` (total J/K of a particle), a scalar or ``(E, N)``. The row
writes ``temperature``. ``evaluate`` is also the free-surface area of ``sph_surface_evaporation`` and
the surface weight of ``sph_component_tracking``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring._groups import by_environment, by_particle, by_support

__all__ = ['entry', 'evaluate']

_WALLS = ('boundary_pos', 'boundary_valid', 'boundary_pair', 'boundary_pair_valid')


def evaluate(sim, fields, temperature, heat_capacity, ambient_temperature, convection_coefficient, emissivity, dt):
    """Run ``sph_surface_exchange`` on the frame ``fields`` of ``sim``; outputs for the fluid particles.

    When the SPH state has fluid-wall pairs, the wall samples follow the fluid particles as boundary
    samples (positions and validity only) and the fluid-wall pairs follow the frame pairs, so a wall
    next to a surface particle blocks its patch. Each group of environments with one support radius is
    one call, with that radius as the kernel radius.
    """
    pos = fields['pos']
    (nenv, nparticle), dtype = pos.shape[:2], pos.dtype
    shape = (nenv, nparticle)
    columns = dict(pos=pos, mass=fields['mass'], density=fields['density'],
                   temperature=by_particle(temperature, shape, dtype),
                   heat_capacity=by_particle(heat_capacity, shape, dtype), valid=fields['valid'],
                   boundary=np.zeros(shape, bool))
    pair, pair_valid = fields['pair'], fields['pair_valid']
    if sim.solver('sph').options.config.nboundary_pair:
        walls = sim.solver('sph').read(*_WALLS)
        samples = walls['boundary_valid'].shape
        extra = dict(pos=walls['boundary_pos'], mass=np.zeros(samples, dtype), density=np.zeros(samples, dtype),
                     temperature=np.zeros(samples, dtype), heat_capacity=np.zeros(samples, dtype),
                     valid=walls['boundary_valid'], boundary=np.ones(samples, bool))
        columns = {name: np.concatenate((value, extra[name]), axis=1) for name, value in columns.items()}
        wall_pair = walls['boundary_pair'].astype(np.int64)
        wall_pair[..., 1] += nparticle
        pair = np.concatenate((pair.astype(np.int64), wall_pair), axis=1)
        pair_valid = np.concatenate((pair_valid, walls['boundary_pair_valid']), axis=1)
    ambient, coefficient, emission, dt = (by_environment(value, nenv, dtype) for value in
                                          (ambient_temperature, convection_coefficient, emissivity, dt))
    exchange = partial(ops.run, 'sph_surface_exchange', device=sim._device)

    def call(rows, radius):
        return exchange(columns['pos'][rows], columns['mass'][rows], columns['density'][rows],
                        columns['temperature'][rows], columns['heat_capacity'][rows], columns['valid'][rows],
                        columns['boundary'][rows], pair[rows], pair_valid[rows], radius, ambient[rows],
                        coefficient[rows], emission[rows], dt[rows])

    result = by_support(fields['support'], call)
    return {name: value[:, :nparticle] if value.ndim > 1 else value for name, value in result.items()}


def entry(sim, dt, ambient_temperature, convection_coefficient, emissivity, heat_capacity):
    """Exchange heat with the ambient for one step ``dt`` (E,) on the frame the step left."""
    fields = frame(sim)
    return evaluate(sim, fields, fields['temperature'], heat_capacity, ambient_temperature, convection_coefficient,
                    emissivity, dt)
