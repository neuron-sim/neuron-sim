"""sph_pbd_exchange as the step of the sph-pbd link: the operator advances particles and PBD nodes.

``Link("sph", "pbd", sph=..., pbd=..., bindings=..., weights=..., boundary_mass=..., boundary_valid=...,
smoothing_length=..., reference_density=..., pressure_coefficient=..., viscosity=..., endpoints=...,
rest_length=..., compliance=..., constraint_valid=..., iterations=...)`` carries a particle set (``position``,
``velocity``, ``mass``, ``valid``) and PBD nodes (``position``, ``velocity``, ``inv_mass``, ``valid``), environment
axis first. ``bindings`` (B, 3) name the PBD triangle of each boundary sample and ``weights`` (env, B, 3) its
barycentric point, ``boundary_mass`` and ``boundary_valid`` (env, B) its effective mass and validity; ``endpoints``
(C, 2) are PBD distance edges with ``rest_length``, ``compliance`` and ``constraint_valid`` (env, C). Every step
forms the fluid-only density of the particles (``sph_density``) and the pairs of every particle with every sample,
then runs the operator once: the SPH boundary exchange with the samples, the particle step and the compliant
distance step of the nodes under the sample reactions; nothing else acts on the particles or the nodes. The link
state holds ``sph_<field>``, ``pbd_<field>``, the per-environment inputs as ``boundary_<field>`` and
``edge_<field>``, and the outputs ``sph_density`` (fluid and boundary density of the step) and
``pbd_node_force``. The step runs on the host (reference and simulator devices).

An environment in which a valid particle or a valid PBD node holds a NaN or an Inf in its position or velocity
(:func:`diverged`) does not stop the batch: the operator sees a finite stand-in for it, the row keeps its
particles, nodes, ``sph_density`` and ``pbd_node_force``, ``sim.solver('coupling').diverged()`` names it and
``Sim.reset`` recovers it. When every environment diverged the step does not run.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined

PARTICLES = ('position', 'velocity', 'mass', 'valid')
NODES = ('position', 'velocity', 'inv_mass', 'valid')
OUTPUTS = ('sph_position', 'sph_velocity', 'pbd_position', 'pbd_velocity', 'sph_density', 'pbd_node_force')
# outputs that are not positions or velocities: read too, so that a kept row has its last value
KEPT = ('sph_density', 'pbd_node_force')
# the carried sets and their mask fields (_carried.nonfinite_rows)
SIDES = {'sph': 'valid', 'pbd': 'valid'}
# the per-environment inputs of the step
INPUTS = (*(f'sph_{name}' for name in PARTICLES), *(f'pbd_{name}' for name in NODES), 'boundary_weights',
          'boundary_mass', 'boundary_valid', 'edge_rest_length', 'edge_compliance', 'edge_valid')


def diverged(state):
    """(env,) bool: the environments in which a valid particle or a valid PBD node holds a NaN or an Inf in its
    position or velocity; ``state`` is the link state (a mapping or the step batch)."""
    return _carried.nonfinite_rows(state, SIDES)


def _step(model, data, *, bindings, endpoints, smoothing_length, reference_density, pressure_coefficient, viscosity,
          iterations, device):
    bad = diverged(data)
    if bad.all():
        return data
    fields = {name: _joined.stand_in(getattr(data, name), bad) for name in INPUTS}
    _, _, density = ops.run('sph_density', fields['sph_position'], fields['sph_mass'], fields['sph_valid'],
                            smoothing_length, device=device)
    nenv, count = data.sph_valid.shape
    samples = len(bindings)
    pair = np.stack(np.meshgrid(np.arange(count), np.arange(samples), indexing='ij'), axis=-1).reshape(-1, 2)
    pair = np.ascontiguousarray(np.broadcast_to(pair.astype(np.int32), (nenv, *pair.shape)))
    pair_valid = (fields['sph_valid'][:, :, None] & fields['boundary_valid'][:, None, :]).reshape(nenv, -1)
    result = ops.run('sph_pbd_exchange', fields['sph_position'], fields['sph_velocity'], fields['sph_mass'],
                     np.asarray(density, data.dtype), fields['sph_valid'], fields['pbd_position'],
                     fields['pbd_velocity'], fields['pbd_inv_mass'], fields['pbd_valid'], bindings,
                     fields['boundary_weights'], fields['boundary_mass'], fields['boundary_valid'], pair, pair_valid,
                     smoothing_length, reference_density, pressure_coefficient, viscosity,
                     data.dtype.type(model.opt.timestep), endpoints, fields['edge_rest_length'],
                     fields['edge_compliance'], fields['edge_valid'], iterations, device=device)
    keys = dict(zip(OUTPUTS, ('pos', 'vel', 'position', 'velocity', 'density', 'node_force'), strict=True))
    updates = {name: np.asarray(_joined.output(result, key), data.dtype).reshape(getattr(data, name).shape)
               for name, key in keys.items()}
    # a diverged row keeps every output (every output is also read, so the batch holds them)
    return data.replace(**{name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()})


def declare(sim, *, sph, pbd, bindings, weights, boundary_mass, boundary_valid, smoothing_length, reference_density,
            pressure_coefficient, viscosity, endpoints, rest_length, compliance, constraint_valid, iterations):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the sph-pbd step runs on the host; device "trainium" has no '
                                  'program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    bindings, endpoints = np.array(bindings), np.array(endpoints)
    if bindings.ndim != 2 or bindings.shape[1] != 3 or bindings.dtype.kind not in 'iu':
        raise OptionsError('coupling Options.links: sph-pbd bindings must be integer (B, 3)')
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise OptionsError('coupling Options.links: sph-pbd endpoints must be integer (C, 2)')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise OptionsError('coupling Options.links: sph-pbd iterations must be a nonnegative integer')
    initial = {**_carried.nodes('sph-pbd', 'sph', sph, nenv, dtype, PARTICLES),
               **_carried.nodes('sph-pbd', 'pbd', pbd, nenv, dtype, NODES)}
    for name, given, value, rows, tail in (('boundary_weights', 'weights', weights, len(bindings), (3,)),
                                           ('boundary_mass', 'boundary_mass', boundary_mass, len(bindings), ()),
                                           ('boundary_valid', 'boundary_valid', boundary_valid, len(bindings), ()),
                                           ('edge_rest_length', 'rest_length', rest_length, len(endpoints), ()),
                                           ('edge_compliance', 'compliance', compliance, len(endpoints), ()),
                                           ('edge_valid', 'constraint_valid', constraint_valid, len(endpoints), ())):
        value = np.asarray(value)
        want = np.dtype(np.bool_) if name.endswith('_valid') else dtype
        if value.shape != (nenv, rows, *tail) or value.dtype != want:
            raise OptionsError(f'coupling Options.links: sph-pbd {given} must be {(nenv, rows, *tail)} {want}')
        initial[name] = value.copy()
    initial['sph_density'] = np.zeros_like(initial['sph_mass'])
    initial['pbd_node_force'] = np.zeros_like(initial['pbd_position'])
    run = partial(_step, bindings=bindings, endpoints=endpoints, smoothing_length=smoothing_length,
                  reference_density=reference_density, pressure_coefficient=pressure_coefficient, viscosity=viscosity,
                  iterations=int(iterations), device=sim._device)
    return _carried.extension('sph_pbd_exchange', 'advance', initial, OUTPUTS, run, reads=KEPT), initial
