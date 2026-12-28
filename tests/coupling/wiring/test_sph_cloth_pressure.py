"""sph_cloth_pressure on the joined sph-cloth link: after one step, one call of the row replaces the SPH velocities
and adds the cloth node forces to the cloth's applied force; then the Sim steps. Before the first SPH step and
right after a reset the stored SPH density is zero; the row then takes the fluid-only density at the current
positions, so the fluid near the cloth gets no spurious pull.

``joined`` attaches the SPH unit case and the cloth panel together; the other tests of the sph-cloth link import
it and ``SAMPLES``.
"""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined
from neuron_sim.sim import Sim
from tests.cloth.wiring import case
from tests.coupling.wiring.test_cloth_cable_coupling import call
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, ZERO_LOAD, cloth_options
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state

SAMPLES = dict(triangles=np.array([[0, 1, 2], [1, 0, 3]]), sample_face=np.array([0, 0, 1]),
               barycentric=np.array([[1 / 3, 1 / 3, 1 / 3], [.5, .25, .25], [1 / 3, 1 / 3, 1 / 3]], np.float32))
BOUNDARY = dict(surface_density=.5, smoothing_length=.5, reference_density=1000., pressure_coefficient=2.,
                viscosity=.125)
USE = ops.Use('sph_cloth_pressure', **SAMPLES, **BOUNDARY)


def joined(*terms, cloth=(), xml=case.XML, device='reference', dt=case.DT, links=(('sph', 'cloth'),), more=()):
    """The SPH unit case, the cloth panel (with ``cloth`` terms) and the ``more`` options attached together and,
    with ``terms``, the joined ``links`` running them."""
    options = (ns.sph.Options(CONFIG, state(nenv=NENV)), cloth_options(*cloth, dt=dt), *more)
    if terms:
        options += (ns.coupling.Options(*(ns.coupling.Link(*link) for link in links), terms=terms),)
    sim = Sim(xml, NENV, device)
    sim.attach(*options)
    return sim


def test_sph_cloth_pressure():
    sim = joined(USE, cloth=(ZERO_LOAD,))
    sim.step()
    _check(sim, sim.solver('sph').read('density')['density'])
    sim.step()


def _check(sim, density):
    """Run the row once and compare it with the operator called with fluid ``density``."""
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'density', 'valid')
    cloth = sim.solver('cloth').read('position', 'velocity', 'mass', 'fixed', 'count', 'cloth_applied_force')
    call(sim, USE)
    present = np.arange(cloth['position'].shape[1]) < cloth['count'].reshape(-1, 1)
    fixed = cloth['fixed'] | ~present | (cloth['mass'] <= 0)
    expected = ops.reference('sph_cloth_pressure')(
        fluid['pos'], fluid['vel'], fluid['mass'], density, fluid['valid'], cloth['position'],
        cloth['velocity'], np.where(fixed, 0, cloth['mass']).astype(np.float32), fixed, dt=np.float32(case.DT),
        **SAMPLES, **BOUNDARY)
    force = np.where(fixed[..., None], 0, expected.node_force)
    assert np.any(force)
    assert_allclose(sim.solver('sph').read('vel')['vel'], expected.vel)
    applied = sim.solver('cloth').read('cloth_applied_force')['cloth_applied_force']
    assert_allclose(applied - cloth['cloth_applied_force'], force, atol=1e-6)


def _fresh(sim):
    fluid = sim.solver('sph').read('pos', 'mass', 'valid')
    return _carried.fluid_density(fluid['pos'], fluid['mass'], fluid['valid'], BOUNDARY['smoothing_length'],
                                  device='reference')


def test_sph_cloth_pressure_before_the_first_step():
    sim = joined(USE, cloth=(ZERO_LOAD,))
    fluid = sim.solver('sph').read('density', 'valid')
    assert not np.any(fluid['density'][fluid['valid']])
    density = _fresh(sim)
    assert np.all(density[fluid['valid']] > 0)
    _check(sim, density)
    sim.step()


def test_sph_cloth_pressure_after_a_reset():
    sim = joined(USE, cloth=(ZERO_LOAD,))
    sim.step()
    sim.reset([0])
    stored = sim.solver('sph').read('density')['density']
    assert not np.any(stored[0]) and np.any(stored[1:])
    density = stored.copy()
    density[0] = _fresh(sim)[0]
    _check(sim, density)
    sim.step()


def test_fluid_density_keeps_stepped_rows():
    position = np.array([[[0, 0, 0], [.1, 0, 0]], [[0, 0, 0], [.2, 0, 0]]], np.float32)
    mass = np.ones((2, 2), np.float32)
    valid = np.ones((2, 2), bool)
    stored = np.array([[0, 0], [3, 4]], np.float32)
    density = _joined.fluid_density(dict(pos=position, mass=mass, density=stored, valid=valid), .5, 'reference')
    assert_allclose(density[0], _carried.fluid_density(position, mass, valid, .5, device='reference')[0])
    assert_allclose(density[1], stored[1])
