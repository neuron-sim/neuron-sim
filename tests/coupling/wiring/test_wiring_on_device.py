"""The coupling wiring on a simulator Sim (2026-12-28 wiring audit).

Routed paths (they ran the NumPy reference on every device):

- the fluid-only density ``sph_density`` the sph-pbd step forms every step, the one the sph-cloth, sph-cloth-rigid
  and sph-cable-rigid steps form (``_carried.fluid_density``, also their initial ``sph_density``), and the one a
  joined SPH term takes for a row with no SPH step yet (``_joined.fluid_density``): ``ops.run`` on the Sim's device;
- the MPM grid-particle gather of the joined mpm terms (``_joined.mpm_gather``): the port-only
  ``mpm_grid_to_particle`` kernel, built for the grid and stencil sizes and launched with ``ops.launch``.

On the simulator each builds or launches its kernel, the NumPy reference is never called, every call is on
``'sim'``, and the result is the kernel's and agrees with the reference on the same arguments within 16 float32 eps
of 1 + |value| (the bound of tests/sph/core/test_sph_density.py and of the mpm_grid_to_particle kernel test).

Already on the device (the ``ops.reference`` call in their wiring is the cpu branch, ``launch is None``): the rigid
link variants ``mpm_rigid_coupling``, ``fem_rigid_attachment``, ``cloth_rigid_coupling``, ``cloth_wet_anchor`` and
``cable_rigid_slider``. On the simulator their kernels run and their references are never called. The last two
declare their step with a ``plan.Implementation`` whose build is a ``conv.LocalPlan`` (the link step launching its
leaves); the simulator launcher runs such a plan (``conv.run_local_plan``), and three steps of each agree with the
cpu Sim within 16 float32 eps of 1 + |value|.
"""

from functools import partial
from unittest import mock

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring import case
from tests.coupling.wiring.test_cloth_cable_coupling import call
from tests.coupling.wiring.test_cloth_pbd_heat import ZERO_LOAD
from tests.coupling.wiring.test_fem_pbd_binding import NENV as MPM_NENV
from tests.coupling.wiring.test_mpm_fem_coupling import USE as MPM_FEM
from tests.coupling.wiring.test_mpm_fem_heat_exchange import fem_options
from tests.coupling.wiring.test_mpm_sph_heat import XML as MPM_XML
from tests.coupling.wiring.test_mpm_sph_heat import mpm_options
from tests.coupling.wiring.test_sph_cloth_coupling import arrays as sph_cloth
from tests.coupling.wiring.test_sph_cloth_pressure import USE as PRESSURE
from tests.coupling.wiring.test_sph_cloth_pressure import joined
from tests.coupling.wiring.test_sph_pbd_exchange import arrays as sph_pbd
from tests.support.wiring_device import EPS, agree, routed

pytestmark = pytest.mark.simulator


def _link(pair, given, device):
    sim = Sim(case.XML, len(given['sph']['position']), device)
    sim.attach(ns.coupling.Options(ns.coupling.Link(*pair, **given)))
    return sim


@pytest.mark.parametrize('pair, given', [(('sph', 'pbd'), sph_pbd), (('sph', 'cloth'), sph_cloth)],
                         ids=['sph_pbd_exchange', 'sph_cloth_coupling'])
def test_link_density_on_simulator(pair, given):
    """The density the link step forms from the particles: the sph_density kernel each step (and at attach for the
    sph-cloth link's initial ``sph_density``)."""
    if pair == ('sph', 'cloth'):
        with routed(['sph_density']) as attached:
            sim = _link(pair, given(), 'sim')
        agree('sph_density', attached.last('sph_density'))
    else:
        sim = _link(pair, given(), 'sim')
    with routed(['sph_density']) as record:
        sim.step()
    agree('sph_density', record.last('sph_density'))
    stored = sim.solver('coupling').read('sph_density')['sph_density']
    assert np.isfinite(stored).all() and np.any(stored)


def test_joined_stale_density_on_simulator():
    """A joined SPH term before the first SPH step takes the fluid-only density of the current particles:
    the sph_density kernel."""
    sim = joined(PRESSURE, cloth=(ZERO_LOAD,), device='sim')
    with routed(['sph_density']) as record:
        call(sim, PRESSURE)
    args, _, result = record.last('sph_density')
    assert np.any(result[2])
    agree('sph_density', record.last('sph_density'))


def test_mpm_gather_on_simulator():
    """The joined mpm-fem term gathers its grid velocity changes with the mpm_grid_to_particle kernel (built per
    grid, launched with ops.launch on 'sim'); no NumPy reference call; the gathered velocities are the reference's
    on the same ports within the bound."""
    from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as unit, reference as numpy_ref

    sim = Sim(MPM_XML, MPM_NENV, 'sim')
    sim.attach(mpm_options(), fem_options(), ns.coupling.Options(ns.coupling.Link('mpm', 'fem'), terms=(MPM_FEM,)))
    launches = []
    launch = ops.launch

    def recorded(kernel, /, **kwargs):
        result = launch(kernel, **kwargs)
        if kernel.segment == 'mpm_grid_to_particle':
            launches.append((kwargs, result))
        return result

    with (mock.patch.object(unit, 'build', wraps=unit.build) as build,
          mock.patch.object(numpy_ref, 'mpm_grid_to_particle', wraps=numpy_ref.mpm_grid_to_particle) as numpy,
          mock.patch.object(ops, 'launch', recorded)):
        call(sim, MPM_FEM)
    assert build.call_count >= 1 and numpy.call_count == 0 and launches, (build.call_count, numpy.call_count)
    for kwargs, result in launches:
        ports = dict(kwargs)
        assert ports.pop('device') == 'sim'
        expected = numpy_ref.mpm_grid_to_particle(
            ports['grid_velocity'], ports['node_index'], ports['weight'], ports['particle_valid'],
            ports['neighbor_valid']).astype(np.float64)
        actual = result['particle_velocity'].reshape(expected.shape)
        error = np.abs(actual - expected) / (16 * EPS * (1 + np.abs(expected)))
        assert error.max() <= 1, float(error.max())
    assert any(np.any(result['particle_velocity']) for _, result in launches)


# -- rigid link variants that already launch their kernels -------------------------------------------------------

def _mpm_rigid():
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_step
    from tests.coupling.mpm_rigid.test_mpm_rigid_step_behaviour import _sim
    from tests.coupling.wiring.test_cable_rigid_heat import build

    return build(mpm_rigid_step, ('mpm', 'rigid'), partial(_sim, 'sim', 'support', 3), variant='mpm_rigid_coupling')


def _fem_rigid():
    from neuron_sim.coupling.fem_rigid import fem_rigid_step
    from tests.coupling.fem_rigid.test_fem_rigid_step_behaviour import _scene
    from tests.coupling.wiring.test_cable_rigid_heat import build

    return build(fem_rigid_step, ('fem', 'rigid'), partial(_scene, 3, 'sim', False, (0, 1)),
                 variant='fem_rigid_attachment')[0]


def _cloth_rigid(wet, device='sim'):
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_step
    from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import _case, _start
    from tests.coupling.wiring.test_cable_rigid_heat import build

    mesh, frames = _case(3, True)
    start = partial(_start, device, mesh, frames[0])
    if not wet:
        return build(cloth_rigid_step, ('cloth', 'rigid'), start, variant='cloth_rigid_coupling')
    snapshot = frames[0][0]
    moisture = np.full((3, mesh.nface), .25, np.float32)
    material = ops.Use('cloth_wet_anchor', reference=snapshot.position[0, :, :2].copy(), alpha_warp=.5,
                       alpha_weft=-.25, warp=4., weft=8., shear=2.)
    return build(cloth_rigid_step, ('cloth', 'rigid'), start, variant=material, moisture=moisture)


def _cable_rigid(device='sim'):
    from neuron_sim.coupling.solver import Link, Options
    from neuron_sim.runtime import loader
    from tests.chip.coupling.test_cable_rigid_step import MATERIALS, XML, _target
    from tests.coupling.wiring.test_cable_rigid_slider import slider
    from tests.support.cases import cable_rigid_sequence as sequence
    from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as cable_rigid_step

    count = 3
    data = sequence.inputs(count, False, 5)
    target = _target(loader.put_model(loader.compile_source(XML)), next(sequence.frames(data)), 0)
    mounts = tuple(cable_rigid_step.EndpointBinding(int(identity), 5, link + 1, tuple(data['anchor'][0, link]),
                                                    coordinate=float(data['coordinate'][0, link]))
                   for link, identity in enumerate(data['connection_id'][0]))
    table = slider(count)
    table['anchor'] = np.array([[.25, 0., 0.]], np.float32)
    sim = Sim(XML, count, device)
    sim.attach(Options(Link('cable', 'rigid', target=target, bindings=MATERIALS, endpoints=mounts,
                            link_stiffness=data['stiffness'] / 4, link_damping=data['damping']), slider=table))
    sim.write(qpos=data['phase'], qvel=data['spin'])
    sim.solver('coupling').write(target=target, endpoints=mounts, speed=-.125, link_rest_length=.375)
    return sim


VARIANTS = {
    'mpm_rigid_coupling': (_mpm_rigid, None),
    'fem_rigid_attachment': (_fem_rigid, None),
    'cloth_rigid_coupling': (partial(_cloth_rigid, False), None),
    'cloth_wet_anchor': (partial(_cloth_rigid, True), 'cloth_wet_anchor'),
    'cable_rigid_slider': (_cable_rigid, None),
}


@pytest.mark.parametrize('name', sorted(VARIANTS))
def test_rigid_variant_already_on_simulator(name):
    """The wiring's ``ops.reference`` call is the cpu branch: on the simulator the step launches the operator's
    kernel and never calls its NumPy reference."""
    from tests.support.chip_rerun import _function_module
    from tests.support.kernel_contract_checks import launches

    make, function = VARIANTS[name]
    sim = make()
    reference, kernel = ops.locate(name, 'reference'), ops.locate(name, 'kernel')
    function = function or ops.get(name).default_reference
    package = kernel.__name__.rpartition('.')[0]
    with (mock.patch.object(reference, function, wraps=getattr(reference, function)) as numpy,
          mock.patch.object(kernel, 'build', wraps=kernel.build) as build, launches() as launched):
        sim.step()
    modules = [_function_module(item) or '' for item in launched]
    assert numpy.call_count == 0, numpy.call_count
    assert build.call_count or any(module.startswith(package) for module in modules), (build.call_count, modules)


PLANS = {'cloth_wet_anchor': (partial(_cloth_rigid, True), ('cloth_position', 'cloth_velocity', 'exchange_point_force',
                                                             'qfrc_coupling')),
         'cable_rigid_slider': (_cable_rigid, ('slider_arc_length', 'qfrc_coupling'))}


@pytest.mark.parametrize('name', sorted(PLANS))
def test_rigid_variant_plan_matches_cpu(name):
    """A step declared as a ``conv.LocalPlan`` runs on the simulator (it stopped at the first step with "kernel
    binding mismatch" before 2026-12-28) and its three steps agree with the cpu Sim's."""
    make, ports = PLANS[name]
    results = {}
    for device in ('reference', 'sim'):
        sim = make(device=device)
        for _ in range(3):
            sim.step()
        results[device] = {**sim.solver('coupling').read(*ports), **sim.read('qpos', 'qvel')}
        if device == 'sim':
            assert sim.last_run()['execution'] == 'simulator'
    for port, expected in results['reference'].items():
        expected = np.asarray(expected, np.float64)
        error = np.abs(results['sim'][port] - expected) / (16 * EPS * (1 + np.abs(expected)))
        assert error.max() <= 1, (port, float(error.max()))
