"""The SPH terms, queries and tools on the simulator run their operators' kernels (2026-12-28 wiring audit: the
wiring called the NumPy reference of every operator at run time, on every device).

Each case replays the Sim of one cpu wiring test (``tests/sph/wiring/test_<name>.py``, which checks the cpu result
against the reference): its ``Sim`` is made again on ``device='sim'`` with the same options, and its steps, state
writes, queries and tools are repeated. In the repeat every operator the glue runs (the case's ``ops``) goes through
``ops.run`` on ``'sim'``, builds or launches its kernel and never calls its NumPy reference
(``tests.support.wiring_device.routed``). The last call of each operator is then checked: its result is the kernel's
(the same call made again gives the same arrays) and the NumPy reference on the same inputs agrees with it within
16 float32 eps of 1 + |reference| (``wiring_device.agree``), the bound of the operators' own kernel tests unless a
case says otherwise.

The periodic forms of ``sph_adaptive_support`` and ``sph_volume_sources`` (``advance='periodic'``) pass the Config's
box to the operator (``PERIODIC``): on the simulator their kernels take it.

``sph_fluid_step`` is the frame (``wiring._frame``) of the frame-based glue. A case whose Sim runs a step variant on
the host (``support='particle'``, ``advance='periodic'``) lists in ``HOST`` the operators whose NumPy reference
that host advance itself runs; for them the witness checks the glue's calls only (every one on ``'sim'``, a kernel
built), not the reference count.
"""

import importlib

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sph import solver as sph_solver
from tests.support import wiring_device

FRAME = 'sph_fluid_step'

# operator: (test function in tests/sph/wiring/test_<module>.py, the operators the glue runs)
CASES = {
    'sph_adaptive_support': ('sph_adaptive_support.test_adaptive_support_before_step', ('sph_adaptive_support',)),
    'sph_cloud_remap': ('sph_cloud_remap.test_remap_per_support_group', ('sph_cloud_remap',)),
    'sph_component_tracking': ('sph_component_tracking.test_component_tracking_query',
                               ('sph_component_tracking', FRAME)),
    'sph_compression_loss': ('sph_compression_loss.test_compression_loss_before_step',
                             ('sph_compression_loss', FRAME)),
    'sph_diffusive_interface': ('sph_diffusive_interface.test_diffusive_interface_after_step',
                                ('sph_diffusive_interface', FRAME)),
    'sph_double_diffusion': ('sph_double_diffusion.test_double_diffusion_after_step', ('sph_double_diffusion',)),
    'sph_enthalpy_phase': ('sph_enthalpy_phase.test_enthalpy_phase_after_step', ('sph_enthalpy_phase', FRAME)),
    'sph_field_probes': ('sph_field_probes.test_field_probes_query', ('sph_field_probes', FRAME)),
    'sph_flux_control': ('sph_flux_control.test_flux_through_one_disk_over_one_step', ('sph_flux_control',)),
    'sph_heat_transport': ('sph_heat_transport.test_heat_transport_after_step', ('sph_heat_transport', FRAME)),
    'sph_implicit_heat': ('sph_implicit_heat.test_implicit_heat_after_step', ('sph_implicit_heat', FRAME)),
    'sph_moving_wall_heat': ('sph_moving_wall_heat.test_moving_wall_heat_after_step',
                             ('sph_moving_wall_heat', FRAME)),
    'sph_multiphase': ('sph_multiphase.test_multiphase_before_step', ('sph_multiphase', FRAME)),
    'sph_multiscale_probe': ('sph_multiscale_probe.test_multiscale_probe_query', ('sph_multiscale_probe', FRAME)),
    'sph_open_boundary': ('sph_open_boundary.test_open_boundary_after_step', ('sph_open_boundary',)),
    'sph_open_enthalpy': ('sph_open_enthalpy.test_open_enthalpy_after_step', ('sph_open_enthalpy',)),
    'sph_particle_shift': ('sph_particle_shift.test_particle_shift_after_step',
                           ('sph_particle_shift', 'sph_surface_tension', FRAME)),
    'sph_periodic_remap': ('sph_periodic_remap.test_remap_in_a_periodic_box', ('sph_periodic_remap',)),
    'sph_periodic_section': ('sph_periodic_section.test_periodic_section_query', ('sph_periodic_section',)),
    'sph_periodic_transport': ('sph_periodic_transport.test_periodic_transport_after_step',
                               ('sph_periodic_transport', 'sph_periodic_step')),
    'sph_phase_transfer': ('sph_phase_transfer.test_phase_transfer_after_step', ('sph_phase_transfer',)),
    'sph_scalar_transport': ('sph_scalar_transport.test_scalar_transport_after_step',
                             ('sph_scalar_transport', FRAME)),
    'sph_section_flux': ('sph_section_flux.test_section_flux_query', ('sph_section_flux',)),
    'sph_solutal_buoyancy': ('sph_solutal_buoyancy.test_solutal_buoyancy_after_step',
                             ('sph_solutal_buoyancy', FRAME)),
    'sph_solutal_capillary': ('sph_solutal_capillary.test_solutal_capillary_after_step',
                              ('sph_solutal_capillary', FRAME)),
    'sph_species_heat': ('sph_species_heat.test_species_heat_after_step', ('sph_species_heat', FRAME)),
    'sph_split_merge': ('sph_split_merge.test_split_and_merge_are_written', ('sph_split_merge',)),
    'sph_step_budget': ('sph_step_budget.test_step_budget_query', ('sph_step_budget', FRAME)),
    'sph_surface_evaporation': ('sph_surface_evaporation.test_surface_evaporation_after_step',
                                ('sph_surface_evaporation', 'sph_surface_exchange', FRAME)),
    'sph_surface_exchange': ('sph_surface_exchange.test_surface_exchange_after_step',
                             ('sph_surface_exchange', FRAME)),
    'sph_surface_tension': ('sph_surface_tension.test_surface_tension_before_step', ('sph_surface_tension', FRAME)),
    'sph_tensor_conduction': ('sph_tensor_conduction.test_tensor_conduction_after_step',
                              ('sph_tensor_conduction', FRAME)),
    'sph_thermal_buoyancy': ('sph_thermal_buoyancy.test_thermal_buoyancy_before_step', ('sph_thermal_buoyancy',)),
    'sph_thermal_resample': ('sph_thermal_resample.test_enthalpy_of_the_products_follows_the_rebuilt_temperature',
                             ('sph_thermal_resample', FRAME)),
    'sph_thermocapillary': ('sph_thermocapillary.test_thermocapillary_before_step', ('sph_thermocapillary', FRAME)),
    'sph_topology_transfer': ('sph_topology_transfer.test_versioned_requests_and_pressure',
                              ('sph_topology_transfer',)),
    'sph_visco_remap': ('sph_visco_remap.test_visco_remap_tool_writes_nothing', ('sph_visco_remap', 'sph_cloud_remap')),
    'sph_viscoelastic_history': ('sph_viscoelastic_history.test_viscoelastic_history_before_step',
                                 ('sph_viscoelastic_history', FRAME)),
    'sph_viscous_heat': ('sph_viscous_heat.test_viscous_heat_before_step', ('sph_viscous_heat', FRAME)),
    'sph_volume_sources': ('sph_volume_sources.test_volume_sources_after_step', ('sph_volume_sources',)),
    'sph_vorticity': ('sph_vorticity.test_vorticity_before_step', ('sph_vorticity', FRAME)),
    'sph_wall_adsorption': ('sph_wall_adsorption.test_wall_adsorption_after_step', ('sph_wall_adsorption',)),
    'sph_wall_heat': ('sph_wall_heat.test_wall_heat_after_step', ('sph_wall_heat', FRAME)),
    'sph_wetting': ('sph_wetting.test_wetting_before_step', ('sph_wetting', FRAME)),
}

# cases whose cpu test runs in float64: replayed in float32 (wiring_device.single), the simulator's only dtype
FLOAT64 = {'sph_cloud_remap', 'sph_flux_control', 'sph_periodic_remap', 'sph_split_merge', 'sph_thermal_resample',
           'sph_topology_transfer'}

# case: operators whose NumPy reference the case's host advance (a step variant on the simulator) runs itself
HOST = {}



def _thermal_buoyancy(args, kwargs):
    """The reference of the recorded kernel call: the material table read back per particle, as the kernel reads
    it (``tests/sph/transport/test_sph_thermal_buoyancy.py::_reference``)."""
    pos, vel, mass, valid, temperature, material_id, materials, gravity, acceleration, dt = args
    selected = materials[np.arange(len(material_id))[:, None], material_id]
    return ops.reference('sph_thermal_buoyancy')(pos, vel, mass, valid, temperature, selected[..., 0],
                                                 selected[..., 1], selected[..., 2], gravity, acceleration, dt)


# case: {operator: keyword arguments of wiring_device.agree}: another bound where a kernel test gives one, or the
# reference call of a kernel entry with other arguments
AGREE = {'sph_thermal_buoyancy': {'sph_thermal_buoyancy': {'reference': _thermal_buoyancy}}}


def transcript(name):
    """The Sim of the case's cpu test that uses ``name`` (a term, query or tool)."""
    path, _ = CASES[name]
    module, _, function = path.partition('.')
    test = getattr(importlib.import_module(f'tests.sph.wiring.test_{module}'), function)
    found = [item for item in wiring_device.record(test, {'sph': sph_solver.Solver}) if name in item.names]
    assert found, f'{path} made no Sim with {name}'
    return found[0]


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_glue_runs_the_kernels_on_the_simulator(name):
    _, names = CASES[name]
    host = HOST.get(name, ())
    sim, calls = wiring_device.rebuild(transcript(name), 'sim', float32=name in FLOAT64)
    with wiring_device.routed([item for item in names if item not in host]) as record:
        wiring_device.repeat(sim, calls)
    for item in names:
        if item in host:
            continue
        wiring_device.agree(item, record.last(item), **AGREE.get(name, {}).get(item, {}))


# operator: the cpu test of its periodic form (Options(advance='periodic'): the operator takes the Config's box)
PERIODIC = {
    'sph_adaptive_support': 'sph_adaptive_support.test_adaptive_support_takes_minimum_images_in_the_periodic_box',
    'sph_volume_sources': 'sph_volume_sources.test_volume_sources_take_minimum_images_in_the_periodic_box',
}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(PERIODIC))
def test_periodic_forms_run_the_kernels_on_the_simulator(name):
    """The periodic forms ran the NumPy reference with a box on every device before 2026-12-28; now the kernel takes
    the box (``box=(box_size, periodic)``)."""
    module, _, function = PERIODIC[name].partition('.')
    test = getattr(importlib.import_module(f'tests.sph.wiring.test_{module}'), function)
    found = [item for item in wiring_device.record(test, {'sph': sph_solver.Solver}) if name in item.names]
    assert found, f'{PERIODIC[name]} made no Sim with {name}'
    sim, calls = wiring_device.rebuild(found[0], 'sim', float32=False)
    assert sim.solver('sph').options.advance == 'periodic'
    with wiring_device.routed([name]) as record:
        wiring_device.repeat(sim, calls)
    args, kwargs, _ = record.last(name)
    config = sim.solver('sph').options.config
    assert kwargs['box'] == (config.box_size, config.periodic), kwargs.get('box')
    wiring_device.agree(name, record.last(name))


def test_every_site_has_a_case():
    """Every operator the SPH wiring runs through ``ops.run`` has a case here (``sph_particle_step``, which has no
    kernel entry, stays on the reference)."""
    import pathlib
    import re

    root = pathlib.Path(sph_solver.__file__).parent / 'wiring'
    named = set()
    for path in root.glob('*.py'):
        named |= set(re.findall(r"ops\.run\(\s*'(\w+)'", path.read_text()))
        named |= set(re.findall(r"partial\(ops\.run, '(\w+)'", path.read_text()))
    covered = {item for _, names in CASES.values() for item in names}
    assert named <= covered, sorted(named - covered)
    assert np.all([ops.get(item).status == 'chip' for item in covered])


def test_thermal_buoyancy_material_table():
    """``sph_thermal_buoyancy.materials``: every particle's table row is its own (T0, rho0, beta), bit for bit, with
    one row per distinct triple of the environment (a NaN is a row of its own); the kernel reads the reference's
    values particle by particle."""
    from neuron_sim.sph.wiring.sph_thermal_buoyancy import materials

    rng = np.random.default_rng(3)
    density = rng.choice(np.float32([1000, 800, 1200]), (3, 7))
    density[1, 2] = np.nan
    expansion = np.where(rng.random((3, 7)) < .5, np.float32(2e-4), np.float32(1e-3))
    valid = rng.random((3, 7)) < .8
    ids, table = materials(np.float32(293), density, expansion, valid)
    assert ids.dtype == np.int32 and table.dtype == np.float32 and table.shape[0] == 3
    selected = table[np.arange(3)[:, None], ids]
    expected = np.stack(np.broadcast_arrays(np.float32(293), density, expansion), axis=-1)
    np.testing.assert_array_equal(selected.view(np.uint32), expected.view(np.uint32))
    for env in range(3):
        assert len(np.unique(ids[env])) == len(np.unique(expected[env].view(np.uint32), axis=0))


@pytest.mark.simulator
def test_topology_transfer_ids_on_the_simulator():
    """The topology tool shifts the SPH ids (numbered from 2**34) into the kernel's int32 range and back: the ids,
    ``next_id``, generations, validity and statuses it writes and returns on the simulator are those of the same
    calls on cpu, and the kernel received ids below 2**31."""
    from neuron_sim.sph.wiring.sph_topology_transfer import _local

    record = transcript('sph_topology_transfer')
    outcomes = []
    for device in ('reference', 'sim'):
        sim, calls = wiring_device.rebuild(record, device, float32=True)
        results = wiring_device.repeat(sim, calls)
        state = sim.solver('sph').read('particle_id', 'next_id', 'generation', 'valid')
        outcomes.append((state, results[-1]))
    (cpu, cpu_result), (device, device_result) = outcomes
    assert (cpu['particle_id'][cpu['valid']] >= 2**34).all()     # beyond int32: the case needs the shift
    for name in cpu:
        np.testing.assert_array_equal(device[name], cpu[name], err_msg=name)
    for name in ('status', 'particle_id', 'next_id', 'pair_id'):
        np.testing.assert_array_equal(device_result[name], cpu_result[name], err_msg=name)
    np.testing.assert_array_equal(device_result['cache'].neighbors.particle_id,
                                  cpu_result['cache'].neighbors.particle_id)
    request = np.full((len(cpu['next_id']), 1, 2), -1)
    local, _, _, _ = _local(cpu, request, cpu_result['cache'])
    assert 0 <= local['particle_id'].max() < 2**31 and 0 <= local['next_id'].max() < 2**31
