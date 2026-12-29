"""The drive chain and the PD laws on a trainium Sim, with every launch in the NKI simulator.

On device ``"trainium"`` the chain (``Options(drive=...)``, ``Options(inserts=...)``) and a PD law without a device build
(``Options(pd_law=...)``) are a host stage of the resident step (``plan.Implementation.host_trainium``): at their place
in the step their reads are copied from the resident batch, the members run on the host and launch their operators'
kernels on the NeuronCore (``ops.run`` / ``ops.launch`` / ``chain.run`` with ``device="trn"``; the chain's standard
``actuation`` as its segment kernel, ``actuation`` ``transmit`` as its kernel), and the fields they write go back into
the resident batch before ``acceleration`` reads ``qfrc_actuator``.

Each case replays one operator's own cpu wiring test (``device_routing.check_trainium``): cpu against the simulator as
in the ``test_on_simulator_*`` files, then the test with every Sim on ``"trainium"`` (``tests.support.simulated_trainium``:
the trainium code, each launch in the NKI simulator) and again on the simulator, each Sim with a chain or a law stepped
``device_routing.STEPS`` more times: the trainium steps never enter the operator's NumPy reference, launch its kernel,
run the chain or law as a host stage, and give the simulator's records bit for bit over every step. The cases cover
every kind of member: ctrl-stage inserts (``entry``, ``prepared``), the chain's own ``actuation`` segment, drive laws
(own transmission, one that calls ``actuation`` itself, a law with ``uint64`` clock state), force-stage inserts through
the ``actuation`` ``transmit`` kernel, port-only members (with the inputs checked on the device branch), joint-space,
task-space and allocating PD laws, and ``implicit_pd``'s port launch.

``tests/chip/actuation/test_on_trainium.py`` runs the same cases on a NeuronCore; it has not run on a chip yet.
"""

import pytest

from tests.actuation.wiring import device_routing

W = 'tests.actuation.wiring.'
CASES = {
    # ctrl stage: an entry insert, a prepared insert (chain.run), the chain's standard actuation (segment kernel)
    'drive_slew': W + 'test_drive_slew::test_drive_slew_conditions_ctrl_in_step',
    'action_slew_profile': W + 'test_action_slew_profile::test_action_slew_profile_limits_ctrl_in_step',
    'actuation': W + 'test_drive_slew::test_drive_slew_conditions_ctrl_in_step',
    # drive laws: own transmission (forcerange), actuation called by the law, uint64 tick clock, cam geometry
    'drive_lag': W + 'test_drive_lag::test_drive_lag_replaces_actuation',
    'action_delay_batch': W + 'test_action_delay_batch::test_action_delay_batch_delays_ctrl_in_step',
    'actuator_multirate_activation':
        W + 'test_actuator_multirate_activation::test_actuator_multirate_activation_samples_ctrl_across_steps',
    'cam_profile_drive': W + 'test_cam_profile_drive::test_cam_profile_drive_replaces_transmission',
    'drive_fractional_delay': W + 'test_drive_fractional_delay::test_drive_fractional_delay_replaces_actuation',
    # force stage: entry insert, port-only inserts (one checks its inputs on the device branch), prepared insert
    'drive_visco_link': W + 'test_drive_visco_link::test_drive_visco_link_transmits_maxwell_force_in_step',
    'drive_backlash': W + 'test_drive_backlash::test_drive_backlash_transmits_flank_force_in_step',
    'actuator_bus_network': W + 'test_actuator_bus_network::test_actuator_bus_network_drives_from_supply_in_step',
    'drive_mutual_inductance':
        W + 'test_drive_mutual_inductance::test_drive_mutual_inductance_couples_winding_currents_in_step',
    'dual_encoder_elastic': W + 'test_dual_encoder_elastic::test_dual_encoder_elastic_feeds_back_load_in_step',
    # PD laws: joint space (ops.launch of implicit_pd, an entry law), task space, allocating (replace_forces)
    # implicit_pd has a kernel only; its NumPy form is implicit_pd_scalar, its launch the implicit_pd kernel
    'implicit_pd_scalar': (W + 'test_implicit_pd::test_implicit_pd_adds_joint_force_in_step', {'implicit_pd'}),
    'implicit_pd_coupled': W + 'test_implicit_pd_coupled::test_implicit_pd_coupled_adds_clipped_joint_force_in_step',
    'pd_nullspace': W + 'test_pd_nullspace::test_pd_nullspace_adds_task_and_posture_force_in_step',
    'pd_actuator_allocation':
        W + 'test_pd_actuator_allocation::test_pd_actuator_allocation_replaces_available_actuator_forces_in_step',
    'implicit_pd_antiwindup':
        W + 'test_implicit_pd_antiwindup::test_implicit_pd_antiwindup_adds_force_and_carries_integral_in_step',
}

# a force-stage insert and an allocating PD law send their new force through the transmit kernel of actuation
TRANSMIT = {
    'force insert': W + 'test_drive_visco_link::test_drive_visco_link_transmits_maxwell_force_in_step',
    'allocating law':
        W + 'test_pd_actuator_allocation::test_pd_actuator_allocation_replaces_available_actuator_forces_in_step',
}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_runs_its_kernel_on_trainium(name):
    test, segments = CASES[name] if isinstance(CASES[name], tuple) else (CASES[name], None)
    device_routing.check_trainium(name, test, segments)


MULTIRATE = W + 'test_on_trainium::_multirate_ends_early_on_trainium'


def _multirate_ends_early_on_trainium():
    """Three steps of ``actuator_multirate_activation``; an exact check that fails on ``"trn"`` after the first, as
    the operator's wiring test's bit-for-bit checks against the NumPy reference did on a NeuronCore (chip day r2)."""
    import numpy as np

    from neuron_sim import actuation, ops
    from tests.actuation.wiring.test_drive_lag import case

    sim = case(actuation.Options(drive=ops.Use(
        'actuator_multirate_activation', period=np.array([1, 2, 3], np.int64), phase=np.array([0, 1, 2], np.int64),
        step_ticks=np.int64(2), gain=np.array([4, 2, 3], np.float32), bias=np.array([0, 0, .5], np.float32),
        tau_rise=np.full(3, .05, np.float32), tau_release=np.full(3, .2, np.float32))))
    for _ in range(3):
        sim.step()
        assert sim._device != 'trn', 'the exact check a chip run fails'


@pytest.mark.simulator
def test_a_replay_its_checks_end_early_makes_the_followed_runs_steps():
    """A trainium replay whose test ends on its own exact check after one step: alone it records one step where the
    simulator records three (the chip's ``AssertionError: (1, 2)``); following the simulator's replay it makes the two
    steps the test skipped on the same Sim, and its records are the simulator's bit for bit, every multirate sub-step
    and tick clock included."""
    from tests.support.simulated_trainium import trainium

    name = 'actuator_multirate_activation'
    sim = device_routing.replay(name, MULTIRATE, 'sim', 2)
    with trainium():
        alone = device_routing.replay(name, MULTIRATE, 'trn', 2)
        trn = device_routing.replay(name, MULTIRATE, 'trn', 2, follow=sim)
    assert sim.ended is None and sim.own == 3, (sim.ended, sim.own)
    assert alone.own == 1 and alone.ended.startswith('after 1 step records'), (alone.own, alone.ended)
    assert trn.own == sim.own and trn.ended == alone.ended, (trn.own, trn.ended)
    assert trn.stepped == sim.stepped
    assert device_routing._launches(trn, {name}) == device_routing._launches(sim, {name}) == {name: 5}
    device_routing.same(trn.records, sim.records, f'{name}: trainium following the simulator')
    assert not any(device_routing.worst(trn.records, sim.records).values())


@pytest.mark.simulator
@pytest.mark.parametrize('case', sorted(TRANSMIT))
def test_transmit_runs_its_kernel_on_trainium(case):
    """``actuation``'s reference (``run`` and ``transmit``) is never entered; its ``transmit`` kernel launches."""
    device_routing.check_trainium('actuation', TRANSMIT[case], segments={'actuation_transmit'})


@pytest.mark.simulator
def test_chain_runs_between_transmission_and_acceleration_on_trainium():
    """A drive law with an insert attaches on trainium; its host stage runs after ``transmission`` and ``velocity``
    (which give the actuator lengths, moments and velocities it reads) and before ``acceleration`` (which reads the
    ``qfrc_actuator`` it writes), and every other step segment runs on the chip."""
    import numpy as np

    from neuron_sim import actuation, ops
    from tests.actuation.wiring.test_drive_lag import case
    from tests.support.simulated_trainium import trainium

    gain, bias = np.array([4, 2, 3], np.float32), np.array([0, 0, .5], np.float32)
    with trainium():
        sim = case(actuation.Options(drive=ops.Use('drive_lag', tau_rise=np.float32(.05), tau_release=np.float32(.2),
                                                   gain=gain, bias=bias),
                                     inserts=(ops.Use('drive_slew', rise=2., fall=5., lower=-1., upper=1.),)),
                   device='trainium')
        sim.step()
    steps = [(step['segment'], step['execution']) for step in sim.last_run()['steps']]
    names = [name for name, _ in steps]
    assert names.index('transmission') < names.index('velocity') < names.index('actuation_chain') < names.index(
        'acceleration'), names
    assert all(execution == ('host' if name == 'actuation_chain' else 'chip') for name, execution in steps), steps
