"""The in-step solver variants on a trainium Sim, with every launch in the NKI simulator.

A PGS, TGS or NoSlip variant, a sleep decision, wake or joint hook, ``noslip="sleep"`` and ``Sleep(source="noslip")``
run inside a stage of the step: the stage's host form (the reference PGS, TGS or NoSlip solve, the reference sleep
step) with the variant's hooks, each launching its operator's kernel on the Sim's device. On ``"trainium"`` that stage
is a host stage of the resident step (``plan.Implementation.host_trainium``, ``launcher._run_host_stage``): its ports
are read off the resident batch, the host form runs, the hooks' kernels launch on the NeuronCore, and the fields it
writes go back into the resident batch before the next launch.

Each case replays the variant's own simulator test (``tests.solver.wiring._trainium.check``): the test's checks
against cpu pass with the variant's Sims on trainium (its bounds, its kernel builds, no NumPy reference of the
hooks' operators), every record matches the simulator's bit for bit over the test's steps and two more, and each
trainium step runs the variant's stage on the host and every other stage as a resident launch.

``tests/chip/solver/test_variants_trainium.py`` runs the same cases on a NeuronCore; it has not run on a chip yet.
"""

import pytest

from tests.solver.wiring import _trainium

W = 'tests.solver.wiring.'
CASES = {
    # PGS: contact solves, warm start, whole-solve replacements, row hooks, inserts
    'pgs_anisotropic': W + 'test_pgs_anisotropic::test_pgs_anisotropic_on_simulator',
    'pgs_color_sweep': W + 'test_pgs_color_sweep::test_pgs_color_sweep_on_simulator',
    'pgs_normal_patch': W + 'test_pgs_normal_patch::test_pgs_normal_patch_on_simulator',
    'pgs_patch': W + 'test_pgs_patch::test_pgs_patch_on_simulator',
    'pgs_patch_transfer': W + 'test_pgs_patch_transfer::test_pgs_patch_transfer_on_simulator',
    'pgs_island_step': W + 'test_pgs_island_step::test_pgs_island_step_on_simulator',
    'pgs_joint_contact': W + 'test_pgs_joint_contact::test_pgs_joint_contact_on_simulator',
    'pgs_island_transfer': W + 'test_pgs_island_transfer::test_pgs_island_transfer_on_simulator',
    'pgs_coupled_sweep': W + 'test_pgs_coupled_sweep::test_pgs_coupled_sweep_rows_on_simulator',
    'pgs_joint_dry_friction': W + 'test_pgs_joint_dry_friction::test_pgs_joint_dry_friction_rows_on_simulator',
    'pgs_polynomial_joint': W + 'test_pgs_polynomial_joint::test_pgs_polynomial_joint_rows_on_simulator',
    'pgs_tendon_coupling': W + 'test_pgs_tendon_coupling::test_pgs_tendon_coupling_rows_on_simulator',
    'pgs_tendon_rows': W + 'test_pgs_tendon_rows::test_pgs_tendon_rows_rows_on_simulator',
    'pgs_compliant_joint': W + 'test_pgs_compliant_joint::test_pgs_compliant_joint_rows_on_simulator',
    'pgs_joint_block': W + 'test_pgs_joint_block::test_pgs_joint_block_rows_on_simulator',
    'pgs_joint_rows': W + 'test_pgs_joint_rows::test_pgs_joint_rows_rows_on_simulator',
    'pgs_clutch': W + 'test_pgs_clutch::test_pgs_clutch_on_simulator',
    'pgs_motor_limit': W + 'test_pgs_motor_limit::test_pgs_motor_limit_on_simulator',
    # TGS: contact and friction hooks, warm start, inserts, joint friction loss
    'tgs_active_rows': W + 'test_tgs_active_rows::test_tgs_active_rows_on_simulator',
    'tgs_compliance': W + 'test_tgs_compliance::test_tgs_compliance_on_simulator',
    'tgs_dynamic_islands': W + 'test_tgs_dynamic_islands::test_tgs_dynamic_islands_on_simulator',
    'tgs_history_timestep': W + 'test_tgs_history_timestep::test_tgs_history_timestep_on_simulator',
    'tgs_frame_transport': W + 'test_tgs_frame_transport::test_tgs_frame_transport_on_simulator',
    'tgs_stick': W + 'test_tgs_stick::test_tgs_stick_on_simulator',
    'tgs_frame_warmstart': W + 'test_tgs_frame_warmstart::test_tgs_frame_warmstart_on_simulator',
    'tgs_distance_range': W + 'test_tgs_distance_range::test_tgs_distance_range_on_simulator',
    'tgs_joint_loss': W + 'test_tgs_joint_loss::test_tgs_joint_loss_on_simulator',
    'tgs_rotational_friction': W + 'test_tgs_rotational_friction::test_tgs_rotational_friction_on_simulator',
    # NoSlip: corrections and the conveyor insert
    'noslip_sweep': W + 'test_noslip_sweep::test_noslip_sweep_on_simulator',
    'noslip_spin_budget': W + 'test_noslip_spin_budget::test_noslip_spin_budget_on_simulator',
    'noslip_anchor_history': W + 'test_noslip_anchor_history::test_noslip_anchor_history_on_simulator',
    'noslip_patch_motion': W + 'test_noslip_patch_motion::test_noslip_patch_motion_on_simulator',
    'noslip_conveyor': W + 'test_noslip_conveyor::test_noslip_conveyor_on_simulator',
    # sleep: noslip="sleep" (two host stages), Sleep(source="noslip"), decisions, wake, joints
    'noslip_sleep': W + 'test_noslip_sleep::test_noslip_sleep_on_simulator',
    'sleep_after_noslip': W + 'test_sleep_after_noslip::test_sleep_after_noslip_on_simulator',
    'sleep_hysteresis': W + 'test_sleep_hysteresis::test_sleep_hysteresis_kernel_on_simulator',
    'sleep_island_energy': W + 'test_sleep_island_energy::test_sleep_island_energy_on_simulator',
    'sleep_impulse_memory': W + 'test_sleep_impulse_memory::test_sleep_impulse_memory_on_simulator',
    'sleep_excitation': W + 'test_sleep_excitation::test_sleep_excitation_on_simulator',
    'loop_sleep_transition': W + 'test_loop_sleep_transition::test_loop_sleep_transition_on_simulator',
}
# tgs_exit: the record hook (tgs_restart.record) keeps the substep exits on the host and has no kernel; the test also
# checks that the restore is refused off cpu on the trainium Sim too
NO_KERNEL = {'tgs_restart': W + 'test_tgs_restart::test_tgs_restart_restore_refused_on_the_simulator'}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_variant_runs_as_a_host_stage_on_trainium(name):
    _trainium.check(CASES[name])


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(NO_KERNEL))
def test_variant_without_kernel_runs_as_a_host_stage_on_trainium(name):
    _trainium.check(NO_KERNEL[name], kernels=False)
