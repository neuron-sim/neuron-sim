"""The drive chain and the PD laws on a simulator Sim run their operators' kernels, never the NumPy references.

The chain (``Options(inserts=...)``, ``Options(drive=...)``) and the PD laws (``Options(pd_law=...)``) run on the host
between the simulator's kernels. They pass the Sim's device to their members, which call ``ops.run(..., device=...)``.
One operator of each kind: an ``entry`` insert (``drive_slew``), a ``prepared`` insert (``action_slew_profile``, through
``chain.run``), a PD law (``pd_nullspace``), and the chain's own standard ``actuation`` operator, which runs its segment
kernel when the chain has no drive law. ``tests/actuation/wiring/device_routing.py`` replays each operator's cpu wiring
test on the simulator and compares; the other members are in the ``test_on_simulator_*`` files next to this one.
"""

import pytest

from tests.actuation.wiring import device_routing

CASES = {
    'drive_slew': 'tests.actuation.wiring.test_drive_slew::test_drive_slew_conditions_ctrl_in_step',
    'action_slew_profile': 'tests.actuation.wiring.test_action_slew_profile::test_action_slew_profile_limits_ctrl_in_step',
    'pd_nullspace': 'tests.actuation.wiring.test_pd_nullspace::test_pd_nullspace_adds_task_and_posture_force_in_step',
    # a ctrl-stage insert only: the chain's actuation is the standard operator, its segment kernel on the simulator
    'actuation': 'tests.actuation.wiring.test_drive_slew::test_drive_slew_conditions_ctrl_in_step',
}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_runs_its_kernel_on_the_simulator(name):
    device_routing.check(name, CASES[name])


def _on_simulator(build):
    """``build`` with every Sim it makes on the simulator."""
    from unittest import mock

    from neuron_sim.sim import Sim

    init = Sim.__init__

    def sim_init(self, source, nenv=1, _device='cpu', *args, **kwargs):
        kwargs.pop('device', None)
        init(self, source, nenv, 'sim', *args, **kwargs)

    def made(options):
        with mock.patch.object(Sim, '__init__', sim_init):
            return build(options)

    return made


@pytest.mark.simulator
@pytest.mark.parametrize('law', ['drive_backlash', 'drive_slider_crank'])
def test_nan_state_on_the_simulator_stays_in_its_row(law):
    """On the simulator a member's kernel does not refuse the batch as its NumPy reference does on cpu
    (``test_chain_bad_state``): the diverged environment's row gets the kernel's output. The other rows are those of
    a run without the NaN, bit for bit: the kernels compute each environment on its own."""
    import numpy as np
    from numpy.testing import assert_array_equal

    from neuron_sim import actuation, ops
    from tests.actuation.wiring import test_chain_bad_state as bad_state
    from tests.actuation.wiring import test_drive_slider_crank as crank
    from tests.actuation.wiring.test_drive_lag import NENV, case

    if law == 'drive_backlash':
        rng = np.random.default_rng(7)
        constants = dict(gap=np.array([.01, .02, 0], np.float32), stiffness=np.array([300, 200, 100], np.float32),
                         damping=np.array([2, 1, .5], np.float32),
                         forcerange=np.array([[-5, 5], [-4, 4], [-3, 3]], np.float32))
        writes = dict(drive_backlash_input_pos=rng.uniform(-.2, .2, (NENV, 3)).astype(np.float32),
                      drive_backlash_input_vel=rng.uniform(-1, 1, (NENV, 3)).astype(np.float32))
        build, options = case, actuation.Options(inserts=(ops.Use('drive_backlash', **constants),))
        state = ('act', 'actuator_force', 'qfrc_actuator', 'qpos', 'qvel')
    else:
        writes = None
        build = bad_state.crank_case
        options = actuation.Options(drive=ops.Use('drive_slider_crank', actuators=np.array([0]), **crank.GEOMETRY))
        state = ('actuator_force', 'qfrc_actuator', 'qpos', 'qvel')
    bad, _ = bad_state.stepped(_on_simulator(build), options, True, writes)
    clean, _ = bad_state.stepped(_on_simulator(build), options, False, writes)
    got, expected = bad.read(*state), clean.read(*state)
    for name in state:
        assert_array_equal(got[name][bad_state.GOOD], expected[name][bad_state.GOOD], err_msg=name)
    got, expected = bad.solver('actuation').read(), clean.solver('actuation').read()
    for name in expected:
        assert_array_equal(got[name][bad_state.GOOD], expected[name][bad_state.GOOD], err_msg=name)
