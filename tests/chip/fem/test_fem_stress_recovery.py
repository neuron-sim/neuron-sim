"""fem_stress_recovery on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.core import test_fem_stress_recovery as simulator
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator, exclude={
    'test_nki': 'it pins the interface stress to a value of the simulator\'s host arithmetic; restated below with the '
                'checks of test_trn2',
}))


@pytest.mark.parametrize('case,nenv', simulator.CASES)
def test_nki(case, nenv):
    """The checks of ``simulator.test_trn2``, the compiled trn2 program: ``simulator.test_nki`` also pins the interface
    stress to exactly [5, -3], a property of the simulator's host arithmetic that the compiled program does not have
    either; the field tolerances are the same at every level."""
    from neuron_sim.fem.core.fem_stress_recovery import kernel as recovery
    from tests.support.kernel_contract_checks import simulator_only

    data = simulator._frame(case, nenv)
    expected = simulator.numpy_ref(**data)
    with launched() as block, simulator_only():
        actual = recovery.fem_stress_recovery(**data)
    assert block.launches == (nenv + 127) // 128
    simulator._check(actual, expected)
