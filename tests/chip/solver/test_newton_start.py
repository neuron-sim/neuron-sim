"""newton_start on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core.

The simulator test replays each backend in a fresh interpreter; here ``replay`` runs at the simulator level in this
process, where its launch reaches the core.
"""

import pytest

from tests.solver.newton import test_newton_start as simulator
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator, exclude={
    'test_replay': 'replayed below at the simulator level only',
}))


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('swapped', [False, True], ids=['original', 'swapped-warmstart'])
def test_replay(tmp_path, nenv, swapped):
    path = tmp_path / 'ports.npz'
    witness = simulator.freeze(path, nenv, swapped)
    output = tmp_path / 'nki.npy'
    with launched():
        simulator.replay(path, 'nki', output)
    simulator.compare(output, witness, 'nki')
