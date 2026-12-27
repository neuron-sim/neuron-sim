"""linesearch_mass_derivatives on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on
the core.

The simulator test replays each backend in a fresh interpreter (``run_worker``); here the same ``replay`` runs in
this process, where its launches reach the core.
"""

import pytest

from tests.solver.linesearch import test_linesearch_mass_derivatives as simulator
from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator))


@pytest.fixture(autouse=True)
def in_process(monkeypatch):
    monkeypatch.setattr(simulator, 'run_worker', simulator.replay)
