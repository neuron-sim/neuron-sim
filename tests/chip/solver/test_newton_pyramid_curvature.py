"""newton_pyramid_curvature on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the
core.

The simulator test replays each level in a fresh interpreter (``run``); here the same ``replay`` runs in this
process, where its launches reach the core.
"""

import numpy as np
import pytest

from tests.solver.newton import test_newton_pyramid_curvature as simulator
from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator, exclude={
    'test_resident_views': "emits into a caller's context; launches nothing",
    'test_build_contract': 'compile and capacity checks; launches nothing',
}))


def _run(path, level, records):
    simulator.replay(path, level, records)
    return np.load(records / 'curvature.npy', allow_pickle=False)


@pytest.fixture(autouse=True)
def in_process(monkeypatch):
    monkeypatch.setattr(simulator, 'run', _run)
