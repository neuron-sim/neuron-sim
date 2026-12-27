"""newton_equality_direction on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the
core.

The simulator tests replay each level in a fresh interpreter (``run_replay``) and loop over the simulator and the
compiler levels; here ``replay`` runs at the simulator level in this process, where its launches reach the core.
"""

import hashlib
import json

import numpy as np
import pytest

from tests.solver.newton_directions import test_newton_equality_direction as simulator
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator, exclude={
    'test_frozen_replay': 'replayed below at the simulator level only',
    'test_capacity': 'capacity check of the built kernel; launches nothing',
}))


def _replay(path, level):
    records = path.parent / level
    simulator.replay(path, level, records)
    record = json.loads((records / 'record.json').read_text())
    assert record['level'] == level and record['input_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    return np.load(records / 'direction.npy', allow_pickle=False).reshape(-1, 2)[:record['nenv']]


@pytest.fixture(autouse=True)
def in_process(monkeypatch):
    monkeypatch.setattr(simulator, 'run_replay', _replay)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frozen_replay(tmp_path, nenv):
    path = tmp_path / 'system.npz'
    simulator.freeze(path, nenv)
    numpy_ref = _replay(path, 'reference')
    with launched():
        direction = _replay(path, 'nki')
    simulator.compare(path, direction, numpy_ref)
