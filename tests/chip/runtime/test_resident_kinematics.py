"""Trainium: ``launcher.kinematics`` on a NeuronCore, on the resident batch.

The cases of tests/runtime/test_resident_kinematics.py on device "trainium": the kinematics, centre-of-mass and
com_vel passes of the step run on the resident batch (two stored batches, the second partly filled), with and
without body records. Their fields are those of a forward of the same state on cpu within the kernel bound; the
batch holds the same tensors with the same values afterwards (every field read back); a second call returns the
same values, and a write of the state is followed.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from tests.runtime.test_resident_kinematics import NAMES, NENV, build, close, forward, state

pytestmark = pytest.mark.chip


def _published(sim):
    """Every field of the resident batch of ``sim`` that holds device tensors, read back."""
    from neuron_sim.runtime import device

    data = sim._data
    return {name: device.read_field(data, name) for name, tensors in data.tensors.items()
            if tensors and all(tensor is not None for tensor in tensors)}


@pytest.mark.parametrize('override', [False, True])
def test_resident_kinematics_on_trainium(override):
    sim = build('trainium', NENV, override)
    tensors = {name: list(batches) for name, batches in sim._data.tensors.items()}
    before = _published(sim)
    first = launcher.kinematics(sim._model, sim._data, NAMES, device='trn')
    close(first, forward(sim, override))
    for name, batches in tensors.items():
        assert all(now is then for now, then in zip(sim._data.tensors[name], batches, strict=True)), name
    for name, value in _published(sim).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)
    again = launcher.kinematics(sim._model, sim._data, NAMES, device='trn')
    for name in NAMES:
        np.testing.assert_array_equal(again[name], first[name], err_msg=name)
    sim.write(**state(NENV, 1))
    close(launcher.kinematics(sim._model, sim._data, NAMES, device='trn'), forward(sim, override))
