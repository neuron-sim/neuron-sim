"""Trainium: fixed capsule-capsule slots against MuJoCo C and the NumPy reference, with the simulator test's checks.

The simulator tests that call ``Kernel.simulate`` outside a witness run here inside ``executor.using('trn')``,
so those launches go to the NeuronCore too.
"""

import pytest

from tests.contact.narrowphase import test_narrowphase_capsule_capsule as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('angle,offset,count', [(0, (.1, 0, 0), 2), (90, (0, .1, 0), 1),
                                                (90, (.6, 0, .6), 1), (90, (0, 0, 0), 1)])
def test_pair_on_trainium(monkeypatch, angle, offset, count):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_pair(angle, offset, count)


def test_empty_family_on_trainium(monkeypatch):
    from neuron_sim.runtime import executor
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    with executor.using('trn'):
        simulated.test_empty_family()


@pytest.mark.parametrize('half1,half2', [(1e-10, .5), (.5, 1e-10), (1e-10, 1e-10)])
def test_point_segments_preserve_other_family_on_trainium(monkeypatch, half1, half2):
    from neuron_sim.runtime import executor
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    with executor.using('trn'):
        simulated.test_point_segments_preserve_other_family(half1, half2)


@pytest.mark.parametrize('nenv,group', [(128, 1), (256, 2)])
def test_arm_on_trainium(monkeypatch, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_arm(nenv, group)


def test_padding_on_trainium(monkeypatch):
    from neuron_sim.runtime import executor
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    with executor.using('trn'):
        simulated.test_padding()
