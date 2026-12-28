"""The six joined-link terms that run their kernels through a device entry: mpm_fem_coupling, mpm_fem_heat_exchange,
mpm_pbd_exchange, sph_fem_heat_exchange, sph_mpm_drag and sph_mpm_heat_exchange.

Each operator's kernel role has an array-level function that takes the reference's arguments, so ``ns.ops.run``
calls it on the simulator and on trainium, the coupling options attach the terms on the simulator (their coupled
steps there are checked against cpu in tests/coupling/wiring), and the status is the one their chip tests earned.
"""

from importlib import import_module

import pytest

import neuron_sim as ns
from neuron_sim.coupling import solver

TERMS = ('mpm_fem_coupling', 'mpm_fem_heat_exchange', 'mpm_pbd_exchange', 'sph_fem_heat_exchange', 'sph_mpm_drag',
         'sph_mpm_heat_exchange')


def test_no_joined_term_is_kept_off_the_simulator():
    assert not hasattr(solver, '_REFERENCE_ONLY')


@pytest.mark.parametrize('name', TERMS)
def test_term_has_a_device_entry(name):
    operator = ns.ops.get(name)
    assert operator.invocation == 'entry' and operator.device_entry == name
    assert operator.devices == ('reference', 'sim', 'trn')
    assert operator.signature_match is True
    assert operator.wired


@pytest.mark.parametrize('name', TERMS)
def test_status_is_verified_on_trainium(name):
    declared = import_module(f'neuron_sim.coupling.deformable.{name}').OPERATOR
    assert declared.status == ns.ops.get(name).status == 'chip'
    assert ns.ops.get(name).verified == 'verified on Trainium'
