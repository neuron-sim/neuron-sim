"""The terms of joined links on a NeuronCore, with the joined topics resident on the device.

Each scene of tests/coupling/wiring/test_joined_trainium.py is built on device "trainium": the joined topics are
placed in device memory, the term reads their state from the resident batch, launches its kernels on the core and
writes the state back, and the resident programs step from what it wrote. ``compare`` runs the call of the row and
the coupled steps next to the same scene on cpu (the simulator for the scenes with a cable, which has no cpu step),
every written field within 16 float32 eps of 1 + |value|, the bound of the simulator tests. The terms the trainium
programs cannot run are refused when a trainium Sim attaches them, with the reason.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

import neuron_sim as ns
from tests.coupling.wiring import test_fem_pbd_binding
from tests.coupling.wiring.test_joined_trainium import REFUSED, SCENES, compare
from tests.fem.core.test_step_fem_behaviour import XML as FEM_XML

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', sorted(SCENES))
def test_joined_term_on_trainium(name):
    compare(SCENES[name], 'trn')


def test_refused_term_on_a_trainium_sim():
    """pbd_fem_interface next to resident FEM and PBD: refused at attach, naming its stage inside the step."""
    from neuron_sim.sim import Sim

    sim = Sim(FEM_XML, test_fem_pbd_binding.NENV, 'trainium')
    with pytest.raises(NotImplementedError, match='pbd_fem_interface runs a stage inside the step on the host'):
        sim.attach(*test_fem_pbd_binding.topics(),
                   ns.coupling.Options(ns.coupling.Link('fem', 'pbd'), terms=['pbd_fem_interface']))
    assert 'pbd_fem_interface' in REFUSED
