"""The in-step sensor operators on a NeuronCore: the cases of tests/sensors/wiring/test_sensor_terms_trainium.py with
every launch on the chip.

Each term replays its simulator test with the Sim on ``"trainium"`` (``tests.solver.wiring._trainium.check_chip``):
``sensor_terms`` runs as a host stage of the resident step, each term launches its operator's kernel on the core and
never its NumPy reference, each call agrees with the reference path within the kernel tests' bound, and every record
matches the simulator's within ``tests.actuation.wiring.device_routing.bound``.

Written before a chip run: none of these cases has run on a NeuronCore yet; verified on the simulated trainium
runtime only.
"""

import pytest

from neuron_sim.sensors.wiring import sensor_terms
from tests.sensors.wiring.test_sensor_terms_trainium import TEST
from tests.solver.wiring import _trainium

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', sensor_terms.ORDER)
def test_sensor_term_runs_as_a_host_stage_on_trainium(name):
    _trainium.check_chip(TEST, name=name)
