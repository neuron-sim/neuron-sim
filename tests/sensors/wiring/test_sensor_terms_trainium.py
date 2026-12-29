"""The in-step sensor operators on a trainium Sim, with every launch in the NKI simulator.

The operators that ``sensors.Options`` switches on inside the step run in the host stage ``sensor_terms``: on
``"trainium"`` it is a host stage of the resident step (``plan.Implementation.host_trainium``). After the plan copies
``sensordata`` into ``sensor_raw`` on the device, the stage reads ``sensor_raw``, ``time`` and the terms' state off
the resident batch, each term launches its operator's kernel on the NeuronCore, and the frame and the state go back
into the resident batch before the sensor schedule's launch samples and holds it.

Each term replays its simulator test (tests/sensors/wiring/test_sensor_terms_device.py,
``tests.solver.wiring._trainium.check``): with the Sim on trainium the term launches its kernel and never its NumPy
reference, each call agrees with the reference path on the same inputs within the kernel tests' bound, the Sim keeps
the device result, and every record (``sensordata``, every field of the sensors handle) equals the simulator's bit for
bit over the test's three steps and two more; each trainium step runs ``sensor_terms`` on the host and every other
stage as a resident launch.

``tests/chip/sensors/test_sensor_terms_trainium.py`` runs the same cases on a NeuronCore; it has not run on a chip yet.
"""

import pytest

from neuron_sim.sensors.wiring import sensor_terms
from tests.solver.wiring import _trainium

TEST = 'tests.sensors.wiring.test_sensor_terms_device::test_sensor_term_runs_its_kernel_on_the_simulator'


@pytest.mark.simulator
@pytest.mark.parametrize('name', sensor_terms.ORDER)
def test_sensor_term_runs_as_a_host_stage_on_trainium(name):
    _trainium.check(TEST, name=name)
