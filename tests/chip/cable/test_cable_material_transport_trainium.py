"""``Options(transport='material')`` on a NeuronCore: the schedule of tests/cable/wiring/
test_cable_material_transport_trainium.py (grid changes, steps with and without a bind, a reset, a save and restore)
on device "trainium", against the simulator after every step. The NKI simulator run of trainium code is bit for bit;
on the chip the committed cable is held to the bound of the cable unit tests (``cases.check``, as
tests/chip/cable/test_cable_resident_steps.py does), ``cable_transported``, ``cable_marker`` and ``cable_scalar``
to the transport bound of tests/cable/wiring/test_cable_material_transport.py (``close``), the time bit for bit.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import numpy as np
import pytest

from neuron_sim.cable.core import cable_step_state as schema
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_material_transport_trainium import ADDED, schedule

pytestmark = pytest.mark.chip


def test_transport_on_trainium_as_on_the_simulator(tmp_path):
    actual, expected = schedule('trainium', tmp_path), schedule('sim', tmp_path)
    assert len(actual) == len(expected)
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        try:
            cases.check({name: got[name] for name in schema.AXES}, {name: want[name] for name in schema.AXES},
                        tuple(schema.AXES))
            for name in ADDED:
                np.testing.assert_array_equal(np.isfinite(got[name]), np.isfinite(want[name]))
                finite = np.isfinite(want[name])
                close(got[name][finite], want[name][finite])
        except AssertionError as error:
            raise AssertionError(f'record {index + 1}: {error}') from error
        np.testing.assert_array_equal(got['time'], want['time'])
