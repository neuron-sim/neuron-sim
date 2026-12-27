"""Trainium: directed contact wrench queries between bodies, checked as in the simulator test."""

import numpy as np
import pytest

from tests.contact.core import test_contact_wrench_view as simulated
from tests.support.chip_rerun import active, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulated, exclude={
    'test_loads': 'restated below with the launch count of every case',
}))


@pytest.mark.parametrize('name,envs', [('twist', 1), ('swapped', 1), ('couple', 1), ('filters', 7),
                                       ('empty', 7), ('no_slots', 1), ('shift', 7), ('dynamic', 7), ('dynamic', 129)])
def test_loads(name, envs):
    from neuron_sim.contact.core.contact_wrench_view import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    args = simulated._case(name, envs, 9, 5) if envs == 129 else simulated._case(name, envs)
    for array in args.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    model, data = device.bind(**args)
    program = device.build(model)
    idle = program.idle(data)
    before = active().launches
    with simulator_only(launch=not idle):
        result = program.simulate(data)
    assert active().launches - before == (0 if idle else (envs + 127) // 128)
    simulated._check(args, {field: getattr(result, field) for field in program.writes}, name)
