"""The simulator kernel cases of mpm_cell_resample, launched on the NeuronCore."""

import numpy as np
import pytest

from tests.mpm.domain import test_mpm_cell_resample as simulator
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(simulator, exclude={
    'test_operator_history_shapes': "it calls ops.run(device='simulator'); restated below with device='trainium'",
}))


@pytest.mark.parametrize('tail', [(), (2,), (3, 3)])
def test_operator_history_shapes(tail):
    from neuron_sim import ops
    from neuron_sim.mpm.domain.mpm_cell_resample import kernel as device

    particles, args = simulator.scene(np.float32, 7)
    history = np.random.default_rng(41).uniform(.1, .9, (7, 7, *tail)).astype(np.float32)
    particles = particles._replace(history=history)
    spec, _ = device.bind(particles, **args)
    assert spec.nhistory == max(1, int(np.prod(tail)))
    expected = simulator.mpm_cell_resample(particles, **args)
    with launched():
        outputs = ops.run('mpm_cell_resample', particles, device='trainium', **args)
    actual = simulator.Result(simulator.Particles(*(outputs[name] for name in device.PARTICLE)),
                              *(outputs[name] for name in device.BINDING.writes[9:]))
    assert actual.particles.history.shape == history.shape
    simulator.compare(actual, expected)
