"""``_ports.own_batches`` gives one row per environment whatever the kernel's layout (2026-12-28: it reshaped every
output tile as 128 x G rows, so the outputs of a kernel that spreads one environment over P partitions came back
in the wrong rows).

The stand-ins need no toolchain: a kernel that packs G = 2 environments per partition, and the P = 4 kernel of
``tests/ops/test_launch_partitions.py``, whose ``batches`` also takes a scalar here (as the kernels launched through
``own_batches`` take ``dt``). Each output row k must be environment k, as ``ops.launch`` gives it.
"""

import numpy as np
import pytest

from neuron_sim.mpm.wiring import _ports
from tests.ops import test_launch_partitions as wide


class _Grouped:
    """A G = 2 stand-in: tiles ``(128, 2, rows, width)``, one environment per (partition, group) slot."""

    segment = 'test_grouped'
    G = 2
    partitions = 1
    reads = ('x', 'dt')
    writes = ('y',)

    def __init__(self):
        self.launches = 0

    def batches(self, data):
        step = float(np.asarray(data.dt))
        for start in range(0, data.nenv, 256):
            indices = np.arange(start, start + 256)
            indices[indices >= data.nenv] = 0
            yield np.asarray(data.x, np.float32)[indices].reshape(128, 2, 3, 2), step

    def simulate_batch(self, x, dt):
        self.launches += 1
        return x * dt


class _Wide(wide._WideKernel):
    """The P = 4 stand-in, whose ``batches`` also reads the scalar ``dt`` and scales the output ``x`` by it."""

    def batches(self, data):
        self.dt = float(np.asarray(data.dt))
        yield from super().batches(data)

    def simulate_batch(self, x, m):
        outputs = super().simulate_batch(x, m)
        return (outputs[0] * self.dt, *outputs[1:])


@pytest.mark.parametrize('nenv', [1, 130, 300])
def test_grouped_kernel_gives_one_row_per_environment(nenv):
    kernel = _Grouped()
    x = np.arange(nenv * 6, dtype=np.float32).reshape(nenv, 3, 2)
    result = _ports.own_batches(kernel, 'sim', nenv, {'x': x, 'dt': np.float32(.5)}, y=((nenv, 3, 2), np.float32))
    assert kernel.launches == -(-nenv // 256)
    np.testing.assert_array_equal(result['y'], x * .5)


@pytest.mark.parametrize('nenv', [1, 32, 37, 70])
def test_wide_kernel_gives_one_row_per_environment(nenv):
    kernel = _Wide()
    x, m = wide._ports(nenv)
    result = _ports.own_batches(kernel, 'sim', nenv, {'x': x, 'm': m, 'dt': np.float32(.25)},
                                x=(x.shape, np.float32), s=(m.shape, np.float32), c=(m.shape, np.float32))
    assert kernel.launches == -(-nenv // wide.ENVS)
    np.testing.assert_array_equal(result['x'], 2 * x * .25)
    np.testing.assert_array_equal(result['s'], 3 * m)
    np.testing.assert_array_equal(result['c'], 5 * m)
