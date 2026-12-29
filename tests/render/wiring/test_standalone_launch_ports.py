"""A render leaf launched as a standalone kernel on device "trainium" (``executor.using('trn')``), as the host
render passes and the shadow step's host form launch them.

2026-12-29 chip run: the raster leaf names its seven binding reads as ``reads`` and no ``input_names`` (the
resident step launches its adapter ``build_resident`` instead), while its kernel function takes eleven tensors
(the camera tables too). Launched on its own on the chip, ``device._compile`` bound the eleven tensors to the seven
reads with ``zip(..., strict=True)``: every shadow-map case, the host-pass operator cases and the calibrated screen
occlusion failed with "zip() argument 2 is shorter than argument 1". The simulated trainium replaced the standalone
launch with a plain simulator call, so it never compiled the kernel and hid it.

Now a kernel without ``input_names`` whose reads do not count its kernel inputs is launched on its own with its
kernel function's tensors in order, as the simulator does (``device._input_ports``); ``input_names`` that do not
count them are refused. The simulated trainium runs the trainium launch itself with a stand-in compile that binds the
tensors to the ports through the same function.
"""

from copy import copy

import numpy as np
import pytest

from tests.render.core.test_raster import scene

WORLD = ('<camera pos="0 0 3" resolution="17 9"/><geom type="sphere" size=".5"/>'
         '<geom type="plane" pos="0 0 -1" size="2 2 .1"/>')


def _leaf():
    from neuron_sim.render.core.raster import kernel as raster

    _, _, model, data = scene(WORLD, np.float32, 2)
    return raster.build(model), data


@pytest.mark.simulator
def test_raster_leaf_launches_standalone_on_trainium():
    """The raster leaf's standalone launches on the simulated trainium give the simulator's images and counters."""
    from neuron_sim.runtime import executor
    from tests.support.simulated_trainium import trainium

    leaf, data = _leaf()
    assert leaf.input_names is None and len(leaf.shapes) == 11 > len(leaf.reads)
    want = leaf.simulate(data)
    with trainium() as runtime, executor.using('trn') as scope:
        got = leaf.simulate(data)
    assert runtime.operators == scope.launches == len(list(leaf.batches(data)))
    assert not runtime.executed
    for name in leaf.writes:
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)
    assert (want.raster_geomid >= 0).any()


@pytest.mark.simulator
def test_simulated_trainium_refuses_input_names_that_miss_kernel_inputs():
    """``input_names`` that name fewer inputs than the kernel function takes are refused at the first standalone
    launch on the simulated trainium, as by the chip compile, listing both."""
    from neuron_sim.runtime import executor
    from tests.support.simulated_trainium import trainium

    leaf, data = _leaf()
    named = copy(leaf)
    named.input_names = leaf.reads
    args = next(leaf.batches(data))
    with trainium() as runtime, executor.using('trn'):
        with pytest.raises(ValueError, match=r'raster: the kernel function takes 11 tensors \(positions, .*\), its '
                                             r'input_names name 7 \(geom_xpos, '):
            executor.launch(named, *args)
    assert runtime.operators == 1
