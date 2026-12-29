"""The raster leaf launched as a standalone kernel on device "trainium" (``executor.using('trn')``).

2026-12-29 chip run: the shadow step with a map runs on the host on trainium and launches its raster leaf on the
core. The leaf names its seven binding reads as its ports (the resident step recognises that form and launches its
adapter, ``build_resident``), while its kernel function takes eleven tensors (``raster._PORTS``): the chip compile
mapped the tensors to the ports with ``zip(..., strict=True)`` and every shadow-map case failed. The simulated
trainium replaced the standalone launch with a plain simulator call, so it never compiled the kernel and hid it.

Now a standalone launch of the leaf names its eleven inputs (``raster._RasterKernel.ports``), and the simulated
trainium runs the trainium launch itself with a stand-in compile that binds the kernel function's tensors to the
ports as the chip compile does (``device._input_ports``).
"""

import numpy as np
import pytest

from tests.render.core.test_raster import scene

WORLD = ('<camera pos="0 0 3" resolution="17 9"/><geom type="sphere" size=".5"/>'
         '<geom type="plane" pos="0 0 -1" size="2 2 .1"/>')


@pytest.mark.simulator
def test_raster_launches_standalone_on_trainium():
    """The leaf's standalone launches on the simulated trainium give the simulator's images and counters."""
    from neuron_sim.render.core.raster import kernel as raster
    from neuron_sim.runtime import executor
    from tests.support.simulated_trainium import trainium

    _, _, model, data = scene(WORLD, np.float32, 2)
    leaf = raster.build(model)
    want = leaf.simulate(data)
    with trainium() as runtime, executor.using('trn') as scope:
        got = leaf.simulate(data)
    launches = len(list(leaf.batches(data)))
    assert runtime.operators == scope.launches == launches
    assert not runtime.executed
    for name in leaf.writes:
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)
    assert (want.raster_geomid >= 0).any()


@pytest.mark.simulator
def test_simulated_trainium_refuses_unnamed_kernel_inputs():
    """A kernel whose ports do not name every tensor of its kernel function is refused at its first standalone
    launch on the simulated trainium, as by the chip compile: the leaf launched on its binding reads, as before."""
    from neuron_sim.render.core.raster import kernel as raster
    from neuron_sim.runtime import executor
    from tests.support.simulated_trainium import trainium

    _, _, model, data = scene(WORLD, np.float32, 2)
    leaf = raster.build(model)
    assert leaf.input_names is None and len(leaf.shapes) == len(raster._PORTS) > len(leaf.reads)
    args = next(leaf.batches(data))
    with trainium() as runtime, executor.using('trn'):
        with pytest.raises(ValueError, match='raster: the kernel function takes 11 tensors .* name 7'):
            executor.launch(leaf, *args)
    assert runtime.operators == 1
