"""Gather current world positions and local-to-world matrices of selected bodies, geoms and cameras on Trainium.

The simulator cases of tests/render/export/test_render_world_pose.py, launched on a NeuronCore.
``test_current_frame`` counts the NKI simulator runs there; here it counts the launches on the chip.
"""

import sys

import numpy as np
import pytest

from neuron_sim.render.export.render_pose import export_render_pose
from tests.render.export import test_render_world_pose as cases
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun(cases, exclude={
    'test_current_frame': 'it counts the NKI simulator runs; restated below with the launches on the core',
}))


@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 1), (129, 1), (129, 2)])
@pytest.mark.parametrize('order,seed', [(cases.FULL, 119), (cases.ORDERED, 505), (cases.SPARSE, 808)])
def test_current_frame(scene, nenv, group, order, seed):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export import render_world_pose

    _, model = scene
    data = cases.frame(scene, nenv, seed)
    reference = export_render_pose(model, data)
    kernel = cases.bind(model, order, group)
    if order == cases.FULL:
        assert render_world_pose.build(model, group) is kernel
    for kind, ids in zip(cases.KINDS, order, strict=True):
        binding = getattr(kernel, kind)
        assert binding.ids == ids
        assert binding.mask == tuple(obj != -1 for obj in ids)

    def witness(call, event, arg):
        if event == 'call':
            assert call.f_code is not export_render_pose.__code__

    previous = sys.getprofile()
    sys.setprofile(witness)
    try:
        with launched() as block:
            actual = kernel.simulate(data)
    finally:
        sys.setprofile(previous)
    assert block.launches == (nenv + 128 * group - 1) // (128 * group)
    cases.check(actual, reference, order)
    for name in kernel.reads:
        np.testing.assert_array_equal(getattr(data, name), getattr(reference, name))
        assert not np.shares_memory(getattr(actual, name), getattr(data, name))
    assert kernel.instructions['DMA'] == 12
    assert kernel.instructions['Vector'] == {cases.FULL: 6, cases.ORDERED: 12, cases.SPARSE: 14}[order]
    assert kernel.sbuf_peak == 48 * group * (8 + sum(map(len, order))) <= _conv.CAPACITY
