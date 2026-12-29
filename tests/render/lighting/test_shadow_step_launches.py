"""Launches of the shadow step's host form (``step_shadow.build``, a step with a shadow map).

2026-12-29 chip run: a step with a 256-texel map took 151 ms on trainium against 3.2 ms without shadows. On
trainium the host form launches every kernel of its local plan on its own, and each launch is a round trip to the
device. The receiver queries (one per pixel and light) and the shading (one per pixel) went 128 to a launch: 144
query launches and 48 shading launches a step for two 64 x 48 images. They now take ``128 * lanes`` a launch, lanes
up to 16 (``step_shadow._packed``); every lane is computed by the same operations, so the published fields are
those of one lane a partition, bit for bit.
"""

from collections import Counter
from unittest import mock

import numpy as np
import pytest

from neuron_sim.render.solver import Options
from neuron_sim.runtime import conv, executor
from neuron_sim.sim import Sim
from tests.render.lighting.test_step_shadow_maps import CASES, SCENE

pytestmark = pytest.mark.simulator

FIELDS = ('shadow_visibility', 'shadow_ray_geomid', 'shadow_geomid', 'shadow_position', 'shadow_rgb')


def _sim(nenv=2):
    sim = Sim(SCENE, nenv=nenv, device='sim')
    sim.write(qvel=np.linspace(.2, .6, nenv, dtype=np.float32)[:, None])
    sim.attach(Options(shadows=True, **CASES['filter'][0]))
    return sim


def test_packed_lanes():
    from neuron_sim.render.lighting.step_shadow import _packed

    lanes = lambda count, G=1: _packed(lambda value: value, count, G)  # noqa: E731
    assert [lanes(count) for count in (1, 128, 129, 768, 2048, 2049, 10**6)] == [1, 1, 2, 8, 16, 16, 16]
    assert lanes(10**6, G=2) == 2

    def tight(value):
        if value > 4:
            raise conv.CapacityError('over')
        return value

    assert _packed(tight, 10**6, 1) == 4


def test_query_lanes_are_bit_identical():
    """The receiver queries of one frame (2 environments, two 16 x 12 cameras, 3 lights: 2,304 queries) with 1 and 8
    lanes a partition: the same fields bit for bit, in 18 and 3 launches."""
    from neuron_sim.render.lighting.render_shadow_step import kernel as render_shadow_step

    sim = _sim()
    sim.step()
    model, data = sim._model.cast(np.float32), sim._data
    frames, launches = [], []
    for lanes in (1, 8):
        kernel = render_shadow_step.build(model, 1, lanes=lanes)
        assert kernel.G == lanes and kernel.poses.G == kernel.raster.G == 1
        frame = kernel.raster.simulate(kernel.poses.simulate(data))
        launches.append(len(list(kernel._queries(frame, render_shadow_step.light_ids(model)))))
        frames.append(kernel.simulate(data))
    assert launches == [18, 3]
    for name in ('position', 'valid', 'visibility', 'ray_dist', 'ray_geomid'):
        np.testing.assert_array_equal(getattr(frames[1], name), getattr(frames[0], name), err_msg=name)


def test_step_launches_queries_and_shading_packed():
    """One step with a map, 2 environments with two 16 x 12 cameras and 3 lights: two query launches (2,304 queries,
    16 lanes) and one shading launch (768 pixels, 8 lanes), where 128 a launch took 18 and 6."""
    sim = _sim()
    sim.step()
    launch, counts = executor.launch, Counter()

    def counted(kernel, *args):
        counts[kernel.segment] += 1
        return launch(kernel, *args)

    with mock.patch.object(executor, 'launch', counted):
        sim.step()
    assert counts['render_shadow_step'] == 2 and counts['shadow_lighting'] == 1, counts
    assert sim.read(*FIELDS)['shadow_visibility'].any()
