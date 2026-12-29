"""Render tables too large for one partition are refused at attach on a NeuronCore: the environment_light mip chain
(``levels``) and the ``weight_texture`` of ``Options.layers``, as in tests/render/wiring/test_table_capacity.py,
with the bytes per partition the simulator gives.

Written before a chip run: these cases have not run on a NeuronCore yet.
"""

import pytest

from neuron_sim.sim import Sim
from tests.render.wiring.test_table_capacity import _bytes, _large

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', ['environment_lighting', 'material_layer_blend'])
def test_a_large_table_is_refused_at_attach_on_trainium(name):
    from neuron_sim.runtime.conv import CapacityError

    scene, options, field = _large(name)
    with pytest.raises(CapacityError) as on_simulator:
        Sim(scene, 2, 'simulator').attach(options)
    with pytest.raises(CapacityError, match=f'render Options.{field}') as caught:
        Sim(scene, 2, 'trainium').attach(options)
    assert _bytes(caught.value) == _bytes(on_simulator.value)
