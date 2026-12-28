"""Binds the advance's entry state, lumped nodal mass and load to fem_linear_implicit as the advance option.

Fixed nodes are stationary supports (prescribed velocity zero). The operator runs on the Sim's device
(``inputs['device']``): on cpu its NumPy reference; on the simulator (and trainium) its kernel, which has no
array-level entry: it is built for the rest mesh and the round count and launched port by port with ``ops.launch``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import axes, device, step

CONSTANTS = ('iterations',)


def run(inputs, iterations):
    on = device(inputs)
    if on != 'reference':
        return _launch(inputs, iterations, on)
    result = ops.reference('fem_linear_implicit')(
        inputs['reference'], inputs['tets'], inputs['position'], inputs['velocity'], inputs['nodal_load'],
        inputs['lame_lambda'], inputs['lame_mu'], inputs['nodal_mass'], step(inputs), iterations,
        inputs['valid'], axes(inputs['fixed']))
    return dict(position=result.position, velocity=result.velocity)


def _launch(inputs, iterations, on):
    """The kernel of ``fem_linear_implicit`` on ``on``: built for the rest mesh and ``iterations``, its ports laid out
    by the kernel's own ``inputs`` (the reference's arguments without the mesh and the round count)."""
    from neuron_sim.fem.core.fem_linear_implicit.kernel import BINDING

    position = inputs['position']
    kernel = ops.build('fem_linear_implicit', np.asarray(inputs['reference'], np.float32), np.asarray(inputs['tets']),
                       iterations)
    data = kernel.inputs(position, inputs['velocity'], inputs['nodal_load'], inputs['lame_lambda'],
                         inputs['lame_mu'], inputs['nodal_mass'], step(inputs), inputs['valid'],
                         np.broadcast_to(axes(inputs['fixed']), position.shape))
    result = ops.launch(kernel, device=on, **{name: getattr(data, name) for name in BINDING.reads})
    return {name: result[name].reshape(position.shape).astype(position.dtype) for name in ('position', 'velocity')}
