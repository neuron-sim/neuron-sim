"""Binds the simulation's body poses to render_instances: instance transforms for an external renderer."""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops


def run(xpos, xmat, sim, device, *, bodyid, local_pos, local_mat, scale, instance_id, visible=None):
    """``render_instances`` of a static instance table at the current body poses of every environment.

    ``bodyid``, ``local_pos``, ``local_mat``, ``scale``, ``instance_id`` and ``visible`` are the operator's
    instance table; the poses and scales are cast to the simulation's precision. On ``"reference"`` the
    NumPy reference runs; on a device the operator's kernel is built for this model and launched there.
    Returns the operator's ``RenderInstances``.
    """
    dtype = xpos.dtype
    table = dict(bodyid=np.asarray(bodyid), local_pos=np.asarray(local_pos, dtype),
                 local_mat=np.asarray(local_mat, dtype), scale=np.asarray(scale, dtype),
                 instance_id=np.asarray(instance_id))
    if visible is not None:
        visible = np.asarray(visible, bool)
    return place(sim._model, device, xpos, xmat, table, visible)


def place(model, device, xpos, xmat, table, visible=None):
    """``render_instances`` of the instance ``table`` (keywords ``bodyid``, ``local_pos``, ``local_mat``,
    ``scale``, ``instance_id``) at the body poses ``xpos``, ``xmat`` on ``device``: the NumPy reference on
    ``"reference"``; on a device the kernel built for ``model`` and the table, launched there."""
    if device == 'reference':
        return ops.reference('render_instances')(xpos, xmat, visible=visible, **table)
    from neuron_sim.runtime import executor

    kernel = ops.build('render_instances', model, **table)
    frame = SimpleNamespace(nenv=len(xpos), xpos=xpos, xmat=xmat)
    if visible is not None:
        frame.visible = visible
    with executor.using(device) as scope:
        result = kernel.simulate(frame)
    if device == 'trn' and not scope.launches:
        raise ops.DeviceUnavailable('render_instances: device="trainium" was asked for but no kernel launch '
                                    'reached the device')
    return result
