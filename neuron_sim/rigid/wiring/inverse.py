"""Inverse dynamics of the current state, for ``sim.query``: the generalized force that produces a given acceleration."""

import dataclasses

import numpy as np

from neuron_sim import ops


def _copy(data):
    return data.replace(**{field.name: getattr(data, field.name).copy() for field in dataclasses.fields(data)
                           if field.name not in ('nenv', 'dtype')})


def run(sim, qacc=None):
    """Return ``qfrc_inverse[nenv, nv]`` for ``qacc[nenv, nv]`` at the current state; the simulation is unchanged.

    ``qacc`` is an array of the simulation dtype; None uses the stored ``qacc`` (the acceleration of
    the last step or forward).

    reference, simulator: a forward pass runs on a copy of the state (positions, velocities,
    controls and loads as they are now), ``qacc`` replaces its acceleration and the ``inverse``
    stage runs on it. The constraint force is the reaction of that forward pass's constraint rows
    (joint limits, contacts, equalities, friction loss) evaluated at the requested acceleration, as
    MuJoCo's ``mj_inverse`` does: applying the result as ``qfrc_applied`` reproduces ``qacc``,
    also at an active limit or contact.
    trainium: the device path computes the same terms from the resident state (tendon springs and
    dampers included); with constraint rows it first runs, on the resident state, the passes of the
    forward pass the rows come from (collision, contact material, constraint assembly), into storage of
    the query's own. It needs one core and continuous dynamics without tendon armature, and raises
    ``NotImplementedError`` naming the reason otherwise.

    On every device each environment is its own row: a row of ``qacc`` that is not finite (also the
    stored acceleration of an environment that diverged) gives a result row that is not finite, and
    the other rows still get their answer.
    """
    if qacc is None:
        qacc = sim.read('qacc')['qacc']
    if sim._device == 'trn':
        from neuron_sim.rigid.core.dynamics_query.host import inverse_dynamics

        return inverse_dynamics(sim, qacc)
    from neuron_sim.runtime import launcher

    data, model = sim._data, sim._model
    if not isinstance(qacc, np.ndarray) or qacc.dtype != data.dtype:
        raise TypeError(f'qacc must be a NumPy array with dtype {data.dtype}')
    if qacc.shape != (data.nenv, model.nv):
        raise ValueError(f'qacc must have shape {(data.nenv, model.nv)}, got {qacc.shape}')
    launcher.set_recorder(sim._recorder)
    forwarded = launcher.run_plan(model, _copy(data), device=sim._device, nstep=0)
    result = ops.run('inverse', model, forwarded.replace(qacc=qacc.copy()), device=sim._device)
    return result.qfrc_inverse
