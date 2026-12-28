"""Binds the actuator lengths and moments of the simulation to tgs_transmission_limit and updates qvel."""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _coordinates


def run(sim, actuator_length, actuator_moment, qvel, qLD, qLDiagInv, *, lower, upper, substeps, iterations):
    """Keep actuator lengths inside ``[lower, upper]`` before the step, writing only ``qvel``.

    Lengths and moments are the simulation's, from the last computed positions; they are frozen
    for the call. A fresh Sim and a row of ``sim.reset`` with no forward since hold the lengths and moments
    of the reset; those rows get both from their current positions on the host (the transmission after
    kinematics, the centre-of-mass pass and tendons), the other rows keep their stored values. ``lower``
    and ``upper`` broadcast to ``(nenv, nout)``; ``None`` takes the model's ``actuator_lengthrange``, with
    no bound on outputs whose range is empty. The inverse mass is the
    diagonal of ``M^-1`` from the factored mass matrix of the last computed positions (``qLD``,
    ``qLDiagInv``); the operator takes one weight per DOF. The step advances the positions. The operator runs
    on the Sim's device (its kernel on ``"simulator"`` and ``"trainium"``). Returns the new ``qvel`` with the
    operator's ``TransmissionLimitTrace``.
    """
    dtype = qvel.dtype
    model = sim._model.cast(dtype)
    if lower is None or upper is None:
        span = np.asarray(model.actuator_lengthrange)
        if span.shape != (actuator_length.shape[1], 2):
            raise ValueError(f'tgs_transmission_limit: {actuator_length.shape[1]} actuator outputs and '
                             f'{len(span)} length ranges; give lower and upper')
        bounded = span[:, 0] < span[:, 1]
        if lower is None:
            lower = np.where(bounded, span[:, 0], -np.inf).astype(dtype)
        if upper is None:
            upper = np.where(bounded, span[:, 1], np.inf).astype(dtype)
    inv_mass = _coordinates.inverse_mass_diagonal(model, qLD, qLDiagInv, np.arange(model.nv),
                                                  'tgs_transmission_limit', sim)
    stale = _coordinates.unfactored_rows(model, qLDiagInv)
    if len(stale):
        length, moment = _coordinates.host_transmission(sim, stale, actuator_length.dtype, 'tgs_transmission_limit')
        actuator_length, actuator_moment = np.array(actuator_length), np.array(actuator_moment)
        actuator_length[stale], actuator_moment[stale] = length, moment
    result = ops.run(
        'tgs_transmission_limit', actuator_length, actuator_moment, qvel, inv_mass, lower, upper,
        model.opt.timestep, int(substeps), int(iterations), device=sim._device)
    return {'qvel': result.qvel[..., -1], 'trace': result}
