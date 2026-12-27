"""Associate one control period per environment with its last physical frame."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="interface_control_outcome",
    summary="Reduce per-substep reward, flag and observation tapes to one outcome per environment control period.",
    reference=(),
    kernel=(),
    static=(),
    host=("ControlOutcome", "control_outcome"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class ControlOutcome:
    accepted: np.ndarray
    steps: np.ndarray
    completion_step: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    final_observation: np.ndarray | dict[str, np.ndarray]


def control_outcome(physical_step, reward, valid, terminated, truncated, observation) -> ControlOutcome:
    """Reduce aligned (environment, substep, ...) tapes, without advancing or resetting.

    Each row starts at its own cycle boundary. Supply increasing physical IDs
    (not episode ages) and pre-reset observations: Gym step output, Scene joint
    fields or refreshed JointBackend fields. Scene and JointBackend rewards and flags belong
    to the caller. Pass an array or a mapping of arrays for the observation.

    The first invalid slot closes the prefix; an end closes it inclusively.
    Empty rows have completion_step -1 and zero payloads. Start the next cycle
    with a new tape; no accumulator or observation aliases the caller's data.
    """
    reward = np.asarray(reward)
    if reward.ndim < 2 or reward.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 rewards with environment and step axes')
    shape = reward.shape[:2]
    physical_step = np.asarray(physical_step)
    if physical_step.shape != shape or physical_step.dtype.kind not in 'iu':
        raise ValueError('expected an integer physical ID per slot')
    valid, terminated, truncated = map(np.asarray, (valid, terminated, truncated))
    if any(flag.shape != shape or flag.dtype != np.bool_ for flag in (valid, terminated, truncated)):
        raise ValueError('expected one boolean per slot for each flag')

    accepted = valid.copy()
    accepted[:, 1:] &= ~(terminated | truncated)[:, :-1]
    np.logical_and.accumulate(accepted, axis=1, out=accepted)
    ids = physical_step[accepted]
    if np.any(ids < 0) or np.any(ids > np.iinfo(np.int64).max):
        raise ValueError('physical IDs must fit nonnegative int64')
    if np.any(accepted[:, 1:] & (physical_step[:, 1:] <= physical_step[:, :-1])):
        raise ValueError('physical IDs must increase within a cycle')

    steps = accepted.sum(axis=1, dtype=np.int64)
    rows = np.flatnonzero(steps)
    last = steps[rows] - 1

    def gather(values):
        values = np.asarray(values)
        if values.shape[:2] != shape or values.dtype.hasobject:
            raise ValueError('expected aligned non-object observation fields')
        result = np.zeros((shape[0], *values.shape[2:]), values.dtype)
        result[rows] = values[rows, last]
        return result

    total = np.zeros((shape[0], *reward.shape[2:]), reward.dtype)
    for slot in range(shape[1]):
        active = accepted[:, slot]
        total[active] += reward[active, slot]
    completion = np.full(shape[0], -1, np.int64)
    completion[rows] = physical_step[rows, last]
    if isinstance(observation, dict):
        final = {name: gather(values) for name, values in observation.items()}
    else:
        final = gather(observation)
    return ControlOutcome(accepted, steps, completion, total, gather(terminated), gather(truncated), final)
