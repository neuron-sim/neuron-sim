"""PBD step ports, not a Data extension of their own. Topology and ordered groups are shared, never batched.

Distance has no lambda; compliant restarts each substep and reports the last
one. Mixed starts cold each step, accumulates within the step (zero response
keeps lambda), and samples residuals after each round. Only frame and batch
export solved distance history. No projection or sweep is performed here.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="pbd_step_state",
    summary="Field layout of the PBD step state, with binding, validation and commit of one step.",
    reference=(),
    kernel=(),
    static=("STAGES", "FAMILIES", "HISTORY_MODES", "Plan", "AXES", "FIELDS", "STATE", "READ_ONLY", "SCRATCH",
            "BINDING", "StepState", "bind", "commit", "check_exchange"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

STAGES = ()
FAMILIES = ('distance', 'angle', 'area')
HISTORY_MODES = ('frame', 'batch')


def _count(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError('invalid count or index')
    return int(value)


@dataclass(frozen=True)
class Plan:
    """Static topology, schedule and mode of a PBD advance (``ns.pbd.Plan``), shared by every environment.

    Parameters
    ----------
    node_id : sequence of int
        Unique stable node IDs, one per node slot.
    distance : sequence of (int, int), optional
        Node slots of each distance row.
    angle, area : sequence of (int, int, int), optional
        Node slots of each angle and area row (mixed mode only).
    schedule : sequence, optional
        Sweeps of the mixed mode, in order; each sweep is a sequence of synchronous groups of family names
        (``'distance'``, ``'angle'``, ``'area'``) projected together: each row takes its correction times one
        over the largest number of solved rows of the group at any of its movable nodes (mode ``'distance'``
        does the same in every round).
    mode : str, optional
        ``'mixed'`` (default), ``'distance'``, ``'compliant'``, ``'frame'`` or ``'batch'``.
    iterations : int, optional
        Projection rounds of the non-mixed modes (default 0); mixed mode takes none.
    substeps : int, optional
        Substeps of the compliant mode (default 1); the other modes take one.
    warm_start : bool, optional
        Start from the stored distance history (frame mode only; default False): each row is seeded with
        half the multiplier of the last step (rescaled by the step ratio squared) over the largest number of
        seeded rows at its movable nodes; mode ``'batch'`` always does. A full seed diverges on stiff meshes
        the rounds leave under-converged.

    Raises
    ------
    ValueError
        Node IDs repeat, an endpoint table has the wrong width or names a missing node, a group is
        invalid, the mode is unknown, or the mode does not fit the schedule, the angle and area rows,
        the iterations, the substeps or ``warm_start``.
    """

    node_id: tuple
    distance: tuple = ()
    angle: tuple = ()
    area: tuple = ()
    schedule: tuple = ()
    mode: str = 'mixed'
    iterations: int = 0
    substeps: int = 1
    warm_start: bool = False

    def __post_init__(self):
        ids = tuple(_count(key) for key in self.node_id)
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate node ID')
        object.__setattr__(self, 'node_id', ids)
        for name in FAMILIES:
            width = 2 if name == 'distance' else 3
            source = getattr(self, name)
            if isinstance(source, np.ndarray) and (source.shape[1:] != (width,) or source.dtype.kind not in 'iu'):
                raise ValueError('invalid endpoint table')
            rows = tuple(tuple(_count(slot) for slot in row) for row in source)
            if any(len(row) != width or max(row) >= len(ids) for row in rows):
                raise ValueError('endpoint width or node capacity')
            object.__setattr__(self, name, rows)
        schedule = tuple(tuple(tuple(group) for group in sweep) for sweep in self.schedule)
        for sweep in schedule:
            for group in sweep:
                if len(set(group)) != len(group) or not set(group).issubset(FAMILIES):
                    raise ValueError('invalid synchronous group')
        object.__setattr__(self, 'schedule', schedule)
        _count(self.iterations)
        _count(self.substeps, 1)
        if self.mode not in ('mixed', 'distance', 'compliant', *HISTORY_MODES):
            raise ValueError('unknown PBD mode')
        if self.mode != 'mixed' and (schedule or self.angle or self.area):
            raise ValueError('mixed topology requires mixed mode')
        if (self.mode == 'mixed' and self.iterations) or (self.mode != 'compliant' and self.substeps != 1):
            raise ValueError('conflicting iteration controls')
        if not isinstance(self.warm_start, bool) or self.warm_start and self.mode != 'frame':
            raise ValueError('only frame uses explicit warm_start')

    def endpoints(self, name):
        """Node slots of one constraint family as an array.

        Parameters
        ----------
        name : str
            ``'distance'``, ``'angle'`` or ``'area'``.

        Returns
        -------
        ndarray of intp
            ``(rows, 2)`` for distance, ``(rows, 3)`` for angle and area.
        """
        return np.asarray(getattr(self, name), np.intp).reshape(-1, 2 if name == 'distance' else 3)


_GROUPS = [
    ('state', 'real', 'node xyz', 'position velocity'),
    ('input', 'real', 'node xyz', 'acceleration'),
    ('input', 'real', 'node', 'inv_mass'),
    ('input', 'bool', 'node', 'valid fixed dynamic'),
    ('input', 'real', '', 'timestep'),
    ('scratch', 'real', 'node xyz', 'original_position predicted_position correction'),
    ('state', 'real', 'distance', 'history_multiplier history_compliance'),
    ('state', 'bool', 'distance', 'history_valid'),
    ('state', 'int', 'distance', 'history_slot'),
    ('state', 'real', '', 'history_timestep'),
    ('scratch', 'int', 'distance', 'claimed_slot'),
    ('scratch', 'real', 'distance', 'initial_multiplier'),
]
for family in FAMILIES:
    _GROUPS.extend((
        ('input', 'int', family, family + '_id'),
        ('input', 'bool', family, family + '_valid'),
        ('input', 'real', family, f'{family}_rest {family}_compliance'),
        ('scratch', 'real', family, family + '_multiplier'),
        ('scratch', 'real', 'round ' + family, family + '_residual'),
    ))


def _size(axis):
    if axis == 'xyz':
        return 3
    attribute = {'node': 'node_id', 'round': 'schedule'}.get(axis, axis)
    return lambda plan: len(getattr(plan, attribute))


AXES = MappingProxyType({name: tuple(axes.split()) for _, _, axes, names in _GROUPS for name in names.split()})
FIELDS = tuple(FieldSpec(name, tuple(map(_size, AXES[name])), kind, 'pbd', name,
                         zero=-1 if name.endswith('_slot') else 0)
               for _, kind, _, names in _GROUPS for name in names.split())


def _names(role):
    return tuple(name for group, _, _, names in _GROUPS if group == role for name in names.split())


STATE, READ_ONLY, SCRATCH = map(_names, ('state', 'input', 'scratch'))
BINDING = Binding('pbd_step_state', STATE + READ_ONLY, STATE + SCRATCH)


def _layout(plan, nenv, dtype):
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64')
    kinds = dict(real=dtype, int=np.int64, bool=np.bool_)
    for spec in FIELDS:
        yield spec.name, (nenv, *field_shapes(spec, plan)[0]), kinds[spec.kind], spec.zero


def _unique(keys):
    if np.any(keys < 0) or len(np.unique(keys)) != len(keys):
        raise ValueError('expected unique nonnegative active IDs per family')


@dataclass(frozen=True, eq=False)
class StepState:
    plan: Plan
    data: dict
    committed: bool = False

    def validate(self):
        data, plan = self.data, self.plan
        if data.keys() != AXES.keys():
            raise ValueError('incorrect field set')
        position = data['position']
        arrays = []
        for name, shape, dtype, _ in _layout(plan, len(position), position.dtype):
            value = data[name]
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                raise ValueError(f'invalid axes or dtype: {name}')
            if not value.flags.c_contiguous or any(np.shares_memory(value, other) for other in arrays):
                raise ValueError(f'aliased or non-contiguous field: {name}')
            arrays.append(value)
        valid, mass = data['valid'], data['inv_mass']
        if not np.all(np.isfinite(mass[valid]) & (mass[valid] >= 0)):
            raise ValueError('invalid inverse mass')
        if (not np.array_equal(data['fixed'], valid & (mass == 0))
                or not np.array_equal(data['dynamic'], valid & (mass > 0))):
            raise ValueError('incorrect node masks')
        dt = data['timestep']
        if not np.all(np.isfinite(dt) & (dt > 0)) or np.unique(dt).size > 1:
            raise ValueError('expected one positive timestep')
        for name in FAMILIES:
            nodes = plan.endpoints(name)
            active = data[name + '_valid'] & valid[:, nodes].all(axis=-1)
            for keys, mask in zip(data[name + '_id'], active, strict=True):
                _unique(keys[mask])
            rest = data[name + '_rest'][active]
            soft = data[name + '_compliance'][active]
            legal = np.abs(rest) <= 1 if name == 'angle' else rest >= 0
            if not np.all(legal & np.isfinite(rest) & np.isfinite(soft) & (soft >= 0)):
                raise ValueError('invalid active material')
            if np.any(data[name + '_multiplier'][~active]) or np.any(data[name + '_residual'].swapaxes(1, 2)[~active]):
                raise ValueError('inactive constraint output')
            if name == 'distance':
                eligible = active & data['dynamic'][:, nodes].any(axis=-1)
        history = data['history_valid']
        if (plan.mode not in HISTORY_MODES and history.any() or np.any(history & ~eligible)
                or np.any(data['history_multiplier'][~history]) or np.any(data['history_slot'][~history] != -1)
                or np.any(data['history_slot'][history] < 0)):
            raise ValueError('invalid or inactive history')
        duration = data['history_timestep'][history.any(axis=1)]
        if not np.all(np.isfinite(duration) & (duration > 0)) or np.unique(duration).size > 1:
            raise ValueError('invalid history timestep')
        if not np.isfinite(data['history_multiplier'][history]).all():
            raise ValueError('nonfinite history')
        if self.committed:
            fixed = data['fixed']
            anchor = data['original_position'][fixed]
            # equal_nan: a fixed node bound at NaN that stays NaN did not move (as the uncommitted check
            # below); a fixed node that goes from finite to NaN still fails.
            if (np.any(data['velocity'][fixed]) or not np.array_equal(data['position'][fixed], anchor, equal_nan=True)
                    or not np.array_equal(data['predicted_position'][fixed], anchor, equal_nan=True)):
                raise ValueError('fixed node moved')
            if plan.mode in HISTORY_MODES:
                slots = np.where(history, np.arange(len(plan.distance)), -1)
                compliance = np.where(history, data['distance_compliance'], 0)
                if (not np.array_equal(data['history_slot'], slots)
                        or not np.array_equal(data['history_timestep'], dt)
                        or not np.array_equal(data['history_multiplier'], data['distance_multiplier'])
                        or not np.array_equal(data['history_compliance'], compliance)):
                    raise ValueError('inconsistent committed history')
        elif not np.array_equal(position, data['original_position'], equal_nan=True):
            raise ValueError('incorrect original position')


def bind(plan, timestep, position, velocity, acceleration, inv_mass, valid, families, *, previous=None, reset=None):
    """Bind (id, rest, compliance, enabled) per family. Inputs are owned copies.

    Supply initial node values for new/reset rows and batch anchors. Only the
    immediately preceding committed state may be passed as previous.
    """
    nenv = len(position)
    data = {name: np.full(shape, zero, dtype) for name, shape, dtype, zero in _layout(plan, nenv, position.dtype)}
    if np.ndim(timestep):
        raise ValueError('expected scalar timestep')
    data['timestep'].fill(timestep)
    for name, value in zip(('position', 'velocity', 'acceleration', 'inv_mass', 'valid'),
                           (position, velocity, acceleration, inv_mass, valid), strict=True):
        data[name] = value.copy(order='C')
    if valid.shape != data['fixed'].shape or inv_mass.shape != valid.shape or valid.dtype != np.bool_:
        raise ValueError('invalid node axes')
    data['fixed'][:] = valid & (inv_mass == 0)
    data['dynamic'][:] = valid & (inv_mass > 0)
    if set(families) - set(FAMILIES):
        raise ValueError('unknown family')
    for name in FAMILIES:
        if not getattr(plan, name) and name not in families:
            continue
        if name not in families:
            raise ValueError('missing family')
        ids, rest, compliance, enabled = families[name]
        if ids.dtype.kind not in 'iu' or (ids.size and int(ids.max()) > np.iinfo(np.int64).max):
            raise ValueError('expected integer IDs representable as int64')
        if ids.shape == (len(getattr(plan, name)),):
            ids = np.broadcast_to(ids, (nenv, len(ids)))
        data[name + '_id'] = ids.astype(np.int64, order='C', copy=True)
        for suffix, value in (('_rest', rest), ('_compliance', compliance), ('_valid', enabled)):
            data[name + suffix] = value.copy(order='C')
    data['original_position'] = data['position'].copy()
    state = StepState(plan, data)
    state.validate()
    if reset is None:
        reset = np.zeros(nenv, bool)
    if reset.shape != (nenv,) or reset.dtype != np.bool_:
        raise ValueError('expected boolean reset per environment')
    if plan.mode == 'batch':
        for name in ('position', 'velocity', 'inv_mass', 'distance_id', 'distance_rest', 'distance_compliance'):
            if not np.all(data[name] == data[name][:1]):
                raise ValueError('batch initial binding must be shared')
        if not valid.all() or any(left == right for left, right in plan.distance):
            raise ValueError('batch requires valid nodes and distinct endpoints')
        if nenv:
            _unique(data['distance_id'][0])
        data['velocity'][data['fixed']] = 0
    if previous is not None:
        _inherit(state, previous, reset)
    data['original_position'][:] = data['position']
    return state


def _inherit(state, previous, reset):
    if not previous.committed:
        raise ValueError('expected a committed previous step')
    previous.validate()
    plan, old_plan = state.plan, previous.plan
    data, old = state.data, previous.data
    if len(old['position']) != len(reset) or data['position'].dtype != old['position'].dtype:
        raise ValueError('cannot change environment axis or precision')
    if plan.mode != 'batch' and plan.node_id != old_plan.node_id:
        raise ValueError('only batch supports node migration')
    nodes = {key: slot for slot, key in enumerate(old_plan.node_id)}
    for slot, key in enumerate(plan.node_id):
        if key in nodes:
            keep = ~reset if plan.mode != 'batch' else ~reset & data['dynamic'][:, slot]
            for name in ('position', 'velocity'):
                data[name][keep, slot] = old[name][keep, nodes[key]]
    if plan.mode != old_plan.mode or not (plan.warm_start or plan.mode == 'batch') or not plan.iterations:
        return
    data['history_timestep'][~reset] = old['history_timestep'][~reset]
    pairs = [tuple(sorted(plan.node_id[node] for node in edge)) for edge in plan.distance]
    old_pairs = [tuple(sorted(old_plan.node_id[node] for node in edge)) for edge in old_plan.distance]
    for env in np.flatnonzero(~reset):
        slots = {old['distance_id'][env, slot]: slot for slot in np.flatnonzero(old['history_valid'][env])}
        for slot, edge in enumerate(plan.distance):
            index = env, slot
            source = slots.get(data['distance_id'][index])
            if (source is None or pairs[slot] != old_pairs[source] or not data['distance_valid'][index]
                    or not data['valid'][env, edge].all() or not data['dynamic'][env, edge].any()):
                continue
            origin = env, source
            before, after = old['distance_compliance'][origin], data['distance_compliance'][index]
            if (old['distance_rest'][origin] != data['distance_rest'][index] or (before == 0) != (after == 0)
                    or plan.mode == 'batch' and before != after):
                continue
            data['history_slot'][index] = slot if plan.mode == 'batch' else source
            data['history_valid'][index] = True
            data['history_multiplier'][index] = old['history_multiplier'][origin]
            data['history_compliance'][index] = before


def _outputs(state, result):
    plan, data = state.plan, state.data
    final = result.state if plan.mode == 'batch' else result
    yield 'position', final.position
    yield 'velocity', final.velocity
    yield 'predicted_position', result.predicted_position
    if plan.mode == 'mixed':
        for name in FAMILIES:
            yield name + '_multiplier', result.multiplier[name]
            yield name + '_residual', result.residual[name]
    elif plan.mode == 'compliant':
        yield 'distance_multiplier', result.multiplier
    elif plan.mode in HISTORY_MODES:
        if plan.mode == 'frame':
            history = result.history
            solved = history.valid
            duration = np.full_like(data['timestep'], history.timestep)
            identity = history
        else:
            history = final
            solved, duration, identity = final.history_valid, final.timestep, final.binding
            if (not np.array_equal(identity.node_id, plan.node_id)
                    or not np.all(identity.inv_mass == data['inv_mass'])):
                raise ValueError('batch node identity mismatch')
        if not np.array_equal(identity.endpoints, plan.endpoints('distance')):
            raise ValueError('history endpoint mismatch')
        for field, value in (('distance_id', identity.constraint_id), ('distance_rest', identity.rest_length),
                             ('distance_compliance', identity.compliance)):
            if plan.mode == 'batch':
                value = np.broadcast_to(value, data[field].shape)
            if not np.array_equal(data[field], value, equal_nan=True):
                raise ValueError('history identity mismatch')
        claimed = result.claimed_slot
        used = claimed >= 0
        if (not np.array_equal(duration, data['timestep']) or np.any(claimed < -1)
                or np.any(used & ~data['history_valid']) or np.any(claimed[used] != data['history_slot'][used])
                or not plan.iterations and (used.any() or solved.any())):
            raise ValueError('invalid claim or history timing')
        rows = np.nonzero(used)[0]
        ratio = data['timestep'][rows] / data['history_timestep'][rows]
        seed = np.zeros_like(data['initial_multiplier'])
        seed[used] = data['history_multiplier'][used] * (ratio * ratio * 0.5)
        soft = used & (data['distance_compliance'] > 0)
        seed[soft] *= data['history_compliance'][soft] / data['distance_compliance'][soft]
        # Half the force-preserving seed over the most claimed rows at a movable node of the row (pbd_frame_history).
        pairs = plan.endpoints('distance')
        count = np.zeros(data['inv_mass'].shape, seed.dtype)
        env, edge = np.nonzero(used)
        for side in range(2):
            np.add.at(count, (env, pairs[edge, side]), 1)
        count *= data['valid'] & (data['inv_mass'] > 0)
        seed *= np.reciprocal(np.maximum(np.max(count[:, pairs], axis=-1, initial=0), 1).astype(seed.dtype))
        if not np.array_equal(seed, result.initial_multiplier):
            raise ValueError('incorrect multiplier seed')
        yield 'claimed_slot', claimed
        yield 'initial_multiplier', result.initial_multiplier
        yield 'distance_multiplier', history.multiplier
        yield 'history_multiplier', history.multiplier
        yield 'history_valid', solved
        yield 'history_timestep', duration
        yield 'history_slot', np.where(solved, np.arange(len(plan.distance)), -1)
        yield 'history_compliance', np.where(solved, data['distance_compliance'], 0)


def commit(state, result):
    """Copy a reference step's ports, replacing rather than merging old history."""
    state.validate()
    if state.committed:
        raise ValueError('step already committed')
    data = {name: value.copy() for name, value in state.data.items()}
    for name, value in _outputs(state, result):
        data[name] = value.copy(order='C')
    output = StepState(state.plan, data, committed=True)
    output.validate()
    return output


def check_exchange(state, output, result):
    """Audit a transported state against the independent, slot-ordered result."""
    if state.committed or not output.committed:
        raise ValueError('expected bound input and committed output')
    state.validate()
    output.validate()
    if output.plan != state.plan:
        raise ValueError('topology or ordered schedule changed')
    expected = dict(state.data)
    expected.update(_outputs(state, result))
    for name, value in output.data.items():
        if any(np.shares_memory(value, source) for source in state.data.values()):
            raise ValueError('input/output alias')
        if not np.array_equal(value, expected[name], equal_nan=True):
            raise ValueError(f'incorrect exchange: {name}')
