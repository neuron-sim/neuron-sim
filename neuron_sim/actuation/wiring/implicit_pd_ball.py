"""PD law ``implicit_pd_ball``: implicit PD on every ball joint in its tangent frame.

The model has at least one ball joint. For each ball joint, in joint order, the law drives the joint
quaternion toward its target with the 3x3 block of the joint inertia ``M`` at the joint's degrees of
freedom and the held load there (``qfrc_applied`` plus the joint loads of ordinary actuation), and adds
its torque, in the joint's local axes, to ``qfrc_actuator`` at those degrees of freedom. Optional
constants ``force_min``, ``force_max`` (scalar or per axis). Inputs per ball joint
(``ImplicitPD(initial=...)`` and ``Solver.write``): ``implicit_pd_ball_target_qpos`` (wxyz; a zero
quaternion gives no force), ``_target_qvel``, ``_kp``, ``_kd`` and ``_enabled`` (per axis). State
``implicit_pd_ball_rotation_error``, ``_force`` and ``_valid``.

On device ``"reference"`` the step calls the NumPy reference of ``implicit_pd_ball`` per ball joint
(``apply``). On ``"simulator"`` and ``"trainium"`` it runs one kernel (``build``) that embeds the
``implicit_pd_ball`` kernel once per ball joint: it gathers the joint's 3x3 block of ``M``, its quaternion,
velocity and held load and the law inputs, and scatters the torque into ``qfrc_actuator`` and the law state.
There ``force_min`` and ``force_max`` are a scalar or one value per axis.

A diverged environment (``pd_law.extension``, the drive chain's rule): when a NaN or an infinity is in a field the
law takes (``M``, ``qpos``, ``qvel``, ``qfrc_applied``, ``qfrc_actuator``, its inputs and its state) or comes out in
``qfrc_actuator`` or its state, the environment keeps ``qfrc_actuator`` as ordinary actuation left it and its law
state. On ``"reference"`` the host step makes that check; the kernel makes the same one in each environment's row
(:func:`_refusal`), so the law stays inside the resident step on trainium.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import pd_law
from neuron_sim.actuation.wiring.implicit_pd_coupled import check_bounds
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.types import JointType

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'enabled')


def _balls(model):
    return np.flatnonzero(np.asarray(model.jnt_type) == JointType.BALL)


def _count(model):
    return int(_balls(model).size)


def state(constants):
    return (('target_qpos', (_count, 4), 'real'), ('target_qvel', (_count, 3), 'real'),
            ('kp', (_count, 3), 'real'), ('kd', (_count, 3), 'real'), ('enabled', (_count, 3), 'bool'),
            ('rotation_error', (_count, 3), 'real'), ('force', (_count, 3), 'real'),
            ('valid', (_count, 3), 'bool'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    if not _count(model):
        raise OptionsError('actuation Options.pd_law: pd_law implicit_pd_ball needs a model with a ball joint')
    # what the reference refuses at the step, refused here for every device (one message; the device build's
    # ``_bounds`` refuses an unordered pair too, and any shape but a scalar or one value per axis)
    check_bounds('implicit_pd_ball', constants, (3,), nenv)


def apply(m, d, state, **optional):
    mass, load = pd_law.inertia(m, d), pd_law.held_load(d)
    qfrc = d.qfrc_actuator.copy()
    error, force, valid = (np.zeros_like(state[field]) for field in ('kp', 'kp', 'enabled'))
    for index, joint in enumerate(_balls(m)):
        pos, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
        axes = slice(dof, dof + 3)
        error[:, index], _, force[:, index], _, valid[:, index] = ops.reference('implicit_pd_ball')(
            np.ascontiguousarray(mass[:, axes, axes]), d.qpos[:, pos:pos + 4], d.qvel[:, axes],
            state['target_qpos'][:, index], state['target_qvel'][:, index], state['kp'][:, index],
            state['kd'][:, index], load[:, axes], pd_law.timestep(m, d), enabled=state['enabled'][:, index],
            **optional)
        qfrc[:, axes] += force[:, index]
    return {'qfrc_actuator': qfrc}, {'rotation_error': error, 'force': force, 'valid': valid}


_MASKS = ('enabled', 'valid')
_SIMULATION = ('M', 'qpos', 'qvel', 'qfrc_applied', 'qfrc_actuator')
_STATE_OUT = ('rotation_error', 'force', 'valid')


def _bounds(constants):
    """``force_min`` and ``force_max`` as (3, 1) float32 columns; the device form takes a scalar or one per axis."""
    from neuron_sim.errors import OptionsError

    columns = []
    for key, default in (('force_min', -np.inf), ('force_max', np.inf)):
        value = np.asarray(constants.get(key, default), np.float32)
        if value.shape not in ((), (3,)):
            raise OptionsError('actuation Options.pd_law: pd_law implicit_pd_ball on devices simulator and trainium '
                               f'takes {key} '
                               f'as a scalar or one value per axis; got shape {value.shape}')
        columns.append(np.broadcast_to(value, (3,)).reshape(3, 1).copy())
    if (columns[0] > columns[1]).any():
        raise OptionsError('actuation Options.pd_law: pd_law implicit_pd_ball needs force_min <= force_max')
    return columns


def _column(cx, row):
    """A new (n, 1) float tile holding the (1, n) row ``row``."""
    column = cx.temp(row.shape[1], 1)
    for axis in range(row.shape[1]):
        cx.issue('copy', column.rows(axis, 1), row.cols(axis))
    return column


def _store_row(cx, row, column):
    """Copy the (n, 1) tile ``column`` into the (1, n) row ``row``."""
    for axis in range(column.shape[0]):
        cx.issue('copy', row.cols(axis), column.rows(axis, 1))


def _flat(cx, tile):
    """The access pattern of a whole tile as one row of ``rows * width`` values (``chol`` patterns)."""
    from neuron_sim.primitives.chol import kernel as _chol

    rows, width = tile.shape
    return _chol._pattern(cx, tile, 1, rows * width, 0, 1)


def _nonfinite(cx, tiles, total):
    """Add to the (1, 1) tile ``total`` 0 when every value of the whole float tiles ``tiles`` is finite in the
    environment's row, else NaN: ``x - x`` is 0 for a finite ``x`` and NaN for a NaN or an infinity, and a sum with a
    NaN is NaN. Three vector instructions per tile."""
    from neuron_sim.primitives.chol import kernel as _chol

    part = cx.temp(1, 1)
    for tile in tiles:
        zero = cx.temp(*tile.shape)
        cx.issue('sub', zero, tile, tile)
        _chol._binary(cx, 'rhs_sum', _flat(cx, part), _flat(cx, zero), None)
        cx.issue('add', total, total, part)
        cx.release(zero)
    cx.release(part)


def _refusal(cx, ports, names):
    """The rule for a diverged environment in the kernel: returns ``finish(ports)``, to call after the law wrote its
    outputs. ``finish`` puts back, in the environments where a field the law takes or an output is not finite, the
    ``qfrc_actuator`` it read and the law state as it was (``pd_law.extension`` makes the same refusal on
    ``"reference"``)."""
    from neuron_sim.primitives.chol import kernel as _chol

    taken = [ports[name] for name in _SIMULATION]
    taken += [ports[names[field]] for field in (*INPUTS, *_STATE_OUT) if field not in _MASKS]
    total = cx.temp(1, 1)
    cx.issue('fill', total, total, 0.)
    _nonfinite(cx, taken, total)
    kept = [ports['qfrc_actuator'], *(ports[names[field]] for field in _STATE_OUT)]
    saved = []
    for tile in kept:
        copy = cx.temp(*tile.shape, cx.dtypes[tile.slot])
        cx.issue('copy', copy, tile)
        saved.append(copy)

    def finish():
        _nonfinite(cx, [ports['qfrc_actuator'], *(ports[names[field]] for field in _STATE_OUT
                                                  if field not in _MASKS)], total)
        finite = cx.temp(1, 1)
        cx.issue('le', finite, total, 0.)       # 1 where the sum is 0, 0 where it is NaN
        masks = {}
        for tile, copy in zip(kept, saved, strict=True):
            mask = masks.get(tile.shape)
            if mask is None:
                mask = masks[tile.shape] = cx.temp(*tile.shape)
                cx.issue('fill', mask, mask, 1.)
                rows, width = tile.shape
                _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, mask, rows, width, width, 1),
                              _chol._pattern(cx, mask, rows, width, width, 1),
                              _chol._pattern(cx, finite, rows, width, 0, 0))
            cx.issue('copy_if', copy, tile, mask)    # the law's value where every value was finite
            cx.issue('copy', tile, copy)
        for tile in (total, finite, *masks.values(), *saved):
            cx.release(tile)

    return finish


def _emit(cx, model, names, low, high):
    """Run the ``implicit_pd_ball`` emission once per ball joint on the step's tiles in ``cx.fields``, with the
    rule for a diverged environment (:func:`_refusal`)."""
    from neuron_sim.errors import OptionsError

    from neuron_sim.actuation.pd.implicit_pd_ball import kernel as _ball

    ports = cx.fields
    finish = _refusal(cx, ports, names)
    rows, cols = mass_indices(model)[:2]
    entries = {(int(row), int(col)): address for address, (row, col) in enumerate(zip(rows, cols, strict=True))}
    timestep = cx.temp(1, 1)
    cx.issue('fill', timestep, timestep, float(model.opt.timestep))
    for index, joint in enumerate(_balls(model)):
        pos, dof = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        inertia = cx.temp(3, 3)
        for row in range(3):
            for col in range(3):
                key = (dof + max(row, col), dof + min(row, col))
                if key not in entries:
                    raise OptionsError(f'actuation Options.pd_law: pd_law implicit_pd_ball: M has no entry {key} of '
                                       f'ball joint {joint}')
                cx.issue('copy', inertia.rows(row, 1).cols(col), ports['M'].rows(entries[key], 1))
        quat = cx.temp(1, 4)
        for axis in range(4):
            cx.issue('copy', quat.cols(axis), ports['qpos'].rows(pos + axis, 1))
        speed, kp, kd, enabled = (_column(cx, ports[names[field]].rows(index, 1))
                                  for field in ('target_qvel', 'kp', 'kd', 'enabled'))
        load = cx.binary('add', ports['qfrc_applied'].rows(dof, 3), ports['qfrc_actuator'].rows(dof, 3))
        written = tuple(cx.temp(3, 1) for _ in _ball.BINDING.writes)
        read = (inertia, quat, ports['qvel'].rows(dof, 3), ports[names['target_qpos']].rows(index, 1), speed, kp,
                kd, load, timestep, low, high, enabled)
        cx.fields = {**dict(zip(_ball.BINDING.reads, read, strict=True)),
                     **dict(zip(_ball.BINDING.writes, written, strict=True))}
        _ball.emit(cx, model, ())
        cx.fields = ports
        error, _, torque, _, valid = written
        total = ports['qfrc_actuator'].rows(dof, 3)
        cx.issue('add', total, total, torque)
        for field, tile in zip(_STATE_OUT, (error, torque, valid), strict=True):
            _store_row(cx, ports[names[field]].rows(index, 1), tile)
        for tile in (inertia, quat, speed, kp, kd, enabled, load, *written):
            cx.release(tile)
    cx.release(timestep)
    finish()


def build(model, binding, names, constants, G=1):
    """The device kernel of the law's step segment (``pd_law.extension`` binds it).

    Parameters
    ----------
    model : Model
        The composed model of the step.
    binding : Binding
        The law's segment binding; the kernel reads the ports it needs, in binding order, and writes all of
        ``binding.writes``.
    names : mapping
        Short state name to declared field (``implicit_pd_ball_<field>``).
    constants : mapping
        The law's constants: optional ``force_min`` and ``force_max``, each a scalar or one value per axis.
    G : int
        Environments per partition.

    Returns
    -------
    runtime.conv.Kernel
    """
    from neuron_sim.errors import OptionsError

    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    bounds = _bounds(constants)         # checked before the NKI toolchain is imported
    model = model.cast(np.float32)
    count = _count(model)
    if not count:
        raise OptionsError('actuation Options.pd_law: pd_law implicit_pd_ball needs a model with a ball joint')
    if len(mass_indices(model)[0]) != int(model.nC):
        raise OptionsError('actuation Options.pd_law: pd_law implicit_pd_ball: M is not in the layout of the model')
    tails = {'M': (int(model.nC),), 'qpos': (model.nq,), 'qvel': (model.nv,), 'qfrc_applied': (model.nv,),
             'qfrc_actuator': (model.nv,)}
    for field in (*INPUTS, *_STATE_OUT):
        tails[names[field]] = (count, 4 if field == 'target_qpos' else 3)
    masks = {names[field] for field in _MASKS}
    # the state is read too: a diverged environment keeps it (_refusal)
    needed = set(_SIMULATION) | {names[field] for field in (*INPUTS, *_STATE_OUT)}
    inputs = tuple(name for name in binding.reads if name in needed)
    outputs = tuple(binding.writes)
    if set(inputs) != needed or set(outputs) != {'qfrc_actuator', *(names[field] for field in _STATE_OUT)}:
        raise OptionsError('actuation Options.pd_law: pd_law implicit_pd_ball: the segment binding does not carry the '
                           'law ports')
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(G)
    for name in dict.fromkeys(inputs + outputs):
        tail = tails[name]
        cx.fields[name] = cx.temp(tail[0], tail[1] if len(tail) == 2 else 1,
                                  nl.int32 if name in masks else nl.float32)
    loads = []
    tiles = []
    for values in bounds:
        tile = cx.temp(3, 1)
        tiles.append(tile)
        loads.append((tile.slot, np.broadcast_to(values, cx.shapes[tile.slot]).copy()))
    _emit(cx, model, names, *tiles)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, operations = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple((cx.fields[name].slot, (128, G, *tails[name])) for name in outputs)
    input_shapes = tuple((128, G, *tails[name]) for name in inputs)
    input_types = tuple(np.int32 if name in masks else np.float32 for name in inputs)
    cx.instructions['DMA'] += len(inputs) + len(loads) + len(outputs)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index].reshape(shapes[index]))
        for slot, values in loads:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(values))
        _chol.execute_ops(slots, operations)
        results = []
        for slot, shape in destinations:
            out = nl.ndarray(shape, dtype=types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot].reshape(shape))
            results.append(out)
        return tuple(results)

    return _conv.Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, input_shapes, input_types, inputs, outputs)
