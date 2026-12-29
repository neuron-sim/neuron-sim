"""``Options(transport='material')``: cable_material_transport in place of the mass and momentum transfer of
cable_batch_state when ``Solver.write`` binds a frame. The segment mass, momentum, markers and scalar of every
cable of the committed snapshot are remapped conservatively onto the segments of the bound grid, matched by cable
identity and laid out in increasing material order: the segment widths are the ``arc`` differences of the live
nodes, and the payout is how far the first material coordinate of the bound grid lies before the committed one.
Material that enters at an end comes from ``Options.parameters['cable_material_transport']``: ``density`` (mass
per length, required), ``velocity``, ``marker`` and ``scalar`` (default 0), each one value or one per end
(start, end). The transported mass and momentum of the bound grid are the added step field ``cable_transported``,
which the advance takes in place of its own transfer (not for a reset environment); markers (``cable_marker``,
one column per label) and the mass-specific ``cable_scalar`` are added step fields kept on the host. A cable the
committed snapshot does not hold keeps the mass and momentum of the bound grid."""

import numpy as np

from neuron_sim import ops

HOOK = 'transport'
HISTORY = False
READS = ('cable_transported',)
_NAMES = ('density', 'velocity', 'marker', 'scalar')


def emitter(**parameters):
    """The insert; ``density`` (required, nonnegative), ``velocity``, ``marker`` and ``scalar`` are checked here
    and used when ``Solver.write`` binds a frame."""
    from neuron_sim.errors import OptionsError

    unknown = set(parameters) - set(_NAMES)
    if unknown:
        raise OptionsError('cable Options.parameters: cable_material_transport takes no parameter '
                           f'{", ".join(sorted(unknown))}')
    if 'density' not in parameters:
        raise OptionsError("cable Options.parameters: cable_material_transport needs "
                           "Options.parameters['cable_material_transport'] "
                           'density')
    values = {name: np.asarray(parameters.get(name, 0.), np.float64) for name in _NAMES}
    if not all(np.isfinite(value).all() for value in values.values()) or (values['density'] < 0).any():
        raise OptionsError('cable Options.parameters: cable_material_transport parameters must be finite, density '
                           'nonnegative')
    return emit


def check_feed(parameters, labels):
    """Refuse a feed value that does not broadcast to its per-end shape: ``density`` and ``scalar`` (2,),
    ``velocity`` (2, 3), ``marker`` (2, ``labels``), ``labels`` the columns of ``cable_marker``. ``transfer``
    broadcasts them so at every bind, the implicit bind before a step included."""
    from neuron_sim.errors import OptionsError

    for name, shape in (('density', (2,)), ('velocity', (2, 3)), ('marker', (2, labels)), ('scalar', (2,))):
        given = np.shape(parameters.get(name, 0.))
        try:
            fits = len(given) <= len(shape) and np.broadcast_shapes(given, shape) == shape
        except ValueError:
            fits = False
        if not fits:
            raise OptionsError(f'cable Options.parameters: cable_material_transport {name} must broadcast to '
                               f'{shape} (one value, or one per end: start, end), got shape {given}')


def emit(cx, grid, keep, restored):
    """Take the segment mass and momentum of ``cable_transported`` on the live edges of environments that are
    not reset."""
    mask = cx.binary('mul', keep, grid.edge)
    source = cx.fields['cable_transported']
    for col in range(4):
        cx.issue('copy_if', restored.cols(8 + col), source.cols(col), mask)
    cx.release(mask)


def _order(snapshot, env, row):
    """Live node slots of one cable in increasing ``arc``, the material order."""
    slots = np.flatnonzero(np.asarray(snapshot['node_id'][env, row]) >= 0)
    return slots[np.argsort(np.asarray(snapshot['arc'][env, row])[slots], kind='stable')]


def _segments(order):
    """Slots where the segments between consecutive material nodes are stored (the lower of the two)."""
    return np.minimum(order[:-1], order[1:])


def transfer(last, bound, marker, scalar, carried, device, parameters):
    """The added fields ``cable_transported``, ``cable_marker`` and ``cable_scalar`` of the bound frame whose
    grid is ``bound``, from the committed snapshot ``last`` with ``marker`` and ``scalar`` on its grid;
    ``carried`` holds the marker and scalar of the bound grid that segments without transport keep."""
    dtype = np.dtype(np.float32)
    labels = np.shape(marker)[-1]
    transported = np.zeros(np.shape(bound['position'])[:3] + (4,), dtype)
    segment = np.shape(bound['mass'])[2]
    transported[:, :, :segment, 0] = bound['mass']
    transported[:, :, :segment, 1:] = bound['momentum']
    new_marker, new_scalar = (np.array(carried[name], copy=True) for name in ('cable_marker', 'cable_scalar'))
    pairs = {}
    for env, row in np.ndindex(np.shape(bound['cable_id'])):
        identity = bound['cable_id'][env, row]
        new = _order(bound, env, row)
        if identity < 0 or new.size < 2:
            continue
        rows = np.flatnonzero(np.asarray(last['cable_id'][env]) == identity)
        old = _order(last, env, rows[0]) if rows.size else ()
        if len(old) < 2:
            continue
        pairs.setdefault(max(len(old), new.size) - 1, []).append((env, row, rows[0], old, new))
    inflow = ops.locate('cable_material_transport', 'reference').Inflow
    feed = inflow(*(np.broadcast_to(np.asarray(parameters.get(name, 0.), dtype), shape) for name, shape in (
        ('density', (2,)), ('velocity', (2, 3)), ('marker', (2, labels)), ('scalar', (2,)))))
    for count, items in sorted(pairs.items()):
        length, new_length, mass = (np.zeros((len(items), count), dtype) for _ in range(3))
        payout = np.zeros(len(items), dtype)
        momentum = np.zeros((len(items), count, 3), dtype)
        label = np.zeros((len(items), count, labels), dtype)
        specific = np.zeros((len(items), count), dtype)
        for index, (env, row, source, old, new) in enumerate(items):
            arc, arc_new = last['arc'][env, source][old], bound['arc'][env, row][new]
            stored = _segments(old)
            length[index, :len(stored)] = np.diff(arc)
            new_length[index, :new.size - 1] = np.diff(arc_new)
            mass[index, :len(stored)] = last['mass'][env, source][stored]
            momentum[index, :len(stored)] = last['momentum'][env, source][stored]
            label[index, :len(stored)] = marker[env, source][stored]
            specific[index, :len(stored)] = scalar[env, source][stored]
            payout[index] = arc[0] - arc_new[0]
        result = ops.run('cable_material_transport', length, mass, momentum, label, specific, payout, feed,
                         new_length, device=device)
        for index, (env, row, _, _, new) in enumerate(items):
            stored = _segments(new)
            transported[env, row, stored, 0] = result.mass[index, :len(stored)]
            transported[env, row, stored, 1:] = result.momentum[index, :len(stored)]
            new_marker[env, row, stored] = result.marker[index, :len(stored)]
            new_scalar[env, row, stored] = result.scalar[index, :len(stored)]
    return {'cable_transported': transported, 'cable_marker': new_marker, 'cable_scalar': new_scalar}
