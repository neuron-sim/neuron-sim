"""tgs_distance_range inserted into the TGS solve: distance ranges (ropes, rods) between two body anchors.

Pair k joins two model bodies (``Options(distance_pairs=DistancePairs(...))``) at anchors given in
each body's frame, relative to the body origin; its distance is kept within [lower, upper] (equal
bounds: a rod). In every sweep of each substep, after the joint rows and before the contacts, the
pairs are solved one after another in slot order, each by one sweep of tgs_distance_range (one
substep of the solve's duration, one iteration) on the TGS body table (COM poses at the substep's
entry, the current velocities), its accumulator starting from the pair's impulse of the substep's
earlier sweeps; the pair's new velocities replace the two bodies' velocities. Extra state:
``tgs_distance_body``, ``tgs_distance_anchor``, ``tgs_distance_range`` (lower, upper) from the
table, writable through ``sim.solver("solver").write``, and ``tgs_distance_impulse``, the signed
impulse of each pair over the last step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec


def fields(count):
    """The extra state of ``count`` distance pairs."""
    return (FieldSpec('tgs_distance_body', (count, 2), 'int', 'solve', 'tgs_distance_body'),
            FieldSpec('tgs_distance_anchor', (count, 2, 3), 'real', 'solve', 'tgs_distance_anchor'),
            FieldSpec('tgs_distance_range', (count, 2), 'real', 'solve', 'tgs_distance_range'),
            FieldSpec('tgs_distance_impulse', (count,), 'real', 'solve', 'tgs_distance_impulse'))


def check(model, bodies):
    """Refuse body ids outside the model."""
    from neuron_sim.errors import OptionsError

    if np.any(bodies >= model.nbody):
        raise OptionsError('solver Options.distance_pairs: distance_pairs name bodies beyond the model\'s '
                           f'{model.nbody}')


def check_written(model, bodies):
    """Refuse a written ``tgs_distance_body``: integer ids in ``[0, nbody)``, two distinct ends per pair.

    The attach checks only the ids of ``DistancePairs``; a write replaces them, and the step indexes the
    body tables with them, so a negative id would wrap to a body counted from the end.
    """
    bodies = np.asarray(bodies)
    if bodies.dtype.kind not in 'iu':
        raise ValueError(f'solver solver: tgs_distance_body holds body ids; got dtype {bodies.dtype}')
    wrong = np.argwhere((bodies < 0) | (bodies >= model.nbody))
    if len(wrong):
        entry = tuple(int(i) for i in wrong[0])
        raise ValueError(f'solver solver: tgs_distance_body{list(entry)} = {int(bodies[entry])} is not a body id '
                         f'in [0, {model.nbody})')
    if bodies.ndim and bodies.shape[-1] == 2:
        same = np.argwhere(bodies[..., 0] == bodies[..., 1])
        if len(same):
            entry = tuple(int(i) for i in same[0])
            raise ValueError(f'solver solver: tgs_distance_body{list(entry)} joins body {int(bodies[entry][0])} '
                             'to itself; each pair joins two distinct bodies')


def step(state, args, *, device, beta=1.0, max_impulse=np.inf):
    """Insert of the TGS solve: the tgs_contact_joint sweep insert and ``done()`` with the pair impulses.

    The insert runs the operator's NumPy reference on every ``device``: each sweep after the first starts
    from the pair's impulse of the substep's earlier sweeps (``accumulated``), and the kernel entry has no
    such input (its accumulators start at zero), so the kernel cannot run this insert.
    """
    del device
    model, data = state.model, state.data
    body = data.tgs_distance_body.astype(np.intp)
    found = state.records()                 # per-environment body records, when the step uses them
    # (nenv, P, 2, 3): with per-environment records each environment reads its own record centre of mass
    ipos = model.body_ipos[body] if found is None else found[2][np.arange(len(body))[:, None, None], body]
    local = data.tgs_distance_anchor - ipos
    lower, upper = data.tgs_distance_range[..., 0], data.tgs_distance_range[..., 1]
    valid = np.ones(body.shape[:2], bool)
    total = np.zeros(body.shape[:2], data.dtype)
    accumulated = np.zeros_like(total)
    distance = ops.reference('tgs_distance_range')
    env = np.arange(len(body))[:, None]

    def insert(linear, angular, position, xquat, impulse, duration, sweep):
        if not sweep:
            total[...] += accumulated
            accumulated[...] = 0
        for slot in range(body.shape[1]):
            index = env, body[:, slot]
            row = np.s_[:, slot:slot + 1]
            trace = distance(position[index][:, None], xquat[index][:, None], linear[index][:, None],
                             angular[index][:, None], args['inv_mass'][index][:, None],
                             args['inv_inertia'][index][:, None], local[row], lower[row], upper[row], valid[row],
                             duration, 1, 1, beta, max_impulse, accumulated=accumulated[row])
            linear[index], angular[index] = trace.linear[:, 0, -1], trace.angular[:, 0, -1]
            accumulated[:, slot] = trace.impulse[:, 0, -1]

    def done():
        return {'tgs_distance_impulse': (total + accumulated).astype(data.tgs_distance_impulse.dtype)}

    return 'sweep', insert, done
