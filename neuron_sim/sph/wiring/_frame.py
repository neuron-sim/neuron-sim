"""Fields of the current SPH frame, for the glue of switched-on terms, queries and tools.

``frame(sim)`` evaluates ``sph_fluid_step`` with a zero time step on the current SPH state: the
cell pairs, densities, pressures and pair forces at the positions the next step starts from,
with nothing advanced. Environments are grouped by their shared support radius, as the SPH step
groups them. The evaluation runs the NumPy reference of ``sph_fluid_step`` on the host, on every
device.

The pairs are cell pairs without minimum images, so ``frame`` raises ``NotImplementedError`` under
``Options(advance='periodic')``: a frame-based term, query or tool would miss the neighbours across
the periodic faces. ``Options.attach`` refuses the frame-based terms (``PERIODIC_EXCLUDED`` of the
SPH solver) with that variant; heat and species transport across the box is ``sph_periodic_transport``.

``neighbor_lists`` turns the undirected pairs of a frame into directed per-particle lists.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.core.sph_step_state import FLUID_NAMES

__all__ = ['STATE', 'frame', 'neighbor_lists']

STATE = ('pos', 'vel', 'mass', 'valid', 'temperature', 'smoothing_length', 'material_id', 'material_params',
         'support', 'external_force')


def frame(sim):
    """Return the current SPH state fields of ``STATE`` plus the fluid fields of the current frame.

    The fluid fields are the outputs of ``sph_fluid_step`` at ``dt = 0`` (``pair``, ``pair_valid``,
    ``count``, ``density``, ``pressure``, ``pressure_force``, ``viscous_pair``, ``viscous_force``,
    ``force``, ...), full batch, with ``active`` (valid particles of positive finite mass and finite
    position) added. A valid particle with a non-finite position is left out of the search, as the
    step leaves it out: it is in no pair and adds no density; ``bad_mass`` still reports its mass alone.
    The cell ordering of the search is ``cell_particle``, as in the step state.
    The state fields keep their names; the returned ``pos`` and ``vel`` are the state's.
    Raises ``NotImplementedError`` under ``Options(advance='periodic')``.
    """
    solver = sim.solver('sph')
    if solver.options.advance == 'periodic':
        raise NotImplementedError("sph: the frame-based terms, queries and tools use cell pairs without minimum "
                                  "images; they are not available with Options(advance='periodic'). Transport heat "
                                  "and species across the periodic box with sph_periodic_transport")
    config = solver.options.config
    state = solver.read(*STATE)
    pos, mass = state['pos'], state['mass']
    stray = state['valid'] & ~np.isfinite(pos).all(axis=-1)
    if stray.any():
        pos = np.where(stray[..., None], np.asarray(config.origin, pos.dtype), pos)
        mass = np.where(stray, mass.dtype.type(0), mass)
    step = partial(ops.run, 'sph_fluid_step', device=sim._device)
    params = state['material_params']
    fluid = {}
    for radius in np.unique(state['support']):
        rows = state['support'] == radius
        group = step(pos[rows], state['vel'][rows], mass[rows], state['valid'][rows], config.origin,
                     config.cell_size, radius, config.capacity, params[rows][..., 0], params[rows][..., 1],
                     config.viscosity, state['external_force'][rows], np.zeros(int(rows.sum()), pos.dtype),
                     eos='linear')
        for name, block in group.items():
            if name in ('pos', 'vel'):
                continue
            block = np.asarray(block)
            name = FLUID_NAMES.get(name, name)
            if name not in fluid:
                fluid[name] = np.zeros((len(pos), *block.shape[1:]), block.dtype)
            fluid[name][rows] = block
    good = np.isfinite(state['mass']) & (state['mass'] > 0)
    if stray.any():
        fluid['bad_mass'] = np.where(stray, ~good, fluid['bad_mass'])
    return {**state, **fluid, 'active': state['valid'] & good & ~stray}


def neighbor_lists(pair, pair_valid, nparticle, width=None):
    """Directed neighbor ids ``(E, N, K)`` and flags from undirected pairs ``(E, P, 2)``.

    Each enabled pair ``(i, j)`` lists ``j`` among the neighbors of ``i`` and ``i`` among those of
    ``j``, in slot order. ``K`` is ``width`` or the largest degree (at least 1). Unused entries are
    ``-1`` with a false flag. A degree above ``width`` raises ``ValueError``.
    """
    pair = np.asarray(pair)
    pair_valid = np.asarray(pair_valid, bool)
    nenv = len(pair)
    lists = [[[] for _ in range(nparticle)] for _ in range(nenv)]
    for env, slot in zip(*np.nonzero(pair_valid), strict=True):
        first, second = (int(index) for index in pair[env, slot])
        lists[env][first].append(second)
        lists[env][second].append(first)
    degree = max((len(row) for rows in lists for row in rows), default=0)
    if width is None:
        width = max(1, degree)
    elif degree > width:
        raise ValueError(f'a particle has {degree} neighbors; width is {width}')
    ids = np.full((nenv, nparticle, width), -1, np.int32)
    for env, rows in enumerate(lists):
        for particle, row in enumerate(rows):
            ids[env, particle, :len(row)] = row
    return ids, ids >= 0

