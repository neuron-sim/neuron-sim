"""Outlets and inlets with their enthalpy and species after every step: the ``after`` row of ``sph_open_enthalpy``.

As ``sph_open_boundary`` (``Options(inlets=...)``, glue ``sph_open_boundary.commit``), with the
declared ``concentration`` (E, N, S) carried by the particles: the inlet samples also give
``material_id``, ``temperature``, ``heat_capacity`` (total J/K) and ``concentration``
(E, I, S_records, S). New particles take ``smoothing_length`` and ``material_params``, when the
samples leave them out, from ``Solver.inlet_defaults`` as in ``sph_open_boundary``. New particles
start at ``generation`` 0 and with their ledgers
``cumulative_exchange`` and ``cumulative_heat`` at zero. Constant: ``heat_capacity`` (total J/K
of a present particle, scalar or ``(E, N)``). The row writes ``inlet_budget``, ``inlet_cursor``, ``concentration``,
``cumulative_exchange`` and ``cumulative_heat``; the enthalpy and species that crossed are
returned (``enthalpy_in``, ``enthalpy_out``, ``species_in``, ``species_out``). A valid particle the step leaves
out (non-finite position, velocity or mass, or mass not positive) keeps its slot and state, as in
``sph_open_boundary.run``.
"""

import numpy as np

from neuron_sim.sph.wiring._groups import by_particle
from neuron_sim.sph.wiring.sph_open_boundary import PARTICLE, commit, records, run

__all__ = ['entry']

CARRIED = ('heat_capacity', 'concentration')


def entry(sim, budget, cursor, concentration, cumulative_exchange, cumulative_heat, dt, heat_capacity):
    """Remove outflow and add inflow for one step ``dt`` (E,) on the particles the step left; one call for the batch."""
    solver = sim.solver('sph')
    inlets = solver.options.inlets
    samples = dict(inlets['samples'])
    missing = sorted({'material_id', 'temperature', *CARRIED} - samples.keys())
    if missing:
        raise ValueError(f'sph_open_enthalpy: inlet samples need {", ".join(missing)}')
    names = PARTICLE + tuple(name for name in samples if name not in PARTICLE + CARRIED)
    state = solver.read(*names)
    next_id = solver.read('next_id')['next_id']
    pos = state['pos']
    state.update(heat_capacity=by_particle(heat_capacity, pos.shape[:2], pos.dtype), concentration=concentration,
                 cumulative_exchange=cumulative_exchange, cumulative_heat=cumulative_heat)
    result = run('sph_open_enthalpy', state, inlets['planes'], records(samples, state), inlets['rate'], dt, budget,
                 cursor.astype(np.int64), next_id, history_fields=('cumulative_heat',), device=sim._device)
    commit(solver, result, names)
    updated = result['state']
    result.update({name: updated[name] for name in ('concentration', 'cumulative_exchange', 'cumulative_heat')})
    return result
