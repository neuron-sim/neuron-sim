"""Well-mixed thermal inlets after the MPM advance:
``Options(terms=(ops.Use('mpm_thermal_inlet', mass_rate=..., template=..., samples=...,
inlet_temperature=..., arrival_start=..., arrival_stop=..., knot_temperature=..., specific_heat=...,
reference_temperature=..., reference_enthalpy=...),))``.

The term runs after every step. Each inlet is supplied ``mass_rate`` (kg/s) at
``inlet_temperature`` (K) during the part of the step just taken that lies in its arrival window
``[arrival_start, arrival_stop)`` (simulation time, s); each is (inlet,) shared by every
environment or (nenv, inlet). The supply mixes with the inlet's stock (added fields
``thermal_inlet_remaining_mass`` and ``thermal_inlet_remaining_enthalpy``) and is released as whole
particles of the template mass into free slots, at the positions of ``samples`` ((inlet, period, 3)
or (nenv, inlet, period, 3)) from ``thermal_inlet_cursor``, as ``mpm_inlet_spawn`` does; the
enthalpy follows the material curves ``knot_temperature`` and ``specific_heat`` ((material, knot))
and ``reference_temperature`` and ``reference_enthalpy`` ((material,), J/kg). A released particle
gets the mixed specific enthalpy: the added field ``enthalpy`` (total, J) is its mass times that
value and ``temperature`` (K) is the inlet or mixed temperature. ``template`` is that of
``mpm_inlet_spawn`` (without ``temperature`` and ``enthalpy``); with ``material_id`` attached it
may give each inlet's material. ``thermal_inlet_generation`` and ``thermal_inlet_stock_material``
keep the operator's stock bookkeeping; the source generation is 0 and stock is retired only when an
enabled inlet's material changes. The frame is written for the whole batch. Returns the operator's
``Result`` (counts, supplied, released and discarded mass and enthalpy, momentum). The operator runs on the Sim's
device: its NumPy reference on ``'cpu'``; on ``'simulator'`` and ``'trainium'`` its kernel, built for the frame's
capacity, the inlets, the sample period, the history width and the material curves, launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports, _resample, _sources
from neuron_sim.mpm.wiring.advance import environment_table
from neuron_sim.mpm.wiring.mpm_inlet_spawn import REQUIRED

__all__ = ['run']


def _inlet(device, layout, state, inlets, dt, curves):
    """``mpm_thermal_inlet`` on ``device`` (no reset): the NumPy reference on ``'reference'``; on a device the
    kernel, built for the frame's capacity, the inlets, the sample period, the history width and the material
    curves, its outputs returned as the reference's ``Result``."""
    if device == 'reference':
        return ops.reference('mpm_thermal_inlet')(layout, state, inlets, dt, curves)
    flow = inlets.flow
    particles = state.particles
    nenv, ninlet = flow.mass_rate.shape
    reset = np.zeros(nenv, bool)
    names = ops.locate('mpm_thermal_inlet', 'static').BINDING.reads
    values = (*particles, *state[1:], flow.mass_rate, *flow.initial, flow.samples, *inlets[1:], dt, reset)
    sizes = dict(nparticle=layout.nparticle, ninlet=ninlet, period=flow.samples.shape[2],
                 history_width=int(np.prod(particles.history.shape[2:], dtype=np.intp)), curves=tuple(curves))
    rows, dtype = (nenv, ninlet), flow.mass_rate.dtype
    targets = (*((field.shape, field.dtype) for field in state.particles),
               *((field.shape, field.dtype) for field in state[1:]), (particles.particle_mass.shape, np.int64),
               (rows, np.int64), *((rows, dtype),) * 6, ((*rows, 3), dtype))
    outputs = _ports.records('mpm_thermal_inlet', device, sizes, dict(zip(names, values, strict=True)), targets)
    State, Result = ops.reference('mpm_thermal_inlet', 'State'), ops.reference('mpm_thermal_inlet', 'Result')
    return Result(State(type(particles)(*outputs[:9]), *outputs[9:17]), *outputs[17:])


def run(sim, time, mass_rate, template, samples, inlet_temperature, arrival_start, arrival_stop, knot_temperature,
        specific_heat, reference_temperature, reference_enthalpy):
    current, names, particles = _sources.frame(sim, 'mpm_thermal_inlet', exclude=('temperature', 'enthalpy'))
    fields = current.fields
    enthalpy = fields['enthalpy']
    layout = _sources.layout(current)
    nenv, dtype = layout.nenv, layout.dtype
    dt = np.full(nenv, sim._model.opt.timestep, dtype)
    rate = environment_table(mass_rate, nenv, dtype, 2)
    initial = _sources.template(current, names, template, rate.shape[1], 'mpm_thermal_inlet', REQUIRED,
                                exclude=('particle_position',))
    mass = particles.particle_mass
    specific = np.zeros_like(mass)
    np.divide(enthalpy, mass, out=specific, where=particles.particle_valid & (mass > 0))
    State = ops.reference('mpm_thermal_inlet', 'State')
    state = State(particles, fields['temperature'], specific, enthalpy, fields['thermal_inlet_remaining_mass'],
                  fields['thermal_inlet_remaining_enthalpy'], fields['thermal_inlet_cursor'].astype(np.int64),
                  fields['thermal_inlet_generation'].astype(np.int64), fields['thermal_inlet_stock_material'])
    start = (np.broadcast_to(np.asarray(time, dtype), (nenv,)) - dt)[:, None]
    flow = ops.reference('mpm_inlet_spawn', 'Inlets')(rate, initial, environment_table(samples, nenv, dtype, 4))
    inlets = ops.reference('mpm_thermal_inlet', 'Inlets')(
        flow, environment_table(inlet_temperature, nenv, dtype, 2), np.zeros(rate.shape, np.int64),
        environment_table(arrival_start, nenv, dtype, 2) - start,
        environment_table(arrival_stop, nenv, dtype, 2) - start)
    curves = ops.reference('mpm_thermal_inlet', 'Curves')(
        *(np.asarray(value, dtype) for value in (knot_temperature, specific_heat, reference_temperature,
                                                 reference_enthalpy)))
    result = _inlet(sim._device, layout, state, inlets, dt, curves)
    updated = result.state
    written = _sources.commit(current, updated.particles, names, result.entry_inlet >= 0)
    _resample.write(
        current, **written, temperature=updated.particle_temperature, enthalpy=updated.particle_energy,
        thermal_inlet_remaining_mass=updated.remaining_mass,
        thermal_inlet_remaining_enthalpy=updated.remaining_enthalpy,
        thermal_inlet_cursor=updated.cursor.astype(np.int32),
        thermal_inlet_generation=updated.generation.astype(np.int32),
        thermal_inlet_stock_material=updated.stock_material.astype(np.int32))
    return result
