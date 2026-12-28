"""pbd_mass_ports as a term of the PBD step, against the operator on the continued step.

The system is every node of the scene, node 0 its lock. Mass enters at node 1 and leaves at node 3;
the new stocks become the step state's inverse masses.
"""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(nodes=np.array([0, 1, 2, 3]), endpoints=np.array([[1, 2], [2, 3]]), rest_length=np.array([1., 2.]),
                 compliance=np.array([.01, 0.]), constraint_valid=rows([True, True], bool),
                 node=rows([1, 3], np.int64), minimum_mass=.1, iterations=2)
CARRIED = dict(port_mass=rows([5, 1, 2, 1]), port_multiplier=rows([0, 0]),
               port_history_valid=rows([False, False], bool), port_timestep=rows(0.), port_request=rows([.5, -.25]),
               port_inflow_velocity=rows([[1, 0, 0], [0, 0, 0]]))


def test_mass_ports_continue_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_mass_ports', **CONSTANTS), carried=CARRIED)
    sim.step()
    inputs = start(state)
    position = inputs['position']
    binding = ops.reference('pbd_batch_state', 'Binding')(
        np.arange(4), position[0], np.zeros_like(position[0]), np.array([0., 1, 1, 1]), np.arange(2),
        CONSTANTS['endpoints'], CONSTANTS['rest_length'], CONSTANTS['compliance'])
    batch = ops.reference('pbd_batch_state', 'BatchState')(
        binding, position, inputs['velocity'], CARRIED['port_multiplier'], CARRIED['port_history_valid'],
        CARRIED['port_timestep'])
    result = ops.reference('pbd_mass_ports')(
        batch, CARRIED['port_mass'], inputs['timestep'], inputs['acceleration'], 2, CONSTANTS['node'],
        CARRIED['port_request'], CARRIED['port_inflow_velocity'], minimum_mass=CONSTANTS['minimum_mass'],
        constraint_valid=CONSTANTS['constraint_valid'])
    compare(sim, {'position': result.state.position, 'velocity': result.state.velocity, 'inv_mass': result.inv_mass,
                  'port_mass': result.mass, 'port_multiplier': result.state.multiplier,
                  'port_history_valid': result.state.history_valid, 'port_timestep': result.state.timestep},
            {'position': state['position'], 'velocity': state['velocity'], 'inv_mass': state['inv_mass'], **CARRIED})


def test_mass_ports_need_their_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_mass_ports', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_mass_ports'), carried=CARRIED)


def _float32(values):
    return {name: np.asarray(value, np.float32) if np.asarray(value).dtype.kind == 'f' else value
            for name, value in values.items()}


def _on(device):
    """The scene of :func:`attached` in float32 on ``device``, mass ports switched on."""
    import neuron_sim as ns
    from neuron_sim.sim import Sim
    from tests.pbd.core.test_pbd_step_state import MIXED, scene
    from tests.runtime.test_step_extension_behaviour import XML

    inputs = scene(2, np.float32)
    del inputs['timestep']
    sim = Sim(XML, 2, device)
    sim.attach(ns.pbd.Options(MIXED, **inputs, terms=(ops.Use('pbd_mass_ports', **_float32(CONSTANTS)),),
                              carried=_float32(CARRIED)))
    sim.solver('pbd').write(enabled=np.array([True, False]))
    return sim


@pytest.mark.simulator
def test_mass_ports_term_on_the_simulator():
    """Two public steps on the simulator run the term's kernel and nothing of any NumPy reference.

    The term's glue once built the operator's binding and batch state with the classes of the
    pbd_batch_state reference, so the strict witness refused the step. The two steps (the second
    one continues the port history of the first) match the float32 reference within sixteen float32
    ulps of each value; a velocity is a position difference over the step, so its scale is the
    positions it is taken from over the step.
    """
    from tests.support.kernel_contract_checks import simulator_only

    sim, reference = _on('sim'), _on('reference')
    with simulator_only():
        sim.step(2)
    reference.step(2)
    names = ('position', 'velocity', 'inv_mass', 'port_mass', 'port_multiplier', 'port_history_valid',
             'port_timestep')
    got, want = sim.solver('pbd').read(*names, 'original_position', 'timestep'), reference.solver('pbd').read(
        *names, 'original_position', 'timestep')
    assert want['port_history_valid'][0].all() and not np.array_equal(want['port_mass'], CARRIED['port_mass'])
    eps = 16 * np.finfo(np.float32).eps
    for name in names:
        assert got[name].dtype == want[name].dtype, name
        if want[name].dtype.kind != 'f':
            np.testing.assert_array_equal(got[name], want[name], err_msg=name)
            continue
        scale = abs(want[name].astype(float))
        if name == 'velocity':
            step = want['timestep'].astype(float).reshape(-1, 1, 1)
            scale = (abs(want['original_position'].astype(float)) + abs(want['position'].astype(float))) / step
        error = abs(got[name].astype(float) - want[name])
        assert (error <= eps * (1 + scale)).all(), (name, error.max())
