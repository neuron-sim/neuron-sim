"""Force-stage member ``actuator_bus_network``: DC drives fed by a resistive distribution network.

Drive ``i`` is actuator ``actuators[i]`` (default: actuators ``0 .. len(actuator_node) - 1``) at network
node ``actuator_node[i]``. Its back EMF is ``torque_constant * actuator_velocity`` and its force
``torque_constant * current``; actuators not on the network keep their force. State
``actuator_bus_network_current`` (per drive), ``_node_voltage``, ``_line_current`` and ``_source_power``.

On the simulator the step runs the operator's kernel (built once per network size and sweep count, launched port
by port); on cpu its NumPy reference.
"""

import functools
import types

import numpy as np

from neuron_sim import ops

STAGE = 'force'
READS = ()
CONSTANTS = ('nnode', 'source_node', 'source_voltage', 'line_nodes', 'line_resistance', 'actuator_node',
             'actuator_resistance', 'current_limit', 'torque_constant')
OPTIONAL = ('actuators', 'iterations', 'line_enabled')


def state(constants):
    return (('current', (len(np.asarray(constants['actuator_node'])),), 'real'),
            ('node_voltage', (int(constants['nnode']),), 'real'),
            ('line_current', (len(np.asarray(constants['line_nodes'])),), 'real'),
            ('source_power', (len(np.asarray(constants['source_node'])),), 'real'))


def _actuators(actuator_node, optional):
    return np.asarray(optional.get('actuators', np.arange(len(np.asarray(actuator_node)))))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    actuators = _actuators(constants['actuator_node'], constants)
    if (actuators.shape != np.asarray(constants['actuator_node']).shape or actuators.dtype.kind not in 'iu'
            or np.unique(actuators).size != actuators.size or np.any((actuators < 0) | (actuators >= model.nu))):
        raise OptionsError('actuation Options.inserts: actuator_bus_network needs one distinct actuator index per '
                           'drive node')


@functools.cache
def _kernel(nnode, nsource, nline, nactuator, iterations):
    return ops.build('actuator_bus_network', nnode=nnode, nsource=nsource, nline=nline, nactuator=nactuator,
                     iterations=iterations)


def _launch(device, nnode, source_node, voltage, line_nodes, line_resistance, actuator_node, back_emf,
            actuator_resistance, current_limit, iterations=8, line_enabled=True):
    """The kernel's outputs as (nenv, -1) arrays by output name: the reference's arguments, the static node
    indices and every line and drive parameter broadcast over the environments."""
    nenv, nsource = voltage.shape
    nline, nactuator = len(line_nodes), len(actuator_node)
    if not np.isfinite(back_emf).all():
        raise ValueError('actuator_bus_network: expected finite circuit parameters')   # as the reference refuses
    kernel = _kernel(int(nnode), nsource, nline, nactuator, int(iterations))
    outputs = ops.launch(
        kernel, device=device, source_node=np.broadcast_to(source_node, (nenv, nsource)), source_voltage=voltage,
        line_nodes=np.broadcast_to(line_nodes, (nenv, nline, 2)),
        line_resistance=np.broadcast_to(line_resistance, (nenv, nline)),
        actuator_node=np.broadcast_to(actuator_node, (nenv, nactuator)), back_emf=back_emf,
        actuator_resistance=np.broadcast_to(actuator_resistance, (nenv, nactuator)),
        current_limit=np.broadcast_to(current_limit, (nenv, nactuator)),
        line_enabled=np.broadcast_to(np.asarray(line_enabled, dtype=bool), (nenv, nline)))
    return {name: value.reshape(nenv, -1).astype(voltage.dtype) for name, value in outputs.items()}


def apply(m, d, ctrl, force, state, *, nnode, source_node, source_voltage, line_nodes, line_resistance,
          actuator_node, actuator_resistance, current_limit, torque_constant, device='reference', **optional):
    candidate = force['actuator_force']
    dtype = candidate.dtype
    actuators = _actuators(actuator_node, optional)
    constant = np.asarray(torque_constant, dtype=dtype)
    voltage = np.broadcast_to(np.asarray(source_voltage, dtype=dtype), (d.nenv, len(np.asarray(source_node))))
    extra = {key: optional[key] for key in ('iterations', 'line_enabled') if key in optional}
    arguments = (int(nnode), np.asarray(source_node), voltage, np.asarray(line_nodes), line_resistance,
                 np.asarray(actuator_node), constant * d.actuator_velocity[:, actuators], actuator_resistance,
                 current_limit)
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, *arguments, **extra))
    else:
        result = ops.reference('actuator_bus_network')(*arguments, **extra)
    after = candidate.copy()
    after[:, actuators] = constant * result.actuator_current
    return ({'actuator_force': after},
            {'current': result.actuator_current, 'node_voltage': result.node_voltage,
             'line_current': result.line_current, 'source_power': result.source_power})
