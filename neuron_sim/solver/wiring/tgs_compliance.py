"""tgs_compliance in place of the joint and contact sweeps of the TGS solve: spring-damper contact normals.

Each contact's stiffness and damping come from the solref and solimp of its first constraint row as
the assembly reads them (reference acceleration gains, stiffness times impedance), times the contact's
normal effective mass at entry; compliance is the inverse of that stiffness (zero, a hard row, where
the stiffness is not positive). There is no friction and no restitution.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.wiring import _tgs

READS = ('efc_solref', 'efc_solimp', 'efc_pos_imp')


def check(model):
    """Refuse models with slide-limit rows."""
    _tgs.contact_only(model, "tgs_contact='compliance'")


def step(state, args, seed, *, device):
    """Contact hook of the TGS solve: the operator's trace, nothing to keep.

    tgs_normal_mass and tgs_compliance run on ``device`` (the Sim's): their NumPy references on ``"cpu"``,
    their kernels on ``"simulator"``. The gains come from ``constraint_assemble``'s host helper ``kbi``.
    """
    model, data = state.model, state.data
    valid, normal = args['valid'], args['frame'][..., 0, :]
    row = np.maximum(make_constraint_layout(model).contact_efc_address, 0)
    gains = ops.reference('constraint_assemble', 'kbi')
    stiffness, damping, impedance = gains(model, data.efc_solref[:, row], data.efc_solimp[:, row],
                                          data.efc_pos_imp[:, row])
    pair, arm = _tgs.pairs(args)
    env = np.arange(len(valid))[:, None, None]
    _, mass = ops.run('tgs_normal_mass', arm, np.zeros_like(arm), args['inv_mass'][env, pair],
                      args['inv_inertia'][env, pair], normal, valid, device=device)
    spring = stiffness * impedance * mass
    compliance = np.divide(1, spring, out=np.zeros_like(spring), where=valid & (spring > 0))
    viscous = np.where(valid & (spring > 0), damping * mass, 0)
    trace = ops.run(
        'tgs_compliance', args['xpos'], args['xquat'], args['linear'], args['angular'], args['inv_mass'],
        args['inv_inertia'], args['body'], args['anchor'], normal, args['gap0'], compliance.astype(normal.dtype),
        viscous.astype(normal.dtype), valid, args['timestep'], args['substeps'], args['iterations'], device=device)
    return trace, {}
