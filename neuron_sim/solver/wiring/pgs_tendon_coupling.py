"""pgs_tendon_coupling in place of the mixed scan for the tendon equalities of the PGS solve.

Each tendon equality L1 - L1_0 = P(L2 - L2_0) is solved on the tendon lengths and moment arms of
the current state with the dense generalized inverse mass, from zero impulse, with the length error
converted to a target speed by the gain beta / timestep.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel,
built once per equality block (tendon references, ids, coefficients) and sweep count and launched with
``ops.launch``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports, _pgs

FAMILIES = ('tendon_equality',)
READS = ('ten_length', 'ten_J')


def step(state, args, *, beta, device):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), nothing to keep."""
    model, data = state.model, state.data
    rows = _pgs.family_rows(state, FAMILIES)
    if not rows.any():
        return rows, np.zeros_like(args['qvel']), None
    equalities = _pgs.row_ids(state, rows)
    first, second, coefficients = model.eq_obj1id[equalities], model.eq_obj2id[equalities], model.eq_data[equalities]
    active, gain = args['efc_active'][:, rows], beta / state.dt
    if device == 'reference':
        _, _, jac, impulse, _, _, _ = ops.reference('pgs_tendon_coupling')(
            data.ten_length, data.ten_J, args['qvel'], args['inv_mass'], model.tendon_length0, first, second,
            coefficients, active, args['iterations'], gain=gain)
    else:
        nenv, count, nv, dtype = data.nenv, len(equalities), args['qvel'].shape[1], args['qvel'].dtype
        result = _kernel_ports.launch(
            'pgs_tendon_coupling', device,
            dict(nv=nv, tendon_length0=np.asarray(model.tendon_length0), eq_obj1id=np.asarray(first),
                 eq_obj2id=np.asarray(second), eq_data=np.asarray(coefficients), iterations=int(args['iterations'])),
            dict(ten_length=data.ten_length, ten_J=data.ten_J, qvel=args['qvel'], inv_mass=args['inv_mass'],
                 eq_active=active, efc_R=np.zeros((nenv, count), dtype), gain=np.full((nenv, count), gain, dtype)),
            {'efc_J': ((nenv, count, nv), dtype), 'impulse': ((nenv, count), dtype)})
        jac, impulse = result['efc_J'], result['impulse']
    return rows, np.einsum('erv,er->ev', jac, impulse), None
