"""tgs_compliance with Options(method="tgs", tgs_contact="compliance"): the step against the operator."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.primitives.vector_math import reference as vector_math
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, entry, stepped


def test_tgs_compliance_step():
    sim = stepped(Options(method='tgs', tgs_contact='compliance', **SETTINGS))
    state, args = entry()
    model, data, valid = state.model, state.data, args['valid']
    assert valid.any()
    row = np.maximum(make_constraint_layout(model).contact_efc_address, 0)
    stiffness, damping, impedance = ops.reference('constraint_assemble', 'kbi')(
        model, data.efc_solref[:, row], data.efc_solimp[:, row], data.efc_pos_imp[:, row])
    env = np.arange(len(valid))[:, None, None]
    pair = np.where(valid[..., None], args['body'], 0)
    arm = np.einsum('...ij,...j->...i', vector_math.quat_to_mat(args['xquat'])[env, pair], args['anchor'])
    normal = args['frame'][..., 0, :]
    _, mass = ops.reference('tgs_normal_mass')(arm, np.zeros_like(arm), args['inv_mass'][env, pair],
                                               args['inv_inertia'][env, pair], normal, valid)
    spring = stiffness * impedance * mass
    loaded = valid & (spring > 0)
    assert loaded.any()
    compliance = np.divide(1, spring, out=np.zeros_like(spring), where=loaded)
    trace = ops.reference('tgs_compliance')(
        args['xpos'], args['xquat'], args['linear'], args['angular'], args['inv_mass'], args['inv_inertia'],
        args['body'], args['anchor'], normal, args['gap0'], compliance, np.where(loaded, damping * mass, 0), valid,
        args['timestep'], args['substeps'], args['iterations'])
    check_commit(sim, *committed(state, trace))


@pytest.mark.simulator
def test_tgs_compliance_on_simulator():
    """On the simulator tgs_compliance and tgs_normal_mass (tgs_contact="compliance") launch their kernels (built at
    least once per run, never their NumPy references); on cpu the reverse. After two steps qpos and qvel are the cpu
    Sim's within 16 float32 eps of 1 + |value|, the bound of their kernel tests, and the steps moved qvel by more
    than that bound."""
    from tests.solver.wiring._tgs_device import check_device
    from tests.solver.wiring.test_tgs_active_rows import QPOS, QVEL, XML

    check_device(XML, [Options(method='tgs', tgs_contact='compliance', **SETTINGS)],
                 ['tgs_compliance', 'tgs_normal_mass'], qpos=QPOS, qvel=QVEL)
