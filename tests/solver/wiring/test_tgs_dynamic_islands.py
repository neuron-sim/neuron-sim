"""tgs_dynamic_islands with Options(method="tgs", tgs_contact="dynamic_islands"): the step against the operator."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, entry, stepped

XML = '''<mujoco><option timestep=".125" gravity="0 0 0" cone="elliptic"/>
  <worldbody><geom type="plane" size="4 4 1"/>
    <body pos="0 0 .19"><freejoint/><geom type="box" size=".2 .2 .2" mass="2"/></body>
    <body pos="1 0 .24"><freejoint/><geom size=".25" mass="1"/></body>
  </worldbody></mujoco>'''
QPOS = np.array([[0, 0, .19, 1, 0, 0, 0, 1, 0, .24, 1, 0, 0, 0]])
QVEL = np.array([[1, .5, -1, 0, 0, .25, 0, 0, -2, 1, 0, 0]])


def test_tgs_dynamic_islands_step():
    sim = stepped(Options(method='tgs', tgs_contact='dynamic_islands', **SETTINGS), XML, QPOS, QVEL)
    state, args = entry(XML, QPOS, QVEL)
    valid = args['valid']
    assert valid.sum() >= 2
    trace = ops.reference('tgs_dynamic_islands')(
        args['xpos'], args['xquat'], args['linear'], args['angular'], args['inv_mass'], args['inv_inertia'],
        args['body'], args['anchor'], args['frame'][..., 0, :], args['gap0'],
        np.broadcast_to(valid[..., None], (*valid.shape, SETTINGS['substeps'])).copy(), args['timestep'],
        args['iterations'])
    check_commit(sim, *committed(state, trace))


@pytest.mark.simulator
def test_tgs_dynamic_islands_on_simulator():
    """On the simulator tgs_dynamic_islands (tgs_contact="dynamic_islands") launches its kernel (built at least once
    per run, never its NumPy reference); on cpu the reverse. After two steps qpos and qvel are the cpu Sim's within
    16 float32 eps of 1 + |value|, the bound of its kernel tests, and the steps moved qvel by more than that bound."""
    from tests.solver.wiring._tgs_device import check_device

    check_device(XML, [Options(method='tgs', tgs_contact='dynamic_islands', **SETTINGS)], ['tgs_dynamic_islands'],
                 qpos=QPOS, qvel=QVEL)
