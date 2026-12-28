"""fem_cloth_advance: the fem-cloth link stepped on the simulator against the same link on the reference device.

The link registers fem_cloth_advance once per domain: through the FEM ports it runs the leaf of fem_step_entry
(elastic, or with the plastic history), through the cloth ports the leaf of cloth_step_entry. On the reference
device the same segments run ``fem_cloth_advance.reference.run``. Both Sims hold float32 state (the link takes
float32 batches only), the cloth moves under gravity, its own elasticity and an initial velocity field, and every
field of both domains is compared after each of three steps.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.deformable import step_fem_cloth
from neuron_sim.coupling.solver import Link, Options
from neuron_sim.sim import Sim
from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import _case as cloth_case
from tests.fem.core.test_fem_step_state import _case as fem_case
from tests.support.cases.cloth_attachment_reference import DT

# the bound of the FEM and cloth leaf tests (tests/fem/core/test_fem_step_entry.py,
# tests/cloth/core/test_cloth_step_entry.py), relative to 1 + |reference|
LIMIT = 16 * np.finfo(np.float32).eps
XML = f'<mujoco><option timestep="{DT}" gravity="0 0 -9.81"/><worldbody/></mujoco>'
PARAMETERS = dict(seam=dict(stiffness=1.5, rate=0., strength=1.), lame_lambda=1., lame_mu=1.25,
                  bending_stiffness=.75, damping=.125)
NENV = 3


def link(device, history):
    mesh, data = fem_case(NENV)
    panel, frames = cloth_case(NENV, True)
    snapshot = frames[0][0]
    snapshot.velocity[:] += np.linspace(-.5, .5, snapshot.velocity.size, dtype=np.float32).reshape(
        snapshot.velocity.shape)
    sim = Sim(XML, NENV, device)
    sim.attach(Options(Link('fem', 'cloth', mesh=mesh, data=data, panel=panel, snapshot=snapshot, history=history,
                            **PARAMETERS)))
    return sim


def check(actual, expected, domain):
    for name, want in vars(expected).items():
        if not isinstance(want, np.ndarray):
            continue
        got = getattr(actual, name)
        assert got.shape == want.shape and got.dtype == want.dtype, (domain, name)
        if want.dtype.kind != 'f':
            assert_array_equal(got, want, err_msg=f'{domain} {name}')
            continue
        finite = np.isfinite(want)
        assert_array_equal(np.isfinite(got), finite, err_msg=f'{domain} {name}')
        error = abs(got[finite].astype(float) - want[finite])
        bound = LIMIT * (1 + abs(want[finite].astype(float)))
        assert (error <= bound).all(), (domain, name, float((error / bound).max()))


@pytest.mark.simulator
@pytest.mark.parametrize('history', [False, True], ids=['elastic', 'history'])
def test_link_steps_match_reference(history):
    from tests.support.kernel_contract_checks import simulator_only

    reference, kernel = link('reference', history), link('sim', history)
    start = {domain: step_fem_cloth.read_state(reference, domain) for domain in ('fem', 'cloth')}
    for _ in range(3):
        reference.step()
        with simulator_only():
            kernel.step()
        for domain in ('fem', 'cloth'):
            expected = step_fem_cloth.read_state(reference, domain)
            assert (expected.position != start[domain].position).any(), domain
            check(step_fem_cloth.read_state(kernel, domain), expected, domain)
