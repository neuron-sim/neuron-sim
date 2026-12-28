"""The ``transmit`` kernel of ``actuation`` against its NumPy reference, ``reference.transmit``.

``transmit`` sends actuator forces a caller gives (a drive law's own force, an insert's replaced force, a PD law's
allocated force) through the transmission: with ``forcerange`` the actuators of disabled groups get zero force,
tendon totals are scaled into the tendons' ``actfrcrange``, with ``forcerange`` the force-limited actuators are clipped
to their ``forcerange``, and ``qfrc_actuator`` is ``moment^T force`` plus gravity compensation, clipped to the joints'
``actfrcrange``. The kernel is the corresponding part of the ``actuation`` segment kernel's instructions, so it is held
to the kernel bound of the ``actuation`` segment (``tests/assets/tolerances.json``).

Each case runs the kernel entry ``ops.entry('actuation', 'transmit', 'transmit')`` on the simulator inside
``simulator_only`` (the reference is never entered, the kernel launches). ``tests/chip/actuation/
test_actuation_transmit.py`` runs these cases again with every launch on a NeuronCore.
"""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.actuation.core.actuation import reference as numpy_ref
from neuron_sim.runtime import loader
from neuron_sim.types import DisableBit
from tests.actuation.core.test_actuation import LIMITED_CONTROLS, limited_model, stage
from tests.support import fixtures as testing

MODELS = ("pendula", "humanoid", "arm", "actuator/tendon_force_clamp.xml")


def _data(mjm, nenv=7):
    sources = stage(mjm, nenv)
    model = loader.put_model(mjm)
    return model, loader.put_data(mjm, sources, model, np.float32)


def _forces(model, data, scale, seed=3):
    """Forces of every size: a few far outside each force range, so the tendon and actuator limits act."""
    rng = np.random.default_rng(seed)
    return (scale * rng.standard_normal(data.actuator_force.shape)).astype(np.float32)


def _check(model, data, force, moment=None, *, forcerange, name="*"):
    from tests.support import kernel_contract_checks as _testing

    entry = ops.entry('actuation', 'transmit', 'transmit')
    with _testing.simulator_only(bool(data.actuator_force.size or data.qfrc_actuator.size)):
        got = entry(model, data, force, moment, forcerange=forcerange, device='simulator')
    want = numpy_ref.transmit(model, data, force, moment, forcerange=forcerange)
    _testing.assert_kernel_fields("actuation", name, dict(zip(('actuator_force', 'qfrc_actuator'), got, strict=True)),
                                  dict(zip(('actuator_force', 'qfrc_actuator'), want, strict=True)))
    return got


@pytest.mark.simulator
@pytest.mark.parametrize("forcerange", (False, True))
@pytest.mark.parametrize("name", MODELS)
def test_transmit_kernel_matches_reference(name, forcerange):
    mjm = testing.model(name)
    model, data = _data(mjm)
    _check(model, data, _forces(model, data, 3.), forcerange=forcerange, name=name)


@pytest.mark.simulator
@pytest.mark.parametrize("forcerange", (False, True))
@pytest.mark.parametrize("name", ("tendon", "gravcomp"))
def test_transmit_kernel_with_every_limit(name, forcerange):
    """Tendon, actuator and joint force limits (``tendon``), gravity compensation with actuator and joint limits
    (``gravcomp``): the raw force of a model without limits, as the reference test ``test_transmit_with_forcerange_
    matches_run`` gives it, is limited by the kernel as by the reference."""
    mjm, free = limited_model(name), limited_model(name, limits=False)
    sources = stage(mjm, 3)
    for source, ctrl in zip(sources, LIMITED_CONTROLS[name], strict=True):
        source.ctrl[:] = ctrl
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    raw = numpy_ref.run(loader.put_model(free).cast(np.float32), data).actuator_force
    force, qfrc = _check(model, data, raw, forcerange=forcerange)
    if name == "gravcomp":
        assert np.all(data.qfrc_gravcomp != 0)
    else:
        np.testing.assert_allclose(force[:, 3], -0.5 if forcerange else -4 / 3, rtol=1e-6)


@pytest.mark.simulator
def test_transmit_kernel_takes_the_given_moment():
    """A drive law's transmission with the rows of disabled channels at zero (``chain.masked_moment``)."""
    mjm = testing.model("humanoid")
    model, data = _data(mjm)
    moment = data.actuator_moment.copy()
    moment[:, ::3] = 0
    force, qfrc = _check(model, data, _forces(model, data, 50.), moment, forcerange=True)
    _, plain = numpy_ref.transmit(model, data, force)
    assert not np.allclose(qfrc, plain)


@pytest.mark.simulator
@pytest.mark.parametrize("flag", ("group", "actuation"))
def test_transmit_kernel_disabled_actuators(flag):
    """``opt.disableactuator`` zeroes the forces of a group with ``forcerange`` only; ``DisableBit.ACTUATION`` gives
    zero forces and loads."""
    mjm = testing.model("actuator/tendon_force_clamp.xml")
    if flag == "group":
        mjm.actuator_group[1:4] = 2
        mjm.opt.disableactuator = 1 << 2
    else:
        mjm.opt.disableflags |= int(DisableBit.ACTUATION)
    model, data = _data(mjm, 3)
    force = _forces(model, data, 2.)
    for forcerange in (False, True):
        got, load = _check(model, data, force, forcerange=forcerange)
        if flag == "actuation":
            assert not got.any() and not load.any()
        else:
            assert np.all(got[:, 1:4] == 0) == forcerange


@pytest.mark.simulator
def test_transmit_kernel_without_actuators():
    """No actuator: nothing to transmit, zero joint loads (the kernel fills them), as the reference returns."""
    import mujoco

    mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody>'
                                         '</mujoco>')
    model, data = _data(mjm, 2)
    force, qfrc = _check(model, data, np.zeros((2, 0), np.float32), forcerange=True)
    assert force.shape == (2, 0) and qfrc.shape == (2, 1) and not qfrc.any()
