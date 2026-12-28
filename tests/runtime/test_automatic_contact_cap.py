"""The automatic contact-slot cap of a Sim on the simulator or trainium.

A model without a ``max_contact_points`` numeric whose constraint rows, every candidate with a slot, do not fit
one partition gets the largest cap that fits (``layout_constraint.automatic_contact_cap``) when a Sim on the
simulator or trainium makes it (``layout_contact.with_automatic_cap``). The cap is the same layout a
``max_contact_points`` numeric of that value gives, so it keeps the contact-overflow contract: the deepest
contacts are kept and ``CONTACT_OVERFLOW`` is set. The reference device, a model that fits and a model with the
numeric are not touched.
"""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.runtime.layout_contact import AUTOMATIC_CAP, make_contact_layout, with_automatic_cap
from neuron_sim.runtime.layout_constraint import (PARTITION_BYTES, contact_slot_bytes, make_constraint_layout,
                                                  sbuf_bytes)

WIDTH = 4                         # rows of a pyramidal condim-3 slot


def capsules(count, cap=None):
    """``count`` free capsules lying on a plane, each a little deeper than the last: two contacts each.

    The capsules collide with the plane only, two plane-capsule candidates a capsule. With 17 capsules the
    102 dofs leave room for only a few contact rows: the 34 candidates do not fit.
    """
    custom = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    bodies = ''.join(f'<body pos="0 {0.1 * index:.1f} {0.0195 - 0.0005 * index:.4f}"><freejoint/>'
                     '<geom type="capsule" fromto="-0.1 0 0 0.1 0 0" size="0.02" contype="1" conaffinity="0"/>'
                     '</body>' for index in range(count))
    return mujoco.MjModel.from_xml_string(f'<mujoco>{custom}<worldbody><geom type="plane" size="5 5 .1"/>'
                                          f'{bodies}</worldbody></mujoco>')


def _layout(model):
    return make_contact_layout(model), make_constraint_layout(model)


def test_a_model_that_fits_is_not_capped():
    model = loader.put_model(capsules(3))
    assert with_automatic_cap(model) is model
    contacts, _ = _layout(model)
    assert contacts.ncon_max == contacts.ncand == 6
    assert sbuf_bytes(model) <= PARTITION_BYTES


def test_a_model_that_does_not_fit_gets_the_largest_cap_that_does():
    reference = loader.put_model(capsules(17))
    contacts, _ = _layout(reference)
    assert contacts.ncon_max == contacts.ncand == 34            # the reference device keeps every candidate
    assert sbuf_bytes(reference) > PARTITION_BYTES
    model = with_automatic_cap(reference)
    assert model is not reference and model.stat[AUTOMATIC_CAP] and AUTOMATIC_CAP not in reference.stat
    assert with_automatic_cap(model) is model
    contacts, rows = _layout(model)
    cap = contacts.ncon_max
    assert contacts.ncand == 34 and 0 < cap < 34
    assert rows.nefc_max == WIDTH * cap
    assert contact_slot_bytes(model.nv, WIDTH * cap, cap) <= PARTITION_BYTES
    assert contact_slot_bytes(model.nv, WIDTH * (cap + 1), cap + 1) > PARTITION_BYTES
    assert sbuf_bytes(model) <= PARTITION_BYTES
    assert layout_constraint.automatic_contact_cap(model, {3: 34}) == cap


def test_the_automatic_cap_is_the_layout_of_the_same_numeric():
    automatic = _layout(with_automatic_cap(loader.put_model(capsules(17))))[0]
    explicit = _layout(loader.put_model(capsules(17, cap=automatic.ncon_max)))[0]
    for name in ('pair_geom', 'pair_id', 'pair_family', 'pair_dim', 'contact_dim'):
        np.testing.assert_array_equal(getattr(automatic, name), getattr(explicit, name), err_msg=name)
    assert automatic.ncand == explicit.ncand
    assert dict(automatic.candidates) == dict(explicit.candidates)
    assert automatic.uncapped_candidates.keys() == explicit.uncapped_candidates.keys() == set()


def test_a_numeric_is_kept_even_when_it_does_not_fit():
    model = loader.put_model(capsules(17, cap=30))
    assert with_automatic_cap(model) is model
    contacts, rows = _layout(model)
    assert contacts.ncon_max == 30 and rows.nefc_max == 120


@pytest.mark.parametrize("disable", ["contact", "constraint"])
def test_no_cap_without_contact_rows(disable):
    mjm = capsules(17)
    mjm.opt.disableflags |= getattr(mujoco.mjtDisableBit, f"mjDSBL_{disable.upper()}")
    model = loader.put_model(mjm)
    assert with_automatic_cap(model) is model


def test_an_overflowing_environment_keeps_the_deepest_contacts_and_sets_the_flag():
    # The capped model on the reference device: the same results as the numeric of the same value.
    mjm = capsules(17)
    model = with_automatic_cap(loader.put_model(mjm))
    cap = make_contact_layout(model).ncon_max
    sims = [ns.Sim(model, nenv=2, device="cpu"), ns.Sim(capsules(17, cap=cap), nenv=2, device="cpu")]
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    assert data.ncon == 34 > cap
    deepest = np.sort(data.contact.dist)[:cap]
    for sim in sims:
        sim.forward()
        state = sim.read("ncon", "contact_dist")
        np.testing.assert_array_equal(state["ncon"], [cap, cap])
        for env in range(2):
            np.testing.assert_allclose(np.sort(state["contact_dist"][env]), deepest, rtol=0, atol=1e-6)
        assert sim.flags()["decoded"]["CONTACT_OVERFLOW"].all()
    for sim in sims:
        sim.step(3)
    first, second = (sim.read("qpos", "qvel") for sim in sims)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name], err_msg=name)
    assert all(sim.flags()["decoded"]["CONTACT_OVERFLOW"].all() for sim in sims)


def test_the_reference_device_keeps_every_candidate():
    sim = ns.Sim(capsules(17), nenv=1, device="cpu")
    assert AUTOMATIC_CAP not in sim._model.stat
    assert make_contact_layout(sim._model).ncon_max == 34


@pytest.mark.simulator
def test_a_simulator_sim_gets_the_automatic_cap():
    reference = with_automatic_cap(loader.put_model(capsules(17)))
    sim = ns.Sim(capsules(17), nenv=1, device="simulator")
    assert sim._model.stat[AUTOMATIC_CAP]
    assert make_contact_layout(sim._model).ncon_max == make_contact_layout(reference).ncon_max < 34
    explicit = ns.Sim(capsules(17, cap=30), nenv=1, device="simulator")
    assert AUTOMATIC_CAP not in explicit._model.stat and make_contact_layout(explicit._model).ncon_max == 30
