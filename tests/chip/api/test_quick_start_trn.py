"""The quick start (docs/quickstart.md) on a NeuronCore, with the defaults the page types.

The hand on the plane has 498 candidate contacts, whose 2040 constraint rows do not fit a partition; a trainium
Sim caps the slots automatically at the most that fit (113) and keeps the contact-overflow contract. Each
checked step matches mj_step from the same state within the reference "step" tolerances, and the page's 100
steps of 16 environments stay finite with no flag set. The same step check runs on the simulator in
tests/api/test_scene_robot.py. The camera is drawn at (256, 192): the page's (320, 240) is above the batch
camera kernel's 256 pixels a side.
"""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.api.test_scene_robot import quick_start_hand, step_against_mujoco

pytestmark = pytest.mark.chip


def test_the_quick_start_hand_matches_mujoco_on_trainium():
    arm, sim = quick_start_hand(device="trainium")
    assert sim.mjmodel.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert make_contact_layout(sim._model).ncon_max == 113
    assert make_constraint_layout(sim._model).nefc_max == 500
    largest = step_against_mujoco(sim, arm, np.array([[0.3], [0.1]]), 5)
    assert np.isfinite(sim.read("qpos")["qpos"]).all() and largest < 50.0
    assert not sim.flags()["flags"].any()


def test_the_quick_start_steps_run_on_trainium():
    # The page's physics as typed: 16 environments, 100 steps. Its (320, 240) camera is left out: the batch
    # camera kernel draws at most 256 pixels a side (docs/known-limits.md).
    scene = ns.Scene()
    scene.add_plane()
    arm = scene.add_robot(ns.asset("arm"), name="arm", kp=50.0, kv=5.0)
    sim = scene.build(nenv=16, device="trainium")
    for _ in range(100):
        arm.control_dofs_position(0.3)
        sim.step()
    qpos = arm.get_qpos()
    assert qpos.shape == (16, arm.n_qpos) and np.isfinite(qpos).all()
    assert not sim.flags()["flags"].any()


def test_the_quick_start_camera_at_256_renders_on_trainium():
    scene = ns.Scene()
    scene.add_plane()
    scene.add_robot(ns.asset("arm"), name="arm", kp=50.0, kv=5.0)
    camera = scene.add_camera("front", pos=(2.0, 0.0, 1.0), lookat=(0.0, 0.0, 0.3), resolution=(256, 192))
    scene.build(nenv=16, device="trainium")
    rgb = camera.render()["rgb"]
    assert rgb.shape == (16, 192, 256, 3) and rgb.dtype == np.uint8
