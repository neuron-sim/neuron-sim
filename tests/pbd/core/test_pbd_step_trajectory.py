"""Fifty public PBD steps on a device against the float32 reference, with the bound the reference itself propagates.

Each scene is a body a user builds with ``scene.add_deformable('pbd', ...)``, with the default material values
but four projection rounds (the simulator runs every round): a ``PbdCloth`` sheet (mode ``'mixed'``: one
synchronous group of stretch and bend rows, then one of area rows) and a ``PbdElastic`` bar in mode
``'distance'`` (one synchronous group of edge rows). Both modes project their synchronous groups in Jacobi
fashion; each node moves by the mean of the corrections of its solved rows.

The propagated float32 bound. Next to the reference run, two more reference runs get a one-ulp random change of every
free node position after every step. Their largest distance from the reference is what float32 rounding, one ulp
per step, carries to that step; the device run may be that far off plus the single-value bound
``16 eps (1 + |x|)``. The perturbation itself must stay inside the single-value bound: a step that amplifies a
one-ulp change is not a float32 reference to compare against. Before the per-node mean the plain sum of a group
over-shot at every node with more than one row, which on these meshes is a divergent iteration: a one-ulp change
doubled every step on the sheet (past the single-value bound by step 9, and a run of 400 steps went NaN; with
ten rounds on a finer sheet the reference went NaN within ten steps), and a distance-mode bar flew apart in its
first step.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.pbd.core import step_pbd
from neuron_sim.runtime import launcher, step_extension

STEPS = 50
EPS = 16 * float(np.finfo(np.float32).eps)


def _build(kind, device):
    scene = ns.Scene(dt=2e-3, integrator='euler')
    if kind == 'cloth':
        body = scene.add_deformable('pbd', nd.Sheet((0.3, 0.3)), name='sheet', material=nd.PbdCloth(iterations=4),
                                    pos=(0.0, 0.0, 0.5), resolution=0.1, pin=[0])
    else:
        body = scene.add_deformable('pbd', nd.Box((0.06, 0.02, 0.02)), name='bar',
                                    material=nd.PbdElastic(mode='distance', iterations=4), pos=(0.0, 0.0, 0.5), resolution=0.02,
                                    pin=lambda points: points[:, 0] < points[:, 0].min() + 1e-6)
    scene.build(nenv=2, device=device)
    return scene, body


def _nudge(body, rng):
    """Move every free node coordinate one ulp up or down, at random."""
    position = body.get_positions()
    moved = np.where(rng.random(position.shape) < .5, np.nextafter(position, np.inf),
                     np.nextafter(position, -np.inf)).astype(position.dtype)
    free = ~body.pinned
    position[:, free] = moved[:, free]
    body.set_positions(position)


def _pbd_segments(model):
    """The segments that carry the PBD advance of ``model``, in step order.

    A simulator Sim declares the advance itself as segment ``step_pbd``; a Trainium Sim declares the leaves of the
    resident PBD program instead (``step_pbd._Resident``, segments ``step_<leaf>_<signature>``), each one launch.
    """
    segments = [item.binding.segment for item in step_extension.declarations(model)
                if isinstance(item, step_pbd._Resident) or item.binding.segment == step_pbd.BINDING.segment]
    assert segments
    return segments


def device_step(execution):
    """One step of a device scene whose PBD segments must each have run once as ``execution`` (``'simulator'``,
    ``'chip'``)."""
    def step(scene):
        scene.step(1)
        segments = _pbd_segments(scene.sim._model)
        records = [record for record in launcher.last_run()['steps'] if record['segment'] in segments]
        assert [record['segment'] for record in records] == segments
        assert [record['execution'] for record in records] == [execution] * len(segments)

    return step


def trajectory(kind, device, step=None):
    """Step ``device`` and the reference ``STEPS`` times; return the worst error and perturbation ratios.

    ``step(scene)`` advances the device scene one step (default ``scene.step(1)``).
    """
    step = step or (lambda scene: scene.step(1))
    reference, body = _build(kind, 'cpu')
    nudged = [_build(kind, 'cpu') for _ in range(2)]
    tested, actual = _build(kind, device)
    rng = np.random.default_rng(7)
    worst = dict(error=0., spread=0.)
    for number in range(1, STEPS + 1):
        reference.step(1)
        step(tested)
        for scene, copy in nudged:
            scene.step(1)
            _nudge(copy, rng)
        target = body.get_positions().astype(float)
        value = actual.get_positions()
        assert value.dtype == np.float32 and np.isfinite(target).all() and np.isfinite(value).all(), number
        single = EPS * (1 + abs(target))
        spread = np.max([abs(copy.get_positions().astype(float) - target) for _, copy in nudged], axis=0)
        ratio = float((spread / single).max())
        assert ratio <= 1, (kind, number, 'a one-ulp change grew past the single-value bound', ratio)
        worst['spread'] = max(worst['spread'], ratio)
        error = float((abs(value - target) / (single + spread)).max())
        assert error <= 1, (kind, device, number, error)
        worst['error'] = max(worst['error'], error)
    return worst


@pytest.mark.parametrize('kind', ['cloth', 'distance'])
def test_reference_keeps_a_one_ulp_change(kind):
    """The reference against itself: only the perturbation check, no device."""
    trajectory(kind, 'cpu')


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['cloth', 'distance'])
def test_simulator_trajectory(kind):
    from tests.support import kernel_contract_checks as _testing

    checked = device_step('simulator')

    def step(scene):
        with _testing.simulator_only():
            checked(scene)

    trajectory(kind, 'simulator', step)
