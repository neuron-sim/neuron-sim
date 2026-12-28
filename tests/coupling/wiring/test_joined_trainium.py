"""The terms of joined links on device "trainium".

A joined-link term runs before or after each step on the host: it reads the state of the joined topics through
their handles, runs its operator on the Sim's device and writes the state back through the handles. On trainium
the handles copy that state from and into the resident batch (as each topic's own after terms do), so the same
path runs there. Nineteen terms need something the trainium programs do not have; ``Options.attach`` refuses them
on trainium and the message says what (``coupling.solver._trainium_refusals``):

- the cloth load or thermal fields (``cloth_applied_force``, ``cloth_temperature``): only cloth terms that run on
  cpu and the simulator keep them, and the trainium cloth program has a fixed layout;
- the cable node temperatures (``cable_node_temperature``): added state the resident cable program does not keep;
- pbd_fem_interface: a stage inside the step that runs on the host and has no kernel;
- rigid_fem_cable_joint: the bodies at the start of the coming step, from a forward pass on a copy of the state.

``SCENES`` holds one scene per term that runs on trainium: the topics' Options, the term, the fields it writes
and the device the run is compared with (cpu; the simulator for the scenes with a cable, which has no cpu step).
``compare`` runs a scene on two devices: one call of the row, then coupled steps, each written field within the
operators' kernel bound, 16 float32 eps times (1 + |value|), of the other device. The simulator tests below run
the scenes that no other simulator test compares with cpu; tests/chip/coupling/test_joined_resident.py runs every
scene on a NeuronCore with the resident batch.
"""

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling import solver
from neuron_sim.runtime import attach
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.core.test_step_cable_behaviour import XML as CABLE_XML
from tests.cloth.wiring import case as cloth_case
from tests.coupling.wiring import (test_cable_fem_attachment, test_fem_cable_coupling, test_fem_pbd_binding,
                                   test_fem_pbd_heat, test_mpm_cable_exchange, test_mpm_fem_coupling,
                                   test_mpm_fem_heat_exchange, test_mpm_fem_surface_heat, test_mpm_pbd_attachment,
                                   test_mpm_pbd_exchange, test_mpm_pbd_heat, test_mpm_sph_heat,
                                   test_sph_cable_exchange, test_sph_cable_load, test_sph_fem_heat_exchange,
                                   test_sph_fem_permeation, test_sph_mpm_drag, test_sph_mpm_heat_exchange,
                                   test_sph_pbd_heat)
from tests.coupling.wiring.test_cloth_cable_coupling import call
from tests.coupling.wiring.test_cloth_pbd_heat import NENV as THREE
from tests.coupling.wiring.test_cloth_pbd_heat import pbd_options
from tests.coupling.wiring.test_fem_pbd_binding import NENV
from tests.coupling.wiring.test_mpm_fem_heat_exchange import fem_options
from tests.coupling.wiring.test_mpm_sph_heat import XML as MPM_XML
from tests.coupling.wiring.test_mpm_sph_heat import mpm_options
from tests.fem.core.test_fem_step_state import _case as fem_case
from tests.fem.core.test_step_fem_behaviour import XML as FEM_XML
from tests.mpm.wiring.test_advance import _values
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state

# what each refused term lacks on trainium, by a phrase of its message
CLOTH_FORCE, CLOTH_HEAT = 'cloth_applied_force', 'cloth_temperature'
CABLE_HEAT = 'cable_node_temperature'
REFUSED = {
    'cable_pbd_heat': (CABLE_HEAT,), 'cloth_cable_coupling': (CLOTH_FORCE,), 'cloth_cable_eyelet': (CLOTH_FORCE,),
    'cloth_cable_heat': (CLOTH_HEAT, CABLE_HEAT), 'cloth_pbd_heat': (CLOTH_HEAT,), 'fem_cable_heat': (CABLE_HEAT,),
    'mpm_cable_heat': (CABLE_HEAT,), 'mpm_cloth_exchange': (CLOTH_FORCE,), 'mpm_cloth_heat': (CLOTH_HEAT,),
    'pbd_fem_interface': ('a stage inside the step on the host',),
    'rigid_cloth_cable_heat': (CLOTH_HEAT, CABLE_HEAT), 'rigid_cloth_cable_joint': (CLOTH_FORCE,),
    'rigid_fem_cable_joint': ('forward pass on a copy of the state',), 'sph_cable_heat': (CABLE_HEAT,),
    'sph_cloth_cable_step': (CLOTH_FORCE,), 'sph_cloth_heat': (CLOTH_HEAT,), 'sph_cloth_pressure': (CLOTH_FORCE,),
    'sph_porous_cloth': (CLOTH_FORCE,), 'wet_cloth_cable': (CLOTH_FORCE,),
}


class Scene(NamedTuple):
    """A joined scene: ``options()`` the topics' Options, ``use`` the term, ``fields`` ({topic: names}) the state
    compared, ``xml`` the model, ``steps`` the coupled steps after the call, ``against`` the device compared with,
    ``nenv`` the environments and ``first`` the coupled steps taken before the call (a term that acts on the state
    of a step: the SPH pressure, the SPH density). With ``synced`` each coupled step starts on both devices from
    the state of ``against`` (see ``compare``)."""

    options: object
    use: ops.Use
    fields: dict
    xml: str
    steps: int = 2
    against: str = 'reference'
    nenv: int = NENV
    first: int = 0
    synced: bool = False


def sph_options(nenv=NENV):
    return ns.sph.Options(CONFIG, state(nenv=nenv))


def cable_options():
    """The first frame of the cable step entry cases (``THREE`` environments) with no added state: the resident
    cable program keeps none."""
    target, controls = cases.inputs(THREE, 0, None)
    return ns.cable.Options(target, cases.MATERIALS, controls)


def cable_fem_options():
    """The FEM unit case with ``dt`` the timestep of the cable model."""
    return test_cable_fem_attachment.fem_options()


CABLE = ('position', 'velocity', 'controls')
# The PBD unit scene departs from cpu on the simulator by itself from its second step (CHANGELOG 0.1.0), so the
# scenes with PBD take one coupled step. fem_pbd_binding moves the PBD positions, and the PBD step makes its
# velocities from the change of position over the step (dt 1/64), so the rounding of the call, within the bound,
# reaches the PBD velocities of the step 64 times larger: 2.28 bounds on the simulator. From the same state on both
# devices that step (PBD advance and the row again) is within 0.80 bounds, so that scene compares each step from
# the state of cpu (``synced``).
SCENES = {
    'fem_pbd_binding': Scene(test_fem_pbd_binding.topics, ops.Use('fem_pbd_binding', **test_fem_pbd_binding.CONSTANTS),
                             {'fem': ('position', 'velocity'), 'pbd': ('position', 'velocity')}, FEM_XML, steps=1,
                             synced=True),
    'fem_pbd_heat': Scene(lambda: (fem_options(), pbd_options(NENV)),
                          ops.Use('fem_pbd_heat', **test_fem_pbd_heat.CONSTANTS),
                          {'fem': ('temperature',), 'pbd': ('thermal_temperature',)}, FEM_XML, steps=1),
    'mpm_fem_coupling': Scene(lambda: (mpm_options(), fem_options()), test_mpm_fem_coupling.USE,
                              {'mpm': ('particle_velocity',), 'fem': ('velocity', 'position')}, MPM_XML),
    'mpm_fem_heat_exchange': Scene(lambda: (mpm_options(), fem_options()),
                                   ops.Use('mpm_fem_heat_exchange', **test_mpm_fem_heat_exchange.CONSTANTS),
                                   {'mpm': ('temperature',), 'fem': ('temperature',)}, MPM_XML),
    'mpm_fem_surface_heat': Scene(lambda: (mpm_options(), fem_options()),
                                  ops.Use('mpm_fem_surface_heat', **test_mpm_fem_surface_heat.CONSTANTS),
                                  {'mpm': ('temperature',), 'fem': ('temperature',)}, MPM_XML),
    'mpm_pbd_attachment': Scene(lambda: (mpm_options(), pbd_options(NENV)),
                                ops.Use('mpm_pbd_attachment', **test_mpm_pbd_attachment.CONSTANTS),
                                {'mpm': ('particle_position', 'particle_velocity'), 'pbd': ('position', 'velocity')},
                                MPM_XML, steps=1),
    'mpm_pbd_exchange': Scene(lambda: (mpm_options(), pbd_options(NENV)), test_mpm_pbd_exchange.USE,
                              {'mpm': ('particle_velocity',), 'pbd': ('velocity', 'position')}, MPM_XML, steps=1),
    'mpm_pbd_heat': Scene(lambda: (mpm_options(), pbd_options(NENV)),
                          ops.Use('mpm_pbd_heat', **test_mpm_pbd_heat.CONSTANTS),
                          {'mpm': ('temperature',), 'pbd': ('thermal_temperature',)}, MPM_XML, steps=1),
    'mpm_sph_heat': Scene(lambda: (mpm_options(), sph_options()), ops.Use('mpm_sph_heat', **test_mpm_sph_heat.CONSTANTS),
                          {'mpm': ('temperature',), 'sph': ('temperature',)}, MPM_XML),
    'sph_fem_heat_exchange': Scene(lambda: (sph_options(), ns.fem.Options(*fem_case(NENV))),
                                   ops.Use('sph_fem_heat_exchange', **test_sph_fem_heat_exchange.CONSTANTS),
                                   {'sph': ('temperature',), 'fem': ('temperature',)}, FEM_XML),
    'sph_fem_permeation': Scene(lambda: (sph_options(), ns.fem.Options(*fem_case(NENV))),
                                ops.Use('sph_fem_permeation', **test_sph_fem_permeation.CONSTANTS),
                                {'sph': ('mass', 'vel'), 'fem': ('velocity',), 'coupling': ('permeation_inventory',)},
                                FEM_XML, first=1),
    'sph_mpm_drag': Scene(lambda: (mpm_options(), sph_options()), test_sph_mpm_drag.USE,
                          {'mpm': ('particle_velocity',), 'sph': ('vel', 'pos')}, MPM_XML),
    'sph_mpm_heat_exchange': Scene(lambda: (mpm_options(), sph_options()),
                                   ops.Use('sph_mpm_heat_exchange', **test_sph_mpm_heat_exchange.CONSTANTS),
                                   {'mpm': ('temperature',), 'sph': ('temperature',)}, MPM_XML),
    'sph_pbd_heat': Scene(lambda: (sph_options(THREE), pbd_options(THREE)),
                          ops.Use('sph_pbd_heat', **test_sph_pbd_heat.CONSTANTS),
                          {'sph': ('temperature',), 'pbd': ('thermal_temperature',)}, cloth_case.XML, steps=1,
                          nenv=THREE),
    # the cable has no cpu step: these scenes are compared with the simulator
    'cable_fem_attachment': Scene(lambda: (cable_fem_options(), cable_options()), test_cable_fem_attachment.USE,
                                  {'fem': ('velocity', 'position'), 'cable': CABLE}, CABLE_XML, against='sim',
                                  nenv=THREE),
    'fem_cable_coupling': Scene(lambda: (cable_fem_options(), cable_options()), test_fem_cable_coupling.USE,
                                {'fem': ('velocity', 'position'), 'cable': CABLE}, CABLE_XML, against='sim',
                                nenv=THREE),
    'mpm_cable_exchange': Scene(lambda: (ns.mpm.Options(state=_values(THREE)), cable_options()),
                                test_mpm_cable_exchange.USE, {'mpm': ('particle_velocity',), 'cable': CABLE},
                                test_mpm_cable_exchange.XML, against='sim', nenv=THREE),
    'sph_cable_exchange': Scene(lambda: (sph_options(THREE), cable_options()), test_sph_cable_exchange.USE,
                                {'sph': ('vel',), 'cable': CABLE}, CABLE_XML, against='sim', nenv=THREE, first=1),
    'sph_cable_load': Scene(lambda: (sph_options(THREE), cable_options()), test_sph_cable_load.USE,
                            {'sph': ('vel',), 'cable': CABLE}, CABLE_XML, against='sim', nenv=THREE, first=1),
}
# the scenes another simulator test already compares with cpu (test_<term>_on_simulator)
COMPARED = ('mpm_fem_coupling', 'mpm_fem_heat_exchange', 'mpm_pbd_exchange', 'sph_fem_heat_exchange', 'sph_mpm_drag',
            'sph_mpm_heat_exchange')


def build(scene, device):
    """The Sim of ``scene`` on ``device``, its topics and the joined link of the term attached."""
    from neuron_sim.sim import Sim

    sim = Sim(scene.xml, scene.nenv, device)
    link = ns.coupling.Link(*solver._TERMS[scene.use.name][0])
    sim.attach(*scene.options(), ns.coupling.Options(link, terms=(scene.use,)))
    return sim


def read(sim, fields):
    """The fields of ``scene.fields`` ({topic: names}) by (topic, name), copies. The cable gives its last commit
    (its target before the first step) and ``controls``, the bound frame its loads go to, read from the batch."""
    values = {}
    for topic, names in fields.items():
        if topic == 'cable':
            snapshot = sim.solver('cable').committed(*(name for name in names if name != 'controls'))
            values.update({(topic, name): value for name, value in snapshot.items()})
            if 'controls' in names:
                stored = attach.field(sim, 'cable', 'controls')
                values[(topic, 'controls')] = np.array(sim.read(stored)[stored], copy=True)
        else:
            values.update({(topic, name): np.array(value, copy=True)
                           for name, value in sim.solver(topic).read(*names).items()})
    return values


def sync(sim, source):
    """Write the declared topic state and ``qpos``, ``qvel`` and ``time`` of ``source`` into ``sim``."""
    from neuron_sim.runtime import step_extension

    attach.write_state(sim, **step_extension.read_state(source))
    sim.write(**source.read('qpos', 'qvel', 'time'))


def compare(scene, device):
    """Run ``scene`` on ``device`` and on ``scene.against``: one call of the row, then ``scene.steps`` coupled steps
    (the row runs inside each). After the call and after every step each field on ``device`` is the value on
    ``scene.against`` within 16 float32 eps times (1 + |value|), the operators' kernel bound; the call changes at
    least one field, so the row did act, and a device that is not cpu builds the operator's kernel (the device entry
    ran, not the reference). With ``scene.synced`` every coupled step starts on ``device`` from the state of
    ``scene.against`` (every declared topic field and ``qpos``, ``qvel``, ``time``, written into the batch, the
    resident one on trainium), so each step is compared from the same inputs."""
    from unittest import mock

    kernel = ops.locate(scene.use.name, 'kernel')
    sims = [build(scene, device), build(scene, scene.against)]
    for sim in sims:
        sim.step(scene.first)
    before = read(sims[1], scene.fields)
    for stage in range(scene.steps + 1):
        for sim in sims:
            if stage and scene.synced and sim is sims[0]:
                sync(sim, sims[1])
            with mock.patch.object(kernel, 'build', wraps=kernel.build) as built:
                if stage:
                    sim.step()
                else:
                    call(sim, scene.use)
            assert built.called == (sim._device != 'reference'), (stage, sim._device)
        actual, expected = (read(sim, scene.fields) for sim in sims)
        if stage == 0:
            assert any(not np.array_equal(expected[key], before[key]) for key in before), 'the row changed nothing'
        for key, value in expected.items():
            assert actual[key].shape == value.shape, (stage, key)
            if value.dtype.kind not in 'fc':
                np.testing.assert_array_equal(actual[key], value, err_msg=str((stage, key)))
                continue
            value = value.astype(np.float64)
            error = np.abs(actual[key] - value) / (16 * np.finfo(np.float32).eps * (1 + np.abs(value)))
            assert np.isfinite(actual[key]).all(), (stage, key)
            assert error.max() <= 1, (stage, key, float(error.max()))


def _links(name):
    links = solver._TERMS[name][0]
    return links if isinstance(links[0], tuple) else (links,)


def test_every_joined_term_is_refused_or_has_a_scene():
    joined = {name for name in solver._TERMS if solver._joined_only(name)}
    assert set(REFUSED) | set(SCENES) == joined and not set(REFUSED) & set(SCENES)
    assert set(solver._trainium_refusals(sorted(joined))) == set(REFUSED)


@pytest.mark.parametrize('name', sorted(REFUSED))
def test_refused_on_trainium_with_what_it_lacks(name):
    options = ns.coupling.Options(*(ns.coupling.Link(*link) for link in _links(name)), terms=[name])
    with pytest.raises(NotImplementedError) as raised:
        options.attach(SimpleNamespace(_device='trn'))
    message = str(raised.value)
    assert message.startswith(f'coupling Options.terms: {name} ')
    assert all(phrase in message for phrase in REFUSED[name]), message
    assert message.endswith('Such terms run on devices "cpu" and "simulator"')


def test_one_message_names_every_refused_term():
    names = ['fem_pbd_heat', 'pbd_fem_interface', 'fem_cable_heat']
    options = ns.coupling.Options(ns.coupling.Link('fem', 'pbd'), ns.coupling.Link('fem', 'cable'), terms=names)
    with pytest.raises(NotImplementedError, match='pbd_fem_interface runs a stage.*; fem_cable_heat needs') as raised:
        options.attach(SimpleNamespace(_device='trn'))
    assert 'fem_pbd_heat' not in str(raised.value)


@pytest.mark.parametrize('name', sorted(set(SCENES) - set(COMPARED)
                                        - {name for name, scene in SCENES.items() if scene.against == 'sim'}))
@pytest.mark.simulator
def test_runs_on_the_simulator_as_on_cpu(name):
    compare(SCENES[name], 'sim')


@pytest.mark.parametrize('name', sorted(name for name, scene in SCENES.items() if scene.against == 'sim'))
@pytest.mark.simulator
def test_cable_scene_runs_on_the_simulator(name):
    """The cable scenes of the chip test, as trainium takes them (no added cable state): the row writes the other
    topic and loads the cable's bound frame, and the coupled steps stay finite. On the chip they are compared with
    these simulator runs."""
    scene = SCENES[name]
    sim = build(scene, 'sim')
    sim.step(scene.first)
    before = read(sim, scene.fields)
    call(sim, scene.use)
    after = read(sim, scene.fields)
    other = next(topic for topic in scene.fields if topic != 'cable')
    assert any(not np.array_equal(after[key], before[key]) for key in before if key[0] == other)
    assert not np.array_equal(after[('cable', 'controls')], before[('cable', 'controls')])
    for _ in range(scene.steps):
        sim.step()
    for key, value in read(sim, scene.fields).items():
        if value.dtype.kind == 'f':
            assert np.isfinite(value).all(), key
