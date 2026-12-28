"""The terms of joined links on device "trainium".

A joined-link term runs before or after each step on the host: it reads the state of the joined topics through
their handles, runs its operator on the Sim's device and writes the state back through the handles. On trainium
the handles copy that state from and into the resident batch (as each topic's own after terms do), so the same
path runs there. The state a term needs is carried there too: the cloth's ``cloth_applied_force`` (which the
resident cloth program adds to the step and zeroes, ``cloth_resident.build(applied=True)``) and its optional
fields such as ``cloth_temperature``, and the cable's ``cable_node_temperature``, each allocated only when a cloth
or cable term that keeps it is attached; the stage of pbd_fem_interface inside the step has a kernel
(``pbd_fem_interface.start_kernel``). rigid_fem_cable_joint and rigid_cloth_cable_joint take the bodies as the
coming step starts: on trainium from the kinematics passes of the step run on the resident batch into scratch
storage (``launcher.kinematics``), since the poses the batch holds after a step are those the step started from.

``SCENES`` holds one scene per term that runs on trainium: the topics' Options, the term, the fields it writes
and the device the run is compared with (cpu; the simulator for the scenes with a cable, which has no cpu step).
``compare`` runs a scene on two devices: one call of the row, then coupled steps, each written field within the
operators' kernel bound, 16 float32 eps times (1 + |value|), of the other device. The simulator tests below run
the scenes that no other simulator test compares with cpu; tests/chip/coupling/test_joined_resident.py runs every
scene on a NeuronCore with the resident batch. ``test_trainium_layout`` attaches every scene on a trainium Sim
backed by the in-memory runtime of tests/runtime (no launch): the terms are not refused and the resident batch
holds the fields the terms read. The two terms that act on the bodies also run on
``tests.support.simulated_trainium`` (the trainium code with its launches in the NKI simulator): ``compare`` against
the simulator, and ``follow``, the row over many coupled steps with moving bodies. Every compared run binds the
next cable frame after each step (``advance``), as ``Scene.step`` does.
"""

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
from tests.coupling.wiring import (test_cable_fem_attachment, test_cable_pbd_heat, test_cloth_cable_coupling,
                                   test_cloth_cable_eyelet, test_cloth_cable_heat, test_cloth_pbd_heat,
                                   test_fem_cable_coupling, test_fem_cable_heat, test_fem_pbd_binding,
                                   test_fem_pbd_heat, test_mpm_cable_exchange, test_mpm_cable_heat,
                                   test_mpm_cloth_exchange, test_mpm_cloth_heat, test_mpm_fem_coupling,
                                   test_mpm_fem_heat_exchange, test_mpm_fem_surface_heat, test_mpm_pbd_attachment,
                                   test_mpm_pbd_exchange, test_mpm_pbd_heat, test_mpm_sph_heat, test_pbd_fem_interface,
                                   test_rigid_cloth_cable_heat, test_rigid_cloth_cable_joint,
                                   test_rigid_fem_cable_joint, test_sph_cable_exchange, test_sph_cable_heat,
                                   test_sph_cable_load, test_sph_cloth_cable_step, test_sph_cloth_heat,
                                   test_sph_cloth_pressure, test_sph_fem_heat_exchange, test_sph_fem_permeation,
                                   test_sph_mpm_drag, test_sph_mpm_heat_exchange, test_sph_pbd_heat,
                                   test_sph_porous_cloth, test_wet_cloth_cable)
from tests.coupling.wiring.test_cloth_cable_coupling import call
from tests.coupling.wiring.test_cloth_pbd_heat import NENV as THREE
from tests.coupling.wiring.test_cloth_pbd_heat import ZERO_LOAD, cloth_options, pbd_options
from tests.coupling.wiring.test_fem_pbd_binding import NENV
from tests.coupling.wiring.test_mpm_fem_heat_exchange import fem_options
from tests.coupling.wiring.test_mpm_sph_heat import XML as MPM_XML
from tests.coupling.wiring.test_mpm_sph_heat import mpm_options
from tests.fem.core.test_fem_step_state import _case as fem_case
from tests.fem.core.test_step_fem_behaviour import XML as FEM_XML
from tests.mpm.wiring.test_advance import _values
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state

class Scene(NamedTuple):
    """A joined scene: ``options()`` the topics' Options, ``use`` the term, ``fields`` ({topic: names}) the state
    compared, ``xml`` the model, ``steps`` the coupled steps after the call, ``against`` the device compared with,
    ``nenv`` the environments and ``first`` the coupled steps taken before the call (a term that acts on the state
    of a step: the SPH pressure, the SPH density). With ``synced`` each coupled step starts on both devices from
    the state of ``against`` (see ``compare``). ``recovered`` names the topics whose velocity the row recovers from
    its positions, ``(position - start) / dt`` from the step's synced start (see ``compare``)."""

    options: object
    use: ops.Use
    fields: dict
    xml: str
    steps: int = 2
    against: str = 'reference'
    nenv: int = NENV
    first: int = 0
    synced: bool = False
    recovered: tuple = ()


def sph_options(nenv=NENV):
    return ns.sph.Options(CONFIG, state(nenv=nenv))


def cable_options():
    """The first frame of the cable step entry cases (``THREE`` environments) with no added state: the resident
    cable program keeps none."""
    target, controls = cases.inputs(THREE, 0, None)
    return ns.cable.Options(target, cases.MATERIALS, controls)


def cable_fem_options(dt=None):
    """The FEM unit case with ``dt`` the timestep of the cable model (``cases.DT``), or ``dt``."""
    options = test_cable_fem_attachment.fem_options()
    if dt is not None:
        options.state.dt.fill(dt)
    return options


def heated_cable():
    """The cable of ``cable_options`` keeping node temperatures (cable_heat and ``cable_node_temperature``), the
    one added field the resident cable batch carries."""
    return test_cable_pbd_heat.cable_options()


def cable_cloth(*terms, dt=cases.DT):
    """The cloth panel keeping ``cloth_temperature`` (and ``terms``) with ``dt`` the timestep of the cable model."""
    return cloth_options(*terms, dt=dt)


# the cable's committed nodes and payout, and the bound frame's controls (see ``read``)
CABLE = ('position', 'velocity', 'length', 'controls')
# the timestep of the scenes of the two terms that act on the bodies, and their model
STEADY = 1 / 32
STEADY_XML = CABLE_XML.replace(f'timestep="{cases.DT}"', f'timestep="{STEADY}"')
assert STEADY_XML != CABLE_XML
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
    'cloth_pbd_heat': Scene(lambda: (cloth_options(), pbd_options(THREE)),
                            ops.Use('cloth_pbd_heat', **test_cloth_pbd_heat.CONSTANTS),
                            {'cloth': ('cloth_temperature',), 'pbd': ('thermal_temperature',)}, cloth_case.XML,
                            steps=1, nenv=THREE),
    'mpm_cloth_exchange': Scene(lambda: (ns.mpm.Options(state=_values(THREE)),
                                         cloth_options(ZERO_LOAD, dt=test_mpm_cloth_exchange.DT)),
                                test_mpm_cloth_exchange.USE,
                                {'mpm': ('particle_velocity',), 'cloth': ('cloth_applied_force', 'position', 'velocity')},
                                test_mpm_cloth_exchange.XML, nenv=THREE),
    'mpm_cloth_heat': Scene(lambda: (mpm_options(), cloth_options(nenv=NENV, dt=test_fem_pbd_binding.DT)),
                            ops.Use('mpm_cloth_heat', **test_mpm_cloth_heat.CONSTANTS),
                            {'mpm': ('temperature',), 'cloth': ('cloth_temperature',)}, MPM_XML),
    'pbd_fem_interface': Scene(test_fem_pbd_binding.topics,
                               ops.Use('pbd_fem_interface', **test_pbd_fem_interface.CONSTANTS),
                               {'fem': ('position', 'velocity'), 'pbd': ('position', 'velocity'),
                                'coupling': ('fem_start_position', 'interface_multiplier')}, FEM_XML, steps=1,
                               first=1, synced=True, recovered=('fem', 'pbd')),
    'sph_cloth_heat': Scene(lambda: (sph_options(THREE), cloth_options()),
                            ops.Use('sph_cloth_heat', **test_sph_cloth_heat.CONSTANTS),
                            {'sph': ('temperature',), 'cloth': ('cloth_temperature',)}, cloth_case.XML, nenv=THREE),
    'sph_cloth_pressure': Scene(lambda: (sph_options(THREE), cloth_options(ZERO_LOAD)), test_sph_cloth_pressure.USE,
                                {'sph': ('vel',), 'cloth': ('cloth_applied_force', 'position', 'velocity')},
                                cloth_case.XML, nenv=THREE, first=1),
    'sph_porous_cloth': Scene(lambda: (sph_options(THREE), cloth_options(ZERO_LOAD)),
                              ops.Use('sph_porous_cloth', **test_sph_porous_cloth.CONSTANTS),
                              {'sph': ('vel',), 'cloth': ('cloth_applied_force', 'position', 'velocity')},
                              cloth_case.XML, nenv=THREE, first=1),
    # the cable has no cpu step: these scenes are compared with the simulator
    'cable_pbd_heat': Scene(lambda: (pbd_options(THREE), heated_cable()),
                            ops.Use('cable_pbd_heat', **test_cable_pbd_heat.CONSTANTS),
                            {'pbd': ('thermal_temperature',), 'cable': ('cable_node_temperature',)}, CABLE_XML,
                            steps=1, against='sim', nenv=THREE),
    'cloth_cable_coupling': Scene(lambda: (cable_cloth(ZERO_LOAD), cable_options()), test_cloth_cable_coupling.USE,
                                  {'cloth': ('cloth_applied_force', 'position', 'velocity'), 'cable': CABLE},
                                  CABLE_XML, against='sim', nenv=THREE),
    'cloth_cable_eyelet': Scene(lambda: (cable_cloth(ZERO_LOAD), cable_options()), test_cloth_cable_eyelet.USE,
                                {'cloth': ('cloth_applied_force', 'position', 'velocity'), 'cable': CABLE,
                                 'coupling': ('eyelet_coordinate',)}, CABLE_XML, against='sim', nenv=THREE),
    'cloth_cable_heat': Scene(lambda: (cable_cloth(), heated_cable()),
                              ops.Use('cloth_cable_heat', **test_cloth_cable_heat.CONSTANTS),
                              {'cloth': ('cloth_temperature',), 'cable': ('cable_node_temperature',)}, CABLE_XML,
                              against='sim', nenv=THREE),
    'fem_cable_heat': Scene(lambda: (cable_fem_options(), heated_cable()),
                            ops.Use('fem_cable_heat', **test_fem_cable_heat.CONSTANTS),
                            {'fem': ('temperature',), 'cable': ('cable_node_temperature',)}, CABLE_XML, against='sim',
                            nenv=THREE),
    'mpm_cable_heat': Scene(lambda: (ns.mpm.Options(state=_values(THREE), terms=(test_mpm_cable_heat.KEEP,),
                                                    added={'temperature': test_mpm_cable_heat.TEMPERATURE.copy()}),
                                     heated_cable()),
                            ops.Use('mpm_cable_heat', **test_mpm_cable_heat.CONSTANTS),
                            {'mpm': ('temperature',), 'cable': ('cable_node_temperature',)},
                            test_mpm_cable_exchange.XML, against='sim', nenv=THREE),
    'rigid_cloth_cable_heat': Scene(lambda: (cable_cloth(), heated_cable()),
                                    ops.Use('rigid_cloth_cable_heat', **test_rigid_cloth_cable_heat.CONSTANTS),
                                    {'cloth': ('cloth_temperature',), 'cable': ('cable_node_temperature',),
                                     'coupling': ('junction_body_temperature', 'junction_temperature')}, CABLE_XML,
                                    against='sim', nenv=THREE),
    'sph_cable_heat': Scene(lambda: (sph_options(THREE), heated_cable()),
                            ops.Use('sph_cable_heat', **test_sph_cable_heat.CONSTANTS),
                            {'sph': ('temperature',), 'cable': ('cable_node_temperature',)}, CABLE_XML,
                            against='sim', nenv=THREE, first=1),
    'sph_cloth_cable_step': Scene(lambda: (sph_options(THREE), cable_cloth(ZERO_LOAD), cable_options()),
                                  test_sph_cloth_cable_step.USE,
                                  {'sph': ('vel',), 'cloth': ('cloth_applied_force', 'position', 'velocity'),
                                   'cable': CABLE}, CABLE_XML, against='sim', nenv=THREE, first=1),
    'wet_cloth_cable': Scene(lambda: (cable_cloth(ZERO_LOAD), cable_options()), test_wet_cloth_cable.USE,
                             {'cloth': ('cloth_applied_force', 'position', 'velocity'), 'cable': CABLE}, CABLE_XML,
                             against='sim', nenv=THREE),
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
    # the terms that act on the bodies, over twenty coupled steps with the next cable frame bound after each; at the
    # timestep of the cable model (0.75) these scenes blow up after four to eight steps, on every device
    'rigid_cloth_cable_joint': Scene(lambda: (cable_cloth(ZERO_LOAD, dt=STEADY), cable_options()),
                                     test_rigid_cloth_cable_joint.USE,
                                     {'cloth': ('cloth_applied_force', 'position', 'velocity'), 'cable': CABLE,
                                      'coupling': ('cloth_cable_joint_load',)}, STEADY_XML, steps=20, against='sim',
                                     nenv=THREE),
    'rigid_fem_cable_joint': Scene(lambda: (cable_fem_options(STEADY), cable_options()), test_rigid_fem_cable_joint.USE,
                                   {'fem': ('velocity', 'position'), 'cable': CABLE,
                                    'coupling': ('fem_cable_joint_load',)}, STEADY_XML, steps=20, against='sim',
                                   nenv=THREE),
}
# the terms that take the bodies as the coming step starts
BODY_TERMS = ('rigid_cloth_cable_joint', 'rigid_fem_cable_joint')
# the coupled steps ``follow`` takes with a moving body. The cloth steps with its resident program on trainium and
# with the wired host step on the simulator (the cloth keeps a term): the two agree within 0.013 bounds after five
# steps of the cloth alone. Through the joint load that difference reaches the cable, and 1.12 bounds after 17 steps
# (0.21 at most up to step 15); the same Sim on the simulator with qvel one float32 ulp apart stays within 0.27.
FOLLOW = {'rigid_cloth_cable_joint': 15, 'rigid_fem_cable_joint': 20}
# the scenes another simulator test already compares with cpu (test_<term>_on_simulator)
COMPARED = ('mpm_fem_coupling', 'mpm_fem_heat_exchange', 'mpm_pbd_exchange', 'sph_fem_heat_exchange', 'sph_mpm_drag',
            'sph_mpm_heat_exchange')


def build(scene, device):
    """The Sim of ``scene`` on ``device``, its topics and the joined link of the term attached."""
    from neuron_sim.sim import Sim

    sim = Sim(scene.xml, scene.nenv, device)
    links = (ns.coupling.Link(*link) for link in _links(scene.use.name))
    sim.attach(*scene.options(), ns.coupling.Options(*links, terms=(scene.use,)))
    return sim


def read(sim, fields):
    """The fields of ``scene.fields`` ({topic: names}) by (topic, name), copies. The cable gives its last commit
    (its target before the first step) and ``controls``, the bound frame its loads go to, read from the batch,
    without column 10, the payout length the frame was bound with: a bind on trainium keeps the target's there and
    the resident program steps from the payout of its last commit, while the simulator binds that commit's payout
    into it. The payout a step uses is the committed ``length`` on both devices."""
    values = {}
    for topic, names in fields.items():
        if topic == 'cable':
            handle = sim.solver('cable')
            added = [name for name in names if name in handle._added]
            committed = [name for name in names if name != 'controls' and name not in added]
            if committed:
                values.update({(topic, name): value for name, value in handle.committed(*committed).items()})
            if added:
                values.update({(topic, name): value for name, value in handle.read(*added).items()})
            if 'controls' in names:
                stored = attach.field(sim, 'cable', 'controls')
                values[(topic, 'controls')] = np.delete(sim.read(stored)[stored], 10, axis=-1)
        else:
            values.update({(topic, name): np.array(value, copy=True)
                           for name, value in sim.solver(topic).read(*names).items()})
    return values


def sync(sim, source):
    """Write the declared topic state and ``qpos``, ``qvel`` and ``time`` of ``source`` into ``sim``."""
    from neuron_sim.runtime import step_extension

    attach.write_state(sim, **step_extension.read_state(source))
    sim.write(**source.read('qpos', 'qvel', 'time'))


def advance(sim, count=1):
    """``count`` steps of ``sim``, each followed, when the cable topic is attached, by the bind of the next cable
    frame (``sim.solver('cable').write()``, what ``Scene.step`` does). ``sim.step`` alone gives the same cable on
    both devices (it binds the next frame from the last commit when no write did); the bind here keeps the frame of
    every step explicit, so the two devices are compared on bound frames."""
    for _ in range(count):
        sim.step()
        if 'cable' in sim._solvers:
            sim.solver('cable').write()


def compare(scene, device):
    """Run ``scene`` on ``device`` and on ``scene.against``: one call of the row, then ``scene.steps`` coupled steps
    (the row runs inside each). After the call and after every step each field on ``device`` is the value on
    ``scene.against`` within 16 float32 eps times (1 + |value|), the operators' kernel bound; the call changes at
    least one field, so the row did act, and a device that is not cpu builds the operator's kernel (the device entry
    ran, not the reference). With ``scene.synced`` every coupled step starts on ``device`` from the state of
    ``scene.against`` (every declared topic field and ``qpos``, ``qvel``, ``time``, written into the batch, the
    resident one on trainium), so each step is compared from the same inputs. The velocity of a topic in
    ``scene.recovered`` is ``(position - start) / dt`` with the same (synced) start on both devices, so it differs
    by the two devices' position difference over dt, beside its own rounding: its bound is the single-value bound
    plus ``|position difference| / dt`` (at dt = 1/64 one ulp of a position near 1 is 128 ulps of a velocity near
    1; the position itself is held to the single-value bound)."""
    from unittest import mock

    kernel = ops.locate(scene.use.name, 'kernel')
    sims = [build(scene, device), build(scene, scene.against)]
    for sim in sims:
        advance(sim, scene.first)
    before = read(sims[1], scene.fields)
    for stage in range(scene.steps + 1):
        for sim in sims:
            if stage and scene.synced and sim is sims[0]:
                sync(sim, sims[1])
            with mock.patch.object(kernel, 'build', wraps=kernel.build) as built:
                if stage:
                    advance(sim)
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
            bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(value))
            if key[1] == 'velocity' and key[0] in scene.recovered:
                moved = np.abs(actual[key[0], 'position'] - expected[key[0], 'position'].astype(np.float64))
                bound = bound + moved / sims[1].timestep
            error = np.abs(actual[key] - value) / bound
            assert np.isfinite(actual[key]).all(), (stage, key)
            assert error.max() <= 1, (stage, key, float(error.max()))


def follow(name, device, steps=20):
    """The body term ``name`` over ``steps`` coupled steps on ``device`` next to the simulator: the slide body
    starts moving (``qvel`` 0.5) and the term's load moves it on; the next cable frame is bound after every step
    (``advance``). After each call of the row every field the row writes (the scene's fields and ``xfrc_applied``)
    is the simulator's within 16 float32 eps of 1 + |value|, and the bodies the term took are those of a forward of
    the state: the body has moved, so the poses the batch holds (those of the start of the last step) would give
    another load. Each Sim runs on its own: no state is carried from one to the other."""
    scene = SCENES[name]
    sims = [build(scene, device), build(scene, 'sim')]
    for sim in sims:
        sim.write(qvel=np.full((scene.nenv, 1), .5, np.float32))
    for stage in range(steps):
        for sim in sims:
            call(sim, scene.use)
        actual, expected = (read(sim, scene.fields) | {('rigid', 'xfrc_applied'): sim.read('xfrc_applied')[
            'xfrc_applied']} for sim in sims)
        assert np.any(expected[('rigid', 'xfrc_applied')]), stage
        for key, value in expected.items():
            value = value.astype(np.float64)
            bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(value))
            if key[1] == 'velocity' and key[0] in scene.recovered:
                moved = np.abs(actual[key[0], 'position'] - expected[key[0], 'position'].astype(np.float64))
                bound = bound + moved / sims[1].timestep
            error = np.abs(actual[key] - value) / bound
            assert error.max() <= 1, (stage, key, float(error.max()))
        for sim in sims:
            advance(sim)
    assert not np.allclose(sims[1].read('qpos')['qpos'], 0)


def _links(name):
    links = solver._TERMS[name][0]
    return links if isinstance(links[0], tuple) else (links,)


def test_every_joined_term_has_a_scene():
    """Every term of a joined link runs on trainium: each has a scene, and none is refused there."""
    assert set(SCENES) == {name for name in solver._TERMS if solver._joined_only(name)}
    assert not hasattr(solver, '_trainium_refusals')


@pytest.mark.parametrize('name', sorted(set(SCENES) - set(COMPARED)
                                        - {name for name, scene in SCENES.items() if scene.against == 'sim'}))
@pytest.mark.simulator
def test_runs_on_the_simulator_as_on_cpu(name):
    compare(SCENES[name], 'sim')


@pytest.mark.parametrize('name', sorted(name for name, scene in SCENES.items() if scene.against == 'sim'))
@pytest.mark.simulator
def test_cable_scene_runs_on_the_simulator(name):
    """The cable scenes of the chip test, as trainium takes them (no added cable state but the node temperatures):
    the row writes another topic and the cable (its bound frame takes the loads, or its node temperatures change),
    and the coupled steps stay finite. On the chip they are compared with these simulator runs."""
    scene = SCENES[name]
    sim = build(scene, 'sim')
    advance(sim, scene.first)
    before = read(sim, scene.fields)
    call(sim, scene.use)
    after = read(sim, scene.fields)
    changed = {key[0] for key in before if not np.array_equal(after[key], before[key])}
    assert 'cable' in changed and changed - {'cable', 'coupling'}, changed
    advance(sim, scene.steps)
    for key, value in read(sim, scene.fields).items():
        if value.dtype.kind == 'f':
            assert np.isfinite(value).all(), key


@pytest.fixture
def trainium(monkeypatch, tmp_path):
    """Route device.py to the in-memory runtime of tests/runtime: a trainium Sim is placed and read there, and
    nothing is launched."""
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import launcher
    from tests.runtime.test_device_envs_per_partition import Runtime

    node = tmp_path / 'neuron0'
    node.touch()
    runtime = Runtime()
    monkeypatch.setattr(_device, '_DEVICE', node)
    monkeypatch.setattr(_device, '_runtime', lambda: (runtime, runtime))
    monkeypatch.setattr(_device, 'topology', lambda: dict(lnc=1, visible=2, cores_per_chip=8))
    monkeypatch.setattr(launcher, '_recorder', None)
    return runtime


def _item(sim, segment):
    from neuron_sim.runtime import plan

    return next(item for item in plan.declarations(sim._model)
                if isinstance(item, plan.StepExtension) and item.binding.segment == segment)


@pytest.mark.parametrize('name', sorted(SCENES))
@pytest.mark.simulator
def test_trainium_layout(name, trainium):
    """Every scene attaches on a trainium Sim: no refusal, and every field the scene compares is read from the
    resident batch through the topic handles. A cloth that keeps ``cloth_applied_force`` steps with the resident cloth program that takes it (the
    launcher builds that program for the declared step and it commits the field); the cable reads its node
    temperatures from the resident batch; the start stage of pbd_fem_interface has its kernel."""
    from neuron_sim.runtime import launcher

    scene = SCENES[name]
    if 'mpm' in scene.fields:
        pytest.importorskip('neuronxcc', reason='a trainium MPM frame is placed with the compiler')
    sim = build(scene, 'trn')
    values = read(sim, scene.fields)
    assert values.keys() == {(topic, field) for topic, names in scene.fields.items() for field in names}
    assert all(len(value) == scene.nenv for value in values.values())
    if 'cloth_applied_force' in scene.fields.get('cloth', ()):
        item = _item(sim, 'cloth_step_entry')
        assert 'cloth_applied_force' in item.binding.reads and item.implementation.build_resident is not None
        program = launcher._resident_kernel(sim._model, sim._data, item.binding)
        assert program.commits['cloth_applied_force'] == 'next_cloth_applied_force'
    if 'cable_node_temperature' in scene.fields.get('cable', ()):
        handle = sim.solver('cable')
        np.testing.assert_array_equal(handle.read('cable_node_temperature')['cable_node_temperature'],
                                      handle._added['cable_node_temperature'])
        assert not handle.diverged().any()
    if name == 'pbd_fem_interface':
        item = _item(sim, 'pbd_fem_interface_start')
        kernel = launcher._kernel(sim._model, item.binding)
        stored = attach.field(sim, 'fem', 'position')
        assert kernel.shapes == ((128, 3 * sim._data.fields[stored][0][0]),)


@pytest.mark.simulator
def test_trainium_cloth_without_terms_pays_nothing(trainium):
    """A cloth without terms keeps the plain resident cloth program: no optional field in the batch and no
    implementation of its own (the trainium step builds ``cloth_step_entry.build_resident``)."""
    from neuron_sim.sim import Sim

    model, snapshot = cloth_case.panel(THREE)
    sim = Sim(cloth_case.XML, THREE, 'trn')
    sim.attach(ns.cloth.Options(model, snapshot))
    item = _item(sim, 'cloth_step_entry')
    assert item.implementation is None and 'cloth_applied_force' not in item.binding.reads
    assert not {'cloth_applied_force', 'cloth_temperature'} & set(sim._data.fields)


@pytest.mark.simulator
def test_trainium_refuses_what_the_resident_programs_lack(trainium):
    """What is still refused on trainium, with its reason: a cloth step variant, a cloth term that writes state the
    step owns, a cable added field other than the node temperatures, and cable_plastic_heat."""
    from neuron_sim.sim import Sim
    from tests.cable.wiring.test_cable_heat import HEAT

    model, snapshot = cloth_case.panel(THREE)
    sim = Sim(cloth_case.XML, THREE, 'trn')
    with pytest.raises(NotImplementedError, match="membrane='orthotropic' run in the wired cloth step"):
        sim.attach(ns.cloth.Options(model, snapshot, membrane='orthotropic', uv=cloth_case.PANEL_UV,
                                    parameters={'cloth_orthotropic': dict(warp=1., weft=1., shear=1.)}))
    sim = Sim(cloth_case.XML, THREE, 'trn')
    with pytest.raises(NotImplementedError, match='cloth_strain_limit write cloth state'):
        sim.attach(ns.cloth.Options(model, snapshot, uv=cloth_case.PANEL_UV, terms=(
            ops.Use('cloth_strain_limit', lower=.9, upper=1.1, iterations=1),)))
    target, controls = cases.inputs(THREE, 0, None)
    sim = Sim(CABLE_XML, THREE, 'trn')
    with pytest.raises(NotImplementedError, match='cable_twist needs the added step state cable_material'):
        sim.attach(ns.cable.Options(target, cases.MATERIALS, controls,
                                    terms=(ops.Use('cable_twist', stiffness=1., damping=0., inv_inertia=1.),)))
    sim = Sim(CABLE_XML, THREE, 'trn')
    with pytest.raises(NotImplementedError, match='cable_plastic_heat writes the committed plastic stretch'):
        sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, terms=(
            ops.Use('cable_heat', **HEAT), ops.Use('cable_plastic_heat', yield_tension=1., hardening=0.,
                                                   heat_capacity=1., heat_fraction=.5, expansion=0.,
                                                   reference_temperature=0.)),
            state={'cable_node_temperature': np.zeros((THREE, *target['position'].shape[1:3]), np.float32)}))


@pytest.mark.simulator
@pytest.mark.parametrize('name', BODY_TERMS)
def test_body_term_on_simulated_trainium(name):
    """The terms that act on the bodies on a trainium Sim (the trainium code with its launches in the NKI
    simulator): the call and twenty coupled steps as on the simulator (``compare``), and the row over ``FOLLOW``
    coupled steps with a moving body (``follow``), each Sim stepping on its own."""
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        compare(SCENES[name], 'trn')
        follow(name, 'trn', FOLLOW[name])
    assert {'kinematics', 'com_pos', 'com_vel'} <= set(runtime.executed) and runtime.operators
