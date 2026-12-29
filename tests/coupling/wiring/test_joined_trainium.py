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
operators' kernel bound, 16 float32 eps times (1 + |value|), of the other device, with the propagated bounds of
``compare`` where a value is formed by cancellation (velocities made from positions over dt, the body load). The simulator tests below run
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
    the state of ``against`` (see ``compare``). ``recovered`` names the topics whose velocity is recovered from
    their positions, ``(position - start) / dt`` from the position the last step started from; ``projected`` those
    whose velocity the row forms as the velocity it was given plus its displacement over dt; ``propagated`` the
    (topic, field) pairs that hold a load of the row, an operator impulse over dt: the body load, the cable's bound
    frame, the cloth's applied force (see ``compare``)."""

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
    projected: tuple = ()
    propagated: tuple = ()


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
# the timestep of the scenes of the two terms that act on the bodies (and of sph_cloth_cable_step), and their model
STEADY = 1 / 32
STEADY_XML = CABLE_XML.replace(f'timestep="{cases.DT}"', f'timestep="{STEADY}"')
assert STEADY_XML != CABLE_XML
# The PBD unit scene departs from cpu on the simulator by itself from its second step (CHANGELOG 0.1.0), so the
# scenes with PBD take one coupled step. fem_pbd_binding moves the PBD positions, and the PBD step makes its
# velocities from the change of position over the step (dt 1/64), so the rounding of the call, within the bound,
# reaches the PBD velocities of the step 64 times larger: 2.28 bounds on the simulator. From the same state on both
# devices that step (PBD advance and the row again) is within 0.80 bounds, so that scene compares each step from
# the state of cpu (``synced``). In that step the advances move the nodes the call left fast (FEM 25, PBD 100 per
# second) and the row pulls them back, ``v = v_in + (x - x_in) / dt`` = -0.12 and 0.71: a cancellation of terms of
# size |v_in|, so its velocities take the ``projected`` bound. On the chip (run of 2026-12-29) they were 1.78 (FEM)
# and 2.34 (PBD) single-value bounds apart, one and two float32 ulps of |v_in|, with the row on the same inputs
# within 0.06 of the kernel bound and the advances' own outputs within 0.03.
# sph_cable_load loads the cable with hundreds of newtons in its first step (dt 0.75): the cable's predicted
# positions move about 180 before its constraints pull them back to about 1, so its positions carry float32 error
# of the predicted ones, and the cable recovers its velocity from them (``recovered``). On the chip its loads were
# the simulator's bit for bit and the velocities 1.12 single-value bounds apart (0.53 of the recovered bound).
# The body terms over twenty coupled steps without a sync: the row's inputs drift apart within their own bounds
# (the cable velocity 0.64 bounds at step 15 on the chip) and the body load is their relative velocity times the
# effective mass over dt = 1/32 (``propagated``): 2.06 single-value bounds at step 16 on the chip, 0.68 of the
# propagated bound, the kernel on the same inputs within 0.18 at every step. In ``follow`` the cable's bound frame
# holds the row's cable load after the call (controls column 3, the z load; not the payout column 10 ``read``
# leaves out): 9.26 single-value bounds at step 4 on the chip, 0.90 of the propagated bound. For
# rigid_cloth_cable_joint the same frame (column 2, the y load of about 20) was up to 2.12 single-value bounds
# apart over the fifteen steps of ``follow``, 0.69 of the propagated bound, the kernel on the same inputs within
# 0.21. Its cable velocities, which the cable step recovers from the positions (``recovered``), were up to 1.41
# single-value bounds apart (step 9), 0.42 of the recovered bound; the cable step on the simulator's state with the
# simulator's row result gave the simulator's cable bit for bit on the chip at every step. On that chip data a
# relative error of 2**-18 in the chip's cable velocities, or one float32 ulp of a node's position over dt, still
# fails the recovered bound (1.02 and 2.0); a cable step that kept its semi-implicit velocity in place of the
# recovered one fails the check ``follow`` makes of how the velocity is formed (step 1).
# sph_cloth_cable_step at dt 0.75 blew up (see its scene); there the cloth positions grew 3 times further apart a
# step on the chip (0.21, 0.69, 1.98 bounds), as the SVK membrane force, cubic in the stretch, carries them, with
# the row on the same inputs within 0.12.
SCENES = {
    'fem_pbd_binding': Scene(test_fem_pbd_binding.topics, ops.Use('fem_pbd_binding', **test_fem_pbd_binding.CONSTANTS),
                             {'fem': ('position', 'velocity'), 'pbd': ('position', 'velocity')}, FEM_XML, steps=1,
                             synced=True, projected=('fem', 'pbd')),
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
    # at the cable model's timestep (0.75) this scene blows up on every device (cloth positions 1.7e3 after the
    # first coupled step, 2e10 after the second): it steps at STEADY, as the body terms do
    'sph_cloth_cable_step': Scene(lambda: (sph_options(THREE), cable_cloth(ZERO_LOAD, dt=STEADY), cable_options()),
                                  test_sph_cloth_cable_step.USE,
                                  {'sph': ('vel',), 'cloth': ('cloth_applied_force', 'position', 'velocity'),
                                   'cable': CABLE}, STEADY_XML, against='sim', nenv=THREE, first=1),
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
                            {'sph': ('vel',), 'cable': CABLE}, CABLE_XML, against='sim', nenv=THREE, first=1,
                            recovered=('cable',)),
    # the terms that act on the bodies, over twenty coupled steps with the next cable frame bound after each; at the
    # timestep of the cable model (0.75) these scenes blow up after four to eight steps, on every device
    'rigid_cloth_cable_joint': Scene(lambda: (cable_cloth(ZERO_LOAD, dt=STEADY), cable_options()),
                                     test_rigid_cloth_cable_joint.USE,
                                     {'cloth': ('cloth_applied_force', 'position', 'velocity'), 'cable': CABLE,
                                      'coupling': ('cloth_cable_joint_load',)}, STEADY_XML, steps=20, against='sim',
                                     nenv=THREE, recovered=('cable',),
                                     propagated=(('coupling', 'cloth_cable_joint_load'), ('cable', 'controls'),
                                                             ('cloth', 'cloth_applied_force'))),
    'rigid_fem_cable_joint': Scene(lambda: (cable_fem_options(STEADY), cable_options()), test_rigid_fem_cable_joint.USE,
                                   {'fem': ('velocity', 'position'), 'cable': CABLE,
                                    'coupling': ('fem_cable_joint_load',)}, STEADY_XML, steps=20, against='sim',
                                   nenv=THREE, propagated=(('coupling', 'fem_cable_joint_load'), ('cable', 'controls'))),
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
    resident one on trainium), so each step is compared from the same inputs.

    Two kinds of velocity are formed from positions, and their bound carries the position differences over dt
    (at dt = 1/64 one ulp of a position near 1 is 128 ulps of a velocity near 1; the positions themselves are held
    to the single-value bound):

    - ``scene.recovered``: the velocity is ``(position - start) / dt``, start the position the last step started
      from, so ``|dv| <= (|dx| + |dx_start|) / dt`` plus each device's own roundings of the subtraction and the
      division (the cable step multiplies by the reciprocal of ``recip_exact``, correctly rounded on the chip): at
      most three half-ulps of |v| per device, within 16 eps (1 + |v|). ``dx_start`` is the position difference of
      the last read: zero after a sync and before the first step (both Sims are built alike).
    - ``scene.projected``: the row forms ``v = v_in + (x - x_in) / dt`` from the position and velocity it was given
      (``x_in``, ``v_in``, recorded from its operator call on each device). The difference is that of the given
      velocity, ``|dv_in|``, plus ``(|dx| + |dx_in|) / dt``, plus the row's own roundings, which are relative to
      the operands, not to the result: per device the subtraction, the scaling by the reciprocal of dt (the
      Scalar-engine table reciprocal is up to 2 ulp off on the chip) and the product take at most 6 float32 half-ulps
      of |x - x_in| / dt <= |v| + |v_in|, the sum one half-ulp of |v|; over the two devices at most
      4 eps |v_in| + 5 eps |v|. So the bound is ``16 eps (1 + |v|) + 4 eps |v_in| + |dv_in| + (|dx| + |dx_in|) /
      dt``. Where |v| << |v_in| (the step moved a node fast and the row pulled it back) the result is a cancellation
      of two terms of size |v_in| and 16 eps (1 + |v|) alone is no float32 bound for it. The given state itself is
      held to the single-value bound (the advance's own).

    ``scene.propagated`` holds the loads of the terms that act on the bodies, the operator's impulses over dt: the
    body load, and the cable and cloth loads in the cable's bound frame and the cloth's ``cloth_applied_force``
    (after the call; a step takes them). Without a sync the two Sims give the row inputs that differ within their own bounds, and the load is the
    effective mass times the relative anchor velocity over dt (dt = 1/32): a velocity difference within 16 eps
    (1 + |v|) reaches the load scaled by the effective mass over dt, which 16 eps (1 + |load|) does not cover. So
    the load on ``device`` is split as ``L_dev(in_dev) - L_ag(in_ag) = [L_dev(in_dev) - L_ag(in_dev)] +
    [L_ag(in_dev) - L_ag(in_ag)]``: the first is the kernel on the same inputs, held to 16 eps (1 + |load|); the
    second is the operator of ``scene.against`` run again on the inputs ``device`` gave its row, minus its own load,
    and is added to the bound as computed."""
    from unittest import mock

    kernel = ops.locate(scene.use.name, 'kernel')
    eps = np.finfo(np.float32).eps
    sims = [build(scene, device), build(scene, scene.against)]
    given, calls = [None, None], []

    def moved(topic):
        first, second = (read(sim, {topic: ('position',)})[topic, 'position'] for sim in sims)
        return np.abs(first - second.astype(np.float64))

    start = dict.fromkeys(scene.recovered, 0.)
    with mock.patch.object(ops, 'run', _recorder(scene.use.name, calls)):
        for _ in range(scene.first):
            start = {topic: moved(topic) for topic in scene.recovered}
            for sim in sims:
                advance(sim)
        before = read(sims[1], scene.fields)
        for stage in range(scene.steps + 1):
            if stage:
                start = {topic: 0. if scene.synced else moved(topic) for topic in scene.recovered}
            for index, sim in enumerate(sims):
                if stage and scene.synced and sim is sims[0]:
                    sync(sim, sims[1])
                count = len(calls)
                with mock.patch.object(kernel, 'build', wraps=kernel.build) as built:
                    if stage:
                        advance(sim)
                    else:
                        call(sim, scene.use)
                assert built.called == (sim._device != 'reference'), (stage, sim._device)
                if len(calls) > count:
                    given[index] = calls[-1]
            actual, expected = (read(sim, scene.fields) for sim in sims)
            if stage == 0:
                assert any(not np.array_equal(expected[key], before[key]) for key in before), 'the row changed nothing'
            for key, value in expected.items():
                assert actual[key].shape == value.shape, (stage, key)
                if value.dtype.kind not in 'fc':
                    np.testing.assert_array_equal(actual[key], value, err_msg=str((stage, key)))
                    continue
                value = value.astype(np.float64)
                bound = 16 * eps * (1 + np.abs(value))
                topic = key[0]
                if key[1] == 'velocity' and topic in scene.recovered:
                    shift = np.abs(actual[topic, 'position'] - expected[topic, 'position'].astype(np.float64))
                    bound = bound + (shift + start[topic]) / sims[1].timestep
                if key[1] == 'velocity' and topic in scene.projected:
                    bound = bound + _projected(given, topic, actual, expected, sims[1].timestep, stage)
                # the cable's frame and the cloth's accumulator hold the row's load until the step takes it
                if key in scene.propagated and (stage == 0 or key[0] == 'coupling'):
                    bound = bound + _propagated(scene, given, sims[1].timestep, key, value.shape)
                error = np.abs(actual[key] - value) / bound
                assert np.isfinite(actual[key]).all(), (stage, key)
                assert error.max() <= 1, (stage, key, float(error.max()))


def _projected(given, topic, actual, expected, dt, stage):
    """The part of the bound of a ``projected`` velocity beyond 16 eps (1 + |v|) (see ``compare``): 4 eps |v_in| +
    |dv_in| + (|dx| + |dx_in|) / dt, from the state the row was given on the two devices, which is first held to
    the single-value bound."""
    eps = np.finfo(np.float32).eps
    (x_in, v_in), (x_ref, v_ref) = ((np.asarray(kwargs[f'{topic}_{name}'], np.float64)
                                     for name in ('position', 'velocity')) for _, kwargs, _ in given)
    for name, mine, theirs in (('position', x_in, x_ref), ('velocity', v_in, v_ref)):
        error = np.abs(mine - theirs) / (16 * eps * (1 + np.abs(theirs)))
        assert error.max() <= 1, (stage, (topic, 'given ' + name), float(error.max()))
    shift = np.abs(actual[topic, 'position'] - expected[topic, 'position'].astype(np.float64))
    return 4 * eps * np.abs(v_ref) + np.abs(v_in - v_ref) + (shift + np.abs(x_in - x_ref)) / dt


def _recorder(name, calls):
    """A stand-in for ``ops.run`` that appends ``(args, kwargs, result)`` of every call of the operator ``name``
    (copies, without ``device``) to ``calls``."""
    run = ops.run

    def record(operator, *args, **kwargs):
        result = run(operator, *args, **kwargs)
        if operator == name:
            calls.append(([np.array(value, copy=True) if isinstance(value, np.ndarray) else value for value in args],
                          {key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value
                           for key, value in kwargs.items() if key != 'device'}, result))
        return result

    return record


def _load(key, result, dt, shape):
    """The load a body term writes into ``key`` from its operator ``result`` (as the wiring forms it): the body
    load (``_rigid.applied``, also all of ``xfrc_applied`` when the term is its only source) is the body impulses
    over ``dt``; the cable's bound frame (``controls``, columns 1 to 3) and the cloth's ``cloth_applied_force`` take
    the cable and cloth impulses over ``dt``."""
    dtype = np.float64
    if key == ('cable', 'controls'):
        load = np.zeros(shape, dtype)
        load[..., 1:4] = (np.asarray(result.cable_impulse, dtype) / dt).reshape(*shape[:-1], 3)
        return load
    if key == ('cloth', 'cloth_applied_force'):
        return (np.asarray(result.cloth_impulse, dtype) / dt).reshape(shape)
    return np.concatenate((result.body_impulse, result.angular_impulse), axis=-1).astype(dtype) / dt


def _propagated(scene, given, dt, key, shape):
    """The part of the bound of a load the row writes beyond 16 eps (1 + |load|) (see ``compare``): the operator of
    ``scene.against`` on the inputs the device gave its row, minus that device's own operator result, as the load
    of ``key``."""
    args, kwargs, _ = given[0]
    again = ops.run(scene.use.name, *args, **kwargs, device=scene.against)
    return np.abs(_load(key, again, dt, shape) - _load(key, given[1][2], dt, shape))


def follow(name, device, steps=20):
    """The body term ``name`` over ``steps`` coupled steps on ``device`` next to the simulator: the slide body
    starts moving (``qvel`` 0.5) and the term's load moves it on; the next cable frame is bound after every step
    (``advance``). After each call of the row every field the row writes (the scene's fields and ``xfrc_applied``)
    is the simulator's within 16 float32 eps of 1 + |value|, and the bodies the term took are those of a forward of
    the state: the body has moved, so the poses the batch holds (those of the start of the last step) would give
    another load. Each Sim runs on its own: no state is carried from one to the other, so the loads the row writes
    (``scene.propagated``, read after the call), and ``xfrc_applied`` (the term is its only source:
    ``xfrc_applied - previous + load`` is the body load itself on each device), take the propagated bound of
    ``compare``. The velocities of ``scene.recovered`` take the recovered bound of ``compare``: the start of each
    step is the position read after the call before it (zero before the first step, both Sims being built alike),
    and on both devices every step checks that the velocity is the one recovered from those positions (the cable
    step's tension limit forms ``(position - initial_position) * recip_exact(dt)``), so the bound is never applied
    to a velocity formed another way. The positions themselves keep the single-value bound."""
    from unittest import mock

    scene = SCENES[name]
    sims = [build(scene, device), build(scene, 'sim')]
    given, calls = [None, None], []
    start, before = dict.fromkeys(scene.recovered, 0.), None
    eps = np.finfo(np.float32).eps
    for sim in sims:
        sim.write(qvel=np.full((scene.nenv, 1), .5, np.float32))
    with mock.patch.object(ops, 'run', _recorder(scene.use.name, calls)):
        for stage in range(steps):
            for index, sim in enumerate(sims):
                call(sim, scene.use)
                given[index] = calls[-1]
            actual, expected = (read(sim, scene.fields) | {('rigid', 'xfrc_applied'): sim.read('xfrc_applied')[
                'xfrc_applied']} for sim in sims)
            assert np.any(expected[('rigid', 'xfrc_applied')]), stage
            shift = {topic: np.abs(actual[topic, 'position'] - expected[topic, 'position'].astype(np.float64))
                     for topic in scene.recovered}
            for topic in scene.recovered if before else ():
                # the bound below holds for a velocity the step recovers from its positions: on each device it is
                # (x - x_start) / dt within three half-ulps of |v| (the subtraction, the correctly rounded
                # reciprocal of dt and the product; zero at fixed nodes, which do not move)
                for now, then in zip((actual, expected), before, strict=True):
                    v = now[topic, 'velocity'].astype(np.float64)
                    moved = (now[topic, 'position'].astype(np.float64) - then[topic, 'position']) / sims[1].timestep
                    assert np.all(np.abs(v - moved) <= (1.5 * eps + eps ** 2) * np.abs(v)), (stage, topic)
            for key, value in expected.items():
                value = value.astype(np.float64)
                bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(value))
                if key[1] == 'velocity' and key[0] in scene.recovered:
                    bound = bound + (shift[key[0]] + start[key[0]]) / sims[1].timestep
                if key in scene.propagated or (key == ('rigid', 'xfrc_applied') and scene.propagated):
                    bound = bound + _propagated(scene._replace(against='sim'), given, sims[1].timestep, key,
                                                value.shape)
                error = np.abs(actual[key] - value) / bound
                assert error.max() <= 1, (stage, key, float(error.max()))
            # the row does not move the recovered topics: the next step starts from these positions
            start, before = shift, (actual, expected)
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


def _not_compiled(kernel):
    raise AssertionError(f'{kernel.segment}: the in-memory runtime compiles nothing')


@pytest.fixture
def trainium(monkeypatch, tmp_path):
    """Route device.py to the in-memory runtime of tests/runtime: a trainium Sim is placed and read there, and
    nothing is compiled or launched, whether or not the Neuron toolchain is installed. A resident program bound
    at attach (the MPM step, ``step_mpm._bind_resident``) gets the executable of
    ``tests.support.simulated_trainium``, its ports sized as the program values; a standalone kernel compile
    fails the test."""
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import launcher
    from neuron_sim.runtime import resident_plan as _resident_plan
    from tests.runtime.test_device_envs_per_partition import Runtime
    from tests.support.simulated_trainium import _compile_leaf

    node = tmp_path / 'neuron0'
    node.touch()
    runtime = Runtime()
    monkeypatch.setattr(_device, '_DEVICE', node)
    monkeypatch.setattr(_device, '_runtime', lambda: (runtime, runtime))
    monkeypatch.setattr(_device, 'topology', lambda: dict(lnc=1, visible=2, cores_per_chip=8))
    monkeypatch.setattr(_device, '_compile', _not_compiled)
    monkeypatch.setattr(_resident_plan, '_compile', _compile_leaf)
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
    sim = build(scene, 'trn')
    values = read(sim, scene.fields)
    assert values.keys() == {(topic, field) for topic, names in scene.fields.items() for field in names}
    assert all(len(value) == scene.nenv for value in values.values())
    if 'cloth_applied_force' in scene.fields.get('cloth', ()):
        item = _item(sim, 'cloth_step_entry')
        assert 'cloth_applied_force' in item.binding.reads and item.implementation.build_resident is not None
        # as the step builds it (launcher._resident_steps): through the port view, which maps the qualified cloth
        # fields of a scene whose other topic has fields of the same names (mpm_cloth_exchange)
        view = launcher.port_view(sim._model, sim._data, item.binding)
        program = launcher._resident_kernel(sim._model, view, item.binding)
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


def _toolchain_installed(monkeypatch):
    """Stand in for neuronx-cc and nrtpy installed (a chip box): both import, and any use of them fails."""
    import importlib.machinery
    import sys
    import types

    from neuron_sim.runtime import device as _device

    class Unusable(types.ModuleType):
        def __getattr__(self, name):
            raise AssertionError(f'{self.__name__}.{name}: the stubbed trainium reached the Neuron toolchain')

    def compile_neff(kernel, folder):
        raise AssertionError(f'{kernel.segment}: the stubbed trainium reached the Neuron compiler')

    for name in ('neuronxcc', 'nrtpy'):
        module = Unusable(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(_device, '_compile_neff', compile_neff)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['mpm_cable_exchange', 'mpm_cloth_exchange'])
def test_trainium_layout_with_toolchain_installed(name, trainium, monkeypatch):
    """Chip day r2: with neuronx-cc and nrtpy installed an MPM scene attached through the real compiler, and the
    in-memory runtime had no ``NrtpyModel`` to load its NEFF. The resident MPM program bound at attach goes through
    the stub on every machine: with the toolchain present (and unusable) the scene attaches as without it, on the
    in-memory runtime and on ``tests.support.simulated_trainium``."""
    import importlib.util

    from tests.support.simulated_trainium import trainium as simulated

    _toolchain_installed(monkeypatch)
    assert importlib.util.find_spec('neuronxcc') and importlib.util.find_spec('nrtpy')
    scene = SCENES[name]
    assert read(build(scene, 'trn'), scene.fields)
    with simulated() as runtime:
        assert read(build(scene, 'trn'), scene.fields)
    assert not runtime.executed and not runtime.operators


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
