"""Options and solver handle of the solver topic: constraint solver choice, NoSlip, cone groups, sleeping.

``Options.attach`` declares what replaces or follows the constraint solve of the rigid step: the
model's Newton or CG solver with its iteration budget, fixed-round PGS, the joint TGS solve and
integration, the Newton and NoSlip schedule, the cone-group solve, and a separate maximal-coordinate
sleep advance. ``OPERATORS`` lists every public operator of the topic with where it runs; a
``standalone`` operator is called by name through ``ns.ops`` only, for the reason its row gives.

``Options(terms=...)`` switches on the operators of ``OPERATORS`` marked ``before``, ``after`` or
``reset``; ``sim.query(name, ...)`` and ``sim.tool(name, ...)`` run the rows marked ``query`` and
``tool``. Their host glue is in ``neuron_sim.solver.wiring``. A row names a field of the sleep advance
as ``state.sleep_<field>``, the name the step extension declares; ``Solver.read`` accepts both forms.

``Options(terms=...)`` switches on, before each step: tgs_joint_motor_budget (velocity motors with a
force budget on declared hinge and slide joints), tgs_polynomial_joint (the model's polynomial
equalities between two joints) and tgs_transmission_limit (bounds on actuator lengths), each writing
``qvel`` only; after each step, on models whose joints are all free joints: pgs_split_impulse
(penetrating bodies pushed apart) and pgs_loop_drift (drift of the connect equalities closed), each
writing ``qpos`` only. The sleep terms sleep_moving_frame, island_impulse_wake, sleep_support_loss,
sleep_constraint_target and sleep_gravity_change are described below with the state they need.

``sim.tool(name, ...)`` runs, with ``cone_groups=True``: cone_shard_layout (row transfer plans between
the batch and one shard); with ``noslip_iterations``: noslip_restart (save the NoSlip frame, or check and
restore it), noslip_restore (contact-local restoration against a saved frame) and noslip_shard_layout
(routes of the NoSlip contact history between shard placements); with ``method="pgs"``: pgs_shard_layout
(a shard copy of the PGS solve, its histories scattered back); with ``sleep``: sleep_restart (save and
restore the sleep advance), sleep_shard_layout (its transfer layout between shards), sleep_wake_receipt
(external wake events staged and acknowledged), sleep_mass_change (mass properties of sleep bodies
changed, their islands woken), sleep_reset_history (history of environments or bodies reset) and
sleep_state_write (poses and twists written, the islands they touch stepped); with ``method="tgs"`` and
``tgs_exit=True``: tgs_restart (save the last TGS step's frame, or restore it). Nothing of this topic is a
``query`` row.

The terms and tools of this topic, and the hooks of the PGS, TGS, NoSlip and sleep variants below, run
their operator on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel
(``ops.run`` for an operator with an array-level entry, ``ops.build`` and ``ops.launch`` on its ports
otherwise, ``neuron_sim.solver.wiring._kernel_ports``). The glue around them (the host solve the hooks
run in, the row and body layouts) stays on the host. The TGS inserts tgs_joint_loss and tgs_distance_range
pass the impulses of the substep's earlier sweeps (``accumulated``) to the reference and the kernel alike.

Twelve step rows run only in part of the steps, and their rows say when by a reason, not by an option.
The default constraint solve is chosen by the model, not by an option: its solver (its own
``<option solver=...>``, or the one ``method="newton"`` or ``"cg"`` sets) and its island flag. A Newton
model that keeps islands on (the MuJoCo default) runs newton_islands; a Newton model with
``<flag island="disable"/>`` runs solve_newton; a CG model with islands disabled runs solve_cg, with
cg_iteration and cg_box_budget_exit inside it and solve_cg_resident_plan as its resident form on
trainium. CG with islands on is refused when the step is planned. ``noslip_iterations``,
``cone_groups``, ``method="pgs"`` and ``"tgs"`` replace this solve; on trainium ``newton_resident=True``
replaces solve_newton by newton_resident_plan, the resident plan of the whole Newton solve. iterative_step_state (the solver
state exchanged by the PGS and TGS solves) runs with ``method="pgs"`` or ``"tgs"`` only, never with Newton
or CG; friction_disk_projection (the friction projection) runs in the PGS contact sweeps and the TGS
friction update and, after a Newton solve, in the NoSlip variants noslip_sweep, noslip_sleep and
noslip_conveyor. solver_common (the shared solve helpers) and solver_linesearch (the line search) run in
the Newton and CG solves only (the default solve, the Newton and NoSlip schedule, the cone-group solve and
newton_islands), never with ``method="pgs"`` or ``"tgs"``; rne_postconstraint runs in the step only when
the model has an accelerometer, force, torque, frame linear acceleration or frame angular acceleration
sensor; warmstart_writeback runs only in the rk4 integrator step (``ns.rigid.Options(integrator="rk4")``),
never in the default Euler step.

A step row's option names the field that selects it; ``TERM_STATE`` lists the other fields that selection
needs, with the one value that works written in (``method='pgs'``, ``method='tgs'``) and otherwise as a
field name (``noslip_iterations``). A sleep variant is selected with ``sleep=Sleep(...)`` and its
row gives that call with the choice it makes.

``Options(pgs_contact=..., pgs_warmstart=..., pgs_solve=...)`` with ``method="pgs"`` selects another
way for the PGS solve to compute one of its parts (at most one of the three); the selected operator
runs in the reference solve in place of the one it replaces (the solve on the host, the operator on the
Sim's device as above; ``device="cpu"`` or ``"simulator"``, ``"trainium"`` refuses it): ``pgs_contact='anisotropic'`` (pgs_anisotropic instead of pgs_rigid_step),
``'color_sweep'`` (pgs_color_sweep), ``'normal_patch'`` (pgs_normal_patch), ``'patch'``
(pgs_normal_patch, then pgs_patch for the friction); ``pgs_warmstart='patch_transfer'``
(pgs_patch_transfer instead of pgs_warmstart); ``pgs_solve='island_step'``, ``'joint_contact'`` or
``'island_transfer'`` (pgs_island_step, pgs_joint_contact or pgs_island_transfer instead of the whole
PGS solve, on models whose moving bodies each have one free joint).

``Options(method="pgs", pgs_rows=(...))`` takes row families out of the mixed scan of the PGS solve
(pgs_mixed_history) and solves them with another operator, also on the host (cpu or simulator):
``'coupled_sweep'`` (pgs_coupled_sweep), ``'dry_friction'`` (pgs_joint_dry_friction),
``'polynomial_joint'`` (pgs_polynomial_joint), ``'tendon_coupling'`` (pgs_tendon_coupling),
``'tendon_rows'`` (pgs_tendon_rows), ``'compliant_joint'`` (pgs_compliant_joint), ``'joint_block'``
(pgs_joint_block) and ``'joint_rows'`` (pgs_joint_rows); ``pgs_rows_beta`` sets the position
correction of the joint and tendon equalities.

``Options(method="pgs", clutches=Clutches(...), motors=Motors(...))`` adds rows to the PGS solve after
its mixed scan, on the host (cpu or simulator): pgs_clutch (torque-limited couplings between two DOFs) and
pgs_motor_limit (torque-capped velocity motors with the stops of their joint ranges); their
engagement, targets and switches are state written through ``sim.solver("solver").write``.

``Options(noslip_iterations=n, noslip=...)`` replaces the NoSlip pass after the Newton solve, on
the host (cpu or simulator): ``'sweep'`` (noslip_sweep), ``'spin_budget'`` (noslip_spin_budget),
``'anchor_history'`` (noslip_anchor_history, anchors kept as state), ``'patch_motion'``
(noslip_patch_motion) and, with ``Sleep(bodies=...)``, ``'sleep'`` (noslip_sleep: sleeping islands of the
model bodies stay at rest unless a contact slips, which wakes them). ``Options(noslip_iterations=n,
conveyor=...)`` runs noslip_conveyor after the NoSlip pass, with each geom's surface velocity as state.

``Options(method="tgs", tgs_contact=..., tgs_friction=..., tgs_warmstart=True)`` changes parts of the
TGS solve, on the host (cpu or simulator): ``tgs_contact`` replaces the joint and contact sweeps of
tgs_contact_joint on models without slide-limit rows by ``'active_rows'`` (tgs_active_rows),
``'compliance'`` (tgs_compliance), ``'dynamic_islands'`` (tgs_dynamic_islands) or
``'history_timestep'`` (tgs_history_timestep, history kept as state); ``tgs_friction`` replaces the
friction update of the sweeps (tgs_friction_update) by ``'frame_transport'`` (tgs_frame_transport) or
``'stick'`` (tgs_stick), each with its history as state; ``tgs_warmstart=True`` starts the first
substep from the previous frame's contact impulses (tgs_frame_warmstart, history as state).

``Options(method="tgs", tgs_exit=True)`` keeps the exit of the last TGS step (substep clock, body motion
after each substep, committed motion) as state ``tgs_exit_*``, on the host (cpu or simulator).
``sim.tool("tgs_restart")`` saves it on both; restoring an archive runs on cpu only.

``Options(method="tgs", distance_pairs=DistancePairs(...), joint_loss=True, rotational_friction=True)``
adds rows to each substep of the TGS solve, on the host (cpu or simulator): tgs_distance_range (distance
ranges between two body anchors, the table as state) and tgs_joint_loss (friction loss of slide
joints) in each sweep after the joint rows and before the contacts, tgs_rotational_friction (twist
and rolling friction of the contacts) after its sweeps.

``Sleep(decision=..., wake=..., joints=...)`` changes the sleep advance, on the host (cpu or simulator):
``decision="hysteresis"`` (sleep_hysteresis) or ``"island_energy"`` (sleep_island_energy) replaces the
island sleep decision (island_sleep_update), ``wake="excitation"`` (sleep_excitation) the wake by any
applied wrench, and ``joints`` (loop_sleep_transition) builds the sleep edges from declared joints.
With ``Sleep(supports=...)`` the term sleep_moving_frame carries sleeping bodies with the support
they rest on (a before term, on every device).

``Sleep(decision="impulse_memory", contacts=Q)`` decides island sleep from the decaying impulse memory of
the contact slots ``sleep_contact_*`` (sleep_impulse_memory). The terms that wake sleeping islands before
each step read slots the caller writes: island_impulse_wake (contact impulses) and sleep_support_loss
(lost load paths) need ``Sleep(contacts=Q)``, sleep_constraint_target (changed constraint targets)
``Sleep(targets=T)`` and sleep_gravity_change (a changed gravity field, state ``sleep_gravity``)
``Sleep(gravity=True)``. ``Sleep(source="noslip", bodies=...)`` with ``noslip_iterations`` runs
sleep_after_noslip in place of the NoSlip pass: the sleep step takes the mapped model bodies' velocities
after the correction. The sleep_impulse_memory decision and sleep_after_noslip run inside the step, on the
host (cpu or simulator); the four wake terms run before the step on every device, trainium included (the
plain resident sleep advance carries their state).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.runtime import attach, launcher, layout, plan, step_extension
from neuron_sim.runtime.attach import Attachment, Stage
from neuron_sim.solver.core import step_friction_cone
from neuron_sim.solver.noslip import step_noslip
from neuron_sim.solver.pgs import step_pgs
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.solver.tgs import step_tgs
from neuron_sim.solver.wiring import (cone_shard_layout, island_impulse_wake, loop_sleep_transition,
                                      noslip_anchor_history, noslip_conveyor, noslip_patch_motion, noslip_restart,
                                      noslip_restore, noslip_shard_layout, noslip_sleep, noslip_spin_budget,
                                      noslip_sweep, pgs_anisotropic, pgs_clutch, pgs_color_sweep, pgs_compliant_joint,
                                      pgs_coupled_sweep, pgs_island_step, pgs_island_transfer, pgs_joint_block,
                                      pgs_joint_contact, pgs_joint_dry_friction, pgs_joint_rows, pgs_loop_drift,
                                      pgs_motor_limit, pgs_normal_patch, pgs_patch, pgs_patch_transfer,
                                      pgs_polynomial_joint, pgs_shard_layout, pgs_split_impulse, pgs_tendon_coupling,
                                      pgs_tendon_rows, sleep_after_noslip, sleep_constraint_target, sleep_excitation,
                                      sleep_gravity_change, sleep_hysteresis, sleep_impulse_memory, sleep_island_energy,
                                      sleep_mass_change, sleep_moving_frame, sleep_reset_history, sleep_restart,
                                      sleep_shard_layout, sleep_state_write, sleep_support_loss, sleep_wake_receipt,
                                      tgs_active_rows, tgs_compliance, tgs_distance_range, tgs_dynamic_islands,
                                      tgs_frame_transport, tgs_frame_warmstart, tgs_history_timestep, tgs_joint_loss,
                                      tgs_joint_motor_budget, tgs_polynomial_joint, tgs_restart,
                                      tgs_rotational_friction, tgs_stick, tgs_transmission_limit)
from neuron_sim.solver.wiring import _sleep
from neuron_sim.types import SensorType, SolverType

__all__ = ['OPERATORS', 'TERM_STATE', 'Clutches', 'DistancePairs', 'Motors', 'Options', 'Sleep', 'SleepEnergyLimits',
           'SleepExcitation', 'SleepHysteresis', 'SleepImpulseMemory', 'SleepJoints', 'Solver']

OPERATORS = {
    'cg_box_budget_exit': Stage('step', reason='its start and fixed-round loop run inside solve_cg, which runs when '
                                               'the model\'s solver is CG (its own MJCF option solver="CG", or '
                                               'method="cg") and the model disables islands (MJCF flag '
                                               'island="disable"); CG with islands on is refused when the step is '
                                               'planned; no option selects it on its own'),
    'cg_iteration': Stage('step', reason="one round of solve_cg, which runs when the model's solver is CG (its own "
                                         'MJCF option solver="CG", or method="cg") and the model disables islands '
                                         '(MJCF flag island="disable"); CG with islands on is refused when the step '
                                         'is planned; no option selects it on its own'),
    'cone_step': Stage('step', option='cone_groups', value=True),
    'friction_disk_projection': Stage('step', reason='runs in the PGS contact sweeps (Options(method=\'pgs\')), in the '
                                                     'TGS friction update (Options(method=\'tgs\')) and, after a '
                                                     'Newton solve, in the NoSlip variants noslip_sweep, noslip_sleep '
                                                     'and noslip_conveyor; never in the Newton or CG solve itself; no '
                                                     'option selects it on its own'),
    'island_sleep_update': Stage('step', option='sleep'),
    'loop_sleep_transition': Stage('step', option='sleep', value="Sleep(..., joints=SleepJoints(...))"),
    'iterative_step_state': Stage('step', reason='runs only with Options(method=\'pgs\') or Options(method=\'tgs\'): '
                                                 'the solver state the PGS and TGS solves exchange; never with Newton '
                                                 'or CG; no option selects it on its own'),
    'newton_islands': Stage('step', reason="runs when the model's solver is Newton (its own MJCF option "
                                           'solver="Newton" with method None, or method="newton") and the model keeps '
                                           'islands on (the MuJoCo default); with MJCF flag island="disable" '
                                           'solve_newton runs instead; noslip_iterations, cone_groups, method="pgs" '
                                           'and "tgs" replace the solve; no option selects it on its own'),
    'noslip_anchor_history': Stage('step', option='noslip', value='anchor_history'),
    'noslip_conveyor': Stage('step', option='conveyor'),
    'noslip_patch_motion': Stage('step', option='noslip', value='patch_motion'),
    'noslip_resident': Stage('step', option='noslip_iterations'),
    'noslip_sleep': Stage('step', option='noslip', value='sleep'),
    'noslip_spin_budget': Stage('step', option='noslip', value='spin_budget'),
    'noslip_step': Stage('step', option='noslip_iterations'),
    'noslip_sweep': Stage('step', option='noslip', value='sweep'),
    'pgs_angular_friction': Stage('step', option='method', value='pgs'),
    'pgs_anisotropic': Stage('step', option='pgs_contact', value='anisotropic'),
    'pgs_body_response': Stage('step', option='method', value='pgs'),
    'pgs_clutch': Stage('step', option='clutches', value='Clutches(...)'),
    'pgs_color_sweep': Stage('step', option='pgs_contact', value='color_sweep'),
    'pgs_compliant_joint': Stage('step', option='pgs_rows', value=('compliant_joint',)),
    'pgs_contact_sweep': Stage('step', option='method', value='pgs'),
    'pgs_coupled_sweep': Stage('step', option='pgs_rows', value=('coupled_sweep',)),
    'pgs_island_step': Stage('step', option='pgs_solve', value='island_step'),
    'pgs_island_transfer': Stage('step', option='pgs_solve', value='island_transfer'),
    'pgs_joint_block': Stage('step', option='pgs_rows', value=('joint_block',)),
    'pgs_joint_contact': Stage('step', option='pgs_solve', value='joint_contact'),
    'pgs_joint_dry_friction': Stage('step', option='pgs_rows', value=('dry_friction',)),
    'pgs_joint_rows': Stage('step', option='pgs_rows', value=('joint_rows',)),
    'pgs_mixed_history': Stage('step', option='method', value='pgs'),
    'pgs_motor_limit': Stage('step', option='motors', value='Motors(...)'),
    'pgs_normal_patch': Stage('step', option='pgs_contact', value='normal_patch'),
    'pgs_patch': Stage('step', option='pgs_contact', value='patch'),
    'pgs_patch_transfer': Stage('step', option='pgs_warmstart', value='patch_transfer'),
    'pgs_polynomial_joint': Stage('step', option='pgs_rows', value=('polynomial_joint',)),
    'pgs_rigid_step': Stage('step', option='method', value='pgs'),
    'pgs_solve': Stage('step', option='method', value='pgs'),
    'pgs_step_entry': Stage('step', option='method', value='pgs'),
    'pgs_tendon_coupling': Stage('step', option='pgs_rows', value=('tendon_coupling',)),
    'pgs_tendon_rows': Stage('step', option='pgs_rows', value=('tendon_rows',)),
    'pgs_warmstart': Stage('step', option='method', value='pgs'),
    'rne_postconstraint': Stage('step', reason='the step plan adds it only when the model has an accelerometer, '
                                               'force, torque, frame linear acceleration or frame angular '
                                               'acceleration sensor; no option selects it'),
    'sleep_after_noslip': Stage('step', option='sleep', value="Sleep(..., source='noslip', bodies=...)"),
    'sleep_bridge': Stage('step', option='sleep'),
    'sleep_commit': Stage('step', option='sleep'),
    'sleep_excitation': Stage('step', option='sleep',
                              value="Sleep(..., wake='excitation', excitation=SleepExcitation(...))"),
    'sleep_hysteresis': Stage('step', option='sleep',
                              value="Sleep(..., decision='hysteresis', hysteresis=SleepHysteresis(...))"),
    'sleep_impulse_memory': Stage('step', option='sleep', value="Sleep(..., decision='impulse_memory', "
                                                                "memory=SleepImpulseMemory(...), contacts=...)"),
    'sleep_island_energy': Stage('step', option='sleep',
                                 value="Sleep(..., decision='island_energy', energy=SleepEnergyLimits(...))"),
    'sleep_kinematic_wake': Stage('step', option='sleep'),
    'sleep_resident': Stage('step', option='sleep'),
    'sleep_step': Stage('step', option='sleep'),
    'solve_cg': Stage('step', reason='runs when the model\'s solver is CG (its own MJCF option solver="CG", or '
                                     'method="cg") and the model disables islands (MJCF flag island="disable"); CG '
                                     'with islands on is refused when the step is planned; noslip_iterations, '
                                     'cone_groups, method="pgs" and "tgs" replace the solve; no option selects it on '
                                     'its own'),
    'solve_cg_resident_plan': Stage('step', reason='the resident form of solve_cg on device "trainium": runs when the '
                                                   'model\'s solver is CG (its own MJCF option solver="CG", or '
                                                   'method="cg") and the model disables islands (MJCF flag '
                                                   'island="disable"); CG with islands on is refused when the step is '
                                                   'planned; no option selects it on its own'),
    'solve_newton': Stage('step', reason='runs when the model\'s solver is Newton (its own MJCF option '
                                         'solver="Newton", or method="newton") and the model disables islands '
                                         '(MJCF flag island="disable"); with islands on (the MuJoCo default) '
                                         'newton_islands runs instead; noslip_iterations, cone_groups, method="pgs" '
                                         'and "tgs" replace the solve, and newton_resident on device "trainium"; '
                                         'no option selects it on its own'),
    'solver_common': Stage('step', reason='runs in the Newton and CG solves only: the default solve '
                                          '(method None, "newton" or "cg"), the Newton and NoSlip schedule '
                                          '(noslip_iterations), the cone-group solve (cone_groups) and '
                                          'newton_islands; never with method="pgs" or "tgs"; no option selects '
                                          'it on its own'),
    'solver_linesearch': Stage('step', reason='runs in the Newton and CG solves only: the default solve '
                                              '(method None, "newton" or "cg"), the Newton and NoSlip schedule '
                                              '(noslip_iterations), the cone-group solve (cone_groups) and '
                                              'newton_islands; never with method="pgs" or "tgs"; no option selects '
                                              'it on its own'),
    'step_friction_cone': Stage('step', option='cone_groups', value=True),
    'step_noslip': Stage('step', option='noslip_iterations'),
    'step_pgs': Stage('step', option='method', value='pgs'),
    'step_sleep': Stage('step', option='sleep'),
    'step_tgs': Stage('step', option='method', value='tgs'),
    'tgs_active_rows': Stage('step', option='tgs_contact', value='active_rows'),
    'tgs_apply_normal_impulse': Stage('step', option='method', value='tgs'),
    'tgs_apply_tangent': Stage('step', option='method', value='tgs'),
    'tgs_compliance': Stage('step', option='tgs_contact', value='compliance'),
    'tgs_contact_joint': Stage('step', option='method', value='tgs'),
    'tgs_contact_step': Stage('step', option='method', value='tgs'),
    'tgs_distance_range': Stage('step', option='distance_pairs', value='DistancePairs(...)'),
    'tgs_dynamic_islands': Stage('step', option='tgs_contact', value='dynamic_islands'),
    'tgs_frame_transport': Stage('step', option='tgs_friction', value='frame_transport'),
    'tgs_frame_warmstart': Stage('step', option='tgs_warmstart', value=True),
    'tgs_friction_update': Stage('step', option='method', value='tgs'),
    'tgs_history_timestep': Stage('step', option='tgs_contact', value='history_timestep'),
    'tgs_integrated_solve': Stage('step', option='method', value='tgs'),
    'tgs_joint_loss': Stage('step', option='joint_loss', value=True),
    'tgs_normal_impulse': Stage('step', option='method', value='tgs'),
    'tgs_normal_mass': Stage('step', option='method', value='tgs'),
    'tgs_normal_velocity': Stage('step', option='method', value='tgs'),
    'tgs_resident_plan': Stage('step', option='method', value='tgs'),
    'tgs_rotational_friction': Stage('step', option='rotational_friction', value=True),
    'tgs_step_entry': Stage('step', option='method', value='tgs'),
    'tgs_stick': Stage('step', option='tgs_friction', value='stick'),
    'tgs_tangent_response': Stage('step', option='method', value='tgs'),
    'warmstart_writeback': Stage('step', reason='runs only in the rk4 integrator step (ns.rigid.Options('
                                                'integrator="rk4")), where rk4_warmstart_commit keeps the last '
                                                'stage acceleration as the next warm start; the default Euler step '
                                                'never runs it, and no solver option selects it'),
    'cg_active_workspace':
        Stage('standalone', reason='host table of the stage ownership of a resident CG solve; no step builds a '
                                   'resident CG workspace (the step runs solve_cg)'),
    'cg_iteration_bindings':
        Stage('standalone', reason='host dataflow plan of the ports of the CG kernels; no step builds it (the step '
                                   'runs solve_cg)'),
    'cholesky_resident':
        Stage('standalone', reason='packed island factor plan of a resident Newton solve: build(nv=...) returns a '
                                   'child plan whose matrix, grad and ndof ports only a parent Newton solve '
                                   'supplies, and emit_factor and emit_solve emit inside a kernel; no step runs that '
                                   'plan (newton_islands factors in place)'),
    'cone_shard_layout':
        Stage('tool', reads={'sim': 'sim'}, constants=('physical_envs', 'mapping'), entry=cone_shard_layout.run),
    'island_impulse_wake':
        Stage('before', reads={'body_island': 'state.sleep_body_island', 'fixed': 'state.sleep_fixed',
                               'quiet_time': 'state.sleep_quiet_time', 'sleeping': 'state.sleep_sleeping',
                               'inv_mass': 'state.sleep_inv_mass', 'inv_inertia': 'state.sleep_inv_inertia',
                               'body': 'state.sleep_contact_body', 'arm': 'state.sleep_contact_arm',
                               'frame': 'state.sleep_contact_frame', 'contact_id': 'state.sleep_contact_id',
                               'valid': 'state.sleep_contact_valid', 'impulse': 'state.sleep_contact_impulse',
                               'edges': 'state.sleep_edges', 'edge_valid': 'state.sleep_valid',
                               'wake_request': 'state.sleep_wake_request', 'device': 'device'},
              constants=('linear_threshold', 'angular_threshold'), entry=island_impulse_wake.entry,
              writes={'wake_request': 'state.sleep_wake_request', 'quiet_time': 'state.sleep_quiet_time'}),
    'linesearch_resident':
        Stage('standalone', reason='its by-name kernel (build) is the solver_linesearch leaf alone, without the row '
                                   'refresh; the resident plan of one line search followed by its row refresh is '
                                   'linesearch_resident.plan(model), a child of a solver iteration whose ports only '
                                   'the parent solve supplies; no step builds either (the line search of the step is '
                                   'solver_linesearch)'),
    'newton_iteration_bindings':
        Stage('standalone', reason='host def-use graph of one Newton solve; no step builds that table (the step runs '
                                   'solve_newton or newton_islands)'),
    'newton_resident_plan': Stage('step', option='newton_resident', value=True,
                                  reason='device "trainium" only, on a Newton model that disables islands; it '
                                         'replaces solve_newton. Its simulator check drives the plan\'s kernels '
                                         'through the test executor; on the chip it runs inside the step and by '
                                         'name'),
    'noslip_restart':
        Stage('tool', reads={'sim': 'sim'}, constants=('archive', 'contact_env'), entry=noslip_restart.run),
    'noslip_restore':
        Stage('tool', reads={'sim': 'sim'}, constants=('saved', 'mask', 'contact_state'), entry=noslip_restore.run),
    'noslip_shard_layout':
        Stage('tool', reads={'sim': 'sim'}, constants=('shards', 'before', 'new_ids', 'reset_ids', 'history'),
              entry=noslip_shard_layout.run),
    'pgs_loop_drift':
        Stage('after', reads={'sim': 'sim', 'qpos': 'data.qpos', 'eq_active': 'data.eq_active', 'xipos': 'data.xipos',
                              'xquat': 'data.xquat'},
              constants=('beta', 'max_speed', 'iterations'), entry=pgs_loop_drift.run, writes={'qpos': 'data.qpos'}),
    'pgs_scalar':
        Stage('standalone', reason='scalar PGS kernel on caller-given row ports, which no step supplies; its '
                                   'reciprocal helpers run inside the kernels of the PGS step (pgs_solve, '
                                   'pgs_mixed_history) and of its variants (pgs_clutch, pgs_patch, ...)'),
    'pgs_shard_layout':
        Stage('tool', reads={'sim': 'sim'}, constants=('ids', 'G', 'batch'), entry=pgs_shard_layout.run),
    'pgs_split_impulse':
        Stage('after', reads={'sim': 'sim', 'efc_J': 'data.efc_J', 'efc_pos': 'data.efc_pos',
                              'efc_margin': 'data.efc_margin', 'efc_active': 'data.efc_active', 'qLD': 'data.qLD',
                              'qLDiagInv': 'data.qLDiagInv', 'qpos': 'data.qpos', 'qvel': 'data.qvel'},
              constants=('slop', 'beta', 'max_speed', 'iterations'), entry=pgs_split_impulse.run,
              writes={'qpos': 'data.qpos'}),
    'postconstraint_load_ports':
        Stage('standalone', reason='host table of the loads rne_postconstraint reads; no step builds it (the step runs '
                                   'rne_postconstraint)'),
    'postconstraint_tree':
        Stage('standalone', reason='host traversal tables of the post-constraint pass; no step builds them (the step '
                                   'runs rne_postconstraint)'),
    'postconstraint_wrench_frames':
        Stage('standalone', reason='host wrench-frame bindings of the post-constraint loads; no step builds them (the '
                                   'step runs rne_postconstraint)'),
    'sleep_constraint_target':
        Stage('before', reads={'body_island': 'state.sleep_body_island', 'quiet_time': 'state.sleep_quiet_time',
                               'sleeping': 'state.sleep_sleeping', 'edges': 'state.sleep_edges',
                               'valid': 'state.sleep_valid', 'wake_request': 'state.sleep_wake_request',
                               'target_id': 'state.sleep_target_id', 'target_body': 'state.sleep_target_body',
                               'target_position': 'state.sleep_target_position',
                               'target_velocity': 'state.sleep_target_velocity',
                               'target_enabled': 'state.sleep_target_enabled',
                               'history_id': 'state.sleep_target_history_id',
                               'history_body': 'state.sleep_target_history_body',
                               'history_position': 'state.sleep_target_history_position',
                               'history_velocity': 'state.sleep_target_history_velocity',
                               'history_enabled': 'state.sleep_target_history_enabled', 'device': 'device'},
              entry=sleep_constraint_target.entry,
              writes={'wake_request': 'state.sleep_wake_request', 'quiet_time': 'state.sleep_quiet_time',
                      'history_id': 'state.sleep_target_history_id',
                      'history_body': 'state.sleep_target_history_body',
                      'history_position': 'state.sleep_target_history_position',
                      'history_velocity': 'state.sleep_target_history_velocity',
                      'history_enabled': 'state.sleep_target_history_enabled'}),
    'sleep_gravity_change':
        Stage('before', reads={'xpos': 'state.sleep_xpos', 'xquat': 'state.sleep_xquat', 'qvel': 'state.sleep_qvel',
                               'qacc_warmstart': 'state.sleep_qacc_warmstart', 'sleeping': 'state.sleep_sleeping',
                               'quiet_time': 'state.sleep_quiet_time', 'body_island': 'state.sleep_body_island',
                               'edges': 'state.sleep_edges', 'valid': 'state.sleep_valid',
                               'inv_mass': 'state.sleep_inv_mass', 'fixed': 'state.sleep_fixed',
                               'reset': 'state.sleep_reset', 'wake_request': 'state.sleep_wake_request',
                               'gravity': 'state.sleep_gravity', 'previous_gravity': 'state.sleep_previous_gravity',
                               'device': 'device'},
              entry=sleep_gravity_change.entry,
              writes={'qvel': 'state.sleep_qvel', 'qacc_warmstart': 'state.sleep_qacc_warmstart',
                      'quiet_time': 'state.sleep_quiet_time', 'wake_request': 'state.sleep_wake_request',
                      'previous_gravity': 'state.sleep_previous_gravity', 'load': 'state.sleep_load'}),
    'sleep_island_remap':
        Stage('standalone', reason='rebuilds sleep islands from the current edges inside other sleep operators: the '
                                   'reference of sleep_constraint_target (a before term) and sleep_kinematic_wake '
                                   '(the sleep advance) and the kernels of loop_sleep_transition and '
                                   'sleep_after_noslip call it; it has no stage of its own'),
    'sleep_mass_change':
        Stage('tool', reads={'sim': 'sim', 'body_island': 'state.sleep_body_island', 'fixed': 'state.sleep_fixed',
                             'quiet_time': 'state.sleep_quiet_time', 'sleeping': 'state.sleep_sleeping',
                             'xpos': 'state.sleep_xpos', 'xquat': 'state.sleep_xquat', 'qvel': 'state.sleep_qvel',
                             'inv_mass': 'state.sleep_inv_mass', 'inv_inertia': 'state.sleep_inv_inertia'},
              constants=('selected', 'new_mass', 'new_ipos', 'new_inertia', 'preserve_momentum'),
              entry=sleep_mass_change.run),
    'sleep_moving_frame':
        Stage('before', reads={'xpos': 'state.sleep_xpos', 'xquat': 'state.sleep_xquat', 'qvel': 'state.sleep_qvel',
                               'qacc_warmstart': 'state.sleep_qacc_warmstart', 'sleeping': 'state.sleep_sleeping',
                               'body_island': 'state.sleep_body_island', 'support_xpos': 'state.sleep_support_xpos',
                               'support_xquat': 'state.sleep_support_xquat',
                               'xfrc_applied': 'state.sleep_xfrc_applied', 'wake_request': 'state.sleep_wake_request',
                               'support': 'state.sleep_frame_support', 'previous': 'state.sleep_frame_previous',
                               'pose': 'state.sleep_frame_pose', 'twist': 'state.sleep_frame_twist',
                               'captured': 'state.sleep_frame_captured',
                               'support_twist': 'state.sleep_frame_support_twist', 'opt': 'model.opt',
                               'device': 'device'},
              constants=('linear_limit', 'angular_limit', 'acceleration_limit', 'angular_acceleration_limit'),
              entry=sleep_moving_frame.entry,
              writes={'xpos': 'state.sleep_xpos', 'xquat': 'state.sleep_xquat', 'qvel': 'state.sleep_qvel',
                      'qacc_warmstart': 'state.sleep_qacc_warmstart', 'sleeping': 'state.sleep_sleeping',
                      'wake_request': 'state.sleep_wake_request', 'previous': 'state.sleep_frame_previous',
                      'pose': 'state.sleep_frame_pose', 'twist': 'state.sleep_frame_twist',
                      'captured': 'state.sleep_frame_captured',
                      'support_twist': 'state.sleep_frame_support_twist'}),
    'sleep_reset_history':
        Stage('tool', reads={'sim': 'sim', 'xpos': 'state.sleep_xpos', 'xquat': 'state.sleep_xquat',
                             'qvel': 'state.sleep_qvel', 'qacc_warmstart': 'state.sleep_qacc_warmstart',
                             'sleeping': 'state.sleep_sleeping', 'body_island': 'state.sleep_body_island',
                             'quiet_time': 'state.sleep_quiet_time', 'wake_request': 'state.sleep_wake_request',
                             'edges': 'state.sleep_edges', 'valid': 'state.sleep_valid', 'flags': 'state.sleep_flags'},
              constants=('env_ids', 'body_reset', 'target_xpos', 'target_xquat', 'target_qvel'),
              entry=sleep_reset_history.run),
    'sleep_restart':
        Stage('tool', reads={'sim': 'sim'}, constants=('archive', 'body_ids', 'src_ids', 'dst_ids'),
              entry=sleep_restart.run),
    'sleep_shard_layout':
        Stage('tool', reads={'sim': 'sim'}, constants=('before', 'after'), entry=sleep_shard_layout.run),
    'sleep_state_write':
        Stage('tool', reads={'sim': 'sim', 'xpos': 'state.sleep_xpos', 'xquat': 'state.sleep_xquat',
                             'qvel': 'state.sleep_qvel', 'qacc_warmstart': 'state.sleep_qacc_warmstart',
                             'sleeping': 'state.sleep_sleeping', 'quiet_time': 'state.sleep_quiet_time',
                             'fixed': 'state.sleep_fixed', 'edges': 'state.sleep_edges', 'valid': 'state.sleep_valid',
                             'qacc': 'state.sleep_qacc'},
              constants=('selected', 'pose', 'orientation', 'twist', 'record_valid', 'acceleration'),
              entry=sleep_state_write.run),
    'sleep_support_loss':
        Stage('before', reads={'fixed': 'state.sleep_fixed', 'sleeping': 'state.sleep_sleeping',
                               'quiet_time': 'state.sleep_quiet_time', 'wake_request': 'state.sleep_wake_request',
                               'contact_id': 'state.sleep_contact_id', 'body': 'state.sleep_contact_body',
                               'valid': 'state.sleep_contact_valid', 'normal': 'state.sleep_contact_normal',
                               'force': 'state.sleep_contact_force',
                               'support_contact_id': 'state.sleep_support_contact_id',
                               'support_edges': 'state.sleep_support_edges',
                               'support_valid': 'state.sleep_support_valid', 'device': 'device'},
              constants=('up', 'min_alignment', 'min_force'), entry=sleep_support_loss.entry,
              writes={'wake_request': 'state.sleep_wake_request', 'quiet_time': 'state.sleep_quiet_time',
                      'support_contact_id': 'state.sleep_support_contact_id',
                      'support_edges': 'state.sleep_support_edges', 'support_valid': 'state.sleep_support_valid'}),
    'sleep_wake_receipt':
        Stage('tool', reads={'sim': 'sim'},
              constants=('step', 'events', 'receipt', 'env_id', 'body_id', 'staged', 'completed'),
              entry=sleep_wake_receipt.run),
    'solver_build_options':
        Stage('standalone', reason='build-time option record of a resident line search; no step builds that search'),
    'solver_island_binding':
        Stage('standalone', reason='index contract and checks of resident island snapshots; no step builds those '
                                   'snapshots'),
    'solver_row_groups':
        Stage('standalone', reason='row spans per constraint object or contact slot; the noslip_shard_layout tool '
                                   'computes them when it needs them, and the operator has no stage of its own'),
    'solver_workspace_shapes':
        Stage('standalone', reason='per-environment solver interface shapes; no step reads them'),
    'tgs_joint_motor_budget':
        Stage('before', reads={'sim': 'sim', 'qpos': 'data.qpos', 'qvel': 'data.qvel', 'qLD': 'data.qLD',
                               'qLDiagInv': 'data.qLDiagInv'},
              constants=('joints', 'target_pos', 'target_speed', 'kp', 'kd', 'max_force', 'substeps', 'iterations'),
              entry=tgs_joint_motor_budget.run, writes={'qvel': 'data.qvel'}),
    'tgs_polynomial_joint':
        Stage('before', reads={'sim': 'sim', 'qpos': 'data.qpos', 'qvel': 'data.qvel', 'eq_active': 'data.eq_active',
                               'qLD': 'data.qLD', 'qLDiagInv': 'data.qLDiagInv'},
              constants=('substeps', 'iterations'), entry=tgs_polynomial_joint.run, writes={'qvel': 'data.qvel'}),
    'tgs_restart':
        Stage('tool', reads={'sim': 'sim'}, constants=('archive',), entry=tgs_restart.run),
    'tgs_transmission_limit':
        Stage('before', reads={'sim': 'sim', 'actuator_length': 'data.actuator_length',
                               'actuator_moment': 'data.actuator_moment', 'qvel': 'data.qvel', 'qLD': 'data.qLD',
                               'qLDiagInv': 'data.qLDiagInv'},
              constants=('lower', 'upper', 'substeps', 'iterations'), entry=tgs_transmission_limit.run,
              writes={'qvel': 'data.qvel'}),
}

TERM_STATE = {
    # Terms: the nested Sleep field that declares the state the term reads.
    'island_impulse_wake': ('sleep.contacts',),
    'sleep_constraint_target': ('sleep.targets',),
    'sleep_gravity_change': ('sleep.gravity',),
    'sleep_moving_frame': ('sleep.supports',),
    'sleep_support_loss': ('sleep.contacts',),
    # Step rows: the other Options fields the row's own selection needs (Options refuses it without them), with
    # the one value that works written in: method='pgs' for the PGS variants, method='tgs' for the TGS variants,
    # sleep=Sleep(..., bodies=...) for noslip_sleep; noslip_iterations (any positive count) for the NoSlip variants.
    'noslip_anchor_history': ('noslip_iterations',),
    'noslip_conveyor': ('noslip_iterations',),
    'noslip_patch_motion': ('noslip_iterations',),
    'noslip_sleep': ('noslip_iterations', 'sleep=Sleep(..., bodies=...)'),
    'noslip_spin_budget': ('noslip_iterations',),
    'noslip_sweep': ('noslip_iterations',),
    'pgs_anisotropic': ("method='pgs'",),
    'pgs_clutch': ("method='pgs'",),
    'pgs_color_sweep': ("method='pgs'",),
    'pgs_compliant_joint': ("method='pgs'",),
    'pgs_coupled_sweep': ("method='pgs'",),
    'pgs_island_step': ("method='pgs'",),
    'pgs_island_transfer': ("method='pgs'",),
    'pgs_joint_block': ("method='pgs'",),
    'pgs_joint_contact': ("method='pgs'",),
    'pgs_joint_dry_friction': ("method='pgs'",),
    'pgs_joint_rows': ("method='pgs'",),
    'pgs_motor_limit': ("method='pgs'",),
    'pgs_normal_patch': ("method='pgs'",),
    'pgs_patch': ("method='pgs'",),
    'pgs_patch_transfer': ("method='pgs'",),
    'pgs_polynomial_joint': ("method='pgs'",),
    'pgs_tendon_coupling': ("method='pgs'",),
    'pgs_tendon_rows': ("method='pgs'",),
    'sleep_after_noslip': ('noslip_iterations',),
    'tgs_active_rows': ("method='tgs'",),
    'tgs_compliance': ("method='tgs'",),
    'tgs_distance_range': ("method='tgs'",),
    'tgs_dynamic_islands': ("method='tgs'",),
    'tgs_frame_transport': ("method='tgs'",),
    'tgs_frame_warmstart': ("method='tgs'",),
    'tgs_history_timestep': ("method='tgs'",),
    'tgs_joint_loss': ("method='tgs'",),
    'tgs_rotational_friction': ("method='tgs'",),
    'tgs_stick': ("method='tgs'",),
}
"""Options fields a row needs, by operator. A term row lists the fields that declare the state it reads, a
nested field as a dotted path (``'sleep.contacts'`` is ``sleep=Sleep(..., contacts=...)``). A step row lists
the fields its own option needs besides itself: a field that takes one value only is written with it, as
the call gives it (``"method='pgs'"``: ``pgs_contact`` needs ``method="pgs"``), any other one by its name
(``'noslip_iterations'``). The refusal of a step row named in ``terms`` and the operator catalogue print an
entry that holds ``=`` as it is and a bare name as ``<name>=...``."""

_METHODS = ('newton', 'cg', 'pgs', 'tgs')
_PGS = {
    'pgs_contact': {
        'anisotropic': ('contact', 'pgs_anisotropic', pgs_anisotropic),
        'color_sweep': ('contact', 'pgs_color_sweep', pgs_color_sweep),
        'normal_patch': ('contact', 'pgs_normal_patch', pgs_normal_patch),
        'patch': ('contact', 'pgs_normal_patch, pgs_patch', pgs_patch),
    },
    'pgs_warmstart': {'patch_transfer': ('warmstart', 'pgs_patch_transfer', pgs_patch_transfer)},
    'pgs_solve': {
        'island_step': ('solve', 'pgs_island_step', pgs_island_step),
        'joint_contact': ('solve', 'pgs_joint_contact', pgs_joint_contact),
        'island_transfer': ('solve', 'pgs_island_transfer', pgs_island_transfer),
    },
}
_ROWS = {
    'coupled_sweep': ('pgs_coupled_sweep', pgs_coupled_sweep),
    'dry_friction': ('pgs_joint_dry_friction', pgs_joint_dry_friction),
    'polynomial_joint': ('pgs_polynomial_joint', pgs_polynomial_joint),
    'tendon_coupling': ('pgs_tendon_coupling', pgs_tendon_coupling),
    'tendon_rows': ('pgs_tendon_rows', pgs_tendon_rows),
    'compliant_joint': ('pgs_compliant_joint', pgs_compliant_joint),
    'joint_block': ('pgs_joint_block', pgs_joint_block),
    'joint_rows': ('pgs_joint_rows', pgs_joint_rows),
}
_BETA = ('polynomial_joint', 'tendon_coupling', 'tendon_rows')
_NOSLIP = {
    'sweep': ('noslip_sweep', noslip_sweep),
    'spin_budget': ('noslip_spin_budget', noslip_spin_budget),
    'anchor_history': ('noslip_anchor_history', noslip_anchor_history),
    'patch_motion': ('noslip_patch_motion', noslip_patch_motion),
    'sleep': ('noslip_sleep', noslip_sleep),
}
_TGS_CONTACT = {
    'active_rows': ('tgs_active_rows', tgs_active_rows),
    'compliance': ('tgs_compliance', tgs_compliance),
    'dynamic_islands': ('tgs_dynamic_islands', tgs_dynamic_islands),
    'history_timestep': ('tgs_history_timestep', tgs_history_timestep),
}
_TGS_FRICTION = {
    'frame_transport': ('tgs_frame_transport', tgs_frame_transport),
    'stick': ('tgs_stick', tgs_stick),
}
_SOLVERS = {'newton': SolverType.NEWTON, 'cg': SolverType.CG}
_DECISIONS = ('speed', 'hysteresis', 'island_energy', 'impulse_memory')
_SOURCES = ('advance', 'noslip')
_WAKES = ('force', 'excitation')
_KINDS = {'int': np.int32, 'bool': np.bool_, 'uint32': np.uint32, 'uint64': np.uint64}


@dataclass(frozen=True)
class Sleep:
    """Maximal-coordinate sleep advance: static capacities, thresholds and initial arrays.

    nbody, nedge, nsupport, nattachment   capacities of the sleep bodies, edges, supports and attachments.
    linear_threshold, angular_threshold   speeds below which a body counts as quiet.
    sleep_duration                        quiet time after which an island sleeps.
    initial                               initial arrays by unprefixed input name (``xquat``, ``edges``, ...).
    decision                              the island sleep decision: ``"speed"`` (island_sleep_update),
                                          ``"hysteresis"`` (sleep_hysteresis over a ring of recent activity,
                                          set ``hysteresis``; extra state ``sleep_ring_*``),
                                          ``"island_energy"`` (sleep_island_energy: kinetic energy per unit
                                          mass of each island, set ``energy``) or ``"impulse_memory"``
                                          (sleep_impulse_memory: decaying memory of the contact impulses
                                          of ``sleep_contact_*``, set ``memory`` and ``contacts``; extra
                                          state ``sleep_memory_activity``).
    wake                                  what an applied wrench wakes: ``"force"`` (any nonzero
                                          ``xfrc_applied``) or ``"excitation"`` (sleep_excitation: a load
                                          above limits, with decaying memory; set ``excitation``; extra
                                          state ``sleep_activity_*``).
    hysteresis, energy, excitation, memory
                                          a :class:`SleepHysteresis`, :class:`SleepEnergyLimits`,
                                          :class:`SleepExcitation` or :class:`SleepImpulseMemory` for the
                                          choices above.
    joints                                a :class:`SleepJoints` table: loop_sleep_transition builds the
                                          edges from declared joints every frame (no ``edges``/``valid``
                                          inputs; ``nedge`` counts distinct joint ids; extra state
                                          ``sleep_joint_*``, ``sleep_loop_active``); only with the default
                                          decision and wake.
    supports                              (nbody,) support index of each body (-1: none), needed by the term
                                          sleep_moving_frame (extra state ``sleep_frame_*``).
    contacts                              capacity of the contact slots between sleep bodies, inputs
                                          ``sleep_contact_*`` written by the caller (ids, body pairs,
                                          validity, normals, normal forces, applied impulses, arms,
                                          frames) and history ``sleep_support_*``; needed by the terms
                                          island_impulse_wake and sleep_support_loss.
    targets                               capacity of the constraint target slots, inputs
                                          ``sleep_target_*`` written by the caller and history
                                          ``sleep_target_history_*``; needed by the term
                                          sleep_constraint_target.
    gravity                               True keeps the gravity field as state ``sleep_gravity``
                                          (writable, initially the model's gravity) with
                                          ``sleep_previous_gravity`` and ``sleep_load``; needed by the term
                                          sleep_gravity_change.
    bodies                                (nbody,) model body of each sleep body (-1: none), for
                                          ``Options(noslip="sleep")`` (noslip_sleep) and ``source="noslip"``.
    source                                where the sleep decision takes the bodies' velocities:
                                          ``"advance"`` (their own) or ``"noslip"`` (sleep_after_noslip:
                                          the mapped model bodies' velocities after the NoSlip pass, with
                                          ``Options(noslip_iterations=n)``; only with the default decision,
                                          wake and no ``joints``).

    Any of the choices after ``initial`` runs on the host, on ``device="cpu"`` or ``"simulator"``.
    """

    nbody: int
    linear_threshold: float
    angular_threshold: float
    sleep_duration: float
    nedge: int = 0
    nsupport: int = 0
    nattachment: int = 0
    initial: Mapping = field(default_factory=dict)
    decision: str = 'speed'
    wake: str = 'force'
    hysteresis: 'SleepHysteresis | None' = None
    energy: 'SleepEnergyLimits | None' = None
    excitation: 'SleepExcitation | None' = None
    joints: 'SleepJoints | None' = None
    supports: object = None
    memory: 'SleepImpulseMemory | None' = None
    contacts: int = 0
    targets: int = 0
    gravity: bool = False
    bodies: object = None
    source: str = 'advance'

    def __post_init__(self):
        for name, value, choices in (('decision', self.decision, _DECISIONS), ('wake', self.wake, _WAKES),
                                     ('source', self.source, _SOURCES)):
            if value not in choices:
                raise OptionsError(f'solver Options.sleep: {name} {value!r}; expected one of {", ".join(choices)}')
        for setting, kind, needed in (('hysteresis', SleepHysteresis, self.decision == 'hysteresis'),
                                      ('energy', SleepEnergyLimits, self.decision == 'island_energy'),
                                      ('excitation', SleepExcitation, self.wake == 'excitation'),
                                      ('memory', SleepImpulseMemory, self.decision == 'impulse_memory')):
            value = getattr(self, setting)
            if needed and not isinstance(value, kind):
                raise OptionsError(f'solver Options.sleep: this choice needs {setting}={kind.__name__}(...)')
            if not needed and value is not None:
                raise OptionsError(f'solver Options.sleep: {setting} is used only by its decision or wake choice')
        if self.decision == 'hysteresis' and not (self.linear_threshold > 0 and self.angular_threshold > 0):
            raise OptionsError('solver Options.sleep: decision "hysteresis" measures speed relative to positive '
                               'linear_threshold and angular_threshold')
        if self.joints is not None:
            if not isinstance(self.joints, SleepJoints):
                raise InvalidTypeError('solver Options.sleep: joints must be SleepJoints')
            if self.decision != 'speed' or self.wake != 'force':
                raise OptionsError('solver Options.sleep: joints (loop_sleep_transition) runs the whole sleep step '
                                   'with the '
                                   'speed decision and force wake; leave decision and wake at their defaults')
            if {'edges', 'valid'} & set(self.initial):
                raise OptionsError('solver Options.sleep: joints replace the edges and valid inputs; do not give them')
            if self.nedge != len(np.unique(self.joints.joint_id)):
                raise OptionsError('solver Options.sleep: with joints, nedge is the number of distinct joint ids')
            if np.any(self.joints.body_id >= self.nbody):
                raise OptionsError('solver Options.sleep: joints name bodies beyond nbody')
        if self.supports is not None:
            supports = np.array(self.supports)
            if (self.nsupport < 1 or supports.shape != (self.nbody,) or supports.dtype.kind not in 'iu'
                    or np.any(supports < -1) or np.any(supports >= self.nsupport)):
                raise OptionsError('solver Options.sleep: supports is a (nbody,) list of support indices below '
                                   'nsupport '
                                   '(at least 1), or -1')
            object.__setattr__(self, 'supports', supports.astype(np.int32))
        self._check_links()

    def _check_links(self):
        for name in ('contacts', 'targets'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise OptionsError(f'solver Options.sleep: {name} is a nonnegative slot count')
        if not isinstance(self.gravity, bool):
            raise InvalidTypeError('solver Options.sleep: gravity is True or False')
        if self.decision == 'impulse_memory' and not self.contacts:
            raise OptionsError('solver Options.sleep: decision "impulse_memory" counts the impulses of the contact '
                               'slots; '
                               'set contacts')
        if self.bodies is not None:
            bodies = np.array(self.bodies)
            mapped = bodies[bodies >= 0] if bodies.ndim == 1 else bodies
            if (bodies.shape != (self.nbody,) or bodies.dtype.kind not in 'iu' or np.any(bodies < -1)
                    or not len(mapped) or len(np.unique(mapped)) != len(mapped)):
                raise OptionsError('solver Options.sleep: bodies is a (nbody,) list of distinct model body ids, or '
                                   '-1, with '
                                   'at least one body')
            object.__setattr__(self, 'bodies', bodies.astype(np.intp))
        if self.source == 'noslip':
            if self.bodies is None:
                raise OptionsError('solver Options.sleep: source "noslip" takes the velocities of the model bodies; '
                                   'set bodies')
            if self.decision != 'speed' or self.wake != 'force' or self.joints is not None:
                raise OptionsError('solver Options.sleep: source "noslip" runs the sleep step with the speed decision '
                                   'and '
                                   'force wake; leave decision, wake and joints at their defaults')

    def _variant(self):
        return (self.decision != 'speed' or self.wake != 'force' or self.joints is not None
                or self.supports is not None or bool(self.contacts) or bool(self.targets) or self.gravity
                or self.source != 'advance')


@dataclass(frozen=True)
class SleepHysteresis:
    """Settings of ``Sleep(decision="hysteresis")`` (sleep_hysteresis).

    capacity         frames kept in each island's ring of activity samples.
    enter_threshold  an island falls asleep after its duration-weighted mean activity has stayed at or below
                     this for ``sleep_duration``; activity is a body's speed relative to the thresholds,
                     max(|v| / linear_threshold, |w| / angular_threshold).
    exit_threshold   a sleeping island wakes after the mean has stayed at or above this for ``exit_duration``
                     (greater than ``enter_threshold``).
    exit_duration    nonnegative.
    """

    capacity: int
    enter_threshold: float = 1.0
    exit_threshold: float = 2.0
    exit_duration: float = 0.0

    def __post_init__(self):
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, (int, np.integer)) or self.capacity < 1:
            raise OptionsError('solver Options.sleep: hysteresis capacity is a positive frame count')
        values = (self.enter_threshold, self.exit_threshold, self.exit_duration)
        if not np.isfinite(values).all() or min(values) < 0 or self.enter_threshold >= self.exit_threshold:
            raise OptionsError('solver Options.sleep: hysteresis needs finite 0 <= enter_threshold < exit_threshold '
                               'and '
                               'a nonnegative exit_duration')


@dataclass(frozen=True)
class SleepEnergyLimits:
    """Settings of ``Sleep(decision="island_energy")`` (sleep_island_energy).

    activity_threshold      largest kinetic energy per unit mass of a quiet island.
    max_activity_threshold  largest kinetic energy per unit mass of any body of a quiet island (infinity: none).
    """

    activity_threshold: float
    max_activity_threshold: float = np.inf

    def __post_init__(self):
        if not np.isfinite(self.activity_threshold) or self.activity_threshold < 0 or not (
                self.max_activity_threshold >= 0):
            raise OptionsError('solver Options.sleep: energy thresholds are nonnegative, the first one finite')


@dataclass(frozen=True)
class SleepExcitation:
    """Settings of ``Sleep(wake="excitation")`` (sleep_excitation).

    single_limit       a frame's island load (summed norms of the velocity changes of its wrenches) that
                       wakes a sleeping island.
    accumulated_limit  load plus ``decay`` times the remembered load that wakes it.
    decay              in [0, 1].
    """

    single_limit: float
    accumulated_limit: float
    decay: float

    def __post_init__(self):
        values = (self.single_limit, self.accumulated_limit, self.decay)
        if (not np.isfinite(values).all() or min(self.single_limit, self.accumulated_limit) <= 0
                or not 0 <= self.decay <= 1):
            raise OptionsError('solver Options.sleep: excitation needs positive finite limits and decay in [0, 1]')


@dataclass(frozen=True)
class SleepImpulseMemory:
    """Settings of ``Sleep(decision="impulse_memory")`` (sleep_impulse_memory).

    decay_rate         rate of the exponential decay of each body's remembered impulse (per second).
    single_limit       a frame's island impulse that wakes the island.
    accumulated_limit  the island's remembered impulse that wakes it.
    quiet_limit        largest remembered impulse of an island whose clock runs (below
                       ``accumulated_limit``); it sleeps after ``sleep_duration``.
    """

    decay_rate: float
    single_limit: float
    accumulated_limit: float
    quiet_limit: float = 0.0

    def __post_init__(self):
        values = (self.decay_rate, self.single_limit, self.accumulated_limit, self.quiet_limit)
        if (not np.isfinite(values).all() or min(values) < 0 or min(self.single_limit, self.accumulated_limit) <= 0
                or self.quiet_limit >= self.accumulated_limit):
            raise OptionsError('solver Options.sleep: impulse memory needs finite nonnegative values, positive limits '
                               'and '
                               'quiet_limit below accumulated_limit')


@dataclass(frozen=True)
class SleepJoints:
    """Joint declarations of ``Sleep(joints=...)`` (loop_sleep_transition).

    joint_id  (D,) joint id of each declaration; a repeated id repeats the same body pair.
    body_id   (D,2) sleep bodies the joint links.
    resident  (D,) or scalar: the joint always links its bodies.
    enabled   (D,) or scalar initial switch of a switchable joint (state ``sleep_joint_enabled``, writable).
    """

    joint_id: object
    body_id: object
    resident: object = False
    enabled: object = False

    def __post_init__(self):
        ids, pairs = np.array(self.joint_id), np.array(self.body_id)
        if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu' or pairs.shape != (len(ids), 2) or (
                pairs.dtype.kind not in 'iu' or np.any(pairs < 0) or np.any(pairs[:, 0] == pairs[:, 1])):
            raise OptionsError('solver Options.sleep: joints need (D,) integer ids and (D,2) distinct nonnegative '
                               'bodies')
        count = (len(ids),)
        object.__setattr__(self, 'joint_id', ids.astype(np.int32))
        object.__setattr__(self, 'body_id', pairs.astype(np.int32))
        object.__setattr__(self, 'resident', _table('joints resident', self.resident, count, np.bool_, 'sleep'))
        object.__setattr__(self, 'enabled', _table('joints enabled', self.enabled, count, np.bool_, 'sleep'))


def _table(name, value, shape, dtype, field=None):
    array = np.array(value, dtype=dtype)
    if array.ndim == 0 and len(shape) == 1:
        array = np.full(shape, array)
    if array.shape != shape:
        raise OptionsError(f'solver Options.{field or name.split()[0]}: {name} has shape {array.shape}; expected '
                           f'{shape}')
    if array.dtype.kind == 'f' and not np.isfinite(array).all():
        raise OptionsError(f'solver Options.{field or name.split()[0]}: {name} must be finite')
    return array


@dataclass(frozen=True)
class Clutches:
    """Torque-limited couplings between pairs of DOFs, solved by pgs_clutch with ``method="pgs"``.

    shafts        (K,2) DOF indices a, b; clutch k drives qvel[a] - ratio[k] * qvel[b] toward zero.
    ratio         (K,) gear ratios.
    torque_limit  (K,) largest torque at DOF a (nonnegative).
    engagement    (K,) or scalar initial engagement in [0, 1] (state ``pgs_clutch_engagement``).
    """

    shafts: object
    ratio: object
    torque_limit: object
    engagement: object = 1.0

    def __post_init__(self):
        shafts = np.array(self.shafts)
        if shafts.ndim != 2 or shafts.shape[1] != 2 or not len(shafts) or shafts.dtype.kind not in 'iu':
            raise OptionsError('solver Options.clutches: clutches shafts is a (K,2) table of DOF indices, K at least 1')
        if np.any(shafts < 0) or np.any(shafts[:, 0] == shafts[:, 1]):
            raise OptionsError('solver Options.clutches: each clutch couples two distinct nonnegative DOF indices')
        count = (len(shafts),)
        object.__setattr__(self, 'shafts', shafts.astype(np.intp))
        object.__setattr__(self, 'ratio', _table('clutches ratio', self.ratio, count, np.float64))
        object.__setattr__(self, 'torque_limit', _table('clutches torque_limit', self.torque_limit, count, np.float64))
        object.__setattr__(self, 'engagement', _table('clutches engagement', self.engagement, count, np.float64))
        if np.any(self.torque_limit < 0):
            raise OptionsError('solver Options.clutches: clutches torque_limit must be nonnegative')


@dataclass(frozen=True)
class Motors:
    """Torque-capped velocity motors on hinge and slide DOFs, solved by pgs_motor_limit with ``method="pgs"``.

    axes          (M,) DOF index of each motor; the stops of a limited joint's range act on its axis.
    target        (M,) or scalar initial target speed (state ``pgs_motor_target``).
    torque_limit  (M,) largest motor torque or force (nonnegative).
    enabled       (M,) or scalar initial switch (state ``pgs_motor_enabled``).
    """

    axes: object
    target: object
    torque_limit: object
    enabled: object = True

    def __post_init__(self):
        axes = np.array(self.axes)
        if axes.ndim != 1 or not len(axes) or axes.dtype.kind not in 'iu' or np.any(axes < 0):
            raise OptionsError('solver Options.motors: motors axes is a (M,) list of DOF indices, M at least 1')
        count = (len(axes),)
        object.__setattr__(self, 'axes', axes.astype(np.intp))
        object.__setattr__(self, 'target', _table('motors target', self.target, count, np.float64))
        object.__setattr__(self, 'torque_limit', _table('motors torque_limit', self.torque_limit, count, np.float64))
        object.__setattr__(self, 'enabled', _table('motors enabled', self.enabled, count, np.bool_))
        if np.any(self.torque_limit < 0):
            raise OptionsError('solver Options.motors: motors torque_limit must be nonnegative')


@dataclass(frozen=True)
class DistancePairs:
    """Distance ranges between two body anchors, solved by tgs_distance_range with ``method="tgs"``.

    bodies        (P,2) model body ids of the two ends (0 is the world).
    anchors       (P,2,3) anchor of each end in its body's frame, relative to the body origin.
    lower, upper  (P,) or scalar initial bounds, 0 <= lower <= upper (equal bounds: a rod); state
                  ``tgs_distance_range``, writable with ``tgs_distance_body`` and ``tgs_distance_anchor``.
    beta          fraction of a bound's violation removed per substep.
    max_impulse   largest impulse magnitude per substep (nonnegative).
    """

    bodies: object
    anchors: object
    lower: object
    upper: object
    beta: float = 1.0
    max_impulse: float = np.inf

    def __post_init__(self):
        bodies = np.array(self.bodies)
        if bodies.ndim != 2 or bodies.shape[1] != 2 or not len(bodies) or bodies.dtype.kind not in 'iu':
            raise OptionsError('solver Options.distance_pairs: distance_pairs bodies is a (P,2) table of body ids, P '
                               'at least 1')
        if np.any(bodies < 0) or np.any(bodies[:, 0] == bodies[:, 1]):
            raise OptionsError('solver Options.distance_pairs: each distance pair joins two distinct bodies')
        count = (len(bodies),)
        object.__setattr__(self, 'bodies', bodies.astype(np.int32))
        object.__setattr__(self, 'anchors', _table('distance_pairs anchors', self.anchors, (*count, 2, 3), np.float64))
        object.__setattr__(self, 'lower', _table('distance_pairs lower', self.lower, count, np.float64))
        object.__setattr__(self, 'upper', _table('distance_pairs upper', self.upper, count, np.float64))
        if np.any(self.lower < 0) or np.any(self.lower > self.upper):
            raise OptionsError('solver Options.distance_pairs: distance_pairs need 0 <= lower <= upper')
        if not np.isfinite(self.beta) or self.beta < 0 or not self.max_impulse >= 0:
            raise OptionsError('solver Options.distance_pairs: distance_pairs beta is finite and nonnegative, '
                               'max_impulse nonnegative')


@dataclass(frozen=True)
class Options:
    """Constraint-solver options.

    method             None keeps the model's solver; ``"newton"`` or ``"cg"`` replaces it; ``"pgs"``
                       declares fixed-round PGS; ``"tgs"`` declares TGS as solver and integrator. The island
                       flag stays the model's: a Newton model with islands on (the MuJoCo default) solves
                       island by island (newton_islands), and CG runs only on a model that disables islands
                       (``<flag island="disable"/>``, or ``mujoco.mjtDisableBit.mjDSBL_ISLAND`` on an
                       ``MjSpec``); with islands on the step plan refuses CG. PGS and TGS follow the
                       per-environment body records (``ns.rigid.Options(body_override=...)``,
                       ``ns.randomize.Options(mass=..., com=..., shape=...)``) on every device: the host
                       forms on ``"cpu"`` (and the host variants on ``"simulator"``), the pgs_solve and TGS
                       kernels on ``"simulator"`` and the resident programs on ``"trainium"``. All of them
                       fill the row forces ``efc_force`` (impulse / dt in the row encoding of the model's
                       cone; TGS: contacts and slide limits, spin and rolling rows zero; PGS: every row
                       unless ``pgs_solve`` replaces the whole solve), so touch, contact, force and torque
                       sensors, ``contact_report`` and the row queries read them; ``pgs_solve`` leaves
                       the rows at zero and is refused next to those sensors.
    iterations         TGS iterations with ``method="tgs"``; otherwise the model's iteration budget. A
                       nonnegative integer (0 runs no solver rounds; TGS needs at least 1).
    substeps, restitution, threshold, load_steps
                       TGS settings, only with ``method="tgs"``. load_steps apply xfrc_applied at resident
                       substeps and run on device ``"trainium"`` only.
    noslip_iterations  a positive count runs that many NoSlip iterations after the Newton solve; the
                       model must already disable islands and use Newton (or set ``method="newton"``).
    cone_groups        True replaces the Newton or CG solve by the cone-group solve; the model must
                       already disable islands. The rows then carry the fixed keys of the model's row
                       layout, contact slots included: ``sim.read("efc_type", "efc_id")`` returns the
                       contact keys too, and a reset keeps them on every device.
    newton_resident    True, on device ``"trainium"`` only, replaces the Newton solve (solve_newton) by
                       newton_resident_plan: the resident plan of the whole Newton solve, one group of G=1
                       leaves, runs on the device in its place and writes the same fields. The model must
                       use Newton (or set ``method="newton"``) and disable islands; refused on ``"cpu"``
                       and ``"simulator"``, which keep solve_newton.
    sleep             a :class:`Sleep` advance of maximal-coordinate bodies; with ``noslip_iterations``
                       only for ``noslip="sleep"`` or ``Sleep(source="noslip")``.
    terms              operator names (or ``ops.Use`` values with their constants) of the ``before``,
                       ``after`` and ``reset`` rows of ``OPERATORS`` to run with every step or after a
                       reset, in the order given. Before the step: tgs_joint_motor_budget,
                       tgs_polynomial_joint, tgs_transmission_limit, sleep_moving_frame (needs
                       ``Sleep(supports=...)``), island_impulse_wake and sleep_support_loss (need
                       ``Sleep(contacts=Q)``), sleep_constraint_target (needs ``Sleep(targets=T)``) and
                       sleep_gravity_change (needs ``Sleep(gravity=True)``). After the step:
                       pgs_split_impulse and pgs_loop_drift. The ``tool`` rows are listed in the module
                       docstring.
    pgs_contact        with ``method="pgs"``, replaces the contact solve (pgs_rigid_step):
                       ``"anisotropic"`` (pgs_anisotropic: friction along the first contact tangent and
                       across it from the two sliding coefficients, no twist or rolling),
                       ``"color_sweep"`` (pgs_color_sweep: graph-colored sweep from zero impulse, sliding
                       friction only), ``"normal_patch"`` (pgs_normal_patch: frictionless block solve per
                       patch, the contacts of one geom pair) or ``"patch"`` (pgs_normal_patch, then
                       pgs_patch: one friction ball per patch).
    pgs_warmstart      with ``method="pgs"``, ``"patch_transfer"`` replaces the contact warm start
                       (pgs_warmstart) by pgs_patch_transfer: the previous wrench of each body pair is
                       redistributed onto its new contacts (extra state ``pgs_contact_pos``,
                       ``pgs_contact_body``).
    pgs_solve          with ``method="pgs"``, replaces the whole PGS solve on models whose moving bodies
                       each have one free joint and that have no friction-loss rows: ``"island_step"``
                       (pgs_island_step: scalar rows per island; pyramidal cones), ``"joint_contact"``
                       (pgs_joint_contact) or ``"island_transfer"`` (pgs_island_transfer, warm started
                       by row identity; extra state ``pgs_island_*``).
    pgs_rows           with ``method="pgs"``, names of row-family solves that take their rows out of the
                       mixed scan (pgs_mixed_history); each starts from the same free velocity and adds its
                       impulse: ``"coupled_sweep"`` (pgs_coupled_sweep: every equality, limit and
                       friction-loss row as one box-constrained block on J M^-1 J^T), ``"dry_friction"``
                       (pgs_joint_dry_friction: friction-loss rows), ``"polynomial_joint"``
                       (pgs_polynomial_joint: joint equalities on hinge and slide joints),
                       ``"tendon_coupling"`` (pgs_tendon_coupling: tendon equalities), ``"tendon_rows"``
                       (pgs_tendon_rows: linear tendon equalities and tendon limits), and on models whose
                       moving bodies each have one free joint ``"compliant_joint"`` (pgs_compliant_joint:
                       connect and weld rows as spring-dampers from their solref), ``"joint_block"``
                       (pgs_joint_block: one block per connect or weld) and ``"joint_rows"``
                       (pgs_joint_rows: connect, weld and joint-limit rows). Two names never take the
                       same rows; not with ``pgs_solve``.
    pgs_rows_beta      fraction of the position error that ``"polynomial_joint"``, ``"tendon_coupling"``
                       and ``"tendon_rows"`` remove per step (target speed -beta * error / timestep).
    clutches           with ``method="pgs"``, a :class:`Clutches` table: pgs_clutch runs after the mixed
                       scan of the PGS solve (extra state ``pgs_clutch_impulse``, ``pgs_clutch_connected``,
                       ``pgs_clutch_engagement``; the last one writable).
    motors             with ``method="pgs"``, a :class:`Motors` table: pgs_motor_limit runs after the mixed
                       scan and the clutches (extra state ``pgs_motor_target``, ``pgs_motor_enabled``,
                       writable).
    noslip             with ``noslip_iterations``, replaces the NoSlip pass (noslip_step) after the Newton
                       solve: ``"sweep"`` (noslip_sweep: friction disk on generalized tangent rows),
                       ``"spin_budget"`` (noslip_spin_budget: two tangents and the normal spin share the
                       friction left by the solve), ``"anchor_history"`` (noslip_anchor_history: also
                       cancels drift at body-local contact anchors kept as extra state
                       ``noslip_anchor_*``), ``"patch_motion"`` (noslip_patch_motion: one rigid-slip
                       correction per patch, the contacts of one geom pair) or ``"sleep"`` (noslip_sleep,
                       with ``sleep=Sleep(..., bodies=...)`` on models whose moving bodies each have one
                       free joint: sleeping islands stay at rest unless a contact's slip exceeds the sleep
                       ``linear_threshold``, which wakes them).
    conveyor           with ``noslip_iterations``, (ngeom, 3) surface velocity of each geom in its own frame:
                       noslip_conveyor runs after the NoSlip pass and drives each contact's tangential speed
                       toward the difference of its surfaces' velocities (extra state
                       ``noslip_conveyor_velocity``, writable).
    tgs_contact        with ``method="tgs"`` on models without slide-limit rows, replaces the joint and
                       contact sweeps (tgs_contact_joint); none of them has restitution:
                       ``"active_rows"`` (tgs_active_rows: a normal row is solved only where the predicted
                       separation closes; no friction), ``"compliance"`` (tgs_compliance: spring-damper
                       normals from each contact's solref and solimp; no friction), ``"dynamic_islands"``
                       (tgs_dynamic_islands: normal rows swept island by island; no friction) or
                       ``"history_timestep"`` (tgs_history_timestep: normal and friction rows warm started
                       by the impulse rate kept over last frame's covered time; extra state ``tgs_frame_*``).
    tgs_friction       with ``method="tgs"``, replaces the friction update of the sweeps
                       (tgs_friction_update): the sweeps solve the normals, then once per substep
                       ``"frame_transport"`` (tgs_frame_transport: tangent frame, impulse and stick offset
                       carried with the rotating normal; extra state ``tgs_transport_*``) or ``"stick"``
                       (tgs_stick: tangential drift since a contact started sticking is cancelled; extra
                       state ``tgs_stick_*``). Not with ``tgs_contact``.
    tgs_warmstart      with ``method="tgs"``, True starts the first substep from last frame's impulses of
                       the contacts that persist (tgs_frame_warmstart; extra state ``tgs_frame_*``); normal
                       impulses only with ``tgs_friction`` or ``tgs_contact="active_rows"``; not with the
                       other ``tgs_contact`` values.
    tgs_anchor_tol     largest anchor drift for which a contact of ``tgs_warmstart`` or
                       ``tgs_contact="history_timestep"`` counts as the same contact (0: identical anchors).
    distance_pairs     with ``method="tgs"``, a :class:`DistancePairs` table: in each sweep, after the
                       joint rows and before the contacts, tgs_distance_range keeps each pair's anchor
                       distance within its bounds (extra state ``tgs_distance_*``; the pair impulses in
                       ``tgs_distance_impulse``).
    joint_loss         with ``method="tgs"``, True admits the friction loss of slide joints and solves it
                       with tgs_joint_loss in each sweep, after the joint rows and the distance pairs and
                       before the contacts (friction loss of other joints or of tendons is refused).
    rotational_friction
                       with ``method="tgs"``, True adds twist and rolling friction (tgs_rotational_friction,
                       ``contact_friction[2:5]`` of condim 4 and 6 contacts) after each substep's sweeps.
    tgs_exit           with ``method="tgs"``, True keeps the exit of the last step as extra state
                       ``tgs_exit_*`` (substep clock, body motion after each substep, committed motion), for
                       ``sim.tool("tgs_restart")`` (saving on cpu or simulator, restoring on cpu only).

    ``method="pgs"`` or ``"tgs"``, ``noslip_iterations``, ``cone_groups`` and ``newton_resident`` each replace
    the solve: at most one of them is set. At most one of ``pgs_contact``, ``pgs_warmstart`` and ``pgs_solve`` is set;
    they, ``pgs_rows``, ``clutches``, ``motors``, ``noslip``, ``conveyor``, the ``tgs_*`` fields,
    ``distance_pairs``, ``joint_loss``, ``rotational_friction`` and ``tgs_exit`` run on the host, on
    ``device="cpu"`` or ``"simulator"``.
    ``distance_pairs``, ``joint_loss`` and ``rotational_friction`` are not set with ``tgs_contact``.
    """

    method: str | None = None
    iterations: int | None = None
    substeps: int = 1
    restitution: float = 0.0
    threshold: float = 0.0
    load_steps: tuple = ()
    noslip_iterations: int = 0
    cone_groups: bool = False
    newton_resident: bool = False
    sleep: Sleep | None = None
    terms: tuple = ()
    pgs_contact: str | None = None
    pgs_warmstart: str | None = None
    pgs_solve: str | None = None
    pgs_rows: tuple = ()
    pgs_rows_beta: float = 0.2
    clutches: Clutches | None = None
    motors: Motors | None = None
    noslip: str | None = None
    conveyor: object = None
    tgs_contact: str | None = None
    tgs_friction: str | None = None
    tgs_warmstart: bool = False
    tgs_anchor_tol: float = 0.0
    distance_pairs: DistancePairs | None = None
    joint_loss: bool = False
    rotational_friction: bool = False
    tgs_exit: bool = False

    topic = 'solver'

    def __post_init__(self):
        if self.iterations is not None and (isinstance(self.iterations, (bool, np.bool_))
                                            or not isinstance(self.iterations, (int, np.integer))
                                            or self.iterations < 0):
            raise OptionsError('solver Options.iterations: iterations is a nonnegative integer; got '
                               f'{self.iterations!r}')
        if self.method is not None and self.method not in _METHODS:
            raise OptionsError(f'solver Options.method: method {self.method!r}; expected one of {", ".join(_METHODS)}')
        solves = [name for name, chosen in (('method', self.method in ('pgs', 'tgs')),
                                            ('noslip_iterations', bool(self.noslip_iterations)),
                                            ('cone_groups', bool(self.cone_groups)),
                                            ('newton_resident', bool(self.newton_resident))) if chosen]
        if len(solves) > 1:
            raise OptionsError(f'solver Options.{solves[0]}: {" and ".join(solves)} each replace the solve; set at '
                               'most one')
        if self.method != 'tgs':
            given = [name for name, value, default in (('substeps', self.substeps, 1),
                                                       ('restitution', self.restitution, 0.0),
                                                       ('threshold', self.threshold, 0.0),
                                                       ('load_steps', tuple(self.load_steps), ())) if value != default]
            if given:
                raise OptionsError(f'solver Options.{given[0]}: {", ".join(given)} need method="tgs"')
        if not isinstance(self.newton_resident, (bool, np.bool_)):
            raise InvalidTypeError(f'solver Options.newton_resident: newton_resident is True or False; got '
                                   f'{self.newton_resident!r}')
        if self.newton_resident and self.method not in (None, 'newton'):
            raise OptionsError(f'solver Options.newton_resident: newton_resident replaces the Newton solve; '
                               f'method={self.method!r} selects another solver')
        if self.sleep is not None and not isinstance(self.sleep, Sleep):
            raise InvalidTypeError('solver Options.sleep: sleep must be Sleep')
        chosen = [option for option in _PGS if getattr(self, option) is not None]
        for option in chosen:
            value = getattr(self, option)
            if self.method != 'pgs':
                raise OptionsError(f'solver Options.{option}: {option} needs method="pgs"')
            if value not in _PGS[option]:
                raise OptionsError(f'solver Options.{option}: {option} {value!r}; expected one of '
                                   f'{", ".join(_PGS[option])}')
        if len(chosen) > 1:
            raise OptionsError(f'solver Options.{chosen[0]}: {" and ".join(chosen)} replace parts of the same PGS '
                               'solve; '
                               'set at most one')
        self._check_rows()
        self._check_inserts()
        self._check_tgs()
        self._check_sleep()

    def _check_sleep(self):
        sleep = self.sleep
        linked = sleep is not None and (sleep.source == 'noslip' or self.noslip == 'sleep')
        if sleep is not None and self.noslip_iterations and not linked:
            raise OptionsError('solver Options.noslip_iterations: noslip_iterations and sleep are stepped together '
                               'only with '
                               'noslip="sleep" or Sleep(source="noslip"); set only one of them otherwise')
        if self.noslip == 'sleep' and (sleep is None or sleep.bodies is None or sleep.source != 'advance'):
            raise OptionsError('solver Options.noslip: noslip "sleep" reads the sleep islands of the model bodies; set '
                               'sleep=Sleep(..., bodies=...) with the default source')
        if sleep is None:
            return
        if sleep.source == 'noslip' and (not self.noslip_iterations or self.noslip is not None):
            raise OptionsError('solver Options.sleep: Sleep(source="noslip") replaces the NoSlip pass; set '
                               'noslip_iterations and leave noslip unset')
        if linked and self.conveyor is not None:
            raise OptionsError('solver Options.conveyor: conveyor and sleep were never stepped together; set only one '
                               'of them')
        if sleep.bodies is not None and not linked:
            raise OptionsError('solver Options.sleep: Sleep(bodies=...) is read by noslip="sleep" or '
                               'Sleep(source="noslip") '
                               'with noslip_iterations')

    def _check_tgs(self):
        if not np.isfinite(self.tgs_anchor_tol) or self.tgs_anchor_tol < 0:
            raise OptionsError('solver Options.tgs_anchor_tol: tgs_anchor_tol must be finite and nonnegative')
        if self.tgs_anchor_tol and not (self.tgs_warmstart or self.tgs_contact == 'history_timestep'):
            raise OptionsError('solver Options.tgs_anchor_tol: tgs_anchor_tol needs tgs_warmstart or '
                               'tgs_contact="history_timestep"')
        for name in ('tgs_warmstart', 'joint_loss', 'rotational_friction', 'tgs_exit'):
            if not isinstance(getattr(self, name), bool):
                raise InvalidTypeError(f'solver Options.{name}: {name} is True or False')
        if self.distance_pairs is not None and not isinstance(self.distance_pairs, DistancePairs):
            raise InvalidTypeError('solver Options.distance_pairs: distance_pairs must be DistancePairs')
        for name, table in (('tgs_contact', _TGS_CONTACT), ('tgs_friction', _TGS_FRICTION)):
            value = getattr(self, name)
            if value is not None and value not in table:
                raise OptionsError(f'solver Options.{name}: {name} {value!r}; expected one of {", ".join(table)}')
        if not self._tgs_variant():
            return
        if self.method != 'tgs':
            raise OptionsError('solver Options.tgs_contact: tgs_contact, tgs_friction, tgs_warmstart, distance_pairs, '
                               'joint_loss, '
                               'rotational_friction and tgs_exit need method="tgs"')
        if self.load_steps:
            raise OptionsError('solver Options.load_steps: load_steps run in the resident TGS plan and the tgs_* '
                               'variants in the '
                               'reference solve; set only one of them')
        if self.tgs_contact is not None and self.tgs_friction is not None:
            raise OptionsError('solver Options.tgs_contact: tgs_contact replaces the sweeps whose friction '
                               'tgs_friction replaces; '
                               'set at most one')
        if self.tgs_contact is not None and (self.restitution or self.threshold):
            raise OptionsError(f'solver Options.tgs_contact: tgs_contact {self.tgs_contact!r} has no restitution; '
                               'leave restitution '
                               'and threshold at zero')
        if self.tgs_contact is not None and self._tgs_inserts():
            raise OptionsError(f'solver Options.tgs_contact: tgs_contact {self.tgs_contact!r} replaces the sweeps that '
                               'distance_pairs, joint_loss and rotational_friction run in; set only one of them')
        if self.tgs_warmstart and self.tgs_contact not in (None, 'active_rows'):
            raise OptionsError(f'solver Options.tgs_contact: tgs_contact {self.tgs_contact!r} starts from its own '
                               'impulses; '
                               'tgs_warmstart needs tgs_contact None or "active_rows"')

    def _tgs_inserts(self):
        return self.distance_pairs is not None or self.joint_loss is True or self.rotational_friction is True

    def _tgs_variant(self):
        return (self.tgs_contact is not None or self.tgs_friction is not None or self.tgs_warmstart is True
                or self.tgs_exit is True or self._tgs_inserts())

    def _check_inserts(self):
        for name, kind in (('clutches', Clutches), ('motors', Motors)):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, kind):
                raise InvalidTypeError(f'solver Options.{name}: {name} must be {kind.__name__}')
            if self.method != 'pgs':
                raise OptionsError(f'solver Options.{name}: {name} needs method="pgs"')
            if self.pgs_solve is not None:
                raise OptionsError(f'solver Options.pgs_solve: pgs_solve replaces the whole PGS solve; '
                                   f'{name} cannot be set with it')
        if self.noslip is not None:
            if not self.noslip_iterations:
                raise OptionsError('solver Options.noslip: noslip needs noslip_iterations')
            if self.noslip not in _NOSLIP:
                raise OptionsError(f'solver Options.noslip: noslip {self.noslip!r}; expected one of '
                                   f'{", ".join(_NOSLIP)}')
        if self.conveyor is not None:
            if not self.noslip_iterations:
                raise OptionsError('solver Options.conveyor: conveyor needs noslip_iterations')
            conveyor = np.array(self.conveyor, dtype=np.float64)
            if conveyor.ndim != 2 or conveyor.shape[1] != 3 or not np.isfinite(conveyor).all():
                raise OptionsError('solver Options.conveyor: conveyor is a finite (ngeom, 3) table of surface '
                                   'velocities')
            object.__setattr__(self, 'conveyor', conveyor)

    def _noslip_variant(self):
        return (self.noslip is not None or self.conveyor is not None
                or (self.sleep is not None and self.sleep.source == 'noslip'))

    def _check_rows(self):
        if isinstance(self.pgs_rows, str):
            raise InvalidTypeError('solver Options.pgs_rows: pgs_rows is a tuple of names')
        names = tuple(self.pgs_rows)
        object.__setattr__(self, 'pgs_rows', names)
        if not np.isfinite(self.pgs_rows_beta) or self.pgs_rows_beta < 0:
            raise OptionsError('solver Options.pgs_rows_beta: pgs_rows_beta must be finite and nonnegative')
        if not names:
            if self.pgs_rows_beta != 0.2:
                raise OptionsError('solver Options.pgs_rows_beta: pgs_rows_beta needs pgs_rows')
            return
        if self.method != 'pgs':
            raise OptionsError('solver Options.pgs_rows: pgs_rows needs method="pgs"')
        if self.pgs_solve is not None:
            raise OptionsError('solver Options.pgs_solve: pgs_solve replaces the whole PGS solve; pgs_rows cannot be '
                               'set with it')
        owner = {}
        for name in names:
            if name not in _ROWS:
                raise OptionsError(f'solver Options.pgs_rows: pgs_rows {name!r}; expected one of {", ".join(_ROWS)}')
            for family in _ROWS[name][1].FAMILIES:
                if family in owner:
                    raise OptionsError(f'solver Options.pgs_rows: pgs_rows {owner[family]!r} and {name!r} both take '
                                       'the '
                                       f'{family} rows')
                owner[family] = name

    def _configure(self, model):
        opt = {}
        if self.method in _SOLVERS:
            opt['solver'] = _SOLVERS[self.method]
        if self.iterations is not None and self.method != 'tgs':
            opt['iterations'] = self.iterations
        return replace(model, opt=replace(model.opt, **opt)) if opt else model

    def _prepare(self, model):
        model = self._configure(model)
        if self.noslip_iterations:
            model = (step_noslip._configure(model, self.noslip_iterations) if self._noslip_variant()
                     else step_noslip.with_noslip(model, self.noslip_iterations))
        return model

    def _term_state(self):
        for item in self.terms:
            if not isinstance(item, (str, ops.Use)):
                continue
            try:
                name = ops.get(item.name if isinstance(item, ops.Use) else item).name
            except ops.MissingOperator:
                continue
            stage = OPERATORS.get(name)
            if stage is None or stage.mode == 'step':
                continue                    # a step row named in terms is refused by attach.resolve
            for path in TERM_STATE.get(name, ()):
                value = self
                for part in path.split('.'):
                    value = getattr(value, part, None)
                if value is None or (not isinstance(value, np.ndarray) and not value):
                    head, _, rest = path.partition('.')
                    setting = f'{head}=Sleep(..., {rest}=...)' if rest else f'{path}=...'
                    raise OptionsError(f'solver Options.terms: term {name!r} reads state that {path} declares; '
                                       f'set {setting}')

    def _pgs(self, sim):
        hooks, state, reads = [], [], []
        for option, values in _PGS.items():
            value = getattr(self, option)
            if value is None:
                continue
            keyword, names, glue = values[value]
            _host(sim, f'{option}={value!r}', names)
            if hasattr(glue, 'check'):
                glue.check(sim._model)
            hooks.append((keyword, names, partial(glue.step, device=sim._device)))
            state.extend(getattr(glue, 'STATE', ()))
            reads.extend(getattr(glue, 'READS', ()))
        for value in self.pgs_rows:
            name, glue = _ROWS[value]
            _host(sim, f'pgs_rows {value!r}', name)
            if hasattr(glue, 'check'):
                glue.check(sim._model)
            hook = (partial(glue.step, beta=self.pgs_rows_beta, device=sim._device) if value in _BETA
                    else partial(glue.step, device=sim._device))
            hooks.append(('rows', name, hook))
            reads.extend(getattr(glue, 'READS', ()))
        initial = {}
        nenv, dtype = sim._data.nenv, sim._data.dtype
        if self.clutches is not None:
            _host(sim, 'clutches', 'pgs_clutch')
            clutches = self.clutches
            pgs_clutch.check(sim._model, clutches.shafts)
            hooks.append(('inserts', 'pgs_clutch', partial(pgs_clutch.step, device=sim._device, shafts=clutches.shafts,
                                                           ratio=clutches.ratio, torque_limit=clutches.torque_limit)))
            state.extend(pgs_clutch.fields(len(clutches.shafts)))
            initial['pgs_clutch_engagement'] = np.broadcast_to(clutches.engagement.astype(dtype),
                                                               (nenv, len(clutches.shafts))).copy()
        if self.motors is not None:
            _host(sim, 'motors', 'pgs_motor_limit')
            motors = self.motors
            pgs_motor_limit.axes(sim._model, motors.axes)
            hooks.append(('inserts', 'pgs_motor_limit', partial(pgs_motor_limit.step, device=sim._device,
                                                                dofs=motors.axes,
                                                                torque_limit=motors.torque_limit)))
            state.extend(pgs_motor_limit.fields(len(motors.axes)))
            reads.extend(pgs_motor_limit.READS)
            initial['pgs_motor_target'] = np.broadcast_to(motors.target.astype(dtype), (nenv, len(motors.axes))).copy()
            initial['pgs_motor_enabled'] = np.broadcast_to(motors.enabled, (nenv, len(motors.axes))).copy()
        if not hooks:
            # on the host the plain solve runs in its host form; elsewhere the pgs_solve kernel, which also
            # commits the row forces (efc_force) and follows per-environment body records
            return (step_pgs._variant(()) if sim._device == 'reference' else step_pgs.EXTENSION), initial
        return step_pgs._variant(hooks, tuple(state), tuple(reads)), initial

    def _noslip(self, sim, advance=None):
        """The Newton and NoSlip extension with the selected NoSlip variant, and its initial state.

        ``advance`` is the sleep advance of ``Sleep(source="noslip")``: the sleep step then runs inside
        the NoSlip pass (sleep_after_noslip), so the extension takes over the advance's fields as its
        own state and is the only one that commits them; the advance itself is not declared.
        """
        hooks, state, reads, writes, initial = [], [], [], [], {}
        if self.noslip == 'sleep':
            _host(sim, 'noslip=\'sleep\'', 'noslip_sleep')
            column, slot = noslip_sleep.check(sim._model, self.sleep.bodies)
            hooks.append(('correction', 'noslip_sleep', partial(
                noslip_sleep.step, device=sim._device, column=column, slot=slot,
                slip_threshold=float(self.sleep.linear_threshold))))
            state.extend(noslip_sleep.fields(self.sleep.nbody))
            reads.extend(noslip_sleep.READS)
            writes.extend(noslip_sleep.WRITES)
        elif self.noslip is not None:
            name, glue = _NOSLIP[self.noslip]
            _host(sim, f'noslip={self.noslip!r}', name)
            hooks.append(('correction', name, partial(glue.step, device=sim._device)))
            state.extend(getattr(glue, 'STATE', ()))
            reads.extend(glue.READS)
        if self.sleep is not None and self.sleep.source == 'noslip':
            _host(sim, 'Sleep(source=\'noslip\')', 'sleep_after_noslip')
            sleep_after_noslip.check(sim._model, self.sleep.bodies)
            hooks.append(('correction', 'sleep_after_noslip', partial(
                sleep_after_noslip.step, device=sim._device, config=_sleep_config(sim, self.sleep),
                bodies=self.sleep.bodies)))
            reads.extend(sleep_after_noslip.READS)
            state[:0] = advance.state           # the sleep fields first, as in the advance
        if self.conveyor is not None:
            _host(sim, 'conveyor', 'noslip_conveyor')
            if self.conveyor.shape[0] != sim._model.ngeom:
                raise OptionsError(f'solver Options.conveyor: conveyor has {self.conveyor.shape[0]} rows; the model '
                                   'has '
                                   f'{sim._model.ngeom} geoms')
            hooks.append(('insert', 'noslip_conveyor', partial(noslip_conveyor.step, device=sim._device)))
            state.extend(noslip_conveyor.STATE)
            reads.extend(noslip_conveyor.READS)
            initial['noslip_conveyor_velocity'] = np.broadcast_to(
                self.conveyor.astype(sim._data.dtype), (sim._data.nenv, *self.conveyor.shape)).copy()
        extension = step_noslip._variant(hooks, tuple(state), tuple(reads), tuple(writes))
        if advance is not None:
            # The sleep handle, step_sleep.read/write and the sleep terms find the sleep fields and
            # configuration through the declared _Advance; here that is the NoSlip extension.
            extension = step_sleep._Advance(extension.binding, extension.phase, extension.state,
                                            static_config=extension.static_config,
                                            implementation=extension.implementation, sleep=advance.sleep)
        return extension, initial

    def _tgs(self, sim, extension):
        """The TGS solve-and-integrate extension with the selected variants, and its initial state."""
        hooks, state, reads, initial = [], [], [], {}
        if self.tgs_contact is not None:
            name, glue = _TGS_CONTACT[self.tgs_contact]
            _host(sim, f'tgs_contact={self.tgs_contact!r}', name)
            glue.check(sim._model)
            hook = (partial(glue.step, anchor_tol=self.tgs_anchor_tol, device=sim._device)
                    if self.tgs_contact == 'history_timestep' else partial(glue.step, device=sim._device))
            hooks.append(('contact', name, hook))
            state.extend(getattr(glue, 'STATE', ()))
            reads.extend(getattr(glue, 'READS', ()))
        if self.tgs_friction is not None:
            name, glue = _TGS_FRICTION[self.tgs_friction]
            _host(sim, f'tgs_friction={self.tgs_friction!r}', name)
            hooks.append(('tangential', name, partial(glue.step, device=sim._device)))
            state.extend(glue.STATE)
        if self.tgs_warmstart:
            _host(sim, 'tgs_warmstart', 'tgs_frame_warmstart')
            normal = self.tgs_friction is not None or self.tgs_contact == 'active_rows'
            hooks.append(('seed', 'tgs_frame_warmstart', partial(tgs_frame_warmstart.step, device=sim._device,
                                                                 anchor_tol=self.tgs_anchor_tol, normal_only=normal)))
            state.extend(tgs_frame_warmstart.STATE)
        if self.distance_pairs is not None:
            pairs = self.distance_pairs
            _host(sim, 'distance_pairs', 'tgs_distance_range')
            tgs_distance_range.check(sim._model, pairs.bodies)
            hooks.append(('inserts', 'tgs_distance_range', partial(tgs_distance_range.step, device=sim._device,
                                                                   beta=pairs.beta,
                                                                   max_impulse=pairs.max_impulse)))
            state.extend(tgs_distance_range.fields(len(pairs.bodies)))
            nenv, dtype = sim._data.nenv, sim._data.dtype
            for name, value in (('tgs_distance_body', pairs.bodies),
                                ('tgs_distance_anchor', pairs.anchors.astype(dtype)),
                                ('tgs_distance_range', np.stack((pairs.lower, pairs.upper), axis=-1).astype(dtype))):
                initial[name] = np.broadcast_to(value, (nenv, *value.shape)).copy()
        if self.joint_loss:
            _host(sim, 'joint_loss', 'tgs_joint_loss')
            tgs_joint_loss.joints(sim._model)
            hooks.append(('inserts', 'tgs_joint_loss', partial(tgs_joint_loss.step, device=sim._device)))
            hooks.append(('frictionloss', 'tgs_joint_loss', True))
        if self.rotational_friction:
            _host(sim, 'rotational_friction', 'tgs_rotational_friction')
            hooks.append(('inserts', 'tgs_rotational_friction', partial(tgs_rotational_friction.step,
                                                                        device=sim._device)))
        if self.tgs_exit:
            _host(sim, 'tgs_exit', 'tgs_restart')
            hooks.append(('record', 'tgs_restart', tgs_restart.record))
            state.extend(tgs_restart.fields(self.substeps))
        return step_tgs._variant(extension, tuple(hooks), tuple(state), tuple(reads)), initial

    def attach(self, sim):
        """Build the solver part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The solver :class:`Solver` handle, the step extensions of the chosen method, its variants,
            NoSlip, cone groups and sleep, their initial arrays, and the model edit that sets the solver
            and its iterations.

        Raises
        ------
        ValueError
            A term reads state that its option does not declare, ``noslip_iterations`` is given for a
            model that already declares a step extension, ``conveyor`` does not have one row per geom,
            the sleep parameters are invalid, or the model does not fit a chosen variant.
        NotImplementedError
            A variant that runs only in the host solve (devices ``"cpu"`` and ``"simulator"``) is chosen
            on device ``"trainium"``, or ``load_steps`` (trainium only) on device ``"cpu"`` or ``"simulator"``.
        UnsupportedSettingError
            ``pgs_solve=...`` (a hook that replaces the whole PGS solve and leaves the row forces ``efc_force``
            at zero) next to touch, contact, force or torque sensors, which read those rows. Raised when the
            Sim is attached, after every topic is declared.
        """
        self._term_state()
        extensions, initial, finishes = [], {}, []
        advance = None
        if self.sleep is not None:
            # Built first: with Sleep(source="noslip") the NoSlip extension takes its fields over.
            advance, inputs = _sleep_extension(sim, self.sleep, noslip=self.noslip == 'sleep')
            initial.update(inputs)
        if self.method == 'pgs':
            item, inputs = self._pgs(sim)
            extensions.append(item)
            initial.update(inputs)
            if self.pgs_solve is not None:
                finishes.append(partial(_refuse_row_sensors, setting=f'pgs_solve={self.pgs_solve!r}',
                                        fix='leave pgs_solve unset'))
        if self.method == 'tgs':
            settings = dict(substeps=self.substeps, restitution=self.restitution, threshold=self.threshold)
            if self.iterations is not None:
                settings['iterations'] = self.iterations
            step_tgs.joint_groups(sim._model)
            if self.load_steps and sim._device != 'trn':
                raise NotImplementedError('solver Options.load_steps: load_steps apply xfrc_applied at resident '
                                          'substeps and '
                                          'run on device "trainium" only')
            extension = step_tgs.tgs(load_steps=tuple(self.load_steps), **settings)
            if self._tgs_variant():
                extension, inputs = self._tgs(sim, extension)
                initial.update(inputs)
            elif sim._device == 'reference':
                # the same reference solve in its host form
                extension = step_tgs._variant(extension, ())
            extensions.append(extension)
        if self.noslip_iterations:
            if plan.declarations(sim._model):
                raise OptionsError('solver Options.noslip_iterations: noslip_iterations needs a model with no '
                                   'declared step extension')
            if self._noslip_variant():
                linked = self.sleep is not None and self.sleep.source == 'noslip'
                item, inputs = self._noslip(sim, advance if linked else None)
                extensions.append(item)
                initial.update(inputs)
            else:
                finishes.append(_bind_noslip)
        if self.cone_groups:
            extensions.extend(step_friction_cone._extensions(self._configure(sim._model)))
            finishes.append(_bind_row_keys)
        if self.newton_resident:
            extensions.append(_newton_resident(sim, self._configure(sim._model)))
        if self.sleep is not None:
            if self.sleep.source != 'noslip':
                extensions.append(advance)
            if sim._device == 'trn':
                finishes.append(_sleep_events)

        def finish(sim):
            for run in finishes:
                run(sim)

        changed = self.method in _SOLVERS or bool(self.noslip_iterations) or (
            self.iterations is not None and self.method != 'tgs')
        return Attachment(solver=Solver(sim, self, extensions=extensions), extensions=tuple(extensions),
                          initial=initial, prepare=self._prepare if changed else None,
                          finish=finish if finishes else None)


def _newton_resident_build(model, G=1):
    """The resident plan of the whole Newton solve (newton_resident_plan) for ``Options(newton_resident=True)``."""
    from neuron_sim.solver.newton import newton_resident_plan

    return newton_resident_plan.build(model, G)


def _newton_resident_host(model, data):
    from neuron_sim.errors import UnsupportedSettingError

    raise UnsupportedSettingError('solver Options.newton_resident: the resident Newton plan runs on device '
                                  '"trainium" only')


def _newton_resident(sim, model):
    """The replacement solve of ``Options(newton_resident=True)``: newton_resident_plan in place of solve_newton,
    over the ports of solve_newton, on device "trainium"."""
    from neuron_sim.errors import UnsupportedSettingError
    from neuron_sim.solver.newton.solve_newton.static import BINDING as NEWTON
    from neuron_sim.types import Binding, DisableBit

    if sim._device != 'trn':
        raise UnsupportedSettingError('solver Options.newton_resident: the resident Newton plan runs on device '
                                      '"trainium" only; cpu and simulator run solve_newton')
    if model.opt.solver != SolverType.NEWTON:
        raise OptionsError('solver Options.newton_resident: the model\'s solver is not Newton; set '
                           'method="newton" or use a Newton model')
    if not model.opt.disableflags & DisableBit.ISLAND:
        raise OptionsError('solver Options.newton_resident: the resident Newton plan solves the whole system; '
                           'the model must disable islands (<flag island="disable"/>)')
    binding = Binding('newton_resident_plan', NEWTON.reads, NEWTON.writes)
    return plan.StepExtension(binding, 'solve', implementation=plan.Implementation(
        binding, _newton_resident_host, _newton_resident_build, build_resident=_newton_resident_build))


# Sensors whose values come from the row forces efc_force: touch and contact sensors read them, force and
# torque sensors read the contact wrenches the post-constraint pass builds from them.
_ROW_SENSORS = {SensorType.TOUCH: 'touch', SensorType.CONTACT: 'contact', SensorType.FORCE: 'force',
                SensorType.TORQUE: 'torque'}


def _refuse_row_sensors(sim, *, setting, fix):
    """Refuse a model with sensors that read the row forces when ``setting`` leaves efc_force unfilled."""
    from neuron_sim.errors import UnsupportedSettingError
    from neuron_sim.types import DisableBit

    model = sim._model
    if not model.nsensor or model.opt.disableflags & DisableBit.SENSOR:
        return
    found = sorted({_ROW_SENSORS[kind] for kind in map(int, np.asarray(model.sensor_type)) if kind in _ROW_SENSORS})
    if found:
        raise UnsupportedSettingError(f'solver options: {setting} does not fill the row forces efc_force, which the '
                                      f'model\'s {", ".join(found)} sensors read; {fix}')


def _host(sim, setting, names):
    """Refuse on trainium a variant that runs inside the step as a host segment.

    The variant's hooks run inside the host form of a stage of the step (the PGS, TGS or NoSlip solve, the
    sleep advance); on the simulator the launcher runs that host segment on the host batch and the hooks launch
    their kernels. On trainium every stage of a step with declared extensions is a resident program launched on
    the device batch, one after the other, and the launcher has no host segment (copy the stage's ports off the
    device, run its host form, write its outputs back). A device form of the stage with the variant in it (a
    resident segment) does not exist either.
    """
    if sim._device == 'trn':
        raise NotImplementedError(f'solver options: {setting} ({names}) runs inside the step, in the host form of '
                                  'its stage (devices "cpu" and "simulator", where its kernels launch from that '
                                  'host stage); on device "trainium" each stage of the step is a resident program '
                                  'on the device batch and the launcher has no host stage, nor does a resident '
                                  'program of the stage with this variant exist')


def _bind_noslip(sim):
    if sim._device == 'trn':
        launcher.set_recorder(sim._recorder)
    sim._data = step_extension.bind_batch(sim._model, sim._data)


def _restore_row_keys(sim, env_ids=None):
    ids = sim._env_ids(env_ids)
    for name, values in step_friction_cone._row_keys(sim._model, len(ids)):
        sim._store(name, ids, values)


def _bind_row_keys(sim):
    """Write the fixed row keys of the cone step and make them the reset value of every row.

    ``Sim.reset`` builds the reset rows from a blank batch that holds only the keys of the noncontact rows,
    and the cone step reads the keys of every row. The full keys go into the reset table that ``Sim.reset``
    puts back after the blank rows (on the host the step's initial table, on device "trainium" the device
    reset table), so a plain ``sim.reset(env_ids)`` keeps them on every device. The resident step on device
    "trainium" routes rows by the model's layout keys and does not write the stored keys.
    """
    _restore_row_keys(sim)
    keys = {name: np.array(values) for name, values in step_friction_cone._row_keys(sim._model, sim._data.nenv)}
    if sim._device == 'trn':
        sim._data.spare['reset'] = {**sim._data.spare.get('reset', {}), **keys}
    else:
        sim._step_initial = {**sim.__dict__.get('_step_initial', {}), **keys}


def _sleep_events(sim):
    from neuron_sim.solver.sleep import sleep_resident

    sim._data.spare['external'].update(sleep_resident.EVENTS)


def _sleep_config(sim, sleep):
    return step_sleep._SleepModel(sleep.nbody, sleep.nedge, sleep.nsupport, sleep.nattachment,
                                  sim._model.opt.timestep, float(sleep.linear_threshold),
                                  float(sleep.angular_threshold), float(sleep.sleep_duration))


def _sleep_extension(sim, sleep, *, noslip=False):
    """The sleep advance and its initial state; ``noslip`` is True with ``Options(noslip="sleep")``."""
    config = _sleep_config(sim, sleep)
    params = np.asarray([config.dt, config.linear_threshold, config.angular_threshold, config.sleep_duration],
                        dtype=sim._data.dtype)
    if not np.isfinite(params).all() or params[0] <= 0 or min(params[1:]) < 0:
        raise ValueError('expected positive dt and nonnegative finite sleep parameters')
    if sleep.nbody < 1 or (sleep.nattachment and not sleep.nsupport):
        raise ValueError('sleep requires bodies and a support for attachments')
    # the step indexes the body and support tables with the starting edges and attachments
    step_sleep.check_ids(config, sleep.initial, error=OptionsError, label='solver Options.sleep: initial')
    state = tuple(replace(spec, name='sleep_' + spec.name, put='sleep_' + spec.name,
                          shape=layout.field_shapes(spec, config)[0]) for spec in step_sleep.FIELDS)
    initial = dict(sleep.initial)
    for name, count, tail in (('xquat', sleep.nbody, (4,)), ('support_xquat', sleep.nsupport, (2, 4))):
        if name not in initial:
            quat = np.zeros((sim._data.nenv, count, *tail), sim._data.dtype)
            quat[..., 0] = 1
            initial[name] = quat
    item = step_sleep._Advance(step_sleep.BINDING, 'advance', state, sleep=config)
    for role in ('reference', 'kernel'):
        if ops.provide(step_sleep.BINDING.segment, role, step_sleep) is not step_sleep:
            raise RuntimeError(f'conflicting sleep adapter: {ops.label(step_sleep.BINDING.segment, role)}')
    inputs = step_sleep._inputs(initial)
    if sleep._variant() or noslip:
        item, extra = _sleep_variant(sim, sleep, item, noslip=noslip)
        inputs.update(extra)
    return item, inputs


def _sleep_variant(sim, sleep, item, *, noslip=False):
    """The sleep advance with the selected decision, wake, joints and support state, and its initial state.

    With ``noslip`` (``Options(noslip="sleep")``) the advance first takes the wake requests and quiet
    times that noslip_sleep left in its own state this step (``noslip_sleep.prepare``).
    """
    hooks, state, initial, reads = [], [], {}, ()
    if noslip:
        hooks.append(('prepare', 'noslip_sleep', partial(noslip_sleep.prepare, mapped=sleep.bodies >= 0)))
        reads = noslip_sleep.SLEEP_READS
    nenv = sim._data.nenv
    thresholds = dict(linear_threshold=float(sleep.linear_threshold), angular_threshold=float(sleep.angular_threshold))
    if sleep.decision == 'hysteresis':
        ring = sleep.hysteresis
        hooks.append(('decision', 'sleep_hysteresis', partial(
            sleep_hysteresis.step, device=sim._device, **thresholds, enter_threshold=ring.enter_threshold,
            exit_threshold=ring.exit_threshold, enter_duration=float(sleep.sleep_duration),
            exit_duration=ring.exit_duration)))
        state.extend(sleep_hysteresis.fields(sleep.nbody, ring.capacity))
    if sleep.decision == 'island_energy':
        hooks.append(('decision', 'sleep_island_energy', partial(
            sleep_island_energy.step, device=sim._device, activity_threshold=sleep.energy.activity_threshold,
            max_activity_threshold=sleep.energy.max_activity_threshold, sleep_duration=float(sleep.sleep_duration))))
    if sleep.wake == 'excitation':
        limits = sleep.excitation
        hooks.append(('wake', 'sleep_excitation', partial(
            sleep_excitation.step, device=sim._device, decay=limits.decay, single_limit=limits.single_limit,
            accumulated_limit=limits.accumulated_limit)))
        state.extend(sleep_excitation.fields(sleep.nbody))
    if sleep.joints is not None:
        joints = sleep.joints
        hooks.append(('transition', 'loop_sleep_transition', partial(
            loop_sleep_transition.step, device=sim._device, joint_id=joints.joint_id, body_id=joints.body_id,
            resident=joints.resident)))
        state.extend(loop_sleep_transition.fields(len(joints.joint_id), sleep.nedge))
        initial['sleep_joint_enabled'] = np.broadcast_to(joints.enabled, (nenv, len(joints.joint_id))).copy()
    if sleep.decision == 'impulse_memory':
        memory = sleep.memory
        hooks.append(('decision', 'sleep_impulse_memory', partial(
            sleep_impulse_memory.step, device=sim._device, decay_rate=memory.decay_rate,
            single_limit=memory.single_limit, accumulated_limit=memory.accumulated_limit, quiet_limit=memory.quiet_limit,
            sleep_duration=float(sleep.sleep_duration))))
        state.extend(sleep_impulse_memory.fields(sleep.nbody))
    terms = []
    if sleep.supports is not None:
        state.extend(sleep_moving_frame.fields(sleep.nbody, sleep.nsupport))
        for name in ('sleep_frame_support', 'sleep_frame_previous'):
            initial[name] = np.broadcast_to(sleep.supports, (nenv, sleep.nbody)).copy()
        terms.append('sleep_moving_frame')
    if sleep.contacts:
        state.extend(_sleep.contact_fields(sleep.contacts))
        terms.append('island_impulse_wake, sleep_support_loss')
    if sleep.targets:
        state.extend(_sleep.target_fields(sleep.targets))
        terms.append('sleep_constraint_target')
    if sleep.gravity:
        state.extend(_sleep.gravity_fields(sleep.nbody))
        gravity = np.broadcast_to(np.asarray(sim._model.opt.gravity, dtype=sim._data.dtype), (nenv, 3))
        initial['sleep_gravity'] = gravity.copy()
        initial['sleep_previous_gravity'] = gravity.copy()
        terms.append('sleep_gravity_change')
    if sleep.source == 'noslip':
        terms.append('sleep_after_noslip')
    if not hooks and sleep.source != 'noslip':
        # Only before terms (supports, contacts, targets, gravity) and their state: the terms run on the host
        # before the step and read and write the sleep fields through this topic's handle (sim.read / sim.write
        # of the resident batch on trainium), the step only carries their state. The plain advance (its kernel,
        # its resident program on trainium) runs with the extra fields as carried state, on every device.
        return step_sleep._Advance(item.binding, item.phase, (*item.state, *state), sleep=item.sleep), initial
    names = ', '.join(dict.fromkeys([name for _, name, _ in hooks] + terms))
    _host(sim, 'sleep', names)
    return step_sleep._variant(item, tuple(hooks), tuple(state), reads), initial


def _plain(name):
    return name.removeprefix('sleep_')


class Solver(attach.Solver):
    """Handle of the attached solver topic: PGS histories, NoSlip variant state and the sleep advance.

    ``read`` returns the PGS histories under their own names (``pgs_type``, ``pgs_impulse``, ...), with
    the extra state of the selected PGS variant (``pgs_clutch_*``, ``pgs_motor_*``, ...), the extra
    state of the selected NoSlip variant (``noslip_anchor_*``, ``noslip_conveyor_velocity``), the extra
    state of the selected TGS variants (``tgs_frame_*``, ``tgs_stick_*``, ``tgs_transport_*``,
    ``tgs_distance_*``, ``tgs_exit_*``) and the sleep ports and extra sleep state without their batch prefix
    (``sleeping``, ``body_island``, ``ring_head``, ``frame_pose``, ``contact_id``, ``target_history_id``,
    ``gravity``, ...). ``write`` takes the sleep inputs
    (``wake_request``, ``xfrc_applied``, ...), the extra sleep state, the PGS, NoSlip and TGS fields; it
    replaces the whole batch. ``reset`` restores the selected environments with their declared
    histories and, with cone groups, their fixed constraint-row keys.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('solver')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The solver options that were attached.
    extensions : sequence, optional
        The step extensions the options declared; their state makes up ``fields``.
    """

    topic = 'solver'
    OPERATORS = OPERATORS
    STEP_FIELDS = MappingProxyType({name: needed for name, needed in TERM_STATE.items()
                                    if OPERATORS[name].mode == 'step'})

    def __init__(self, sim, options, *, extensions=()):
        super().__init__(sim, options)
        kinds = {'real': np.dtype(sim._data.dtype), **{kind: np.dtype(dtype) for kind, dtype in _KINDS.items()}}
        fields = {}
        for item in extensions:
            for spec in getattr(item, 'state', ()):
                name = spec.name.removeprefix('sleep_') if isinstance(item, step_sleep._Advance) else spec.name
                fields[name] = (layout.field_shapes(spec, sim._model)[0], kinds[spec.kind])
        self.fields = fields
        self._pgs = tuple(spec.name for item in extensions if item.binding.segment == step_pgs.EXTENSION.binding.segment
                          for spec in item.state)
        self._noslip = tuple(spec.name for item in extensions if item.binding.segment == step_noslip.BINDING.segment
                             and not isinstance(item, step_sleep._Advance) for spec in item.state)
        self._tgs = tuple(spec.name for item in extensions if item.binding.segment == step_tgs._SEGMENT
                          for spec in item.state)
        self._sleep = {_plain(spec.name): spec.name for item in extensions if isinstance(item, step_sleep._Advance)
                       for spec in item.state[len(step_sleep.FIELDS):]}

    def _check(self, names):
        unknown = sorted({name for name in names if _plain(name) not in self.fields})
        if unknown:
            attached = ', '.join(self.fields) or 'none'
            raise ValueError(f'solver solver: no field {", ".join(unknown)}; attached fields: {attached}')

    def read(self, *fields, env_ids=None):
        """Return a copy of attached solver state.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields`` (sleep fields with or without their ``sleep_`` prefix); none
            reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first.

        Raises
        ------
        NotImplementedError
            The attached options keep no state.
        ValueError
            A name is not an attached field.
        """
        if not self.fields:
            raise NotImplementedError('solver solver: read needs method="pgs", a NoSlip or TGS variant with state '
                                      'or sleep; no other choice of this topic keeps state')
        names = fields or tuple(self.fields)
        self._check(names)
        state = {}
        if self._pgs or self._noslip or self._tgs:
            snapshot = step_pgs.read_state(self._sim)
            state.update((name, snapshot[name]) for name in (*self._pgs, *self._noslip, *self._tgs))
        if self.options.sleep is not None:
            state.update(step_sleep.read(self._sim))
        if env_ids is None:
            return {name: state[_plain(name)] for name in names}
        ids = self._sim._env_ids(env_ids)
        return {name: state[_plain(name)][ids] for name in names}

    def write(self, env_ids=None, **fields):
        """Replace solver state or sleep inputs of the whole batch for the following steps.

        Parameters
        ----------
        env_ids : None
            Must be None: a write replaces every environment.
        **fields : ndarray
            New values by name: the PGS, NoSlip and TGS fields, the extra sleep state and the sleep
            inputs (``wake_request``, ``xfrc_applied``, ...), each of the field's full shape and dtype.
            Every field is checked before any is stored, so a refused write changes nothing.

        Raises
        ------
        NotImplementedError
            The attached options keep no state, or ``env_ids`` is given.
        ValueError
            A name is not writable, or an array has the wrong shape or dtype, or ``tgs_distance_body``
            holds an id outside ``[0, nbody)`` or a pair whose two ends are the same body, or a sleep id the
            step would index out of range (``step_sleep.check_ids``, against the written or stored mask): a
            valid ``edges`` pair outside ``[0, nbody)``, an enabled ``attachments`` row whose support is
            outside ``[0, nsupport)`` or whose body is outside ``[0, nbody)``, a valid ``contact_body`` pair
            outside ``[0, nbody)``, an enabled ``target_body`` outside ``[-1, nbody)`` or a ``frame_support``
            outside ``[-1, nsupport)``. Slots that are not live may hold any id.
        """
        writable = {*self._pgs, *self._noslip, *self._tgs, *self._sleep}
        if self.options.sleep is not None:
            writable.update(step_sleep.PORTS.reads)
        if not writable:
            raise NotImplementedError('solver solver: write needs method="pgs", a NoSlip or TGS variant with state '
                                      'or sleep; no other choice of this topic keeps state')
        if env_ids is not None:
            raise NotImplementedError('solver solver: write replaces the whole batch; env_ids is not available')
        unknown = sorted(set(fields) - writable)
        if unknown:
            raise ValueError(f'solver solver: {", ".join(unknown)} not writable; '
                             f'writable: {", ".join(sorted(writable))}')
        if 'tgs_distance_body' in fields:
            # the step indexes the body tables with these ids; the attach checked only the starting ones
            tgs_distance_range.check_written(self._sim._model, fields['tgs_distance_body'])
        declared = {*self._pgs, *self._noslip, *self._tgs}
        histories = {name: value for name, value in fields.items() if name in declared}
        histories.update((self._sleep[name], value) for name, value in fields.items() if name in self._sleep)
        inputs = {name: value for name, value in fields.items() if name not in declared and name not in self._sleep}
        # the histories are checked before the sleep inputs are stored (step_sleep.write checks all of its own
        # first), so a refused write changes nothing
        attach.check_state(self._sim, **histories)
        written = {name: value for name, value in fields.items()
                   if name in self._sleep or (self.options.sleep is not None and name in step_sleep.PORTS.reads)}
        if written:
            # the sleep step and terms index the body and support tables with these ids (edges, attachments,
            # contact and target bodies, frame supports); checked here so the message names this handle
            step_sleep.check_ids(step_sleep._config(self._sim._model), written, lambda: step_sleep.read(self._sim),
                                 label='solver solver: sleep')
        if inputs:
            step_sleep.write(self._sim, **inputs)
        if histories:
            attach.write_state(self._sim, **histories)

    def reset(self, env_ids=None):
        """Restore environments to their initial state, declared solver histories included.

        With cone groups the fixed constraint-row keys of those environments are restored as well.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.
        """
        step_extension.reset(self._sim, env_ids)
        if self.options.cone_groups:
            _restore_row_keys(self._sim, env_ids)
