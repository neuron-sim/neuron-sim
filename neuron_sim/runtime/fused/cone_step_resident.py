"""Resident contact and constraint assembly, cone solve and Euler handoff.

The caller supplies current geometry, kinematics and smooth dynamics. No
constraint rows, contact records or row keys survive as inputs to this plan.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv, resident_plan as _resident_plan
from neuron_sim.solver.core.cone_step import kernel as cone_step
from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor
from neuron_sim.solver.core.cone_step.static import BINDING
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.types import DisableBit, IntegratorType, SolverType

OPERATOR = Operator(
    name="cone_step_resident",
    summary="Resident contact and constraint assembly, cone solve and Euler handoff.",
    reference=(),
    kernel=("build", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)


def _owners(rows):
    keys = ('efc_type', 'efc_id')
    shape = (128, 1, rows.nefc_max, 1)
    tables = tuple(np.broadcast_to(getattr(rows, key).reshape(1, 1, -1, 1), shape).astype(np.int32)
                   for key in keys)
    context = _conv.Context(1)
    context.temp(rows.nefc_max, 1, nl.int32)
    context.instructions['DMA'] = 4

    @nki.jit
    def owners():
        tile = nl.ndarray(shape, dtype=nl.int32, buffer=nl.sbuf)
        outputs = []
        for index in range(2):
            nisa.dma_copy(dst=tile, src=_conv.shared_constant(tables[index]))
            result = nl.ndarray(shape, dtype=nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tile)
            outputs.append(result)
        return tuple(outputs)

    return _conv.Kernel('row_owners', (), keys, 1, context.instructions, context.peak, owners, ())


def _cg_specs(model, rows):
    cones = len(cone_rows(model).slots)
    specs = dict.fromkeys(('history', 'Ma', 'grad', 'gradold', 'Mgradold', 'searchold', 'direction'), 'qacc')
    specs.update(dict.fromkeys(('cost', 'gauss', 'alpha', 'improvement'), Tensor((1,))))
    specs.update(dict.fromkeys(('entry_active', 'next_active', 'committed', 'rounds'), 'solver_niter'))
    if rows:
        specs['Jaref'] = Tensor((rows,))
    if cones:
        specs.update(fri=Tensor((cones, 6)), u=Tensor((cones, 6)), dm=Tensor((cones,)))
    return specs


def _plan(model, *, solve_only=False):
    if not solve_only and model.opt.integrator != IntegratorType.EULER:
        raise NotImplementedError('resident cone handoff requires Euler')
    if (model.opt.disableflags & DisableBit.CONSTRAINT or not model.opt.disableflags & DisableBit.ISLAND
            or model.opt.noslip_iterations or model.opt.solver not in (SolverType.NEWTON, SolverType.CG)):
        raise NotImplementedError('requires monolithic Newton or CG constraints without noslip')
    rows = make_constraint_layout(model)
    inputs, values, current, commits, workspace, steps = {}, {}, {}, {}, {}, []

    def append(name, kernel, exports, auxiliary=None):
        reads = kernel.reads if kernel.input_names is None else kernel.input_names
        writes = kernel.writes if kernel.output_names is None else kernel.output_names
        ports = {key: auxiliary[key] for key in (*reads, *writes) if auxiliary and key in auxiliary}
        sources = {}
        for key in reads:
            if key not in current:
                inputs[key] = current[key] = key
            sources[key] = current[key]
        targets = {}
        for key in writes:
            version = targets[key] = current[key] = f'{name}_{key}'
            values[version] = ports.get(key, key)
            if key in exports:
                commits[key] = version
        steps.append(Stage(name, kernel, sources, targets, auxiliary=ports))

    if not solve_only:
        for index, leaf in enumerate(contact_assemble.build(model).steps):
            append(f'contacts_{index}', leaf, contact_assemble.BINDING.writes)
    if rows.nefc_max:
        owners = _owners(rows)
        append('owners', owners, () if solve_only else owners.writes)
        if not solve_only:
            append('rows', constraint_assemble.build(model), constraint_assemble.BINDING.writes)
    if model.opt.solver == SolverType.NEWTON:
        append(BINDING.segment, cone_step.build(model), BINDING.writes)
    else:
        if rows.nefc_max:
            append('gather', cone_step._leaf(model, 1, 'assemble'), ())
        specs = _cg_specs(model, rows.nefc_max)
        _, leaves = solve_cg._plan_and_leaves(model, 1)
        for leaf in leaves:
            if leaf.segment == 'cg_iteration':
                for key in ('gradold', 'Mgradold', 'searchold'):
                    current[key] = current['history']
                current['rounds'] = current['solver_niter']
                for index in range(model.opt.iterations):
                    append(f'round_{index}', leaf, BINDING.writes, specs)
                    if index + 1 < model.opt.iterations:
                        for key, version in steps[-1].outputs.items():
                            workspace[version] = f'buffer_{index % 2}_{key}'
                    current['entry_active'] = current['next_active']
            else:
                append(leaf.segment, leaf, BINDING.writes, specs)
        if rows.nefc_max:
            append('scatter', cone_step._leaf(model, 1, 'scatter'), BINDING.writes)
    if not solve_only:
        append('advance', integrate_euler.build(model), integrate_euler.BINDING.writes)
    return Plan(inputs, values, tuple(steps), commits, workspace)


def build(model):
    """Return a G=1 Plan for _resident_plan.build or _resident_plan.bind."""
    return model.cache((__name__, 'plan'), lambda: _plan(model))


def bind(model, data):
    """Bind already resident inputs; refresh the smooth/pose prefix before each run."""
    return _resident_plan.bind(model, data, build(model))
