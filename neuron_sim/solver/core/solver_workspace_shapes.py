"""Per-environment solver interfaces, independent of allocation and SBUF accounting."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.types import SolverType

OPERATOR = Operator(
    name="solver_workspace_shapes",
    summary="Per-environment solver interfaces, independent of allocation and SBUF accounting.",
    reference=(),
    kernel=(),
    static=(),
    host=("FieldShape", "Workspace", "constraint_update", "linesearch", "cholesky"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class FieldShape:
    """Logical axes and extents exclude the leading environment axis."""

    axes: tuple[str, ...]
    shape: tuple[int, ...]

    @property
    def tile_tail(self):
        return (self.shape[0], prod(self.shape[1:])) if self.shape else (1, 1)


@dataclass(frozen=True)
class Workspace:
    segment: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    fields: Mapping[str, FieldShape]

    def check_fields(self, fields: Mapping[str, FieldShape]):
        """Check the complete logical interface, including zero-length fields."""
        if fields.keys() != self.fields.keys():
            raise ValueError(f'{self.segment}: differing fields {fields.keys() ^ self.fields.keys()}')
        for name, expected in self.fields.items():
            if fields[name] != expected:
                raise ValueError(f'{self.segment}.{name}: expected {expected}, got {fields[name]}')

    def check_build(self, kernel):
        """Check the declared binding and the nonempty DMA arguments of a Kernel."""
        if (kernel.segment, kernel.reads, kernel.writes) != (self.segment, self.reads, self.writes):
            raise ValueError(f'{self.segment}: incompatible kernel binding')
        for names, actual in ((self.reads, kernel.input_names), (self.writes, kernel.output_names)):
            expected = tuple(name for name in names if all(self.fields[name].shape))
            if (names if actual is None else actual) != expected:
                raise ValueError(f'{self.segment}: expected arguments {expected}, got {actual}')
        inputs = kernel.reads if kernel.input_names is None else kernel.input_names
        for name, shape in zip(inputs, kernel.shapes, strict=True):
            expected = (128, layout._width(kernel.G), *self.fields[name].tile_tail)
            if shape != expected:
                raise ValueError(f'{self.segment}.{name}: expected {expected}, got {shape}')


def _workspace(segment, reads, writes, fields):
    names = dict.fromkeys((*reads, *writes))
    return Workspace(segment, reads, writes, MappingProxyType({name: fields[name] for name in names}))


def _solver_fields(model):
    specs = layout.table(model)

    def declared(name, *axes):
        return FieldShape(axes, layout.field_shapes(specs[name], model)[0])

    cones, width = cone_rows(model).rows.shape
    vector = FieldShape(('cone', 'component'), (cones, width))
    scalar = FieldShape((), ())
    hessian = scalar
    if cones and model.opt.solver == SolverType.NEWTON:
        hessian = FieldShape(('cone', 'component', 'component'), (cones, width, width))
    fields = {name: declared(name, 'row') for name in ('efc_D', 'efc_active', 'efc_frictionloss', 'efc_force')}
    fields.update({name: declared(name, 'dof') for name in ('qacc', 'qacc_smooth', 'qfrc_smooth', 'qfrc_constraint')})
    fields.update(efc_J=declared('efc_J', 'row', 'dof'), M=declared('M', 'mass_entry'),
                  Jaref=fields['efc_D'], active=fields['efc_active'], Ma=fields['qacc'], search=fields['qacc'],
                  fri=vector, u=vector, dm=FieldShape(('cone',), (cones,)), h=hessian,
                  gauss=scalar, cost=scalar, alpha=scalar, improvement=scalar)
    return fields


def constraint_update(model):
    """Resident update only, not context initialization."""
    reads = ('efc_J', 'efc_D', 'efc_active', 'efc_frictionloss', 'qacc', 'qacc_smooth', 'qfrc_smooth',
             'Jaref', 'Ma', 'fri')
    writes = ('efc_force', 'active', 'qfrc_constraint', 'gauss', 'cost', 'dm', 'u', 'h')
    return _workspace('_solver', reads, writes, _solver_fields(model))


def linesearch(model):
    reads = ('efc_J', 'M', 'efc_D', 'efc_active', 'efc_frictionloss', 'Jaref', 'qacc', 'search', 'Ma',
             'qfrc_smooth', 'cost', 'gauss', 'fri', 'u', 'dm')
    writes = ('alpha', 'improvement', 'qacc', 'Ma', 'Jaref')
    return _workspace('_solver_linesearch', reads, writes, _solver_fields(model))


def cholesky(model, *, order=None, nrhs=1):
    """One active block; order zero describes an empty group with no kernel launch."""
    if order is None:
        order = model.nv
    if type(order) is not int or not 0 <= order <= model.nv:
        raise ValueError(f'order must be an integer in [0, {model.nv}]')
    if type(nrhs) is not int or nrhs < 1:
        raise ValueError('nrhs must be a positive integer')
    matrix = FieldShape(('order', 'order'), (order, order))
    rhs = FieldShape(('order', 'rhs'), (order, nrhs))
    fields = dict(matrix=matrix, lower=matrix, rhs=rhs, solution=rhs, failed=FieldShape((), ()))
    return _workspace('_chol', ('matrix', 'rhs'), ('lower', 'failed', 'solution'), fields)
