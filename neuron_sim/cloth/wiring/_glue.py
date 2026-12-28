"""Shared glue of the cloth wiring: optional state fields, the step selection and per-environment layouts.

All per-environment cloth arrays are in slot order: nodes by slot (``node_id[..., 0]`` is the material
vertex, live prefix ``count``), faces by ``face_id``, hinges by ``hinge_id`` and seams by ``seam_id``.
Operators take one shared topology, so the glue works one environment row at a time and reorders
material-order parameters with the row's ids.

``OPTIONAL`` lists the state fields a selection may add to the cloth step state: name -> (axes, kind,
default). Axes are those of ``cloth_step_state`` (``node``, ``face``, ``hinge``, ``seam``, ``xyz``, a
number) or a free axis whose length comes from the given initial value. A default of ``None`` must be
given in ``Options(fields=...)``; a string default names the field or snapshot array it copies.
``RANGES[field]`` is the closed interval ``(low, high)`` (None for no bound) that the values of a field must
lie in; :func:`out_of_range` checks it at attach and in ``Solver.write``, so one bad environment row is refused
there and not in the middle of a later step.
``NEEDS[(field, value)]`` lists the optional fields a step option reads; the wired step reads and writes
them, together with ``cloth_applied_force`` when a term adds force.

A step variant is the ``entry`` of its ``Stage('step', option=..., value=...)`` row:
``step(mesh, config, data, result, fields, row)`` writes the row's forces (and history) into ``result``
and the optional step fields into ``fields``. A stitch variant (``Options(stitch=...)``) is called inside
``cloth_batch_state.loads`` instead: ``step(mesh, config, data, fields, row, position, velocity, damage,
active)`` returns the row's stitch result in the form of ``cloth_seam_damage``; the sliding stitches call
the friction heat (``Options(friction_heat=True)``) on their own result. An integrator variant
(``Options(integrator=...)``) is called in place of the SVK membrane and ``cloth_node_step``, after the
row's external force is complete: ``step(mesh, config, data, result, fields, row, dt, damping)`` writes the
row's forces and motion into ``result``. Its module names its parameters in ``REQUIRED`` and ``ACCEPTED``.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime.layout import FieldSpec

CONFIG_KEY = 'cloth_step_entry.wiring'
APPLIED = 'cloth_applied_force'

OPTIONAL = MappingProxyType({
    'cloth_applied_force': ('node xyz', 'real', 0.),
    'cloth_temperature': ('node', 'real', None),
    'cloth_heat_capacity': ('node', 'real', None),
    'cloth_temperature_back': ('node', 'real', 'cloth_temperature'),
    'cloth_water': ('node', 'real', 0.),
    'cloth_face_water': ('face', 'real', 0.),
    'cloth_plastic_strain': ('face 3', 'real', 0.),
    'cloth_relaxation_history': ('face branch 3', 'real', 0.),
    'cloth_gas': ('chamber', 'real', None),
    'cloth_gas_energy': ('chamber', 'real', None),
    'cloth_previous_position': ('node xyz', 'real', 'position'),
    'cloth_seam_angle': ('seam', 'real', 0.),
    'cloth_slip': ('stitch', 'real', 0.),
    'cloth_zip_closure': ('zip', 'real', 0.),
    'cloth_zip_progress': ('', 'real', 0.),
    'cloth_stitch_damage': ('pair', 'real', 0.),
})

RANGES = MappingProxyType({
    'cloth_water': (0., None),
    'cloth_face_water': (0., None),
    'cloth_gas': (0., None),
    'cloth_gas_energy': (0., None),
    'cloth_zip_closure': (0., 1.),
    'cloth_zip_progress': (0., 1.),
    'cloth_stitch_damage': (0., 1.),
})

NEEDS = MappingProxyType({
    ('membrane', 'hygrostrain'): ('cloth_face_water',),
    ('membrane', 'hygro_seam'): ('cloth_face_water',),
    ('membrane', 'thermal_metric'): ('cloth_temperature',),
    ('membrane', 'thermal_relaxation'): ('cloth_temperature', 'cloth_relaxation_history'),
    ('bending', 'thermal'): ('cloth_temperature', 'cloth_temperature_back'),
    ('stitch', 'sliding'): ('cloth_slip',),
    ('friction_heat', True): ('cloth_temperature', 'cloth_heat_capacity'),
})

DEFAULTS = MappingProxyType({'membrane': 'svk', 'bending': 'crease', 'stitch': 'damage', 'integrator': 'explicit',
                             'friction_heat': False})

UV = frozenset({
    'cloth_orthotropic', 'cloth_tension_field', 'cloth_prestress', 'cloth_plastic_metric', 'cloth_cyclic_damage',
    'cloth_directional_bend', 'cloth_membrane_damping', 'cloth_dissipation_heat', 'cloth_heat_diffusion',
    'cloth_plastic_heat', 'cloth_thermal_metric', 'cloth_thermal_relaxation', 'cloth_seam_water',
    'cloth_moisture_transport', 'cloth_hygrostrain', 'cloth_hygro_seam', 'cloth_thermal_bend', 'cloth_strain_limit',
    'cloth_membrane_implicit',
})

_SLOTS = {'node': 'node_id', 'face': 'face_id', 'hinge': 'hinge_id', 'seam': 'seam_id'}
_LENGTHS = {'branch': ('cloth_thermal_relaxation', 'branch_stiffness'), 'pair': ('cloth_seam_water', 'pairs'),
            'stitch': ('cloth_sliding_seam', 'coordinate'), 'zip': ('cloth_zip_seam', 'samples')}


@dataclass(frozen=True, eq=False)
class Config:
    """The selection the wired cloth step reads from ``model.stat[CONFIG_KEY]``.

    selection   Options field -> operator of the selected step variant.
    steps       Options field -> glue function of that operator (the ``entry`` of its row).
    uv          material warp/weft coordinates (F, 3, 2), or None.
    parameters  keyword parameters of the selected operators, by operator name.
    fields      optional state fields that are ports of the step (read and written back).
    timestep    the frozen ``dt`` of the cloth advance (see :func:`timestep`).
    device      the Sim's device (``'reference'``, ``'sim'``); the step variants run their operators there: on
                ``'reference'`` the NumPy references, on ``'sim'`` the kernels.
    """

    selection: Mapping
    steps: Mapping
    uv: object
    parameters: Mapping
    fields: tuple
    timestep: object = None
    device: str = 'reference'

    def variant(self, option):
        """The glue function of the operator selected for ``option``, or None for the default."""
        return self.steps.get(option)

    def parameters_of(self, name):
        return self.parameters.get(name, MappingProxyType({}))


@dataclass(frozen=True, eq=False)
class Wiring:
    """What a selection adds to the cloth advance (built by :func:`wire`)."""

    specs: tuple
    initial: Mapping
    step: tuple
    selection: Mapping
    users: Mapping
    config: Config | None
    uv: object = None


def no_kernel(model, G=1):
    raise NotImplementedError('the wired cloth step runs on the host (cpu and simulator devices); the trainium cloth '
                              'program does not include it')


def cloth(sim):
    """``(ClothModel, Options)`` of the cloth advance attached to ``sim``."""
    solver = sim.solver('cloth')
    return solver.model, solver.options


def uv(sim):
    """The warp/weft coordinates (F, 3, 2) per material face corner that the attached cloth froze from
    ``Options(uv=...)``, or None. A copy taken at attach: the terms and the step variants read the same
    coordinates, and later edits of the caller's array change neither."""
    return sim.solver('cloth').uv


def node_reference(model, node_id_row, count):
    """Material reference positions (count, 3) of the live node slots of one environment row."""
    return model.reference[np.asarray(node_id_row)[:count, 0]]


def material_uv(model, uv):
    """Warp/weft coordinates per material face corner (F, 3, 2), in the model's dtype."""
    from neuron_sim.errors import OptionsError

    value = np.asarray(uv, dtype=model.reference.dtype)
    if value.shape == (len(model.reference), 2):
        value = value[model.binding.initial.faces]
    if value.shape != (model.nface, 3, 2) or not np.isfinite(value).all():
        raise OptionsError(f'cloth Options.uv: expected finite ({len(model.reference)}, 2) per material vertex '
                           f'or ({model.nface}, 3, 2) per material face corner')
    return value


def face_uv(model, uv, face_id_row):
    """Slot-order warp/weft coordinates (F, 3, 2) of one environment row."""
    return material_uv(model, uv)[np.asarray(face_id_row)]


def hinge_uv(model, uv, hinge_id_row):
    """Slot-order UV triangles (H, 2, 3, 2) of one row's hinges (a, b, c, d): (a, b, c) and (b, a, d)."""
    corners = material_uv(model, uv)
    sides = model.binding.initial.sides
    turn = np.arange(3)
    left = corners[sides[:, 0, 0, None], (sides[:, 0, 1, None] + turn) % 3]
    right = corners[sides[:, 1, 0, None], (sides[:, 1, 1, None] + turn) % 3]
    return np.stack((left, right), axis=1)[np.asarray(hinge_id_row)]


def by_id(value, ids, length):
    """A scalar unchanged, or a material-order parameter (first axis ``length``) in the slot order ``ids``."""
    array = np.asarray(value)
    if array.ndim and array.shape[0] == length:
        return array[np.asarray(ids)]
    return array


def by_node(value, node_id_row, count, length):
    """A scalar unchanged, or a parameter in material vertex order (first axis ``length``) on the
    ``count`` live node slots of one row (``node_id_row`` is the row's (nnode, 2) node keys)."""
    array = np.asarray(value)
    if array.ndim and array.shape[0] == length:
        return array[np.asarray(node_id_row)[:count, 0]]
    return array


def node_slots(node_id_row, count, vertices, name, field='parameters'):
    """Live node slots of the material vertices ``vertices`` (any shape) in one row.

    A vertex without a live slot, or split into several slots, has no single slot: OptionsError (also a
    ValueError) naming ``field``, the ``Options`` field (``'parameters'`` for a step variant, ``'terms'`` for
    a term constant), and ``name``, the parameter that listed it."""
    from neuron_sim.errors import OptionsError

    keys = np.asarray(node_id_row)[:count, 0]
    vertices = np.asarray(vertices)
    if vertices.dtype.kind not in 'iu':
        raise OptionsError(f'cloth Options.{field}: {name}: expected integer material vertex indices')
    matches = keys[None, :] == vertices.reshape(-1, 1)
    if not np.all(matches.sum(axis=1) == 1):
        raise OptionsError(f'cloth Options.{field}: {name}: every material vertex must have exactly one live node '
                           'slot in each environment (a split vertex has several)')
    return matches.argmax(axis=1).reshape(vertices.shape)


def face_slots(face_id_row, faces):
    """Face slots of the material faces ``faces`` (any shape) in one row."""
    return np.argsort(np.asarray(face_id_row))[np.asarray(faces)]


def material_faces(model, faces, name, field='parameters'):
    """``faces`` as an integer array of material face ids, each in [0, nface).

    Checked before :func:`face_slots` maps them: there a -1 would pair with the last face slot and an id past
    the end would fail as a bare index error. OptionsError (also a ValueError) naming ``field`` (as for
    :func:`node_slots`) and ``name``, the parameter that listed them."""
    from neuron_sim.errors import OptionsError

    value = np.asarray(faces)
    if value.dtype.kind not in 'iu' or (value.size and (value.min() < 0 or value.max() >= model.nface)):
        raise OptionsError(f'cloth Options.{field}: {name}: material face ids must be integers in '
                           f'[0, {model.nface})')
    return value


def out_of_range(name, value):
    """Indices of the environment rows (first axis of ``value``) that hold a value outside ``RANGES[name]``
    or a value that is not finite; empty for a field with no range."""
    value = np.asarray(value)
    if name not in RANGES or not value.size:
        return np.zeros(0, np.intp)
    low, high = RANGES[name]
    rows = value.reshape(len(value), -1) if value.ndim else value.reshape(1, 1)
    bad = ~np.isfinite(rows)
    if low is not None:
        bad |= rows < low
    if high is not None:
        bad |= rows > high
    return np.flatnonzero(bad.any(axis=1))


def range_text(name):
    """``RANGES[name]`` in words: ``in [0, 1]`` or ``finite and >= 0``."""
    low, high = RANGES[name]
    if low is not None and high is not None:
        return f'in [{low:g}, {high:g}]'
    return f'finite and >= {low:g}' if low is not None else f'finite and <= {high:g}'


def seam_frames(model, faces_row, face_id_row, seam_id_row):
    """Sample edges (S, 2, 3, 2) of one row's seams, in seam slot order, as cloth_seam_rotation takes them.

    Each side samples the start and end of its stitched face edge and the third corner of that face, each
    a node slot taken at itself (both endpoints the same node; any coordinate gives the node)."""
    sides = model.binding.seam_sides[np.asarray(seam_id_row)]
    slots = face_slots(face_id_row, sides[..., 0])
    corners = (sides[..., 1, None] + np.arange(3)) % 3
    nodes = np.asarray(faces_row)[slots[..., None], corners]
    return np.repeat(nodes[..., None], 2, axis=-1)


def node_uv(model, uv, node_id_row, count, faces_row, face_id_row):
    """Warp/weft coordinates (count, 2) of the live node slots of one row.

    From ``uv`` per material vertex directly; from ``uv`` per material face corner through the row's
    faces, which must give every live slot one coordinate (ValueError otherwise)."""
    from neuron_sim.errors import OptionsError

    value = np.asarray(uv, dtype=model.reference.dtype)
    if value.shape == (len(model.reference), 2):
        return value[np.asarray(node_id_row)[:count, 0]]
    corners = face_uv(model, uv, face_id_row).reshape(-1, 2)
    slots = np.asarray(faces_row).reshape(-1)
    result = np.full((count, 2), np.nan, model.reference.dtype)
    result[slots] = corners
    if not np.isfinite(result).all() or not np.array_equal(result[slots], corners):
        raise OptionsError('cloth Options.uv: the face corners of a node slot give different warp/weft coordinates; '
                           'give one coordinate per material vertex')
    return result


def slot_edges(faces_row):
    """Sorted unique node slot pairs (P, 2) of the edges of one row's faces."""
    faces = np.asarray(faces_row)
    pairs = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    return np.unique(np.sort(pairs, axis=1), axis=0)


def by_edge(value, model, node_id_row, edges):
    """A scalar unchanged, or a parameter in material edge order (``model.edges``) on the slot ``edges``."""
    array = np.asarray(value)
    if not array.ndim or array.shape[0] != model.nedge:
        return array
    keys = np.sort(np.asarray(node_id_row)[:, 0][np.asarray(edges)], axis=1)
    index = {tuple(edge): row for row, edge in enumerate(np.asarray(model.edges).tolist())}
    return array[[index[tuple(edge)] for edge in keys.tolist()]]


def by_face(value, ids, length, rank=0):
    """Like :func:`by_id` for a face parameter whose value on one face has ``rank`` axes: an array with
    more axes and a first axis ``length`` is in material face order and is reordered to ``ids``."""
    if np.ndim(value) > rank:
        return by_id(value, ids, length)
    return np.asarray(value)


def by_side(value, ids, length):
    """A two-sided face parameter (one value, (F,) for both sides or (F, 2) per side, in material face order)
    in the slot order ``ids``: one value unchanged, else (F, 1) or (F, 2)."""
    array = by_id(value, ids, length)
    return array[:, None] if array.ndim == 1 else array


def timestep(dt):
    """One timestep from the cloth advance's frozen ``dt`` (a scalar or one value per node slot), or the
    advance of a Sim (``timestep(sim)``); the thermal terms take one timestep per environment."""
    from neuron_sim.errors import OptionsError

    if hasattr(dt, 'solver'):
        dt = dt.solver('cloth').material['dt']
    values = np.unique(np.asarray(dt))
    if values.size != 1:
        raise OptionsError('cloth Options.terms: expected one timestep for every node; the advance has several')
    return values[0]


def finite(*arrays):
    """True when every value of every array is finite.

    The host thermal terms skip an environment row whose state is not finite (a diverged row): its
    temperature and history stay as they are and the other rows step as usual, as the cloth advance keeps
    a diverged row to itself. Parameters shared by every row are still checked by the operators.
    """
    return all(np.isfinite(np.asarray(array)).all() for array in arrays)


def live(state, row):
    """One environment row of cloth state: node arrays (1, count, ...) and topology rows, by name."""
    get = state.__getitem__ if isinstance(state, Mapping) else (lambda name: getattr(state, name))

    def has(name):
        return name in state if isinstance(state, Mapping) else hasattr(state, name)

    count = int(get('count')[row])
    nodes = (slice(row, row + 1), slice(None, count))
    values = {'count': count}
    for name in ('position', 'velocity', 'mass', 'fixed'):
        if has(name):
            values[name] = get(name)[nodes]
    if has('node_id'):
        values['node_id'] = get('node_id')[row, :count]
    for name in ('faces', 'face_id', 'hinges', 'hinge_id', 'seam_edges', 'seam_id'):
        if has(name):
            values[name] = get(name)[row]
    for name in ('active', 'rest_angle', 'seam_active', 'seam_damage'):
        if has(name):
            values[name] = get(name)[row:row + 1]
    return values


def add_force(total, row, count, node_force):
    """Add one row's node force (count, 3) or (1, count, 3) into the accumulator (nenv, nnode, 3)."""
    if not total.flags.writeable:
        total = total.copy()
    total[row, :count] += np.asarray(node_force, total.dtype).reshape(count, 3)
    return total


def _selection(options, table):
    from neuron_sim.errors import OptionsError

    selection = {}
    for field, default in DEFAULTS.items():
        value = getattr(options, field)
        if value == default:
            continue
        rows = {stage.value: name for name, stage in table.items()
                if stage.mode == 'step' and stage.option == field}
        if value not in rows:
            allowed = ', '.join(repr(item) for item in (default, *rows))
            raise OptionsError(f'cloth Options.{field}: {field}={value!r}; expected one of {allowed}')
        selection[field] = rows[value]
    if selection.get('membrane') == 'cloth_laminate' and 'bending' in selection:
        raise OptionsError("cloth Options.membrane: membrane='laminate' replaces the crease force too; keep "
                           "bending='crease'")
    if 'integrator' in selection and 'membrane' in selection:
        raise OptionsError("cloth Options.integrator: integrator='implicit' brings its own membrane; keep "
                           "membrane='svk'")
    if 'friction_heat' in selection and selection.get('stitch') != 'cloth_sliding_seam':
        raise OptionsError("cloth Options.friction_heat: friction_heat=True heats sliding stitches; select "
                           "stitch='sliding'")
    return selection


def _parameters(selection, parameters, table):
    from neuron_sim.errors import OptionsError

    given = {name: MappingProxyType(dict(value)) for name, value in parameters.items()}
    stray = sorted(set(given) - set(selection.values()))
    if stray:
        raise OptionsError('cloth Options.parameters: parameters for operators that are not selected: '
                           f'{", ".join(stray)}')
    for name in selection.values():
        glue = table[name].entry.__globals__
        values = given.get(name, {})
        missing = sorted(set(glue['REQUIRED']) - set(values))
        unknown = sorted(set(values) - set(glue['REQUIRED']) - set(glue['ACCEPTED']))
        if missing or unknown:
            raise OptionsError(f'cloth Options.parameters: parameters of {name}: missing {missing}, unknown {unknown}')
    return MappingProxyType(given)


def _fields(model, snapshot, names, given, parameters, users):
    from neuron_sim.errors import OptionsError

    resolved = {}
    for name in names:
        axes, kind, default = OPTIONAL[name]
        if name in given:
            value = given[name]
        elif default is None:
            raise OptionsError(f'cloth Options.fields: give the initial value of {name} with '
                               f'Options(fields={{{name!r}: ...}}); '
                               f'{", ".join(users[name])} need it')
        elif isinstance(default, str):
            value = resolved[default] if default in resolved else getattr(snapshot, default)
        else:
            value = default
        resolved[name] = _initial(model, snapshot, name, axes.split(), kind, value, parameters)
    return resolved


def _initial(model, snapshot, name, axes, kind, value, parameters):
    from neuron_sim.errors import OptionsError

    dtype = np.dtype(snapshot.dtype) if kind == 'real' else np.dtype(np.bool_)
    value = np.asarray(value)
    nenv = snapshot.nenv
    full = value.ndim == len(axes) + 1
    shape = []
    for position, axis in enumerate(axes):
        if axis in _SLOTS:
            shape.append({'node': model.nnode, 'face': model.nface, 'hinge': model.nhinge, 'seam': model.nseam}[axis])
        elif axis == 'xyz':
            shape.append(3)
        elif axis.isdigit():
            shape.append(int(axis))
        elif value.ndim >= len(axes):
            length = value.shape[position + full]
            operator, key = _LENGTHS.get(axis, (None, None))
            given = parameters.get(operator, {}) if operator is not None else {}
            if key in given and np.ndim(given[key]) >= 2:
                expected = np.shape(given[key])[-2]
                if length != expected:
                    raise OptionsError(f'cloth Options.fields: {name}: expected {expected} values along its {axis} '
                                       'axis '
                                       f'(one per row of {operator} {key!r}), got {length}')
            shape.append(length)
        elif axis in _LENGTHS and _LENGTHS[axis][1] in parameters.get(_LENGTHS[axis][0], {}):
            operator, key = _LENGTHS[axis]
            shape.append(np.shape(parameters[operator][key])[-2])
        else:
            raise OptionsError(f'cloth Options.fields: {name} has a free {axis} axis; '
                               'give its initial value in Options(fields=...)')
    shape = tuple(shape)
    if value.ndim == 0:
        result = np.full((nenv, *shape), value, dtype)
    elif full:
        if value.shape != (nenv, *shape):
            raise OptionsError(f'cloth Options.fields: {name}: expected shape {(nenv, *shape)}')
        result = value.astype(dtype)
    elif value.ndim == len(axes) and axes[0] in _SLOTS:
        material = {'node': len(model.reference), 'face': model.nface, 'hinge': model.nhinge,
                    'seam': model.nseam}[axes[0]]
        if value.shape != (material, *shape[1:]):
            raise OptionsError(f'cloth Options.fields: {name}: expected material order {(material, *shape[1:])}')
        result = np.zeros((nenv, *shape), dtype)
        ids = getattr(snapshot, _SLOTS[axes[0]])
        for row in range(nenv):
            if axes[0] == 'node':
                count = snapshot.count[row]
                result[row, :count] = value[ids[row, :count, 0]]
            else:
                result[row] = value[ids[row]]
    elif value.ndim == len(axes):
        if value.shape != shape:
            raise OptionsError(f'cloth Options.fields: {name}: expected shape {shape}')
        result = np.broadcast_to(value, (nenv, *shape)).astype(dtype)
    else:
        raise OptionsError(f'cloth Options.fields: {name}: expected a scalar, a {len(axes)}-axis material array or '
                           f'a {len(axes) + 1}-axis array with one row per environment')
    if kind == 'real' and not np.isfinite(result).all():
        raise OptionsError(f'cloth Options.fields: {name}: expected finite values')
    bad = out_of_range(name, result)
    if bad.size:
        raise OptionsError(f'cloth Options.fields: {name}: values must be {range_text(name)}; bad environments '
                           f'{bad.tolist()}')
    return result


def wire(options, model, snapshot, rows, table, timestep=None, device='reference'):
    """Check a cloth selection and return what it adds to the advance.

    ``rows`` are the resolved ``(name, stage, constants)`` terms, ``table`` the cloth ``OPERATORS``,
    ``timestep`` the frozen ``dt`` of the advance and ``device`` the Sim's device (both kept in the step
    configuration).
    ``cloth_chamber_energy`` is refused together with ``cloth_chamber_exchange`` or ``cloth_seam_vent``:
    they share ``cloth_gas`` in different units.
    """
    from neuron_sim.errors import OptionsError

    names = {name for name, _, _ in rows}
    if 'cloth_chamber_energy' in names and names & {'cloth_chamber_exchange', 'cloth_seam_vent'}:
        others = ', '.join(sorted(names & {'cloth_chamber_exchange', 'cloth_seam_vent'}))
        raise OptionsError(f'cloth Options.terms: cloth_chamber_energy keeps a gas mass in cloth_gas, {others} the '
                           'amount '
                           'pV; select one of them')
    selection = _selection(options, table)
    parameters = _parameters(selection, options.parameters, table)
    users = {}
    for name, stage in ((name, stage) for name, stage, _ in rows):
        for source in (*stage.reads.values(), *stage.writes.values()):
            field = source.partition('.')[2]
            if source.startswith('state.') and field in OPTIONAL:
                users.setdefault(field, []).append(name)
    step = {APPLIED} & set(users)
    for option, name in selection.items():
        for field in NEEDS.get((option, getattr(options, option)), ()):
            users.setdefault(field, []).append(name)
            step.add(field)
    uv = [name for name in (*selection.values(), *(name for name, _, _ in rows)) if name in UV]
    if uv and options.uv is None:
        raise OptionsError(f'cloth Options.uv: {", ".join(uv)} need warp/weft coordinates; give Options(uv=...)')
    material = None if options.uv is None else np.array(material_uv(model, options.uv), copy=True)
    if material is not None:
        material.setflags(write=False)
    names = tuple(name for name in OPTIONAL if name in users)
    stray = sorted(set(options.fields) - set(names))
    if stray:
        raise OptionsError(f'cloth Options.fields: initial values for fields nothing selected uses: {", ".join(stray)}')
    sources = {**parameters, **{name: constants for name, _, constants in rows}}
    initial = _fields(model, snapshot, names, options.fields, sources, users)
    specs = tuple(FieldSpec(name, initial[name].shape[1:], OPTIONAL[name][1], 'cloth', name) for name in names)
    step = tuple(name for name in names if name in step)
    config = None
    if selection or step:
        steps = MappingProxyType({option: table[name].entry for option, name in selection.items()})
        config = Config(MappingProxyType(dict(selection)), steps, material, parameters, step, timestep, device)
    return Wiring(specs, MappingProxyType(initial), step, MappingProxyType(dict(selection)),
                  MappingProxyType({name: tuple(value) for name, value in users.items()}), config, material)
