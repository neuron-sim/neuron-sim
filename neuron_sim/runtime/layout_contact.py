# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Copyright 2016 Svetoslav Kolev
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0).
# Changes: static host layout and exchange.
"""Static collision families, condim capacities and single-environment exchange."""

# Box-box capacity from MuJoCo 4.1.0 src/engine/engine_collision_box.c face-clipping bound.
# Cylinder perturbation capacity from src/engine/engine_collision_convex.c (maxContacts, mjc_SubConvex).

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import cache, partial
from itertools import combinations, product
from math import ceil
from threading import local
from types import MappingProxyType
from weakref import WeakKeyDictionary

import numpy as np

from neuron_sim.runtime.layout import FieldSpec, bytes_per_partition
from neuron_sim.types import DisableBit, GeomType

FLAG_BITS = {"CONTACT_OVERFLOW": 8}
COUNTERS = ["contact_overflow"]
CONTACT_INACTIVE_DIST = 1e10
# mjc_PlaneCylinder can emit both disk edge points and both near-disk triangle points.
_WIDTH = dict(plane_sphere=1, plane_capsule=2, plane_ellipsoid=1, plane_cylinder=4, plane_convex=4,
              sphere_sphere=1, sphere_capsule=1, capsule_capsule=2, sphere_convex=1, capsule_convex=2,
              box_box=8, convex_convex=4, hfield_sphere=None, hfield_capsule=None, hfield_convex=4,
              sphere_ellipsoid=1, sphere_cylinder=1, capsule_ellipsoid=1, capsule_cylinder=2,
              ellipsoid_ellipsoid=1, ellipsoid_cylinder=1, cylinder_cylinder=4)


# Geom shapes that take part in collision, in GeomType order: the order the contact layout puts the two
# geoms of a pair in. SDF geoms have no routine in the layout and are left out.
PAIR_SHAPES = ('plane', 'hfield', 'sphere', 'capsule', 'ellipsoid', 'cylinder', 'box', 'mesh')
# Ordered shape pairs that never touch: a plane bounds no volume to hit another plane or a height field.
_NEVER_TOUCH = frozenset({('plane', 'plane'), ('plane', 'hfield')})


@cache
def _unsupported_pair_error():
    """The class ``UnsupportedPairError``, made once on first use.

    It derives from ``neuron_sim.errors.UnsupportedModelError``. The runtime core imports the errors module
    only inside functions, so the class is made here and reached as the module attribute
    ``UnsupportedPairError`` through the module ``__getattr__``.
    """
    from neuron_sim.errors import UnsupportedModelError

    class UnsupportedPairError(UnsupportedModelError):
        """A geom pair of the model has no contact routine.

        An ``ns.errors.UnsupportedModelError``, so also a ``NotImplementedError``. ``ns.Sim`` raises it
        unchanged when the model is made.
        """

    UnsupportedPairError.__qualname__ = 'UnsupportedPairError'
    return UnsupportedPairError


def __getattr__(name):
    """``UnsupportedPairError``: the error class of a geom pair with no contact routine."""
    if name == 'UnsupportedPairError':
        return _unsupported_pair_error()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def _ordered(first, second):
    """The two shape names in GeomType order, the order the contact layout routes a pair in."""
    try:
        return tuple(sorted((first, second), key=lambda shape: GeomType[shape.upper()]))
    except (KeyError, AttributeError):
        from neuron_sim.errors import InvalidArgumentError

        raise InvalidArgumentError(f'expected two geom shape names such as {", ".join(PAIR_SHAPES)}, '
                                   f'not {first!r} and {second!r}') from None


def pair_family(first, second):
    """The narrowphase family that collides two geom shapes, as the contact layout routes them.

    The shapes are put in GeomType order first, so the result does not depend on argument order. The
    family is ``'<left>_<right>'``; box and mesh shapes become ``convex``, except that two boxes keep
    ``box_box``.

    Parameters
    ----------
    first : str
        A geom shape name, lower case: one of ``PAIR_SHAPES`` or another ``GeomType`` name such as
        ``"sdf"``.
    second : str
        The other geom shape name.

    Returns
    -------
    str or None
        The family name, for example ``"sphere_convex"`` for a sphere and a box, so that
        ``"narrowphase_" + family`` names its operator. None when the pair never touches (a plane with a
        plane or a height field) or when no routine exists for it (for example two height fields, or an
        ellipsoid and a box); a model whose geoms of such a pair can touch is refused when its contact
        layout is built.

    Raises
    ------
    InvalidArgumentError
        A name is not a geom shape.
    """
    left, right = _ordered(first, second)
    if (left, right) in _NEVER_TOUCH:
        return None
    family = f'{left}_{right}'
    if family != 'box_box':
        family = family.replace('box', 'convex').replace('mesh', 'convex')
    return family if family in _WIDTH else None


@dataclass(frozen=True)
class Family:
    """Slices into the pair table and the (uncompacted) candidate arrays."""

    name: str
    pairs: slice
    slots: slice


@dataclass(frozen=True)
class ContactLayout:
    families: tuple[Family, ...]
    pair_geom: np.ndarray
    pair_id: np.ndarray
    pair_family: np.ndarray
    pair_dim: np.ndarray
    contact_dim: np.ndarray
    ncand: int
    candidates: MappingProxyType
    uncapped_candidates: MappingProxyType

    @property
    def npair(self):
        return len(self.pair_geom)

    @property
    def ncon_max(self):
        return len(self.contact_dim)


def _pairs(model):
    explicit = set()
    for index, (first, second) in enumerate(zip(model.pair_geom1, model.pair_geom2, strict=True)):
        explicit.add(tuple(sorted((first, second))))
        yield first, second, index
    weld = model.body_weldid
    parent = weld[model.body_parentid[weld]]
    excluded = set(model.exclude_signature)
    contype, affinity = model.geom_contype, model.geom_conaffinity
    by_body = defaultdict(list)
    for geom in np.flatnonzero(contype | affinity):
        by_body[int(model.geom_bodyid[geom])].append(geom)
    for left, right in combinations(sorted(by_body), 2):
        if weld[left] == weld[right] or (left << 16 | right) in excluded:
            continue
        if not model.opt.disableflags & DisableBit.FILTERPARENT and weld[left] and weld[right]:
            if weld[left] == parent[right] or weld[right] == parent[left]:
                continue
        for first, second in product(by_body[left], by_body[right]):
            if tuple(sorted((first, second))) not in explicit and (
                contype[first] & affinity[second] or contype[second] & affinity[first]
            ):
                yield first, second, -1


def _ro(values, *shape):
    array = np.asarray(values, dtype=np.int32)
    if shape:
        array = array.reshape(shape)
    array.flags.writeable = False
    return array


def _single(value):
    """``value`` rounded to float32, as a Python float.

    The window sizes the candidate buffer, which the data of a model is allocated with, while the steps run
    on ``model.cast(dtype)``: computed from float32-rounded sizes, the window is the same for a model and
    every cast of it. From float64 sizes a sphere of radius 0.05 over cells of 0.05 m gets 3 cells and its
    float32 cast 4 (float32(0.05) is a little above 0.05), and the float32 step overruns the buffer.
    """
    return float(np.float32(value))


def hfield_window(model, hill, geom, pair):
    asset = model.geom_dataid[hill]
    if pair >= 0:
        margin, gap = _single(model.pair_margin[pair]), _single(model.pair_gap[pair])
    else:
        margin = _single(model.geom_margin[hill]) + _single(model.geom_margin[geom])
        gap = _single(model.geom_gap[hill]) + _single(model.geom_gap[geom])
    diameter = 2 * (_single(model.geom_rbound[geom]) + margin + gap)

    def cells(samples, half):
        count = int(samples) - 1
        return min(count, max(2, ceil(diameter / (2 * _single(half) / count)) + 1))

    half_x, half_y = model.hfield_size[asset, :2]
    return cells(model.hfield_nrow[asset], half_y), cells(model.hfield_ncol[asset], half_x)


hfield_sphere_window = hfield_window


def declared_cones(model):
    """Return the (geom, signed axis) rows of the MJCF numeric neuron_sim_cones, or None without it.

    The numeric must hold a nonempty, even number of finite integers; the caller checks geom ids and axes.
    The numeric names MJCF geom ids. On a model with decomposed meshes (``geom_source``) each row gets the
    id of the one piece of its source geom; a box is never decomposed, so a carrier maps to one piece.
    """
    names = model.names.tobytes()
    for index, address in enumerate(model.name_numericadr):
        if not names.startswith(b'neuron_sim_cones\0', address):
            continue
        start, size = int(model.numeric_adr[index]), int(model.numeric_size[index])
        values = np.asarray(model.numeric_data[start:start + size])
        if not size or size % 2 or not np.isfinite(values).all() or not np.equal(values, np.trunc(values)).all():
            raise ValueError('expected integer cone geom and axis pairs')
        return _decomposed_rows(model, values.reshape(-1, 2).astype(np.int64))
    return None


def _decomposed_rows(model, rows):
    """``rows`` with each MJCF geom id replaced by its piece id on a model with decomposed meshes."""
    if 'geom_source' not in model.arrays:
        return rows
    source = np.asarray(model.geom_source)
    for row in rows:
        pieces = np.flatnonzero(source == row[0]) if 0 <= row[0] < int(model.nsourcegeom) else ()
        if len(pieces) != 1:
            raise ValueError('invalid cone geom or axis')
        row[0] = pieces[0]
    return rows


def cone_carrier(model, geom):
    """True when geom is a box that carries an analytic cone, attached (cone_axis) or declared in the
    MJCF numeric neuron_sim_cones."""
    if 'cone_axis' in model.arrays:
        return bool(model.cone_axis[geom])
    declared = declared_cones(model)
    return declared is not None and bool(np.any(declared[:, 0] == geom))


def hfield_convex_window(model, hill, geom, pair):
    """Window of a height-field/convex pair, or None when the pair keeps the fixed four slots.

    A field of at most four prisms keeps the fixed interval of _WIDTH['hfield_convex'] slots and
    whole-field prism order. A larger field gets a moving window of hfield_window cells, two prisms a cell.
    A box that carries an analytic cone keeps the fixed slots on any field: the cone writes one contact.
    """
    asset = model.geom_dataid[hill]
    prisms = 2 * (int(model.hfield_nrow[asset]) - 1) * (int(model.hfield_ncol[asset]) - 1)
    if prisms <= _WIDTH['hfield_convex'] or cone_carrier(model, geom):
        return None
    return hfield_window(model, hill, geom, pair)


# The ``Model.stat`` key that turns on the automatic contact cap (``with_automatic_cap``).
AUTOMATIC_CAP = 'contact_automatic_cap'


def _numeric_cap(model):
    """The ``max_contact_points`` numeric of the model, -1 without one."""
    names = model.names.tobytes()
    cap = -1
    for index, address in enumerate(model.name_numericadr):
        if names[address:names.index(b'\0', address)] == b'max_contact_points':
            cap = int(model.numeric_data[model.numeric_adr[index]])
    return cap


def _automatic_cap(model, counts):
    """``layout_constraint.automatic_contact_cap`` of ``counts``, candidates by condim."""
    # Local import: layout_constraint imports this module.
    from neuron_sim.runtime.layout_constraint import automatic_contact_cap

    return automatic_contact_cap(model, counts)


def with_automatic_cap(model):
    """``model`` as a Sim on the simulator or trainium runs it.

    A model with no ``max_contact_points`` numeric whose contact slots, one for every candidate, make more
    constraint rows than one partition holds comes back with ``stat[AUTOMATIC_CAP]`` set: its contact layout
    then caps each condim at ``layout_constraint.automatic_contact_cap``, as the numeric would, so the deepest
    contacts are kept and ``CONTACT_OVERFLOW`` is set past the cap. Every other model comes back unchanged. The
    reference device keeps one slot for every candidate.
    """
    if model.stat.get(AUTOMATIC_CAP) or _numeric_cap(model) >= 0:
        return model
    if _automatic_cap(model, Counter(make_contact_layout(model).contact_dim.tolist())) < 0:
        return model
    return replace(model, stat={**model.stat, AUTOMATIC_CAP: True})


def _build(model):
    names = model.names.tobytes()

    def name(address):
        return names[address:names.index(b'\0', address)].decode()

    cap = _numeric_cap(model)
    groups = defaultdict(list)
    for first, second, index in (() if model.opt.disableflags & DisableBit.CONTACT else _pairs(model)):
        first, second = sorted((first, second), key=model.geom_type.__getitem__)
        left, right = (GeomType(model.geom_type[geom]).name.lower() for geom in (first, second))
        if (left, right) in _NEVER_TOUCH:
            continue
        family = pair_family(left, right)
        if family is None:
            error = _unsupported_pair_error()
            raise error(f'no contact routine for {name(model.name_geomadr[first])!r} ({left}) and '
                        f'{name(model.name_geomadr[second])!r} ({right}); remove any explicit pair '
                        'and use contype/conaffinity bitmasks or a body exclude')
        if index >= 0:
            dim = model.pair_dim[index]
        else:
            _, dim = max((model.geom_priority[geom], model.geom_condim[geom]) for geom in (first, second))
        groups[family].append((first, second, index, dim))

    fams, geom, ids, fam_ids, dims, contact_dims = [], [], [], [], [], []
    by_dim, candidates = defaultdict(list), {}
    ncand = 0
    disabled = model.opt.disableflags
    perturb = disabled & DisableBit.NATIVECCD and not disabled & DisableBit.MULTICCD
    for family, width in _WIDTH.items():
        if family not in groups:
            continue
        if perturb and family in ('capsule_cylinder', 'cylinder_cylinder'):
            width = 5
        start, slot = len(geom), ncand
        for first, second, index, dim in groups[family]:
            if family in ('hfield_sphere', 'hfield_capsule'):
                rows, cols = hfield_window(model, first, second, index)
                width = 2 * rows * cols
            elif family == 'hfield_convex':
                window = hfield_convex_window(model, first, second, index)
                width = _WIDTH['hfield_convex'] if window is None else 2 * window[0] * window[1]
            key = (*sorted((first, second)), dim)
            candidates.setdefault(key, []).append((len(geom), ncand, width))
            geom.append((first, second))
            ids.append(index)
            fam_ids.append(len(fams))
            dims.append(dim)
            by_dim[dim].extend(range(ncand, ncand + width))
            ncand += width
        fams.append(Family(family, slice(start, len(geom)), slice(slot, ncand)))
    if cap < 0 and model.stat.get(AUTOMATIC_CAP):
        cap = _automatic_cap(model, {dim: len(indices) for dim, indices in by_dim.items()})
    uncapped_candidates = {}
    for dim, indices in sorted(by_dim.items()):
        count = len(indices)
        if cap < 0 or count <= cap:
            uncapped_candidates[dim] = _ro(indices)
        contact_dims.extend([dim] * (min(count, cap) if cap >= 0 else count))
    return ContactLayout(tuple(fams), _ro(geom, -1, 2), _ro(ids), _ro(fam_ids), _ro(dims), _ro(contact_dims), ncand,
                         MappingProxyType({key: tuple(value) for key, value in candidates.items()}),
                         MappingProxyType(uncapped_candidates))


def make_contact_layout(m):
    return m.cache(('contact', 'layout'), lambda: _build(m))


def check_supported(m):
    # A NaN or Inf height-field height is refused when the Sim is made, not the first time the convex
    # tables are built (local import: the runtime layer holds no module-level contact import).
    from neuron_sim.contact.core.mesh import check_hfield_heights

    check_hfield_heights(m)
    make_contact_layout(m)


def families(m):
    return tuple(family.name for family in make_contact_layout(m).families)


def _mapping(source, layout):
    contact = source.contact
    slots = np.full(source.ncon, -1, np.int32)
    cand = np.full(source.ncon, -1, np.int32)
    hits = np.zeros(layout.npair, bool)
    by_pair = defaultdict(list)
    for row in range(source.ncon):
        key = (*sorted(contact.geom[row]), contact.dim[row])
        by_pair[key].append(row)
    for key, rows in by_pair.items():
        entries = layout.candidates[key]
        capacity = sum(width for _, _, width in entries)
        if key[2] not in layout.uncapped_candidates or len(rows) > capacity:
            rows.sort(key=contact.dist.__getitem__)
        for pair, start, width in entries:
            if not rows:
                break
            hits[pair] = True
            count = min(width, len(rows))
            cand[rows[:count]] = np.arange(start, start + count)
            rows = rows[count:]
    for dim in np.unique(contact.dim):
        rows = np.flatnonzero((cand >= 0) & (contact.dim == dim))
        dest = np.flatnonzero(layout.contact_dim == dim)
        if dim in layout.uncapped_candidates:
            slots[rows] = dest[np.searchsorted(layout.uncapped_candidates[dim], cand[rows])]
            continue
        if len(rows) > len(dest):
            rows = rows[np.argsort(contact.dist[rows], kind='stable')[:len(dest)]]
        slots[rows] = dest[:len(rows)]
    return slots, cand, hits


def slot_of_contact(mjm, mjd, m):
    """Map current MuJoCo rows to condim-grouped slots; -1 denotes pair or group overflow."""
    return _mapping(mjd, make_contact_layout(m))[0]


_batch = local()


def _read(name, tail, zero, mjm, source, model):
    layout = make_contact_layout(model)
    contact = source.contact
    if not hasattr(_batch, 'pending'):
        _batch.pending = WeakKeyDictionary()
    pending = _batch.pending
    state = (contact.geom.tobytes(), contact.dim.tobytes(), contact.dist.tobytes())
    entry = pending.get(source)
    if name == 'pair_hit' or entry is None or entry[0] is not layout or entry[1] != state:
        entry = (layout, state, _mapping(source, layout))
        pending[source] = entry
    slots, cand, hits = entry[2]
    if name == 'pair_hit':
        return hits
    if name == 'broadphase_geom':
        return np.where(hits[:, None], layout.pair_geom, -1)
    if name == 'ncon':
        pending.pop(source, None)
        return np.count_nonzero((slots >= 0) & (contact.dist < contact.includemargin))
    if name == 'contact_dim':
        return layout.contact_dim
    candidate = name.startswith('cand_')
    field = name.split('_', 1)[1]
    dest = cand if candidate else slots
    valid = dest >= 0
    values = cand if field == 'cand' else getattr(contact, field)
    result = np.full((layout.ncand if candidate else layout.ncon_max, *tail), zero, dtype=values.dtype)
    result[dest[valid]] = values.reshape(len(dest), *tail)[valid]
    return result


def _size(axis, model):
    return getattr(make_contact_layout(model), axis)


def _field(name, axis=None, tail=(), kind='real', zero=0):
    shape = (partial(_size, axis), *tail) if axis else ()
    return FieldSpec(name, shape, kind, 'contact', partial(_read, name, tail, zero), zero=zero)


FIELDS = (
    _field('pair_hit', 'npair', kind='bool', zero=True),
    _field('broadphase_geom', 'npair', (2,), 'int', -1),
    *(_field(f'{prefix}_{field}', axis, tail, zero=zero)
      for prefix, axis in [('cand', 'ncand'), ('contact', 'ncon_max')]
      for field, tail, zero in [('dist', (), CONTACT_INACTIVE_DIST), ('pos', (3,), 0), ('frame', (3, 3), 0)]),
    _field('contact_geom', 'ncon_max', (2,), 'int', -1),
    _field('contact_adhesion', 'ncon_max'),
    *(_field('contact_' + field, 'ncon_max', tail) for field, tail in
      [('includemargin', ()), ('friction', (5,)), ('solref', (2,)), ('solreffriction', (2,)), ('solimp', (5,))]),
    _field('contact_dim', 'ncon_max', kind='int'), _field('contact_cand', 'ncon_max', kind='int', zero=-1),
    _field('ncon', kind='int'),
)


def sbuf_bytes(m):
    """Per-environment pair, candidate and contact slot budget, excluding scalar ncon."""
    return sum(bytes_per_partition(spec, m, 1) for spec in FIELDS if spec.shape)
