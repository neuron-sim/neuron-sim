"""Render selections carried by the model: what ``Options`` switched on, read by the step code and the terms."""

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.wiring.nonconvex_mesh import decomposed, piece_table

KEY = 'render_wiring'


def term_names(terms):
    """Operator names of ``Options.terms`` in the order given (a name or ``ops.Use``; a leading underscore
    names the same operator)."""
    return tuple((item.name if isinstance(item, ops.Use) else str(item)).lstrip('_') for item in terms)


def _split(model):
    """Whether ``model`` has meshes split into convex pieces by contact ``Options(nonconvex=...)``."""
    return getattr(model, 'arrays', None) is not None and decomposed(model)


def geom_rows(model, table, axis=0):
    """A per-geom table with one entry per model geom along ``axis``.

    Per-geom render tables are given per MJCF geom, the ids every render output reports. On a Sim whose
    meshes contact ``Options(nonconvex=...)`` split into convex pieces, a table with one entry per MJCF geom
    (``model.nsourcegeom``) is widened so that every piece takes the entry of its geom
    (``nonconvex_mesh.piece_table``); a table with one entry per piece, and any table of another model, is
    returned as given.
    """
    table = np.asarray(table)
    if not _split(model) or table.ndim <= axis:
        return table
    return piece_table(model, table, axis)


def geom_count(model):
    """The per-geom table length(s) ``model`` takes, for messages: ``ngeom=G``, or on a split model also
    ``nsourcegeom=S`` (one entry per MJCF geom)."""
    if _split(model):
        return f'nsourcegeom={int(model.nsourcegeom)} MJCF geoms or ngeom={int(model.ngeom)} pieces'
    return f'ngeom={int(model.ngeom)}'


def selection(options):
    """The switched-on render selections of ``options``: ``terms`` (names in order) and each set field."""
    chosen = {}
    if options.terms:
        chosen['terms'] = term_names(options.terms)
    kind = getattr(options, 'shadow_map', 'ray')
    if options.shadows and kind != 'ray':
        chosen['shadow_map'] = kind
    if (options.shadows and kind != 'ray') or maps_lit(options):
        chosen['shadow_size'] = int(options.shadow_size)
        chosen['shadow_bias'] = tuple(float(value) for value in options.shadow_bias)
        if kind == 'cascade':
            chosen['cascade'] = cascade(options.cascade)
        if kind == 'soft':
            chosen['light_size'] = float(options.light_size)
    return chosen


def maps_lit(options):
    """True when light outside the shadow step is shadowed by depth maps: the spot lights of the lighting step
    (``spotlight='shadow_map'``) or the projector_light term."""
    return getattr(options, 'spotlight', 'cone') == 'shadow_map' or 'projector_light' in term_names(options.terms)


def cascade(value):
    """``Options.cascade`` as a read-only mapping: ``splits`` (K+1 view distances, near to far), ``fit``
    ('frustum', 'stable' or 'union') and ``overlap`` (view units). A sequence gives the splits alone."""
    from neuron_sim.errors import OptionsError

    if isinstance(value, Mapping):
        unknown = set(value) - {'splits', 'fit', 'overlap'}
        if unknown:
            raise OptionsError(f'render Options.cascade: cascade has no key {", ".join(sorted(unknown))}')
        splits, fit, overlap = value.get('splits', ()), value.get('fit', 'frustum'), value.get('overlap', 0.)
    else:
        splits, fit, overlap = value, 'frustum', 0.
    return MappingProxyType({'splits': tuple(float(edge) for edge in splits), 'fit': fit, 'overlap': float(overlap)})


def prepare(chosen):
    """``Model -> Model`` that stores ``chosen`` in the model statics, or None when nothing is chosen."""
    if not chosen:
        return None
    frozen = MappingProxyType(dict(chosen))

    def apply(model):
        return replace(model, stat={**model.stat, KEY: frozen})

    return apply


def device(model):
    """The device code of the Sim the selections were attached on (``'reference'``, ``'sim'`` or ``'trn'``):
    the inserts and variants that the host passes compute launch their kernels there. ``'reference'`` when
    nothing was switched on."""
    return selected(model, 'device') or 'reference'


def selected(model, field):
    """The value stored for ``field``, or None when it was not switched on."""
    return chosen(model.stat, field)


def chosen(stat, field):
    """As :func:`selected`, from the model statics (``model.stat``) that a term reads."""
    return stat.get(KEY, {}).get(field)
