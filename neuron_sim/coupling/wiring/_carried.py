"""Node sets that a link with a coupling step carries in its own state, and the step extension that advances them.

A set is given as a mapping (or a named tuple) of environment-first arrays; it is stored as ``<side>_<field>``.
Fields named optional start at zero, with the shape of the set's ``position``, when they are not given.
``position`` is (env, node, ...); the vector fields (``velocity`` and the loads) have its shape, the per-node
fields (masses, inverse masses, masks, density) its first two axes.

A row of a set that holds a NaN or an Inf in a position, a velocity or a carried load (:func:`nonfinite_rows`)
has diverged. The links that use :func:`nonfinite_rows` keep such a row as it is: their operator sees a finite
stand-in for it (``_joined.stand_in``), every output of the row keeps its last value (``_joined.keep``), a link on
the model's bodies puts no load on them from that row, and ``sim.solver('coupling').diverged()`` names it.
``Sim.reset`` of the environment recovers it.
"""

from collections.abc import Mapping

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.plan import Implementation, StepExtension
from neuron_sim.types import Binding

KINDS = {'f': 'real', 'b': 'bool', 'i': 'int'}
MASKS = ('valid', 'fixed')
# fields with the shape of ``position``, and fields with its first two axes (env, node)
VECTORS = ('velocity', 'force', 'acceleration', 'internal_force', 'external_force')
PER_NODE = ('inv_mass', 'mass', 'valid', 'fixed', 'density')
# the carried loads :func:`nonfinite_rows` looks at, next to positions and velocities
LOADS = ('force', 'acceleration', 'internal_force', 'external_force')


def nodes(link, side, given, nenv, dtype, required, optional=()):
    """The initial arrays of one node set, checked, by field name."""
    from neuron_sim.errors import OptionsError

    values = dict(given._asdict() if hasattr(given, '_asdict') else given)
    missing, unknown = sorted(set(required) - set(values)), sorted(set(values) - set(required) - set(optional))
    if missing or unknown:
        raise OptionsError(f'coupling Options.links: {link} {side}: missing {missing}, unknown {unknown}')
    initial = {}
    for name in (*required, *optional):
        if name not in values:
            initial[f'{side}_{name}'] = np.zeros_like(initial[f'{side}_position'])
            continue
        value = np.asarray(values[name])
        want = np.dtype(np.bool_) if name in MASKS else dtype
        if value.ndim == 0 or value.dtype != want or len(value) != nenv:
            raise OptionsError(f'coupling Options.links: {link} {side} {name} must be ({nenv}, ...) {want}')
        initial[f'{side}_{name}'] = value.copy()
    check_shapes(link, side, initial, dtype)
    return initial


def check_shapes(link, side, initial, dtype):
    """Refuse fields of one node set whose shape does not follow its ``position`` (env, node, ...): the vector
    fields must have the shape of ``position``, the per-node fields its first two axes. A set without a
    ``position`` is not checked."""
    from neuron_sim.errors import OptionsError

    position = initial.get(f'{side}_position')
    if position is None:
        return
    if position.ndim < 2:
        raise OptionsError(f'coupling Options.links: {link} {side} position must be ({len(position)}, node, ...) '
                           f'{dtype}')
    for names, shape in ((VECTORS, position.shape), (PER_NODE, position.shape[:2])):
        for name in names:
            value = initial.get(f'{side}_{name}')
            if value is not None and value.shape != shape:
                want = np.dtype(np.bool_) if name in MASKS else dtype
                raise OptionsError(f'coupling Options.links: {link} {side} {name} must be {shape} {want} (the shape of '
                                   f'{side} position{"" if names is VECTORS else "[:2]"}), not {value.shape}')


def getter(state):
    """A function that takes a field name of ``state`` (a mapping, or the batch of a step) to its value, or
    to None when ``state`` has no such field."""
    if isinstance(state, Mapping):
        return state.get
    return lambda name: getattr(state, name, None)


def nonfinite(*arrays):
    """(env,) bool: the environments in which one of ``arrays`` (environment axis first) holds a NaN or an Inf."""
    rows = None
    for value in arrays:
        value = np.asarray(value)
        bad = ~np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
        rows = bad if rows is None else rows | bad
    return rows


def nonfinite_rows(state, sides):
    """(env,) bool: the environments in which a node of the carried sets holds a NaN or an Inf in its
    ``position``, ``velocity`` or a carried load (``force``, ``acceleration``, ``internal_force``,
    ``external_force``, those the set has).

    ``state`` holds the sets as ``<side>_<field>``: a mapping (the link state ``read`` returns) or the batch of the
    step. ``sides`` maps each set to the name of its mask field, whose False nodes (padding) do not count, or to
    None when every node of the set counts.
    """
    get = getter(state)
    rows = None
    for side, mask in sides.items():
        held = None if mask is None else np.asarray(get(f'{side}_{mask}'), bool)
        for name in ('position', 'velocity', *LOADS):
            value = get(f'{side}_{name}')
            if value is None:
                continue
            value = np.asarray(value)
            bad = ~np.isfinite(value).all(axis=tuple(range(2, value.ndim)))
            if held is not None:
                bad &= held
            bad = bad.any(axis=1)
            rows = bad if rows is None else rows | bad
    return rows


def particles(link, given, nenv, dtype, smoothing_length, *, device):
    """The initial arrays of an SPH particle set (``position``, ``velocity``, ``mass``, ``valid``) whose step forms
    the fluid-only density from the particles, by field name.

    ``sph_density`` starts as the fluid-only density of the given particles (:func:`fluid_density` on the Sim's
    ``device``). A ``density`` the caller still gives is checked and then ignored, since every step replaces it with
    the density of the current particles.
    """
    from neuron_sim.errors import OptionsError

    values = dict(given._asdict() if hasattr(given, '_asdict') else given)
    density = values.pop('density', None)
    initial = nodes(link, 'sph', values, nenv, dtype, ('position', 'velocity', 'mass', 'valid'))
    if density is not None:
        nodes(link, 'sph', {'density': density}, nenv, dtype, ('density',))
        if np.shape(density) != initial['sph_mass'].shape:
            raise OptionsError(f'coupling Options.links: {link} sph density must be {initial["sph_mass"].shape} '
                               f'{dtype}')
    order = ('sph_position', 'sph_velocity', 'sph_mass', 'sph_density', 'sph_valid')
    initial['sph_density'] = fluid_density(initial['sph_position'], initial['sph_mass'], initial['sph_valid'],
                                           smoothing_length, device=device)
    return {name: initial[name] for name in order}


def fluid_density(position, mass, valid, smoothing_length, *, device):
    """(env, particle) fluid-only SPH density of the particles, in the dtype of ``position``.

    ``sph_density`` runs on ``device`` (the Sim's): on ``'reference'`` its NumPy reference, on ``'sim'`` and
    ``'trn'`` its kernel.
    """
    _, _, density = ops.run('sph_density', position, mass, valid, smoothing_length, device=device)
    return np.asarray(density, np.asarray(position).dtype)


def extension(segment, phase, initial, outputs, run, *, reads=(), writes=(), state=()):
    """The step extension of a link that carries ``initial`` and runs ``run`` on the host.

    ``outputs`` are the carried fields the step writes; ``reads`` and ``writes`` name further batch fields, and
    ``state`` further field specs of the link.
    """
    own = tuple(name for name in initial if name not in outputs or name.endswith(('_position', '_velocity')))
    binding = Binding(segment, (*reads, *own), (*outputs, *writes))
    specs = tuple(FieldSpec(name, value.shape[1:], KINDS[value.dtype.kind], phase, name)
                  for name, value in initial.items())
    return StepExtension(binding, phase, specs + tuple(state),
                         implementation=Implementation(binding, run, no_kernel, host=True))


def no_kernel(model, G=1):
    raise NotImplementedError('this coupling step runs on the host (reference and simulator devices)')
