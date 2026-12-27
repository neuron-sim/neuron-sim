"""The declaration of an operator: one literal per feature unit. Imports only the standard library.

Every feature unit declares exactly one operator. A unit made of several role files declares it in
its ``__init__.py``; a unit that is a single module declares it after the imports::

    from neuron_sim.ops.operator import Operator

    OPERATOR = Operator(
        name="pbd_velocity_recovery",
        summary="Recover PBD particle velocities after constraint projection.",
        reference=("pbd_velocity_recovery",),
        kernel=("build", "BINDING", "emit", "pbd_velocity_recovery"),
        static=(),
        host=(),
        device_entry="pbd_velocity_recovery",
        status="simulator",
        internal=False,
    )

Only literals are allowed (strings, booleans, ``None`` and tuples of them). ``tools/build_manifest.py``
reads every declaration with ``ast``, without importing the unit, and writes the manifest from which
``neuron_sim.ops.registry`` lists and finds operators.

Status vocabulary
-----------------
``status`` is the strongest check the feature's code has passed (see ``op.verified``):

``"chip"``       exercised on Trainium by a test.
``"simulator"``  its kernel was verified in the NKI simulator, not on Trainium.
``"reference"``  reference only: no kernel of this feature was verified in the simulator or on Trainium.

A ``"reference"`` unit whose invocation is ``"host"`` (host code with no kernel) reads ``"host code, no kernel"``
in ``op.verified`` and in the catalogue; it is counted under ``"reference"``. A ``"reference"`` unit that has a
kernel but no NumPy reference reads ``"kernel not verified, no reference"``; it is counted under ``"reference"``
too.

A feature that its topic runs on cpu only (the topic refuses the simulator at attach) is ``"reference"``,
even when a kernel of it was checked in the simulator.

A status is copied from a fixed table; nothing at run time changes it, whatever device a call ran on.
"""

from dataclasses import dataclass, fields

__all__ = ['DERIVED', 'DEVICES', 'Operator', 'PATTERNS', 'ROLES', 'STATUSES', 'STATUS_DEVICES', 'Use']

ROLES = ('kernel', 'reference', 'static', 'host')
STATUSES = ('chip', 'simulator', 'reference')
DEVICES = ('reference', 'sim', 'trn')
PATTERNS = ('entry', 'prepared', 'segment', 'ports', 'resident', 'schedule', 'emitter', 'reference', 'host')
# Filled in by the manifest builder from the unit's path and from the source tree; never declared.
DERIVED = ('topic', 'family', 'module', 'shape', 'wired', 'signature_match')

# The user-facing device names a status says the code is verified on (``ns.contact.pair_devices()``,
# ``ns.terrain.contact_shapes()``).
STATUS_DEVICES = {
    'chip': ('cpu', 'simulator', 'trainium'),
    'simulator': ('cpu', 'simulator'),
    'reference': ('cpu',),
}

_VERIFIED = {
    'chip': 'verified on Trainium',
    'simulator': 'verified in the NKI simulator',
    'reference': 'reference only',
}
# The words of a "reference" unit whose invocation is "host": host code with no kernel, often with no reference.
_HOST_CODE = 'host code, no kernel'
# The words of a "reference" unit with a kernel role and no reference role: nothing to be "reference only" about.
_KERNEL_ONLY = 'kernel not verified, no reference'
_STRINGS = ('name', 'summary', 'status', 'pattern', 'topic', 'family', 'module', 'shape')
_OPTIONAL_STRINGS = ('device_entry', 'reference_entry', 'prepare', 'stage')
_BOOLEANS = ('internal', 'standalone', 'wired')


def _is_names(value):
    return isinstance(value, tuple) and all(isinstance(item, str) for item in value)


def _is_rows(value, width, optional=()):
    """True for a tuple of ``width``-tuples of strings; positions in ``optional`` may hold None."""
    if not isinstance(value, tuple):
        return False
    for row in value:
        if not isinstance(row, tuple) or len(row) != width:
            return False
        for position, item in enumerate(row):
            if not isinstance(item, str) and not (item is None and position in optional):
                return False
    return True


@dataclass(frozen=True)
class Operator:
    """One feature of the engine: what it is made of and how it is called.

    Declared by the unit
    --------------------
    name
        The unit name. It equals the name of the unit's directory or module and is the name the
        registry and the simulation step know the feature by.
    summary
        One English sentence saying what the feature computes.
    reference, kernel, static, host
        One tuple per role file: the public top-level names that file defines, in file order
        (``kernel`` lists ``"build"`` first when the file defines it). An empty tuple means the unit
        has no such role, unless ``roles`` names it. ``reference`` is the NumPy reference, ``kernel`` the NKI kernel,
        ``static`` the binding and model-derived tables, ``host`` the host-side glue. In a unit
        that is a single module every non-empty tuple refers to that module.
    device_entry
        Name of the function of the kernel role that takes caller arrays and runs the kernel, or
        None when the kernel role has no such function.
    status
        ``"chip"``, ``"simulator"`` or ``"reference"``; see the module docstring.
    internal
        True for building blocks. They are found and called by name like any operator but are
        left out of listings unless ``internal=True`` is passed.
    pattern
        How the kernel role is invoked, one of ``PATTERNS``:
        ``"entry"`` an array-level function (``device_entry``);
        ``"prepared"`` a ``prepare`` function, then ``build``, then ``Kernel.simulate``;
        ``"segment"`` a stage of the simulation step, run on the engine model and batch;
        ``"ports"`` only ``build``: the built kernel is launched port by port;
        ``"resident"`` a composition whose intermediate tensors stay on the device;
        ``"schedule"`` ``build`` returns an ordered list of other stages;
        ``"emitter"`` only ``emit``: a building block of other kernels;
        ``"reference"`` for a unit without a kernel role that has a reference role;
        ``"host"`` for a unit with neither: host-side code or static tables, reached with
        ``ops.locate``, and for a host unit that is used through its own functions.
        Left empty it is derived, see :attr:`invocation`. ``"segment"``, ``"resident"`` and
        ``"schedule"`` cannot be derived and must be declared.
    reference_entry
        Name of the function of the reference role that is called by default. None means: ``run``
        if the role defines it, else the function named like the unit, else the only name listed.
    prepare
        For ``"prepared"``: name of the function of the kernel role that validates caller arrays
        and returns either ``(spec, data)`` for ``build(spec)`` or ``data`` alone.
    build_arguments
        For a ``prepare`` that returns data alone: the keyword arguments of ``build`` as pairs
        ``(keyword, expression)``. An expression is an attribute path into the data with optional
        integer indices, for example ``("m", "ctrl.shape[1]")``.
    entries
        Further entry points beyond the default one, as triples
        ``(reference function or None, kernel function or None, summary)``.
    inputs, outputs
        The arguments and results of the default entry as triples ``(name, shape, dtype)`` of
        strings, written as the code states them, for example
        ``("position", "(nenv, nparticle, 3)", "float32")``. Left empty, the manifest builder
        fills in the port names of the kernel's literal binding with empty shape and dtype.
    stage
        Where the topic's solver may compose this operator into a step, or None when it is only
        meaningful as a standalone call.
    roles
        The roles this unit has a file for. When empty, the roles are the non-empty role tuples.
        Declare it only when a role file defines no public name, so that its tuple is ``()``
        although the file exists: ``static=(), roles=("static",)``. When declared it names every
        role of the unit, so it must include each role whose tuple is non-empty.
    standalone
        True for a utility that is called by name (``ns.ops.run``, ``ns.ops.locate``) or by importing its
        module, and that no Sim path reaches by design: a host table, a reader, a leaf of a resident program
        no step builds, or a layer the caller puts on top of an entry class. ``tools/build_manifest.py``
        refuses it on a unit the Sim reaches, and the catalogue says it in the operator's row.

    Filled in by the manifest builder
    ---------------------------------
    topic, family
        The topic package and, when the topic is split, the family package of the unit.
    module
        Dotted path of the unit.
    shape
        ``"package"`` (one file per role) or ``"module"`` (a single file).
    wired
        True when the Sim reaches the unit from ``neuron_sim.sim`` or a topic's ``solver.py``: over static
        imports, the by-name ``ns.ops`` calls of the wiring whose name is written in the source, the binding
        segments the step plan dispatches, and the option-table rows ``runtime.attach`` runs by name
        (``tools/build_manifest.py`` gives the rule).
    signature_match
        True when the device entry and the reference entry take the same parameter names,
        False when they differ, None when there is nothing to compare.

    Creating an operator checks the type of every field, the two vocabularies (``status``,
    ``pattern``) and ``roles`` (role names only, and every role with a non-empty tuple) and
    nothing else, so that a unit is never made unimportable by a slip that only concerns its
    description. :meth:`problems` reports the other consistency rules.
    """

    name: str
    summary: str
    reference: tuple = ()
    kernel: tuple = ()
    static: tuple = ()
    host: tuple = ()
    device_entry: str | None = None
    status: str = 'reference'
    internal: bool = False
    pattern: str = ''
    reference_entry: str | None = None
    prepare: str | None = None
    build_arguments: tuple = ()
    entries: tuple = ()
    inputs: tuple = ()
    outputs: tuple = ()
    stage: str | None = None
    roles: tuple = ()
    standalone: bool = False
    topic: str = ''
    family: str = ''
    module: str = ''
    shape: str = ''
    wired: bool = False
    signature_match: bool | None = None

    def __post_init__(self):
        who = self.name if isinstance(self.name, str) else 'operator'
        for item in _STRINGS:
            if not isinstance(getattr(self, item), str):
                raise TypeError(f'{who}: {item} must be a string')
        for item in ROLES:
            if not _is_names(getattr(self, item)):
                raise TypeError(f'{who}: {item} must be a tuple of names, for example ("build", "emit")')
        for item in _OPTIONAL_STRINGS:
            value = getattr(self, item)
            if value is not None and not isinstance(value, str):
                raise TypeError(f'{who}: {item} must be a string or None')
        for item in _BOOLEANS:
            if not isinstance(getattr(self, item), bool):
                raise TypeError(f'{who}: {item} must be True or False')
        if self.signature_match is not None and not isinstance(self.signature_match, bool):
            raise TypeError(f'{who}: signature_match must be True, False or None')
        if not _is_rows(self.build_arguments, 2):
            raise TypeError(f'{who}: build_arguments holds (keyword, expression) pairs of strings')
        if not _is_rows(self.entries, 3, optional=(0, 1)):
            raise TypeError(f'{who}: entries holds (reference function, kernel function, summary) triples')
        for item in ('inputs', 'outputs'):
            if not _is_rows(getattr(self, item), 3):
                raise TypeError(f'{who}: {item} holds (name, shape, dtype) triples of strings')
        if self.status not in STATUSES:
            raise ValueError(f'{who}: status must be one of {STATUSES}, not {self.status!r}')
        if self.pattern and self.pattern not in PATTERNS:
            raise ValueError(f'{who}: pattern must be one of {PATTERNS}, not {self.pattern!r}')
        if not _is_names(self.roles):
            raise TypeError(f'{who}: roles must be a tuple of role names, for example ("static",)')
        unknown = tuple(role for role in self.roles if role not in ROLES)
        if unknown:
            raise ValueError(f'{who}: roles holds names of {ROLES}, not {unknown}')
        missing = tuple(role for role in ROLES if self.roles and getattr(self, role) and role not in self.roles)
        if missing:
            raise ValueError(f'{who}: roles must include every role that lists names; it lacks {missing}')

    # -- derived facts; none of these imports anything ------------------------------------------

    def has_role(self, role):
        """True when the unit has a file for a role: ``roles`` names it, or its tuple lists a name.

        Parameters
        ----------
        role : str
            ``"reference"``, ``"kernel"``, ``"static"`` or ``"host"``; any other value gives False.

        Returns
        -------
        bool
        """
        return role in ROLES and (role in self.roles or bool(getattr(self, role)))

    @property
    def present_roles(self):
        """The roles this unit has a file for, in the order of ``ROLES``."""
        return tuple(role for role in ROLES if self.has_role(role))

    @property
    def invocation(self):
        """The invocation pattern: ``pattern`` when declared, otherwise derived from the fields.

        ``"entry"`` when ``device_entry`` is set, ``"prepared"`` when ``prepare`` is set,
        ``"ports"`` for any other kernel role that defines ``build``, ``"emitter"`` for a kernel
        role without ``build``, and ``"reference"`` or ``"host"`` for units whose kernel role lists
        no name. The derivation goes by the names a role lists, not by :meth:`has_role`: a role
        file without a public name offers nothing to call, so such a unit derives ``"host"``.
        """
        if self.pattern:
            return self.pattern
        if self.device_entry is not None:
            return 'entry'
        if self.prepare is not None:
            return 'prepared'
        if self.kernel:
            return 'ports' if 'build' in self.kernel else 'emitter'
        return 'reference' if self.reference else 'host'

    @property
    def default_reference(self):
        """Name of the reference function called by default, or None when there is none."""
        if self.reference_entry is not None:
            return self.reference_entry
        if 'run' in self.reference:
            return 'run'
        if self.name in self.reference:
            return self.name
        return self.reference[0] if len(self.reference) == 1 else None

    @property
    def devices(self):
        """Devices on which the default entry can be called: a subset of ``('reference', 'sim', 'trn')``.

        ``'reference'`` needs a default entry of the reference role. ``'sim'`` and ``'trn'`` are listed for the
        patterns that have an array-level or model-level call; ``'trn'`` alone for resident
        compositions. A ``"ports"`` operator is not called this way on a device: its kernel is
        built and launched port by port (see :attr:`launchable`). For ``"entry"`` and
        ``"prepared"`` operators ``'trn'`` means the standalone device launch of
        ``neuron_sim.runtime.executor``, which is not verified on Trainium.
        """
        names = []
        if self.default_reference is not None:
            names.append('reference')
        kind = self.invocation
        if kind == 'resident':
            names.append('trn')
        elif kind in ('entry', 'prepared', 'segment', 'schedule'):
            names.extend(('sim', 'trn'))
        return tuple(names)

    @property
    def launchable(self):
        """True when the unit's ``build`` is expected to return a kernel that can be launched by ports."""
        return 'build' in self.kernel and self.invocation in ('entry', 'prepared', 'segment', 'ports')

    @property
    def verified(self):
        """The status as the sentence used in the documentation. A ``"reference"`` unit whose invocation is
        ``"host"`` has no kernel to verify and often no reference either: it reads ``"host code, no kernel"``.
        A ``"reference"`` unit with a kernel and no reference reads ``"kernel not verified, no reference"``."""
        if self.status == 'reference' and self.invocation == 'host':
            return _HOST_CODE
        if self.status == 'reference' and self.kernel and not self.reference:
            return _KERNEL_ONLY
        return _VERIFIED[self.status]

    def declared(self):
        """Return the declared fields as a dictionary, without those the manifest builder derives."""
        return {item.name: getattr(self, item.name) for item in fields(self) if item.name not in DERIVED}

    def problems(self):
        """Return the consistency rules this declaration breaks, as a tuple of sentences.

        An empty tuple means the declaration is consistent in itself. Whether the names really
        exist in the role files is checked by ``tools/build_manifest.py``, which reads the source.
        """
        found = []
        if not self.name.isidentifier():
            found.append('name must be an identifier')
        if not self.summary or self.summary != self.summary.strip() or '\n' in self.summary:
            found.append('summary must be one line of text')
        if not self.present_roles:
            found.append('a unit has at least one role')
        for label, entry, role in (('device_entry', self.device_entry, 'kernel'),
                                   ('prepare', self.prepare, 'kernel'),
                                   ('reference_entry', self.reference_entry, 'reference')):
            if entry is not None and entry not in getattr(self, role):
                found.append(f'{label}={entry!r} is not listed in {role}')
        for reference, kernel, _ in self.entries:
            if reference is not None and reference not in self.reference:
                found.append(f'entry {reference!r} is not listed in reference')
            if kernel is not None and kernel not in self.kernel:
                found.append(f'entry {kernel!r} is not listed in kernel')
        if self.build_arguments and self.prepare is None:
            found.append('build_arguments needs prepare')
        kind = self.pattern
        if kind == 'entry' and self.device_entry is None:
            found.append('pattern "entry" needs device_entry')
        if kind == 'prepared' and self.prepare is None:
            found.append('pattern "prepared" needs prepare')
        if kind == 'ports' and 'build' not in self.kernel:
            found.append('pattern "ports" needs build in kernel')
        if kind == 'emitter' and (not self.kernel or 'build' in self.kernel):
            found.append('pattern "emitter" is for a kernel role without build')
        if kind == 'reference' and not self.reference:
            found.append('pattern "reference" needs a reference role')
        if kind == 'host' and not self.has_role('host'):
            found.append('pattern "host" needs a host role')
        return tuple(found)

    def __str__(self):
        place = '.'.join(part for part in (self.topic, self.family) if part) or 'unplaced'
        lines = [f'{self.name} [{place}] {self.summary}',
                 f'  pattern {self.invocation}; devices {", ".join(self.devices) or "none"}; {self.verified}']
        for label, ports in (('input', self.inputs), ('output', self.outputs)):
            for name, shape, dtype in ports:
                lines.append(f'  {label:<6} {name} {shape} {dtype}'.rstrip())
        return '\n'.join(lines)

    # -- calling; these delegate to the registry, which is imported on first use ----------------

    def __call__(self, *args, device='reference', **kwargs):
        """Run the default entry of this operator; the same as ``ops.run(self.name, ...)``.

        Parameters
        ----------
        *args
            Positional arguments of the entry on that device; :meth:`signature` shows them.
        device : str, optional
            ``'cpu'`` (also ``'reference'``, the default), ``'simulator'`` or ``'trainium'`` (or the short
            forms ``'sim'``, ``'trn'``).
        **kwargs
            Keyword arguments of the entry on that device.

        Returns
        -------
        Any
            What the entry returns.

        Raises
        ------
        MissingOperator
            The role that holds the entry is missing.
        DeviceUnavailable
            The operator cannot be called this way on ``device``; the message says what to use instead.
        ToolchainMissing
            A device call needs the NKI toolchain and it is not installed.
        """
        from neuron_sim.ops import registry

        return registry.run(self.name, *args, device=device, **kwargs)

    def entry(self, reference=None, kernel=None):
        """Return ``f(*args, device='reference', **kwargs)`` for one of the declared ``entries``.

        The same as ``ops.entry(self.name, reference, kernel)``.

        Parameters
        ----------
        reference : str, optional
            Name of the NumPy reference function of the entry; None when the entry has none.
        kernel : str, optional
            Name of the kernel function of the entry; None when the entry has none.

        Returns
        -------
        callable
            Calls the reference on ``device='cpu'`` (the default) and the kernel function on
            ``'simulator'`` or ``'trainium'``.

        Raises
        ------
        MissingOperator
            ``(reference, kernel)`` is not one of the declared entries.
        """
        from neuron_sim.ops import registry

        return registry.entry(self.name, reference=reference, kernel=kernel)

    def signature(self, device='reference'):
        """Return the ``inspect.Signature`` of the default entry on ``device`` (imports that role).

        Parameters
        ----------
        device : str, optional
            ``'cpu'`` (also ``'reference'``, the default), ``'simulator'`` or ``'trainium'``.

        Returns
        -------
        inspect.Signature
            The native arguments of the entry on that device.
        """
        from neuron_sim.ops import registry

        return registry.signature(self.name, device)


@dataclass(frozen=True, init=False)
class Use:
    """An operator name plus constants for a host stage of a topic's option table.

    A topic's ``Options(terms=...)`` takes it for ``"before"``, ``"after"`` and ``"reset"`` rows, for
    example ``ns.ops.Use("pbd_strain_limit", stretch=1.05)``; ``sim.configure`` changes the constants
    later. A constant left out keeps the operator's default. A ``Use`` is hashable when all its values
    are.

    Parameters
    ----------
    name : str
        The operator name (positional only).
    **parameters
        Constants of the operator by keyword; stored as ``parameters``, a tuple of ``(keyword, value)``
        pairs sorted by keyword.
    """

    name: str
    parameters: tuple = ()

    def __init__(self, name, /, **parameters):
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'parameters', tuple(sorted(parameters.items())))

    def options(self):
        """Return the constants as a dictionary."""
        return dict(self.parameters)
