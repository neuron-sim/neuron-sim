"""Integration checkpoints for public Sim batches with optional StepExtensions.

Plain positional batches use state_archive v1. Version 2 also checksums the
ordered declarations and environment identities in the header with the payload.
Version 3 is version 2 plus a ``structure`` entry, the describe_structure record
of the saved model, which lets restore_state(remap=True) restore into a model
whose named elements were re-ordered. Versions 2 and 3 are read the same way
when the model digest matches.
"""

import json
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, replace
from hashlib import sha256
from math import prod
from pathlib import Path

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher, layout, loader, plan, step_extension
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.sensors.core.sensor_schedule import static as sensor_schedule
from neuron_sim.io.archive import archive_model_compat
from neuron_sim.io.archive.archive_restore_transaction import (
    _identities,
    _rows,
    archive_restore_transaction,
    model_digest,
)
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS, _describe, _stable, _Unstable

OPERATOR = Operator(
    name="checkpoint_step_extension",
    summary="Integration checkpoints for public Sim batches with optional StepExtensions.",
    reference=(),
    kernel=(),
    static=(),
    host=("save_state", "identity_fields", "restore_state", "forward_placed"),
    device_entry=None,
    status="chip",
    internal=False,
)


_NO_STRUCTURE = ('the file has no structure record; save it again with this version to restore into a changed '
                 'model')
_TOPIC_STATE = 'remap restores only the integration state; the file or the Sim has topic state'


class _RemapError(ValueError):
    """A file that cannot be restored with remap=True into this Sim."""

    remap = True


def _contract(sim):
    if sim._device not in ('reference', 'sim', 'trn'):
        raise ValueError('unsupported checkpoint device')
    model = sim._model
    if model.nhistory or model.nuserdata:
        raise ValueError('native history and userdata are outside the state layout')
    extensions = []
    for item in plan.declarations(model):
        if isinstance(item, RenderChain):
            # A render chain has no step state of its own; its passes, published images and inputs still
            # tell one render setup from another in the header and the digest.
            inputs = [(spec.name, spec.kind, layout.field_shapes(spec, model)) for spec in item.inputs]
            extensions.append(('render', [binding.segment for binding in item.bindings], list(item.outputs),
                               inputs))
            continue
        fields = [(spec.name, spec.kind, spec.stage, layout.field_shapes(spec, model),
                   np.asarray(spec.zero).item()) for spec in item.state]
        extensions.append((asdict(item.binding), item.phase, item.exclusive, fields))
    stat = model.stat
    if extensions:
        stat = dict(stat)
        del stat[plan.EXTENSION_KEY]
    # Terms run on the host between steps, so neither the model nor the declarations describe them.
    extensions.extend(_term_records(sim))
    # A static configuration object has no stable bytes of its own (its array bytes are memory
    # addresses); 32 bytes that describe it stand for it.
    stable = {key: _stable(key, value) for key, value in stat.items()}
    stable = {key: value for key, value in stable.items() if value is not None}
    if stable:
        stat = {**stat, **stable}
    if stat is not model.stat:
        model = replace(model, stat=stat)
    return model, extensions


def _canonical(value):
    """A numeric constant as a float64 array, so equal values given as a tuple, a list or an array of any
    numeric type describe the same; any other value as it is."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, RecursionError):
        return value
    if array.dtype.kind in 'biuf':
        return np.ascontiguousarray(array, dtype=np.float64)
    return value


def _term_records(sim):
    """One ``['term', topic, name, mode, digest]`` per attached term, in step order.

    The digest is the SHA-256 of a canonical description of the term's effective constants: the attach-time
    ones with every later ``configure`` applied. A saved state restores only into a Sim whose records are equal,
    so another term, another order or other constants (opposite forces, say) are refused.
    """
    records = []
    for topic, name, stage, constants in getattr(sim, '_terms', ()):
        digest = sha256()
        try:
            _describe({key: _canonical(value) for key, value in constants.items()}, digest.update, set())
        except _Unstable as error:
            raise ValueError(f'the constants of term {name!r} cannot be saved: {error}') from None
        records.append(['term', topic, name, stage.mode, digest.hexdigest()])
    return records


def _terms_of(entries):
    return [list(entry) for entry in entries if isinstance(entry, (list, tuple)) and entry[:1] == ['term']]


def _check_terms(header, extensions):
    """Refuse, with a message that says what differs, a file saved with other terms or term constants."""
    saved = header.get('extensions')
    saved = _terms_of(saved) if isinstance(saved, list) else []
    current = _terms_of(extensions)
    if saved == current:
        return

    def names(records):
        return ', '.join(f'{record[2]} ({record[3]})' for record in records) or 'none'

    if [record[:4] for record in saved] == [record[:4] for record in current]:
        changed = [record[2] for record, other in zip(saved, current, strict=True) if record != other]
        raise ValueError(f'the constants of term {", ".join(changed)} differ from the saved Sim\'s (the '
                         'attach-time constants with every configure() applied); to branch with other constants, '
                         'restore into a Sim with the saved ones, then configure it')
    raise ValueError(f'the attached terms differ from those of the saved Sim: saved {names(saved)}, '
                     f'this Sim {names(current)} (a state saved by 0.1.0 records no terms)')


def _header(digest, extensions, state, count, ids, structure=None):
    fields = [{'name': name, 'dtype': value.dtype.str, 'shape': (count, *value.shape[1:])}
              for name, value in state.items()]
    header = {'version': 1, 'model': digest, 'nenv': count, 'fields': fields}
    if structure is not None:
        header.update(version=3, extensions=extensions, env_ids=ids, structure=structure)
    elif extensions or ids is not None:
        header.update(version=2, extensions=extensions, env_ids=ids)
    return json.dumps(header).encode() + b'\n'


def _covered(extensions, ids, structure):
    """True when the digest also covers the header (versions 2 and 3)."""
    return bool(extensions) or ids is not None or structure is not None


def save_state(sim, path, *, env_ids=None, structure=False):
    """Save every row; optional unique nonnegative IDs label rows, not indices.

    With ``structure=True`` the file is version 3: the header also holds the
    describe_structure record of the model, so the file can be restored with
    remap=True into a model whose named elements were re-ordered. Without it
    the bytes are those of versions 1 and 2.
    """
    model, extensions = _contract(sim)
    state = sim.read(*STATE_FIELDS) | step_extension.read_state(sim)
    count = len(state['time'])
    ids = None if env_ids is None else _identities(env_ids)
    if ids is not None and len(ids) != count:
        raise ValueError('expected one identity per saved environment')
    record = archive_model_compat.describe_structure(sim._model) if structure else None
    header = _header(model_digest(model), extensions, state, count, ids, record)
    checksum = sha256(header if _covered(extensions, ids, record) else b'')
    with Path(path).open('wb') as stream:
        stream.write(header)
        for array in state.values():
            block = array.tobytes()
            checksum.update(block)
            stream.write(block)
        stream.write(checksum.digest())


def _read(path):
    """The header line with its newline, the rest of the file, and the parsed header."""
    line, separator, body = Path(path).read_bytes().partition(b'\n')
    header = json.loads(line.decode('utf-8'))
    if not isinstance(header, dict) or type(header.get('nenv')) is not int or header['nenv'] < 0:
        raise ValueError('invalid archive header')
    return line + separator, body, header


def _decode(raw, digest, extensions, template):
    """Check the header against the expected one and return the field blocks and identities.

    The header must equal, byte for byte, the one save_state writes for
    ``digest``, ``extensions`` and the shapes of ``template``; a version 3
    header is compared with its own structure entry.
    """
    line, body, header = raw
    count = header['nenv']
    ids = header.get('env_ids')
    structure = None
    if header.get('version') == 3:
        structure = header.get('structure')
        if not isinstance(structure, dict):
            raise ValueError('invalid archive header')
    expected = _header(digest, extensions, template, count, ids, structure)
    if line != expected:
        raise ValueError('incompatible archive header')
    checksum = sha256(expected if _covered(extensions, ids, structure) else b'')
    payload = memoryview(body)[:-checksum.digest_size]
    checksum.update(payload)
    row_bytes = sum(value.itemsize * prod(value.shape[1:]) for value in template.values())
    if checksum.digest() != body[-checksum.digest_size:] or len(payload) != count * row_bytes:
        raise ValueError('corrupt archive payload')
    if ids is not None and len(_identities(ids)) != count:
        raise ValueError('invalid archive identities')
    offset = 0
    arrays = {}
    for name, value in template.items():
        shape = (count, *value.shape[1:])
        arrays[name] = np.frombuffer(payload, value.dtype, prod(shape), offset).reshape(shape)
        offset += arrays[name].nbytes
    return arrays, range(count) if ids is None else ids


def _difference(difference):
    return (f'the saved model does not match this model: {difference.kind} {difference.name!r}, '
            f'{difference.field}: saved {difference.source!r}, current {difference.target!r}')


def _remap(sim, raw, extensions, history, template):
    """Decode a version 3 file of another model and re-order its columns into the layout of ``sim``.

    Only the integration state is remapped, so neither side may hold step
    extension state. Elements are matched by name (see compare_structure);
    physics parameters are not compared.
    """
    _, _, header = raw
    if header.get('version') != 3 or not isinstance(header.get('structure'), dict):
        raise _RemapError(_NO_STRUCTURE)
    fields = header.get('fields')
    if not isinstance(fields, list) or not all(isinstance(entry, dict) for entry in fields):
        raise ValueError('invalid archive header')
    names = [entry.get('name') for entry in fields]
    if history or any(name not in STATE_FIELDS for name in names):
        raise _RemapError(_TOPIC_STATE)
    result = archive_model_compat.compare_structure(header['structure'], sim._model)
    if result.difference is not None:
        raise _RemapError(_difference(result.difference))
    if names != list(template) or not isinstance(header.get('model'), str):
        raise ValueError('incompatible archive header')
    shapes = {}
    for entry, (name, value) in zip(fields, template.items(), strict=True):
        shape = entry.get('shape')
        if (entry.get('dtype') != value.dtype.str or not isinstance(shape, list) or len(shape) != value.ndim
                or any(type(size) is not int or size < 0 for size in shape)):
            raise ValueError('incompatible archive header')
        shapes[name] = np.empty((0, *shape[1:]), value.dtype)
    arrays, ids = _decode(raw, header['model'], extensions, shapes)
    for name, key in archive_model_compat.STATE_AXES.items():
        order = result.indices[key]
        if arrays[name].shape[1] != len(order):
            raise ValueError(f'incompatible state field: {name}')
        arrays[name] = np.take(arrays[name], order, axis=1)
    for name, value in template.items():
        if arrays[name].shape[1:] != value.shape[1:]:
            raise ValueError(f'incompatible state field: {name}')
    return arrays, ids


_UNPACKED = (1, 1)


def _placement(sim):
    """``(cores, count)``: the cores the Sim's trainium state is split across and its environments per partition."""
    return len(getattr(sim._data, 'shards', ()) or ()) or 1, getattr(sim._data, 'envs_per_partition', 1)


@contextmanager
def _placed(cores, count):
    """Place new trainium state on ``cores`` cores with ``count`` environments per partition.

    The settings the caller has in force do not reach the upload: a restore places the Sim's state the way it
    was placed first.
    """
    with launcher.shards(cores), launcher.envs_per_partition(count):
        yield


def _resident_batch(staged, base, history, placement):
    """Upload host Data ``base`` with ``placement`` and bind the topic extension fields of ``history``."""
    launcher.set_recorder(staged._recorder)
    with _placed(*placement):
        batch = staged._adapter.upload(staged._model, base, staged._recorder)
        return launcher.bind_batch(staged._model, batch, **history)


def _render_inputs(sim):
    """``(inputs, reader)``: the Sim's current render-chain inputs (``raster_uv`` with texture), every row.

    They are per-frame inputs, not saved state, so a restore keeps the Sim's own. On trainium they are read
    through ``reader``, a copy of ``sim`` with its own recorder, so the caller can count the download; on the
    host ``reader`` is None.
    """
    names = tuple(dict.fromkeys(spec.name for item in plan.declarations(sim._model) if isinstance(item, RenderChain)
                                for spec in item.inputs))
    if not names:
        return {}, None
    if not sim._adapter:
        return {name: getattr(sim._data, name).copy() for name in names}, None
    reader = copy(sim)
    reader._recorder = Recorder()
    rows = np.arange(sim._data.nenv)
    return {name: sim._adapter.read(sim._data, name, rows, reader._recorder) for name in names}, reader


def identity_fields(sim):
    """The batch fields of declared topic state that name the environment of a row.

    These are a topic's ``env_id`` (cloth, FEM) and the fields a topic solver lists in ``IDENTITY`` (the
    randomize record's ``randomize_env_ids``). The topics refuse a batch in which two rows hold the same
    value, so a clone or a restore that moves a row onto another keeps the destination row's own value.
    """
    qualified = getattr(sim, '_qualified', {})
    named = {fields['env_id'] for fields in qualified.values() if 'env_id' in fields}
    for topic, solver in getattr(sim, '_solvers', {}).items():
        renamed = qualified.get(topic, {})
        named.update(renamed.get(name, name) for name in getattr(solver, 'IDENTITY', ()))
    return tuple(dict.fromkeys(spec.name for item in plan.declarations(sim._model)
                               if isinstance(item, plan.StepExtension) for spec in item.state
                               if spec.name == 'env_id' or spec.name in named))


def _schedule_fields(model):
    """``(held, clock)`` batch fields of a declared sensor schedule whose step delivers held readings, or None."""
    for item in plan.declarations(model):
        if (isinstance(item, plan.StepExtension) and item.binding == sensor_schedule.BINDING
                and item.phase == 'advance'):
            return plan.batch_field(item, 'sensor_held'), plan.batch_field(item, 'sensor_clock')
    return None


def _deliver_held(staged):
    """Put the delivered sensor readings back into ``sensordata`` of the staged rows after their forward.

    With a sensor schedule (``ns.sensors.Options`` delay or interval) every step ends by copying the held,
    delayed readings into ``sensordata``, while a forward leaves the raw readings there. The restored rows
    must show what the saved Sim showed, so a row whose schedule clock has run (it stepped since its last
    reset) gets its restored held readings; a row that never stepped keeps the forward's raw readings, as
    the saved Sim did.
    """
    names = _schedule_fields(staged._model)
    if names is None or not staged._data.nenv:
        return
    held, clock = names
    if staged._adapter:
        values = staged._read(held, clock, 'sensordata')
    else:
        values = {name: getattr(staged._data, name) for name in (held, clock, 'sensordata')}
    ticks = values[clock]
    stepped = np.flatnonzero(np.any(ticks.reshape(len(ticks), -1) != 0, axis=1))
    if not stepped.size:
        return
    if staged._adapter:
        staged._store('sensordata', stepped, np.ascontiguousarray(values[held][stepped]))
        return
    sensordata = np.array(values['sensordata'], copy=True)
    sensordata[stepped] = values[held][stepped]
    staged._data = staged._data.replace(sensordata=sensordata)


def _restore_resident(sim, staged, base, initial, destination, history, inputs=None):
    """Run the rows of ``base`` forward on trainium and return the Sim's new state.

    The rows are staged on one core with one environment per partition, so their forward is the plain forward
    whatever the Sim's placement. When the Sim is placed the same way and every row is restored, the staged
    state is the new state. Otherwise the forwarded rows are read back, merged into the Sim's rows on the host
    and the whole batch is placed again with the Sim's own cores and environments per partition.

    ``initial`` holds the topic fields of the staged rows (restored history and the render inputs of the
    destination rows); ``inputs`` holds the Sim's render inputs for every row, bound again when the batch is
    placed again.
    """
    inputs = {} if inputs is None else inputs
    staged._data = _resident_batch(staged, base, initial, _UNPACKED)
    setup = staged.accounting()
    with launcher.envs_per_partition(1):
        staged.forward()
    _deliver_held(staged)
    staged._recorder.transfer('in', setup['totals']['bytes_in'], setup['copies']['in'])
    placement = _placement(sim)
    every = len(destination) == sim._data.nenv
    if every and placement == _UNPACKED:
        return staged._data

    fields = layout.table(sim._model)
    restored = staged._read(*fields) | step_extension.read_state(staged)
    if every:
        # The destination rows are every row in order, so the forwarded rows are the whole batch.
        merged = restored
    else:
        current = copy(sim)
        current._recorder = staged._recorder
        merged = current._read(*fields) | history
        for name, values in restored.items():
            merged[name][destination] = values
    fresh = loader.make_data(sim._model, sim._data.nenv, sim._data.dtype)
    full = fresh.replace(**{name: merged[name] for name in fields})
    return _resident_batch(staged, full, {**{name: merged[name] for name in history}, **inputs}, placement)


# A forward keeps the status flags and running overflow counters that earlier steps set and adds to them, so
# forward_placed carries them through the host with the integration state. A restore starts them afresh.
_FORWARD_FIELDS = (*STATE_FIELDS, 'flags', 'overflow_count')


def _staging(sim, arrays, source, destination, names=STATE_FIELDS):
    """A shallow copy of ``sim`` with its own recorder, and host Data holding the ``source`` rows of ``arrays``.

    ``names`` are the fields of ``arrays`` copied into the staged rows; the other fields start at their zero
    value. The constraint row keys (``efc_type``, ``efc_id``) are not in the file and no step stage writes
    them: the staged rows take the reset value of the ``destination`` rows (``Sim._with_row_keys``), as
    ``Sim.reset`` gives them, so a restored PGS or cone-group Sim steps like a reset one.
    """
    staged = copy(sim)
    staged._recorder = Recorder()
    fresh = sim._with_row_keys(loader.make_data(sim._model, len(source), sim._data.dtype), destination)
    return staged, fresh.replace(**{name: arrays[name][source] for name in names})


def _commit(sim, model, digest, history, arrays, ids, env_ids, selected):
    """Write the decoded rows into ``sim``: row selection, forward, then one transaction."""
    count = sim._data.nenv
    targets = range(count) if env_ids is None else env_ids
    _, source, destination = _rows(count, targets, ids, selected)
    if not destination.size:
        return

    # Render-chain inputs (raster_uv with texture) are not in the file: the restored rows keep the Sim's own.
    inputs, reader = _render_inputs(sim)
    staged, base = _staging(sim, arrays, source, destination)
    initial = {name: arrays[name][source] for name in history}
    # A row's environment identity (cloth and FEM env_id) stays the destination row's own: a saved row
    # restored onto another row (labels, selected) must not give two rows the same identity.
    initial.update({name: history[name][destination] for name in identity_fields(sim) if name in history})
    initial.update({name: value[destination] for name, value in inputs.items()})
    try:
        if sim._device == 'trn':
            old = sim._data
            candidate = _restore_resident(sim, staged, base, initial, destination, history, inputs)
            if candidate is not old:
                # The reset table and the writable topic inputs are the Sim's own, not the restored rows:
                # a later reset puts topic state back to the attach-time values, as on the host.
                candidate.spare['reset'] = dict(old.spare.get('reset', {}))
                candidate.spare['external'] = set(old.spare.get('external', ()))
            if reader is not None:
                download = reader.accounting()
                staged._recorder.transfer('out', download['totals']['bytes_out'], download['copies']['out'])
            sim._data, sim._recorder = candidate, staged._recorder
            return
        staged._data = launcher.bind_batch(sim._model, base, **initial)
        # Staged host rows are never packed; on the simulator this keeps a caller's envs_per_partition
        # setting, which applies to steps, away from this forward.
        with launcher.envs_per_partition(1):
            staged.forward()
        _deliver_held(staged)
        snapshot = staged._read(*layout.table(model)) | step_extension.read_state(staged)
        snapshot.update({name: getattr(staged._data, name) for name in inputs})
        candidate = archive_restore_transaction(
            model, sim._data, snapshot, archive_digest=digest, env_ids=targets,
            archive_ids=[ids[row] for row in source], selected=selected, history_fields=history,
        )
        sim._data, sim._recorder = candidate, staged._recorder
    finally:
        launcher.set_recorder(sim._recorder)


def restore_state(sim, path, *, env_ids=None, selected=None, remap=False):
    """Restore by identity with an optional boolean mask in target row order.

    Omitted IDs mean positional identities. Enable the same extensions on the
    target first. Only selected rows run forward; no live arrays are staged.

    With ``remap=True`` a version 3 file saved from another model restores
    when that model has the same named elements with the same connections,
    in any order: the saved columns are re-ordered by name before the same
    commit. Physics parameters are not compared, so a model that differs only
    in them (another timestep, say) restores with no re-ordering. Remapping
    covers the integration state only: neither the file nor the Sim may hold
    step extension state. When the model digests agree, remap changes nothing.

    On trainium the restored rows run forward as their own batch on one core
    with one environment per partition. A Sim keeps its own placement (the
    ``shards`` and ``envs_per_partition`` in force when its state was
    placed), whatever settings are in force at the call. When that placement
    is one core with one environment per partition and every row is
    restored, the staged batch becomes the Sim's state. Otherwise (only some
    rows, or state packed with ``envs_per_partition`` above 1 or split across
    cores) the state goes through the host: the forwarded rows are read
    back, merged on the host into the Sim's other rows (read too when only
    some rows are restored), and the whole batch is placed again with the
    Sim's placement. On packed or split state, restoring every row (as fork
    and warmup do) therefore costs one more download and upload of the
    whole batch than on one core with one environment per partition; it is
    for setup, not for every step.
    On cpu and the simulator the forward runs unpacked, so these calls also
    work inside ``envs_per_partition``.
    """
    model, extensions = _contract(sim)
    digest = model_digest(model)
    history = step_extension.read_state(sim)
    template = sim.read(*STATE_FIELDS, env_ids=[]) | history
    raw = _read(path)
    _check_terms(raw[2], extensions)
    if remap and raw[2].get('model') != digest:
        arrays, ids = _remap(sim, raw, extensions, history, template)
    else:
        arrays, ids = _decode(raw, digest, extensions, template)
    _commit(sim, model, digest, history, arrays, ids, env_ids, selected)


def forward_placed(sim) -> None:
    """Recompute the kinematics of a trainium Sim whose state is packed or split across cores.

    ``Sim.forward`` calls this for state placed with ``envs_per_partition`` above 1, which the forward
    program cannot run; it works on state split across cores (``shards``) too. The integration state of every
    row, with its status flags and overflow counters, is read to the host and run forward as one batch on one
    core with one environment per partition; the result is read back and placed again with the Sim's own
    cores and environments per partition, whatever settings are in force at the call. The fields are those of
    a forward of the same state on an unpacked Sim: the flags and counters that earlier steps set are kept
    and the forward adds to them, as on any other device. That is two downloads and two uploads of the
    batch, so this is for setup, not for every step. Afterwards ``sim.last_run()`` describes the forward and
    ``sim.accounting()`` counts both downloads and both uploads. If the call raises, the state is unchanged
    and ``sim.last_run()`` is None. An empty batch is left as it is.

    Parameters
    ----------
    sim : Sim
        A Sim on device ``"trainium"`` with no topic extensions.

    Raises
    ------
    DeviceError
        ``sim`` is not on device ``"trainium"`` (also a ValueError).
    UnsupportedSettingError
        The Sim has topic extensions or renders, which packed and split state cannot hold (also a
        NotImplementedError).
    """
    if sim._device != 'trn':
        from neuron_sim.errors import DeviceError

        raise DeviceError('forward_placed recomputes trainium state; call sim.forward() on other devices')
    if plan.declarations(sim._model):
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError('forward_placed needs a physics-only Sim; with topic extensions or renders '
                                      'the state is on one core, one environment per partition: call '
                                      'sim.forward()')
    if not sim._data.nenv:
        return
    rows = np.arange(sim._data.nenv)
    # The first download is counted on its own recorder and added to the staged one, which the forward resets.
    reader = copy(sim)
    reader._recorder = Recorder()
    staged, base = _staging(sim, reader.read(*_FORWARD_FIELDS), rows, rows, _FORWARD_FIELDS)
    try:
        candidate = _restore_resident(sim, staged, base, {}, rows, {})
        download = reader.accounting()
        staged._recorder.transfer('out', download['totals']['bytes_out'], download['copies']['out'])
        sim._data, sim._recorder, sim._last_run = candidate, staged._recorder, staged._last_run
    except BaseException:
        sim._last_run = None
        raise
    finally:
        launcher.set_recorder(sim._recorder)
