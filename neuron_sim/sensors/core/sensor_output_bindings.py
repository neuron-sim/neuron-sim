"""Plan resident sensordata writes. All offsets and strides count scalar elements."""

from dataclasses import dataclass
from operator import index

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.runtime.plan import SENSOR_FAMILIES
from neuron_sim.sensors.contact.sensor_contact import static as sensor_contact
from neuron_sim.sensors.core.sensor import static as sensor
from neuron_sim.sensors.core.sensor_acc_frame import static as sensor_acc_frame
from neuron_sim.sensors.core.sensor_acc_scalar import static as sensor_acc_scalar
from neuron_sim.sensors.core.sensor_pos_frame import static as sensor_pos_frame
from neuron_sim.sensors.core.sensor_pos_scalar import static as sensor_pos_scalar
from neuron_sim.sensors.core.sensor_vel_frame import static as sensor_vel_frame
from neuron_sim.sensors.core.sensor_vel_scalar import static as sensor_vel_scalar
from neuron_sim.types import Binding, Model, SensorType

OPERATOR = Operator(
    name="sensor_output_bindings",
    summary="Resident sensordata write intervals, cutoffs and contact records per sensor.",
    reference=(),
    kernel=(),
    static=(),
    host=("ContactRecords", "SensorOutputBinding", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)

_WRITERS = (sensor_pos_scalar, sensor_pos_frame, sensor_vel_scalar, sensor_vel_frame,
            sensor_acc_scalar, sensor_acc_frame, sensor_contact)
_STAGES = ('position', 'velocity', 'acceleration')
_SCALARS = (SensorType.CLOCK, SensorType.JOINTPOS, SensorType.JOINTVEL, SensorType.TENDONPOS,
            SensorType.TENDONVEL, SensorType.JOINTACTFRC, SensorType.TENDONACTFRC, SensorType.TOUCH)


@dataclass(frozen=True)
class ContactRecords:
    """Kernel group mask from contact_cand and contact_geom, not a host slot count.

    Each environment has its own found = sum(mask). Rank r is valid iff r < found;
    netforce combines all matches into rank zero only. Columns index a full record.
    """

    group: int
    reduction: int
    num: int
    columns: tuple[int, ...]
    valid_source: tuple[str, ...]


@dataclass(frozen=True)
class SensorOutputBinding:
    sensor_id: int
    sensor_needstage: int
    port: Binding
    sensor_adr: int
    sensor_dim: int
    env_stride: int
    cutoff_source: tuple[str, int]
    sensor_cutoff: float
    cutoff_mode: str
    records: ContactRecords | None
    nenv: int | None

    def interval(self, env):
        """Half-open interval in the flattened group buffer, without batch padding."""
        env = index(env)
        if env < 0 or (self.nenv is not None and env >= self.nenv):
            raise ValueError('environment index outside batch')
        start = env * self.env_stride + self.sensor_adr
        return start, start + self.sensor_dim


def _ports():
    """GEOMFROMTO and TOUCH use shared emit_put, not a physical segment."""
    ports = {SensorType.GEOMFROMTO: (1, sensor.BINDING), SensorType.TOUCH: (3, sensor.BINDING)}
    for module in _WRITERS:
        port = module.BINDING
        stage, kinds = SENSOR_FAMILIES[port.segment]
        if set(kinds) != set(port.sensor_types):
            raise ValueError(f'{port.segment}: inconsistent sensor types')
        for kind in kinds:
            ports[kind] = (None if stage is None else _STAGES.index(stage) + 1, port)
    return ports


def _width(model, sensor_id, kind):
    if kind in _SCALARS:
        return 1
    if kind in (SensorType.ACTUATORPOS, SensorType.ACTUATORVEL, SensorType.ACTUATORFRC):
        return int(model.actuator_outnum[model.sensor_objid[sensor_id]])
    if kind in (SensorType.FRAMEQUAT, SensorType.BALLQUAT):
        return 4
    if kind == SensorType.CAMPROJECTION:
        return 2
    if kind == SensorType.GEOMFROMTO:
        return 6
    return 3


def _contacts(model):
    packed = sensor.table(model, (SensorType.CONTACT,))
    if not packed.sensor_id.size:
        return {}
    fields = sensor_contact.FIELD_WIDTHS
    masks = np.repeat(1 << np.arange(len(fields)), fields)
    declarations = {}
    offset = 0
    for sensor_id in packed.sensor_id:
        spec, reduction, num = map(index, model.sensor_intprm[sensor_id])
        if not 0 < spec < 1 << len(fields) or reduction not in range(4) or num < 1:
            raise ValueError(f'sensor {sensor_id}: invalid CONTACT parameters')
        stage = 3 if reduction >= 2 or spec & (2 | 4) else 2 if spec & (128 | 256) else 1
        columns = tuple(map(int, np.flatnonzero(spec & masks)))
        if stage != model.sensor_needstage[sensor_id] or num * len(columns) != model.sensor_dim[sensor_id]:
            raise ValueError(f'sensor {sensor_id}: CONTACT stage or width mismatch')
        declarations[offset] = int(sensor_id), reduction, num, columns
        offset += num * len(columns)

    _, groups, _, _ = sensor_contact.groups(model, packed)
    records = {}
    for group_id, group in enumerate(groups):
        valid_source = ('contact_cand', 'contact_geom')
        if group.site >= 0:
            valid_source += ('contact_pos', 'site_xpos', 'site_xmat')
        if not set(valid_source).issubset(sensor_contact.BINDING.reads):
            raise ValueError('missing CONTACT input port')
        offset = 0
        while offset < len(group.destination):
            start = int(group.destination[offset])
            if start not in declarations:
                raise ValueError('invalid CONTACT destination')
            sensor_id, reduction, num, columns = declarations.pop(start)
            source = np.arange(num)[:, None] * sensor_contact.RECORD_SIZE + columns
            selected = slice(offset, offset + source.size)
            if (reduction != group.reduction or num > group.num
                    or not np.array_equal(group.source[selected], source.ravel())
                    or not np.array_equal(group.destination[selected], np.arange(start, start + source.size))):
                raise ValueError(f'sensor {sensor_id}: inconsistent CONTACT record map')
            records[sensor_id] = ContactRecords(group_id, reduction, num, columns, valid_source)
            offset += source.size
    if declarations:
        raise ValueError('missing CONTACT record map')
    return records


def build(model: Model, data=None) -> tuple[SensorOutputBinding, ...]:
    """Bind model declarations in sensor ID order, optionally checking a concrete batch."""
    host, tile = layout.field_shapes(layout.table(model)['sensordata'], model)
    stride = model.nsensordata
    if host != (stride,) or tile != (stride,):
        raise ValueError('inconsistent sensordata layout')
    nenv = None if data is None else data.nenv
    if data is not None:
        buffer = data.sensordata
        if buffer.shape != (data.nenv, stride) or buffer.dtype != data.dtype or not buffer.flags.c_contiguous:
            raise ValueError('inconsistent sensordata batch layout')
    for name in ('sensor_adr', 'sensor_dim', 'sensor_type', 'sensor_needstage', 'sensor_datatype', 'sensor_cutoff'):
        column = getattr(model, name)
        if column.shape != (model.nsensor,) or (name != 'sensor_cutoff' and column.dtype.kind not in 'iu'):
            raise ValueError(f'invalid {name} column')
    cursor = 0
    for sensor_id in np.argsort(model.sensor_adr):
        start, width = int(model.sensor_adr[sensor_id]), int(model.sensor_dim[sensor_id])
        if start != cursor or width <= 0 or start + width > stride:
            raise ValueError(f'sensor {sensor_id}: invalid sensordata interval')
        cursor += width
    if cursor != stride:
        raise ValueError('incomplete sensordata layout')

    ports = _ports()
    records = _contacts(model)
    result = []
    for value in np.unique(model.sensor_type):
        kind = SensorType(value)
        if kind not in ports:
            raise NotImplementedError(f'no output binding for {kind.name}')
        stage, port = ports[kind]
        if 'sensordata' not in port.reads or port.writes != ('sensordata',):
            raise ValueError(f'{port.segment}: invalid sensordata port')
        packed = sensor.table(model, (kind,), stage)
        offset = 0
        for row, sensor_id in enumerate(map(int, packed.sensor_id)):
            start, width = int(model.sensor_adr[sensor_id]), int(model.sensor_dim[sensor_id])
            span = slice(offset, offset + width)
            offset += width
            if (kind != SensorType.CONTACT and width != _width(model, sensor_id, kind)
                    or not np.array_equal(packed.address[span], np.arange(start, start + width))
                    or not np.all(packed.component[span] == row)):
                raise ValueError(f'sensor {sensor_id}: inconsistent packed layout')
            limit = float(model.sensor_cutoff[sensor_id])
            if not np.all(packed.component_cutoff[span] == limit):
                raise ValueError(f'sensor {sensor_id}: inconsistent cutoff')
            mode = 'none'
            if packed.cutoff_real[span.start]:
                mode = 'real'
            elif packed.cutoff_positive[span.start]:
                mode = 'positive'
            if not (np.all(packed.cutoff_real[span] == (mode == 'real'))
                    and np.all(packed.cutoff_positive[span] == (mode == 'positive'))):
                raise ValueError(f'sensor {sensor_id}: inconsistent cutoff mode')
            result.append(SensorOutputBinding(
                sensor_id, int(model.sensor_needstage[sensor_id]), port, start, width, stride,
                ('sensor_cutoff', sensor_id), limit, mode, records.get(sensor_id), nenv))
    if len(result) != model.nsensor:
        raise ValueError('sensor stage mismatch')
    return tuple(sorted(result, key=lambda item: item.sensor_id))
