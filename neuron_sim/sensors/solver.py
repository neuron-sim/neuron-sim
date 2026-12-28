"""Sensors options and solver: sensor timing, batch views, and their state by name.

Sensors declared in the model need no option: every step computes them into ``sensordata``, the site
rangefinders included (the step plan composes them from the model). Each sensor family segment runs only when
the model has sensors of that family and sensors are enabled; its row's reason names the sensor types.
``Options`` adds at most one of two things. ``schedule`` / ``interval`` / ``delay`` attach a
sample-and-hold schedule with delayed delivery (seconds, scalar or one per sensor). ``views=True`` publishes
versioned batch views after every step and on every edit. ``Solver`` reads the schedule state or
the published views, writes through the views, and resets either. ``OPERATORS`` says how each
operator of the topic is reached: inside the step, by ``sim.query``, by ``sim.tool``, or (a standalone
row, with its reason) through ``ns.ops`` only. The call that reaches a standalone row follows its invocation
pattern, and the catalogue and the refusal of ``Options`` both name it: kernels without a cpu reference are built
and launched on their ports (``ns.ops.build`` then ``ns.ops.launch``, simulator and trainium only), and host
building blocks are reached with ``ns.ops.locate(name, "host")``; ``ns.ops.run`` refuses both.

What can be switched on:

Inside the step, on the raw readings before the schedule (each an ``Options`` field; each attaches the
schedule; devices cpu and simulator, where each launches its operator's kernel, never the NumPy reference):
``sensor_calibration_batch``, ``sensor_crosstalk_randomization``, ``imu_noise_process``,
``sensor_drift_process``, ``observation_noise``, ``sensor_digitizer`` and ``sensor_availability``, and at most
one of ``observation_decimator`` and ``sensor_clock_randomization``, which replace the schedule's sample clock. The topic has no ``before`` / ``after`` / ``reset`` rows, so
``Options(terms=...)`` selects nothing yet.

Inside the step, in place of the acceleration-stage sensor segments, on devices ``"simulator"`` and
``"trainium"`` (kernel only): ``Options(writeback="sensor_acc_mixed_writeback")`` writes the scalar, frame and
unreduced force-only CONTACT sensors in one kernel, ``Options(writeback="postconstraint_contact_net_direction")``
writes the net force-only CONTACT sensors in one kernel, and ``cfrc_ext`` (contact plus applied wrenches) when
no frame acceleration sensor puts ``rne_postconstraint`` in the step.

Queries, ``sim.query(name, **arguments)``, on the current state (no topic option needed):

observation streams     ``observation_time_align``, ``observation_time_view``, ``observation_window``,
                        ``view_window_quantiles``, ``observation_derivative``
statistics, estimators  ``observation_stats``, ``group_observation_stats``, ``view_channel_covariance``,
                        ``view_channel_lag``, ``view_circular_stats``, ``view_dwell_events``,
                        ``scalar_observation_fusion``, ``gravity_attitude_fusion``, ``pose_measurement_update``,
                        ``view_imu_preintegration``
range scans             ``range_scan`` (``scan="lidar"``, ``"height"`` or ``"depth"``: lidar rings, height grids
                        and camera depth images on the current poses)
cameras, inertial       ``depth_point_view``, ``instance_pixel_view``, ``marker_camera_view``,
                        ``rolling_camera_projection``, ``rolling_shutter_view``, ``imu_specific_force``,
                        ``view_wrench_sensor``, ``orientation_history_view``
bodies                  ``body_group_momentum``, ``relative_acceleration_view``, ``relative_body_view``,
                        ``relative_observation``, ``view_kinetic_partition``, ``view_material_points``,
                        ``view_moving_axes``, ``gravity_energy_view``, ``trajectory_error_view``,
                        ``view_frame_handover``
joints, actuators       ``actuator_work_view``, ``drive_tracking_view``, ``elastic_energy_view``,
                        ``joint_load_envelope``, ``joint_state_delta``, ``joint_trajectory_view``,
                        ``joint_work_ledger``, ``view_force_budget``, ``view_joint_margins``, ``task_velocity_view``
wrenches, contacts      ``task_wrench_view``, ``group_wrench_view``, ``view_support_wrench``,
                        ``support_phase_view``, ``contact_report``, ``tactile_taxels``

Tools, ``sim.tool(name, **arguments)``: ``observation_history``, ``observation_pack``,
``observation_packet_view``, ``observation_validity``, ``env_observation_layout``,
``depth_measurement_randomization``, ``sensor_mount_randomization``.

``imu_specific_force``, ``view_material_points``, ``view_wrench_sensor``, ``relative_acceleration_view`` (without
``linacc`` / ``angacc``) and ``group_wrench_view`` with ``source="cfrc_ext"`` read the body accelerations and forces
(``cacc``, ``cfrc_int``, ``cfrc_ext``) that the step computes only for a model with an accelerometer, force,
torque, framelinacc or frameangacc sensor and sensors enabled; on any other model they raise ``ValueError``: add
such a sensor to the model.

``actuator_work_view``, ``drive_tracking_view``, ``group_observation_stats``, ``joint_load_envelope`` and
``support_phase_view`` have no array-level device entry: on ``"cpu"`` their queries run the NumPy reference, in
the precision of the simulation; on ``"simulator"`` and ``"trainium"`` their glue builds the operator's kernel and
launches it on its ports.

State a query or tool carries between calls (rings, ledgers, estimates, previous frames) is the caller's: it is
passed in as a keyword argument and returned. ``neuron_sim.sensors.wiring.<operator>`` lists each one's
arguments; operators without a glue module take the operator's own parameters.
"""

from dataclasses import dataclass, replace
from math import prod
from types import MappingProxyType

import numpy as np

from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.io.state import step_batch_views
from neuron_sim.io.state.batch_view_step.static import VIEW_AXES
from neuron_sim.runtime import attach, layout, plan
from neuron_sim.runtime.attach import Attachment, Stage
from neuron_sim.sensors.core.sensor_schedule import host as sensor_schedule
from neuron_sim.sensors.core.sensor_schedule.static import BINDING as SCHEDULE
from neuron_sim.sensors.wiring import (actuator_work_view, body_group_momentum, contact_report,
                                       depth_measurement_randomization, depth_point_view, drive_tracking_view,
                                       elastic_energy_view, env_observation_layout, gravity_attitude_fusion,
                                       gravity_energy_view, group_observation_stats, group_wrench_view,
                                       imu_specific_force, instance_pixel_view, joint_load_envelope, joint_state_delta,
                                       joint_trajectory_view, joint_work_ledger, marker_camera_view,
                                       observation_derivative, observation_history, observation_pack,
                                       observation_packet_view, observation_stats, observation_time_align,
                                       observation_time_view, observation_window, orientation_history_view,
                                       range_scan, relative_acceleration_view, relative_body_view, relative_observation,
                                       rolling_camera_projection, rolling_shutter_view, scalar_observation_fusion,
                                       sensor_mount_randomization, sensor_terms, support_phase_view, tactile_taxels,
                                       task_velocity_view, task_wrench_view, trajectory_error_view,
                                       view_channel_covariance,
                                       view_channel_lag, view_circular_stats, view_dwell_events, view_force_budget,
                                       view_frame_handover, view_imu_preintegration, view_joint_margins,
                                       view_kinetic_partition,
                                       view_material_points, view_moving_axes, view_support_wrench,
                                       view_window_quantiles, view_wrench_sensor)
from neuron_sim.sensors.wiring import postconstraint_contact_net_direction, sensor_acc_mixed_writeback
from neuron_sim.types import JointType

__all__ = ["OPERATORS", "Options", "Solver"]

OPERATORS = {
    "observation_schedule": Stage("step", option="interval"),
    "range_scan": Stage("query", reads={"sim": "sim", "device": "device"}, entry=range_scan.run),
    "sensor": Stage("step", reason="shared layouts and writeback of the sensor family segments; the step plan runs it "
                                   "inside those segments, so only when the model has enabled sensors; no option "
                                   "selects it"),
    "sensor_acc_frame": Stage("step", reason="the step plan adds it only when the model has an accelerometer, force, "
                                             "torque, framelinacc or frameangacc sensor and sensors are enabled; "
                                             "Options(writeback=...) replaces it; no option selects it"),
    "sensor_acc_scalar": Stage("step", reason="the step plan adds it only when the model has an actuatorfrc, "
                                              "jointactfrc or tendonactfrc sensor and sensors are enabled; "
                                              "Options(writeback=...) replaces it; no option selects it"),
    "sensor_contact": Stage("step", reason="the step plan adds it only when the model has a contact sensor and "
                                           "sensors are enabled; Options(writeback=...) replaces it; no option "
                                           "selects it"),
    "sensor_pos_frame": Stage("step", reason="the step plan adds it only when the model has a magnetometer, "
                                             "camprojection, framepos, framexaxis, frameyaxis, framezaxis or "
                                             "framequat sensor and sensors are enabled; no option selects it"),
    "sensor_pos_scalar": Stage("step", reason="the step plan adds it only when the model has a jointpos, tendonpos, "
                                              "actuatorpos, ballquat, clock or subtreecom sensor and sensors are "
                                              "enabled; no option selects it"),
    "sensor_schedule": Stage("step", option="interval"),
    "sensor_touch": Stage("step", reason="the step plan adds it only when the model has a touch sensor and sensors "
                                         "are enabled; no option selects it"),
    "sensor_vel_frame": Stage("step", reason="the step plan adds it only when the model has a velocimeter, gyro, "
                                             "framelinvel or frameangvel sensor and sensors are enabled; no option "
                                             "selects it"),
    "sensor_vel_scalar": Stage("step", reason="the step plan adds it only when the model has a jointvel, tendonvel, "
                                              "actuatorvel, ballangvel, subtreelinvel or subtreeangmom sensor and "
                                              "sensors are enabled; no option selects it"),
    "touch_sensor": Stage("step", reason="binding and stage of sensor_touch, which the step plan adds only when the "
                                         "model has a touch sensor and sensors are enabled; no option selects it"),
    "actuator_work_view": Stage("query", reads={"actuator_moment": "data.actuator_moment", "qvel": "data.qvel",
        "actuator_force": "data.actuator_force", "opt": "model.opt", "device": "device"}, entry=actuator_work_view.run),
    "body_group_momentum": Stage("query", reads={"sim": "sim", "device": "device", "xipos": "data.xipos",
        "ximat": "data.ximat", "body_mass": "model.body_mass", "body_inertia": "model.body_inertia"},
        entry=body_group_momentum.run),
    "contact_geometry_unreduced": Stage("standalone", reason="no step runs it"),
    "contact_netforce_writeback": Stage("standalone", reason="no step runs it"),
    "contact_report": Stage("query", reads={"sim": "sim", "device": "device"}, entry=contact_report.run),
    "contact_unreduced_force": Stage("standalone", reason="no step runs it"),
    "depth_measurement_randomization": Stage("tool", reads={"depth": "data.raster_depth", "device": "device"},
        entry=depth_measurement_randomization.run),
    "depth_point_view": Stage("query", reads={"depth": "data.raster_depth", "geomid": "data.raster_geomid",
        "cam_xpos": "data.cam_xpos", "cam_xmat": "data.cam_xmat", "xpos": "data.xpos", "xmat": "data.xmat",
        "cam_fovy": "model.cam_fovy", "cam_resolution": "model.cam_resolution",
        "cam_projection": "model.cam_projection", "device": "device", "sim": "sim"}, entry=depth_point_view.run),
    "drive_tracking_view": Stage("query", reads={"time": "data.time", "actuator_length": "data.actuator_length",
        "device": "device"}, entry=drive_tracking_view.run),
    "elastic_energy_view": Stage("query", reads={"sim": "sim", "qpos": "data.qpos", "qvel": "data.qvel",
        "ten_length": "data.ten_length", "ten_velocity": "data.ten_velocity", "device": "device"},
        entry=elastic_energy_view.run),
    "env_observation_layout": Stage("tool", reads={"sim": "sim", "device": "device"}, entry=env_observation_layout.run),
    "first_contact_wrench": Stage("standalone", reason="no step runs it"),
    "gravity_attitude_fusion": Stage("query", reads={"sensordata": "data.sensordata",
        "sensor_type": "model.sensor_type", "sensor_adr": "model.sensor_adr", "name_sensoradr": "model.name_sensoradr",
        "names": "model.names", "opt": "model.opt", "device": "device"}, entry=gravity_attitude_fusion.run),
    "gravity_energy_view": Stage("query", reads={"sim": "sim", "device": "device", "body_mass": "model.body_mass"},
        entry=gravity_energy_view.run),
    "group_observation_stats": Stage("query", reads={"obs": "data.sensordata", "device": "device"},
        entry=group_observation_stats.run),
    "group_wrench_view": Stage("query", reads={"sim": "sim", "xfrc_applied": "data.xfrc_applied",
        "cfrc_ext": "data.cfrc_ext", "xipos": "data.xipos", "subtree_com": "data.subtree_com", "xpos": "data.xpos",
        "xmat": "data.xmat", "device": "device"}, entry=group_wrench_view.run),
    "imu_noise_process": Stage("step", option="imu_noise_process"),
    "imu_specific_force": Stage("query", reads={"sim": "sim", "xquat": "data.xquat", "cvel": "data.cvel",
        "cacc": "data.cacc", "device": "device"}, entry=imu_specific_force.run),
    "instance_pixel_view": Stage("query", reads={"sim": "sim", "raster_geomid": "data.raster_geomid",
        "raster_depth": "data.raster_depth", "geom_bodyid": "model.geom_bodyid", "device": "device"},
        entry=instance_pixel_view.run),
    "joint_load_envelope": Stage("query", reads={"qfrc_actuator": "data.qfrc_actuator",
        "jnt_dofadr": "model.jnt_dofadr", "opt": "model.opt", "device": "device"}, entry=joint_load_envelope.run),
    "joint_state_delta": Stage("query", reads={"sim": "sim", "qpos": "data.qpos", "device": "device"},
        entry=joint_state_delta.run),
    "joint_trajectory_view": Stage("query", reads={"sim": "sim", "qpos1": "data.qpos", "qvel1": "data.qvel",
        "t1": "data.time", "device": "device"}, entry=joint_trajectory_view.run),
    "joint_work_ledger": Stage("query", reads={"sim": "sim", "qvel": "data.qvel", "qfrc_actuator": "data.qfrc_actuator",
        "qfrc_passive": "data.qfrc_passive", "qfrc_applied": "data.qfrc_applied", "xfrc_applied": "data.xfrc_applied",
        "xipos": "data.xipos", "subtree_com": "data.subtree_com", "cdof": "data.cdof", "device": "device"},
        entry=joint_work_ledger.run),
    "marker_camera_view": Stage("query", reads={"xpos": "data.xpos", "xmat": "data.xmat", "cam_xpos": "data.cam_xpos",
        "cam_xmat": "data.cam_xmat", "raster_depth": "data.raster_depth", "cam_fovy": "model.cam_fovy",
        "cam_resolution": "model.cam_resolution", "cam_projection": "model.cam_projection", "device": "device"},
        entry=marker_camera_view.run),
    "observation_decimator": Stage("step", option="observation_decimator"),
    "observation_derivative": Stage("query", reads={"sim": "sim", "xpos": "data.xpos", "xquat": "data.xquat",
        "time": "data.time", "device": "device"}, entry=observation_derivative.run),
    "observation_history": Stage("tool", reads={"sim": "sim", "device": "device"}, entry=observation_history.run),
    "observation_noise": Stage("step", option="observation_noise"),
    "observation_pack": Stage("tool", reads={"sim": "sim", "device": "device"}, entry=observation_pack.run),
    "observation_packet_view": Stage("tool", reads={"time": "data.time", "opt": "model.opt", "device": "device"},
        entry=observation_packet_view.run),
    "observation_stats": Stage("query", reads={"obs": "data.sensordata", "device": "device"},
        entry=observation_stats.run),
    "observation_time_align": Stage("query", reads={"time": "data.time", "device": "device"},
        entry=observation_time_align.run),
    "observation_time_view": Stage("query", reads={"now": "data.time", "device": "device"},
        entry=observation_time_view.run),
    "observation_validity": Stage("tool", reads={"sample": "data.sensordata", "time": "data.time",
        "widths": "model.sensor_dim"}),
    "observation_window": Stage("query", reads={"time": "data.time", "device": "device"}, entry=observation_window.run),
    "orientation_history_view": Stage("query", reads={"sim": "sim", "xquat": "data.xquat", "time": "data.time",
        "device": "device"},
        entry=orientation_history_view.run),
    "pose_measurement_update": Stage("query", reads={"time": "data.time"}),
    "postconstraint_contact_net_direction": Stage("step", option="writeback",
                                                  value="postconstraint_contact_net_direction"),
    "relative_acceleration_view": Stage("query", reads={"sim": "sim", "device": "device", "xpos": "data.xpos",
        "xquat": "data.xquat", "cacc": "data.cacc"}, entry=relative_acceleration_view.run),
    "relative_body_view": Stage("query", reads={"sim": "sim", "device": "device", "xpos": "data.xpos",
        "xquat": "data.xquat"}, entry=relative_body_view.run),
    "relative_observation": Stage("query", reads={"sim": "sim", "device": "device", "xpos": "data.xpos",
        "xquat": "data.xquat"}, entry=relative_observation.run),
    "rolling_camera_projection": Stage("query", reads={"sim": "sim", "cam_xpos": "data.cam_xpos",
        "cam_xmat": "data.cam_xmat", "xpos": "data.xpos", "xquat": "data.xquat", "cam_fovy": "model.cam_fovy",
        "cam_resolution": "model.cam_resolution", "cam_projection": "model.cam_projection", "device": "device"},
        entry=rolling_camera_projection.run),
    "rolling_shutter_view": Stage("query", reads={"sim": "sim", "cam_xpos": "data.cam_xpos",
        "cam_xmat": "data.cam_xmat", "xpos": "data.xpos", "xquat": "data.xquat", "time": "data.time",
        "cam_fovy": "model.cam_fovy", "cam_resolution": "model.cam_resolution",
        "cam_projection": "model.cam_projection", "device": "device"}, entry=rolling_shutter_view.run),
    "scalar_observation_fusion": Stage("query", reads={"observation": "data.sensordata", "opt": "model.opt",
        "device": "device"}, entry=scalar_observation_fusion.run),
    "sensor_acc_mixed_writeback": Stage("step", option="writeback", value="sensor_acc_mixed_writeback"),
    "sensor_availability": Stage("step", option="sensor_availability"),
    "sensor_calibration_batch": Stage("step", option="sensor_calibration_batch"),
    "sensor_clock_randomization": Stage("step", option="sensor_clock_randomization"),
    "sensor_crosstalk_randomization": Stage("step", option="sensor_crosstalk_randomization"),
    "sensor_digitizer": Stage("step", option="sensor_digitizer"),
    "sensor_drift_process": Stage("step", option="sensor_drift_process"),
    "sensor_frame_indices": Stage(
        "standalone", reason="building block of resident observation programs; no step builds one"),
    "sensor_input_versions": Stage(
        "standalone", reason="building block of resident observation programs; no step builds one"),
    "sensor_mount_randomization": Stage("tool", reads={"sim": "sim", "site_pos": "model.site_pos",
        "site_quat": "model.site_quat", "site_bodyid": "model.site_bodyid", "xpos": "data.xpos", "xquat": "data.xquat",
        "device": "device"},
        entry=sensor_mount_randomization.run),
    "sensor_output_bindings": Stage(
        "standalone", reason="building block of resident observation programs; no step builds one"),
    "sensor_shared_derivations": Stage(
        "standalone", reason="building block of resident observation programs; no step builds one"),
    "sensor_stage_inputs": Stage(
        "standalone", reason="building block of resident observation programs; no step builds one"),
    "support_phase_view": Stage("query", reads={"sim": "sim", "time": "data.time", "device": "device"},
        entry=support_phase_view.run),
    "tactile_taxels": Stage("query", reads={"sim": "sim", "device": "device"}, entry=tactile_taxels.run),
    "task_velocity_view": Stage("query", reads={"sim": "sim", "qvel": "data.qvel", "xipos": "data.xipos",
        "subtree_com": "data.subtree_com", "cdof": "data.cdof", "device": "device"}, entry=task_velocity_view.run),
    "task_wrench_view": Stage("query", reads={"sim": "sim", "qvel": "data.qvel", "xipos": "data.xipos",
        "xmat": "data.xmat", "subtree_com": "data.subtree_com", "cdof": "data.cdof", "device": "device"},
        entry=task_wrench_view.run),
    "trajectory_error_view": Stage("query", reads={"sim": "sim", "device": "device", "xpos": "data.xpos",
        "xquat": "data.xquat", "opt": "model.opt"}, entry=trajectory_error_view.run),
    "view_channel_covariance": Stage("query", reads={"obs": "data.sensordata", "device": "device"},
        entry=view_channel_covariance.run),
    "view_channel_lag": Stage("query", reads={"sensordata": "data.sensordata", "device": "device"},
        entry=view_channel_lag.run),
    "view_circular_stats": Stage("query", reads={"samples": "data.sensordata", "device": "device"},
        entry=view_circular_stats.run),
    "view_dwell_events": Stage("query", reads={"observation": "data.sensordata", "opt": "model.opt",
        "device": "device"}, entry=view_dwell_events.run),
    "view_force_budget": Stage("query", reads={"sim": "sim", "qfrc_passive": "data.qfrc_passive",
        "qfrc_bias": "data.qfrc_bias", "qfrc_applied": "data.qfrc_applied", "qfrc_actuator": "data.qfrc_actuator",
        "qfrc_constraint": "data.qfrc_constraint", "qacc": "data.qacc", "M": "data.M", "device": "device"},
        entry=view_force_budget.run),
    "view_frame_handover": Stage("query", reads={"sim": "sim", "device": "device", "xpos": "data.xpos",
        "xquat": "data.xquat"}, entry=view_frame_handover.run),
    "view_imu_preintegration": Stage("query", reads={"sensordata": "data.sensordata",
        "sensor_type": "model.sensor_type", "sensor_adr": "model.sensor_adr", "name_sensoradr": "model.name_sensoradr",
        "names": "model.names", "opt": "model.opt", "device": "device"}, entry=view_imu_preintegration.run),
    "view_joint_margins": Stage("query", reads={"sim": "sim", "qpos": "data.qpos", "qvel": "data.qvel",
        "device": "device"}, entry=view_joint_margins.run),
    "view_kinetic_partition": Stage("query", reads={"sim": "sim", "device": "device", "xipos": "data.xipos",
        "ximat": "data.ximat", "body_mass": "model.body_mass", "body_inertia": "model.body_inertia"},
        entry=view_kinetic_partition.run),
    "view_material_points": Stage("query", reads={"sim": "sim", "device": "device"}, entry=view_material_points.run),
    "view_moving_axes": Stage("query", reads={"sim": "sim", "device": "device"}, entry=view_moving_axes.run),
    "view_support_wrench": Stage("query", reads={"sim": "sim", "device": "device"}, entry=view_support_wrench.run),
    "view_window_quantiles": Stage("query", reads={"time": "data.time", "device": "device"},
        entry=view_window_quantiles.run),
    "view_wrench_sensor": Stage("query", reads={"cfrc_int": "data.cfrc_int", "cfrc_ext": "data.cfrc_ext",
        "subtree_com": "data.subtree_com", "xpos": "data.xpos", "xquat": "data.xquat",
        "body_rootid": "model.body_rootid", "sensor_type": "model.sensor_type", "opt": "model.opt", "device": "device"},
        entry=view_wrench_sensor.run),
}

_KINDS = {"int": np.dtype(np.int32), "bool": np.dtype(np.bool_), "uint32": np.dtype(np.uint32),
          "uint64": np.dtype(np.uint64)}
_WIDTHS = {JointType.FREE: (7, 6), JointType.BALL: (4, 3)}
_IDS = frozenset(("generation", "frame", "env_ids", "joint_ids", "body_ids", "slot_ids"))
_FLAGS = frozenset(("ready", "committed"))
_SELECTIONS = ("joint_ids", "body_ids", "slot_ids")


_WRITEBACK = {"sensor_acc_mixed_writeback": sensor_acc_mixed_writeback,
              "postconstraint_contact_net_direction": postconstraint_contact_net_direction}


def _schedule(interval, delay, terms, device):
    def prepare(model):
        before = (sensor_terms.extension(model, terms, device),) if terms else ()
        model = sensor_schedule.configure(model, interval=interval, delay=delay, before=before)
        plan.build_plan(model)
        return model

    return prepare




def _device_views(sim, solver):
    # The stages are built in ``compose``, against the centre-of-mass pass another topic declares (randomized
    # or overridden body records), so the views refresh cvel and the contact rows with the step's centres of
    # mass. ``initial`` and ``finish`` run after it.
    built = {}

    def compose(items):
        model = step_batch_views.scope(sim._model, items)
        extensions, built["initial"] = step_batch_views.device_extensions(model, sim._data.nenv)
        built["stages"] = step_batch_views._stages(model)
        return tuple(extensions)

    def finish(sim):
        stages = built["stages"]
        sim._model.cache((step_batch_views.__name__, "stages"), lambda: stages)
        sim._model.cache((step_batch_views.__name__, "refresh"), lambda: stages[2])
        step_batch_views.publish(sim)

    return Attachment(solver, compose=compose, initial=lambda model, data: built["initial"], finish=finish)


def _host_views(sim, solver):
    data = sim._data
    width = sum(prod(getattr(data, name).shape[1:]) for name in step_batch_views._REAL)
    columns = 10 + max(1, 3 * data.contact_cand.shape[1])
    specs = (layout.FieldSpec("view_values", (width,), "real", "advance", "view_values"),
             layout.FieldSpec("view_header", (columns,), "int", "advance", "view_header"))

    def compose(items):
        # A centre-of-mass pass of another topic (randomized or overridden body records) gives the views a
        # binding that also reads its records, so the refresh after each step uses them as the step does.
        return (plan.StepExtension(step_batch_views.declare(items), "advance", specs),)

    return Attachment(solver, compose=compose,
                      initial={"view_header": step_batch_views._initial_header(data.nenv, columns)},
                      finish=step_batch_views.publish)


@dataclass(frozen=True)
class Options:
    """Sensor timing or batch views of a simulation; at most one of the two.

    schedule   attach the sample-and-hold schedule; alone it uses the model's seconds for every sensor.
    interval   seconds between samples, scalar or one per sensor; ``None`` uses the model's.
    delay      seconds from sample to delivery, scalar or one per sensor; ``None`` uses the model's.
               Giving either attaches the schedule too.
    views      publish versioned batch views (joint, body and contact state) after every step. Next to
               randomized body mass, centre of mass or shape (``ns.randomize.Options``) or
               ``ns.rigid.Options(body_override=...)``, body ``cvel`` uses those body records, as the step does.
    writeback  one fused kernel in place of acceleration-stage sensor segments, devices "simulator" and
               "trainium" only: ``"sensor_acc_mixed_writeback"`` (sensor_acc_scalar, sensor_acc_frame and the
               unreduced force-only CONTACT sensors) or ``"postconstraint_contact_net_direction"`` (the net
               force-only CONTACT sensors, and the contact plus applied ``cfrc_ext`` unless
               ``rne_postconstraint`` runs in the step and writes the full one). Every CONTACT sensor of the
               model must be one the kernel writes.
    terms      operators of the ``OPERATORS`` table that run before or after every step or after a reset,
               by name or as ``ns.ops.Use(name, constant=...)``; the sensors table has no such row yet, so
               every name is refused with the field, call or reason that applies.

    Operators on the raw readings inside the step, each selected by a mapping of its parameters
    (``neuron_sim.sensors.wiring.<operator>`` lists them). They run in this order, after the
    acceleration sensors and before the schedule, which they attach. A sensor named in their
    parameters is a sensor id, the full model name or, in a Scene, the short name without the entity
    prefix (``"gyro"`` for ``"drone/gyro"``) when exactly one sensor has it, as in ``sim.sensor``:

    sensor_calibration_batch        temperature-dependent zero, gain and misalignment of three-axis
                                    sensors: ``sensors``, ``group``, ``original``.
    sensor_crosstalk_randomization  crosstalk between channels with gains drawn per group, clipped to the
                                    sensor range: ``groups``, ``limits``, ``bounds``, optional ``enabled``.
    imu_noise_process     white noise and a random-walk bias on one gyro and one accelerometer:
                          ``gyro``, ``accelerometer``, ``density``, ``walk_scale``, ``mixing``.
    sensor_drift_process  Ornstein-Uhlenbeck drift on every channel: ``correlation_time``,
                          ``stationary_variance``.
    observation_noise     drifting bias, scaled noise and clipping on every channel: ``noise_scale``,
                          ``drift_scale``, ``retention``, ``bounds``, optional ``mask``.
    sensor_digitizer      uniform digitization with hysteresis: ``bounds``, ``levels``, ``hysteresis``.
    sensor_availability   random outages with recovery and failover by priority: ``groups``,
                          ``probability``, ``bounds``, ``recovery``, ``seed``, ``channel``, optional
                          ``priority``.
    observation_decimator       second-order filter, then one delivered sample every ``period`` frames:
                                ``coeff``, ``period``, optional ``emit_phase``.
    sensor_clock_randomization  per-sensor clocks with random offset and rate error decide which frames a
                                sensor refreshes: ``frequency``, ``groups``, optional ``bounds``.

    The last two replace the schedule's sample clock: at most one of them, ``interval`` left unset (the
    schedule then samples every frame and the term holds each channel between its samples; ``delay`` still
    applies).

    Per-channel values are a scalar or one value per sensordata channel. Random samples are the
    caller's: write fresh standard-normal ``sensor_noise_sample``, ``sensor_noise_drift_sample``,
    ``sensor_drift_sample``, ``sensor_imu_white_sample``, ``sensor_imu_walk_sample`` and the unit samples
    ``sensor_crosstalk_samples`` and ``sensor_clock_samples`` (and the calibration temperature, replacement
    and ``sensor_availability_episodes``) with ``sim.solver("sensors").write(...)`` before a step; an
    unwritten sample keeps its last value (zero at first). The one-shot flags
    ``sensor_calibration_recalibrate`` / ``sensor_calibration_restore``, ``sensor_crosstalk_resample`` and
    ``sensor_clock_redraw`` act on the next step and are cleared by it; the last two start true and are
    true again after a reset. These operators run on the host, on devices cpu and simulator; with
    the model's default seconds, ``sensordata`` is their output of the same step.

    The step operators of the topic run for the model's sensors and the fields above. Without any field,
    the queries and tools listed in the module docstring are available through ``sim.query`` and
    ``sim.tool``; the remaining standalone rows are called by name through ``ns.ops`` only.
    """

    interval: object = None
    delay: object = None
    schedule: bool = False
    views: bool = False
    writeback: object = None
    terms: tuple = ()
    imu_noise_process: object = None
    sensor_drift_process: object = None
    observation_noise: object = None
    sensor_digitizer: object = None
    sensor_calibration_batch: object = None
    sensor_crosstalk_randomization: object = None
    sensor_availability: object = None
    observation_decimator: object = None
    sensor_clock_randomization: object = None

    topic = "sensors"

    @property
    def scheduled(self):
        """True when these options attach the sensor schedule.

        That is when ``schedule`` is set, ``interval`` or ``delay`` is given, or an in-step sensor
        operator option is selected.
        """
        return (bool(self.schedule) or self.interval is not None or self.delay is not None
                or bool(sensor_terms.selected(self)))

    def __post_init__(self):
        for name in ("schedule", "views"):
            value = getattr(self, name)
            if not isinstance(value, (bool, np.bool_)):
                raise InvalidTypeError(f"sensors Options.{name}: {name} is a bool, not {type(value).__name__}")
        if self.views and sensor_terms.selected(self):
            raise OptionsError(f"sensors Options.views: {', '.join(sensor_terms.selected(self))} attach the sensor "
                               "schedule; batch views cannot be attached with them")
        clocks = [name for name in sensor_terms.CLOCKS if getattr(self, name) is not None]
        if len(clocks) > 1:
            raise OptionsError(f"sensors Options.{clocks[0]}: {' and '.join(clocks)} both replace the sample clock; "
                               "select one")
        if clocks and self.interval is not None:
            raise OptionsError(f"sensors Options.{clocks[0]}: {clocks[0]} replaces the sample clock; leave interval "
                               "unset")
        if self.scheduled and self.views:
            raise OptionsError("sensors Options.views: a sensor schedule and batch views cannot be attached together")
        if self.writeback is not None and self.writeback not in _WRITEBACK:
            raise OptionsError(f"sensors Options.writeback: writeback is one of {', '.join(_WRITEBACK)}, not "
                               f"{self.writeback!r}")

    def attach(self, sim):
        """Build the sensors part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The sensors :class:`Solver` handle with the model edit of the sensor schedule and its in-step
            operators, or the batch views, and the fused ``writeback`` when one is chosen.

        Raises
        ------
        NotImplementedError
            ``writeback`` on device ``"cpu"`` (it runs on ``"simulator"`` and ``"trainium"``), or an
            in-step sensor operator on device ``"trainium"`` (it runs on ``"cpu"`` and ``"simulator"``).
        """
        attachment = self._attach(sim)
        if self.writeback is None:
            return attachment
        if sim._device == "reference":
            raise NotImplementedError(f'sensors Options.writeback: writeback {self.writeback} is a kernel; it runs on '
                                      'device '
                                      '"simulator" or "trainium"')
        fuse, inner = _WRITEBACK[self.writeback].prepare, attachment.prepare
        return replace(attachment, prepare=fuse if inner is None else lambda model: inner(fuse(model)))

    def _attach(self, sim):
        solver = Solver(sim, self)
        if self.scheduled:
            selected = sensor_terms.selected(self)
            if selected and sim._device == "trn":
                raise NotImplementedError(f"sensors Options.{selected[0]}: {', '.join(selected)} run inside the "
                                          'step, in the host stage sensor_terms (devices cpu and simulator, where '
                                          'their kernels launch from that stage); on device "trainium" each stage '
                                          'of the step is a resident program on the device batch and the launcher '
                                          'has no host stage, nor does a resident program of sensor_terms exist')
            terms = sensor_terms.configure(sim._model.cast(sim._data.dtype), self) if selected else ()
            interval = 0 if sensor_terms.clock(self) else self.interval
            return Attachment(solver, prepare=_schedule(interval, self.delay, terms, sim._device),
                              initial=sensor_terms.initial)
        if self.views:
            return _device_views(sim, solver) if sim._device == "trn" else _host_views(sim, solver)
        return Attachment(solver)


def _view_dtype(name, real):
    if name.endswith("_valid") or name in _FLAGS:
        return np.dtype(np.bool_)
    if name.endswith("_adr") or name in _IDS:
        return np.dtype(np.int64)
    if name in ("contact_cand", "contact_geom"):
        return np.dtype(np.int32)
    return real


class Solver(attach.Solver):
    """Handle of the attached sensors topic: schedule state or batch views by name.

    With a schedule, ``read`` returns the declared schedule state (``sensor_clock``, ``sensor_held``,
    ...) and the state of the selected in-step operators, ``write`` replaces that operator state (samples,
    bias, ...) for all or the selected environments, and ``reset`` restores both with the selected
    environments. With views, ``read`` returns the
    published view for the selected environments, joints, bodies and contact slots, ``write`` commits a
    ``Sim.write`` together with its refreshed publication, and ``reset`` keeps the last publication
    until the next commit.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('sensors')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The sensors options that were attached.
    """

    topic = "sensors"
    OPERATORS = OPERATORS

    @property
    def fields(self):
        """``{name: (shape, dtype)}`` of the batch views, or of the schedule and in-step operator state."""
        sim = self._sim
        model = sim._model
        real = np.dtype(sim._data.dtype)
        if self.options.views:
            slots = layout.field_shapes(layout.table(model)["contact_cand"], model)[0][0]
            widths = [_WIDTHS.get(int(kind), (1, 1)) for kind in model.jnt_type]
            sizes = {"body": model.nbody, "joint": model.njnt, "slot": slots,
                     "qpos_width": max((pos for pos, _ in widths), default=0),
                     "qvel_width": max((vel for _, vel in widths), default=0)}
            return MappingProxyType({name: (tuple(sizes.get(axis, axis) for axis in axes if axis != "env"),
                                            _view_dtype(name, real))
                                     for name, axes in VIEW_AXES.items()})
        return MappingProxyType({spec.name: (layout.field_shapes(spec, model)[0], _KINDS.get(spec.kind, real))
                                 for item in plan.declarations(model)
                                 if isinstance(item, plan.StepExtension)
                                 and (item.binding == SCHEDULE or item.binding.segment == sensor_terms.SEGMENT)
                                 for spec in item.state})

    def _attached(self, verb):
        if not (self.options.views or self.options.scheduled):
            raise NotImplementedError(f"sensors solver: {verb} needs views=True or a sensor schedule "
                                      "(schedule / interval / delay); model sensors are read with "
                                      "sim.read('sensordata')")

    def read(self, *fields, env_ids=None, joint_ids=None, body_ids=None, slot_ids=None):
        """Read fields by name (every field when none is named) for all or the given environments.

        With views, ``joint_ids``, ``body_ids`` and ``slot_ids`` select joints, bodies and contact
        slots, as ``step_batch_views.snapshot(sim).read`` does.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.
        joint_ids, body_ids, slot_ids : sequence of int, optional
            With views, the joints, bodies and contact slots to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first.

        Raises
        ------
        NotImplementedError
            Neither views nor a sensor schedule is attached.
        ValueError
            A name is not a field, or joint, body or slot ids are given without views.
        """
        self._attached("read")
        names = tuple(dict.fromkeys(fields)) or tuple(self.fields)
        unknown = sorted(set(names) - set(self.fields))
        if unknown:
            raise ValueError(f"sensors solver: no field {', '.join(unknown)}; fields: {', '.join(self.fields)}")
        if self.options.views:
            view = step_batch_views.snapshot(self._sim).read(env_ids=env_ids, joint_ids=joint_ids,
                                                              body_ids=body_ids, slot_ids=slot_ids)
            return {name: view[name] for name in names}
        selected = [name for name, value in zip(_SELECTIONS, (joint_ids, body_ids, slot_ids), strict=True)
                    if value is not None]
        if selected:
            raise ValueError(f"sensors solver: {', '.join(selected)} select batch views; views are not attached")
        state = sensor_schedule.read_state(self._sim)
        if env_ids is None:
            return {name: state[name] for name in names}
        ids = self._sim._env_ids(env_ids)
        return {name: state[name][ids] for name in names}

    def write(self, env_ids=None, **fields):
        """Write public ``Sim`` fields and publish the refreshed views, as ``step_batch_views.write`` does.

        With a schedule, write the state of the selected in-step operators (their samples and history) for
        all or the given environments; it is used from the next step on.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to write; None (default) writes all.
        **fields : ndarray
            With views, public ``Sim`` fields; with a schedule, state of the in-step operators, each an
            array of shape ``(len(env_ids), ...)`` (``(nenv, ...)`` without ``env_ids``) and exactly the
            field's dtype (a ``uint64`` field as ``uint64``); nothing is broadcast or cast.

        Raises
        ------
        NotImplementedError
            Neither views nor a sensor schedule is attached, or the schedule has no in-step operator.
        ValueError
            A name is not writable, or an array has the wrong shape or dtype.
        """
        self._attached("write")
        if self.options.views:
            step_batch_views.write(self._sim, env_ids, **fields)
            return
        item = sensor_terms.declared(self._sim._model)
        if item is None:
            raise NotImplementedError("sensors solver: write needs views=True or an in-step operator option; "
                                      "the sensor schedule has no write")
        declared = {spec.name for spec in item.state}
        unknown = sorted(set(fields) - declared)
        if unknown:
            raise ValueError(f"sensors solver: cannot write {', '.join(unknown)}; "
                             f"writable: {', '.join(sorted(declared))}")
        ids = self._sim._env_ids(env_ids)
        current = sensor_schedule.read_state(self._sim)
        for name, value in fields.items():
            # Exact shape and dtype, as the actuation inputs: a (nsensordata,) sample is not broadcast to
            # every environment and a float array is not cast into a flag field.
            shape, dtype = (len(ids), *current[name].shape[1:]), current[name].dtype
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                got = (f'shape {value.shape} and dtype {value.dtype}' if isinstance(value, np.ndarray)
                       else type(value).__name__)
                raise ValueError(f'sensors solver: {name}: expected an array of shape {shape} and dtype {dtype}, '
                                 f'got {got}')
        merged = {}
        for name, value in fields.items():
            merged[name] = current[name].copy()
            merged[name][ids] = value
        attach.write_state(self._sim, **merged)

    def reset(self, env_ids=None):
        """Restore the selected environments with their schedule state or last publication.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.

        Raises
        ------
        NotImplementedError
            Neither views nor a sensor schedule is attached.
        """
        self._attached("reset")
        if self.options.views:
            step_batch_views.reset(self._sim, env_ids)
        else:
            sensor_schedule.reset(self._sim, env_ids)
