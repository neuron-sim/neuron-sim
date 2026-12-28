# Third-party notices

Draft for review. The terms for neuron_sim itself are in LICENSE; this file does not change them.

Some files of this repository are adapted from the projects below. Each such file keeps the upstream copyright
lines at its top and says where it comes from (`Adapted from <url>; upstream terms apply to the original
portions.`). The upstream terms apply to the original portions of those files.

This file is generated from those headers by `python3 tools/check_release.py --write-notices`. Do not edit it by hand.

## MuJoCo (including MJX)

- Source: https://github.com/google-deepmind/mujoco
- Upstream licence: Apache License 2.0
- Licence text: `LICENSES/Apache-2.0.txt`
- Copyright lines kept in the adapted files:
  - Copyright 2016 Svetoslav Kolev
  - Copyright 2021 DeepMind Technologies Limited
  - Copyright 2022 DeepMind Technologies Limited
  - Copyright 2023 DeepMind Technologies Limited
  - Copyright 2024 DeepMind Technologies Limited
  - Copyright 2025 DeepMind Technologies Limited
  - Copyright 2026 DeepMind Technologies Limited
- Adapted files: 423 in the package, 166 in the tests (the tests are not part of the installed package)

| File | Upstream files |
|---|---|
| `neuron_sim/actuation/core/actuation/reference.py` | mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0). |
| `neuron_sim/actuation/core/actuation/static.py` | mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0). |
| `neuron_sim/actuation/core/actuation_muscle.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/actuation/core/implicit_muscle_velocity/reference.py` | src/engine/engine_derivative.c (MuJoCo 4.1.0). |
| `neuron_sim/actuation/core/implicit_muscle_velocity/static.py` | src/engine/engine_derivative.c (MuJoCo 4.1.0). |
| `neuron_sim/actuation/core/transmission/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/actuation/core/transmission/static.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/assets/models/actuator/arm21.xml` | mjx/mujoco/mjx/test_data/actuator/arm21.xml (MuJoCo 4.1.0), unchanged apart from this comment. |
| `neuron_sim/assets/models/actuator/arm26.xml` | mjx/mujoco/mjx/test_data/actuator/arm26.xml (MuJoCo 4.1.0), unchanged apart from this comment. |
| `neuron_sim/assets/models/actuator/general_dyntype.xml` | mjx/mujoco/mjx/test_data/actuator/general_dyntype.xml (MuJoCo 4.1.0). |
| `neuron_sim/assets/models/arm/arm.xml` | mjx/mujoco/mjx/test_data/shadow_hand/scene_right.xml and its assets folder (MuJoCo 4.1.0). |
| `neuron_sim/assets/models/humanoid/humanoid.xml` | mjx/mujoco/mjx/test_data/humanoid/humanoid.xml (MuJoCo 4.1.0), unchanged apart from this comment. |
| `neuron_sim/assets/models/quadruped/quadruped.xml` | mjx/mujoco/mjx/test_data/barkour_v0/assets/barkour_v0_mjx.xml and the height-field image beside it (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/constraint_contact_elliptic/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/constraint_contact_frictionless/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/constraint_contact_pyramidal/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/elliptic_contact_j_rows.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/elliptic_slot_columns.py` | mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/elliptic_slot_finish/kernel.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/elliptic_slot_finish/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/elliptic_slot_row_ranges.py` | src/engine/engine_core_constraint.c, mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/elliptic_slot_rows.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/frictionless_normal_row.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/frictionless_position.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/frictionless_row_position.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/frictionless_slot_finish/kernel.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/frictionless_slot_finish/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/frictionless_slot_jac_pos.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/frictionless_slot_row.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/normal_contact_row.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/normal_row_from_slot.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/pyramid_row_pair/kernel.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/pyramid_row_pair/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/pyramid_slot_finish.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/pyramid_slot_jac.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/pyramid_slot_row_ranges.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/contact_rows/pyramid_slot_rows.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_assemble/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_equality_connect/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_equality_connect/static.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_equality_joint/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_equality_tendon/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_equality_tendon/static.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_equality_weld/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_equality_weld/static.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_friction/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_friction/static.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_limit_joint/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_limit_joint/static.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/constraint_limit_tendon/reference.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/constraint/core/jdotv.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/forces/contact_force_row_ranges.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/constraint/forces/mixed_contact_dim_force.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex/reference.py` | mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex/static.py` | mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_face_four.py` | src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_face_pair.py` | mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_penetration_features.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_sat/reference.py` | mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_sat/static.py` | mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_segment_witness.py` | src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_separated_slots.py` | mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_separated_witness.py` | src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_single_pair.py` | mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_support_pair.py` | src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_triangle_witness/kernel.py` | src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/convex_triangle_witness/reference.py` | src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/narrowphase_box_box/reference.py` | src/engine/engine_collision_box.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/narrowphase_capsule_convex/reference.py` | mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_box.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/narrowphase_convex_convex/kernel.py` | mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/narrowphase_convex_convex/reference.py` | mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/narrowphase_convex_convex/static.py` | src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/narrowphase_plane_convex/reference.py` | mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/narrowphase_plane_convex/static.py` | mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/narrowphase_sphere_convex/reference.py` | mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_box.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/separated_convex_witness_pair.py` | mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/separated_segment_witness.py` | src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/separated_support_pair.py` | src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/convex_ccd/split_incident_face.py` | mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/core/contact_assemble/reference.py` | mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/core/contact_body_wrench.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/core/contact_compact/reference.py` | mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/core/contact_force.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/core/contact_params.py` | mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/core/contact_without_force_rows.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/core/double_contact_body_wrench.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/core/fixed_slot_body_contact_force.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/core/mesh.py` | mjx/mujoco/mjx/_src/mesh.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_box_prism.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_capsule_limit.py` | src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_capsule_pair.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_capsule_prism.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_capsule_scatter/kernel.py` | src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_capsule_scatter/reference.py` | src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_convex_pair.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_mesh_pair_slots.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_mesh_prism_source.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_sphere_pair/kernel.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_sphere_pair/reference.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/hfield_tetra_pair_candidates.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/narrowphase_hfield_capsule/reference.py` | src/engine/engine_collision_nonconvex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/narrowphase_hfield_convex/kernel.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c, src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/hfield/narrowphase_hfield_convex/reference.py` | src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_convex.c, |
| `neuron_sim/contact/hfield/narrowphase_hfield_sphere/reference.py` | src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/material/contact_adhesion_body_force.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_cylinder_candidate_order.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_cylinder_contacts.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_cylinder_five_slots.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_cylinder_keep_indices.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_cylinder_kept_indices.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_cylinder_legacy_pair.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_cylinder_perturb_pose.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_cylinder_query_positions.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_cylinder_slot_write.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_ellipsoid_contacts.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_ellipsoid_frame.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_ellipsoid_pair.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/capsule_ellipsoid_shallow.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/cylinder_cap_four.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/cylinder_cylinder_contacts.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_cap_gap.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_cylinder_candidate_write.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_cylinder_cap_gap.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_cylinder_pair/kernel.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_cylinder_pair/reference.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_cylinder_slot_write.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_ellipsoid_contacts.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_ellipsoid_pair.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_pair_contact_frame.py` | src/engine/engine_util_spatial.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_pair_frame.py` | src/engine/engine_util_spatial.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_pair_witness_fields.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/ellipsoid_witness_geometry.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/legacy_capsule_cylinder_perturb_pose.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/legacy_cylinder_pair.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/legacy_cylinder_side_contacts.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/legacy_query_position.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/narrowphase_capsule_capsule/reference.py` | src/engine/engine_collision_primitive.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/narrowphase_ellipsoid_cylinder/reference.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/narrowphase_plane_capsule/reference.py` | mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/narrowphase_plane_cylinder/reference.py` | src/engine/engine_collision_primitive.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/narrowphase_plane_ellipsoid/reference.py` | mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/narrowphase_plane_sphere/reference.py` | mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/narrowphase_sdf/reference.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/narrowphase_sphere_capsule/reference.py` | mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/narrowphase_sphere_sphere/reference.py` | mjx/mujoco/mjx/_src/collision_primitive.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/native_cap_manifold.py` | src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/native_capsule_cylinder_candidates.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/native_capsule_cylinder_pair.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/native_cylinder_pair/kernel.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/native_cylinder_pair/reference.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/seven_family_dispatch.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_cylinder_contacts/reference.py` | src/engine/engine_collision_primitive.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_axis_witness/kernel.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_axis_witness/reference.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_contacts.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_epa.py` | src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_first_support.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_legacy.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_legacy_depth.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_libccd.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_native_deep.py` | src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/narrowphase/sphere_ellipsoid_shallow.py` | src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/slots/capped_contact_import/kernel.py` | mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/slots/capped_contact_import/reference.py` | mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0). |
| `neuron_sim/contact/slots/fixed_slot_force_span.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/contact/slots/sensor_contact_match/reference.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/primitives/ray_extra/reference.py` | src/engine/engine_ray.c (MuJoCo 4.1.0). |
| `neuron_sim/primitives/ray_mesh/reference.py` | mjx/mujoco/mjx/_src/ray.py (MuJoCo 4.1.0). |
| `neuron_sim/primitives/ray_prim/reference.py` | mjx/mujoco/mjx/_src/ray.py (MuJoCo 4.1.0). |
| `neuron_sim/primitives/ray_prim/static.py` | mjx/mujoco/mjx/_src/ray.py (MuJoCo 4.1.0). |
| `neuron_sim/primitives/scan.py` | mjx/mujoco/mjx/_src/scan.py (MuJoCo 4.1.0). |
| `neuron_sim/primitives/support/reference.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/primitives/vector_math/reference.py` | mjx/mujoco/mjx/_src/math.py (MuJoCo 4.1.0). |
| `neuron_sim/render/core/ray/reference.py` | mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0). |
| `neuron_sim/render/core/ray/static.py` | mjx/mujoco/mjx/_src/ray.py (MuJoCo 4.1.0). |
| `neuron_sim/render/pathtrace/pathtrace_primitive_hit/kernel.py` | mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0). |
| `neuron_sim/render/pathtrace/pathtrace_primitive_hit/reference.py` | mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0). |
| `neuron_sim/render/pathtrace/pathtrace_triangle_hit/kernel.py` | mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0). |
| `neuron_sim/render/pathtrace/pathtrace_triangle_hit/reference.py` | mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/acceleration/reference.py` | mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/body_override_com_pos/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/camlight/reference.py` | mjx/mujoco/mjx/_src/smooth.py, src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/com_pos/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/com_vel/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/crb/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/factor_m/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/factor_m/static.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/inverse/reference.py` | mjx/mujoco/mjx/_src/inverse.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/kinematics/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/passive/reference.py` | mjx/mujoco/mjx/_src/passive.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/passive_fluid/reference.py` | mjx/mujoco/mjx/_src/passive.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/passive_fluid/static.py` | mjx/mujoco/mjx/_src/passive.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/passive_gravcomp/reference.py` | mjx/mujoco/mjx/_src/passive.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/post_cacc_from_motion.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/postconstraint_adhesion.py` | src/engine/engine_core_util.c, src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/postconstraint_body_wrench.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/postconstraint_dof_acc.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/postconstraint_external_sum.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/postconstraint_force_handoff.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/rne/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/solve_m/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/solve_m/static.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/subtree_vel/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/core/velocity/reference.py` | mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/deriv.py` | mjx/mujoco/mjx/_src/derivative.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/integrate_euler/reference.py` | mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/integrate_euler/static.py` | mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/integrate_implicit/reference.py` | mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/integrate_implicit/static.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/integrate_rk4/reference.py` | mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/integrate_rk4/static.py` | mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_commit_activation.py` | src/engine/engine_forward.c, src/engine/engine_support.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_final_position/reference.py` | src/engine/engine_support.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_final_state.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_final_velocity/reference.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_finish_act.py` | src/engine/engine_forward.c, src/engine/engine_support.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_finish_state.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_increment.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_plan.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_smooth_stages.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_stage_contact_accel.py` | mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_stage_state/reference.py` | src/engine/engine_forward.c, src/engine/engine_support.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_stage_time/kernel.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_stage_time/reference.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_transient_contact_velocity.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/integrators/rk4_warmstart_commit.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/direct_site_path.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/multiwrap_path.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/pack_tendon_paths.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/pulley_path_records.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/spatial_tendon_body_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/spool_path_records/kernel.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/spool_path_records/reference.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon/static.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_bias/reference.py` | mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_chain/reference.py` | mjx/mujoco/mjx/_src/support.py, mjx/mujoco/mjx/_src/smooth.py, src/engine/engine_util_misc.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_empty_interval.py` |  |
| `neuron_sim/rigid/tendons/tendon_multi_path.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_path_batch_write.py` |  |
| `neuron_sim/rigid/tendons/tendon_path_from_pose.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_path_output.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_path_outputs.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_path_pair_write.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_path_slice/kernel.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_path_slice/reference.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_path_store.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_pulley_path.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_shifted_path.py` |  |
| `neuron_sim/rigid/tendons/tendon_shortened_path.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_single_wrap_path.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_single_wrap_records.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_site_path.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_spool/reference.py` | mjx/mujoco/mjx/_src/smooth.py, mjx/mujoco/mjx/_src/support.py, src/engine/engine_util_misc.c (MuJoCo 4.1.0). |
| `neuron_sim/rigid/tendons/tendon_wrap/reference.py` | mjx/mujoco/mjx/_src/support.py, src/engine/engine_util_misc.c (MuJoCo 4.1.0). |
| `neuron_sim/runtime/layout_constraint.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/runtime/layout_contact.py` | mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0). |
| `neuron_sim/runtime/layout_tendon_path.py` | include/mujoco/mjdata.h, src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/runtime/loader.py` | mjx/mujoco/mjx/_src/io.py (MuJoCo 4.1.0). |
| `neuron_sim/runtime/step_extension.py` | src/engine/engine_io.c, src/engine/engine_util_misc.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_geometry_unreduced.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_netforce_step.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_netforce_writeback/kernel.py` | src/engine/engine_sensor.c, mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_netforce_writeback/reference.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_flip/kernel.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_flip/reference.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_max_record.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_netforce/kernel.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_netforce/reference.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_none_refresh.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_record_slots/kernel.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_record_slots/reference.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_reduction_sources.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_sensor_sparse_force.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_unreduced_force.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/contact_unreduced_geometry.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/first_contact_wrench.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/selected_contact_force_reading.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/sensor_contact/reference.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/sensor_contact/static.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/sensor_contact_gather.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/sensor_contact_maxforce/kernel.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/sensor_contact_maxforce/reference.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/sensor_contact_mindist/kernel.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/sensor_contact_mindist/reference.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/sensor_net_from_rows.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/sensor_unreduced_rewrite.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/contact/unreduced_contact_geom.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/range_scan/kernel.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/range_scan/reference.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor/reference.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_acc_frame/reference.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_acc_mixed_writeback.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_acc_scalar/reference.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_acc_scalar/static.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_pos_frame/reference.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_pos_scalar/reference.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_touch/kernel.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_touch/reference.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_vel_frame/reference.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_vel_scalar/reference.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/sensors/core/sensor_vel_scalar/static.py` | mjx/mujoco/mjx/_src/sensor.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_accept_stop.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_advance_trial.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_apply_step.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_box_budget_exit.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_commit_row_force.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_continue.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_direction_choice.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_first_direction.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_first_search_entry.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_first_search_input/kernel.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_first_search_input/reference.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_gradient_stop.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_iteration.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_next_direction.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_next_search_input.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_restart_select.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_search_direction.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_second_row_rate.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_signed_direction.py` | src/engine/engine_solver.c. |
| `neuron_sim/solver/cg/cg_start_select.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/cg_stop_trace.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/solve_cg/kernel.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/cg/solve_cg/reference.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/core/solver_common/reference.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/core/solver_final_generalized_force.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/equality_search_delta.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/frictionloss_trial_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/limit_trial_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_bisection_candidate.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_delta_sum.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_derivative_sum/kernel.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_derivative_sum/reference.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_endpoint_commit.py` | mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_eval_mask.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_mass_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_newton_candidate/kernel.py` | mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_newton_candidate/reference.py` | mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_row_rate.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_selected_result.py` | mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/linesearch_trial_choice.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/ls_bisect_candidate.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/ls_budget_exit_index.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/ls_choose_trial.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/ls_elliptic_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/ls_equality_delta.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/ls_equality_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/ls_loss_delta.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/ls_mass_delta.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/ls_replace_endpoint.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_delta_sum.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_endpoint_choice.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_eval_mask.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_friction_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_frictionloss_delta.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_limit_delta.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_limit_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_mass_delta.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_mass_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/search_row_slope.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/solver_linesearch/kernel.py` | mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/solver_linesearch/reference.py` | mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/trial_row_residual/kernel.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/linesearch/trial_row_residual/reference.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/elliptic_linesearch_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/elliptic_trial_delta.py` | mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/equality_trial_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/ls_limit_delta.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_accepted_cone_curvature.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_accepted_friction.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_commit_point/reference.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_committed_gradient.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_cone_curvature.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_continue.py` |  |
| `neuron_sim/solver/newton/newton_eq_cone_block/kernel.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_eq_friction_block.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_equality_curvature/reference.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_equality_limit_block.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_equality_loss_block.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_friction_curvature/kernel.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_friction_curvature/reference.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_generalized_gradient.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_initial_gradient.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_limit_curvature.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_mass_base/kernel.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_mass_base/reference.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_mass_cone.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_mass_elliptic.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_pyramid_curvature.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_search_row_rate.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/newton_trial_gradient.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton/solve_newton/reference.py` | mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton_directions/newton_direction/reference.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton_directions/newton_direction_to_rows.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton_directions/newton_friction_next_direction/reference.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton_directions/newton_initial_limit_direction/kernel.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/newton_directions/newton_initial_limit_direction/reference.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/noslip/noslip_step/reference.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/body_own_acceleration.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/equality_body_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/post_body_net_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/post_cacc_motion.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/post_contact_user_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/post_tendon_path_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postacc_fixed_child.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postacc_world_seed.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_cacc_scan.py` |  |
| `neuron_sim/solver/postconstraint/postconstraint_combined_internal.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_contact_equality.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_contact_wrench/kernel.py` | mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_contact_wrench/reference.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_current_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_equality_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_ext_sum.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_fixed_child_acc.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_force_scan/kernel.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_force_scan/reference.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_velocity_term/kernel.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/postconstraint_velocity_term/reference.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `neuron_sim/solver/postconstraint/rne_postconstraint/reference.py` | src/engine/engine_core_smooth.c, mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0). |
| `neuron_sim/solver/sleep/newton_islands/reference.py` | src/engine/engine_island.c, src/engine/engine_forward.c, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `neuron_sim/types.py` | mjx/mujoco/mjx/_src/types.py (MuJoCo 4.1.0). |
| `tests/actuation/core/test_actuation.py` | mjx/mujoco/mjx/_src/forward_test.py (MuJoCo 4.1.0). |
| `tests/actuation/core/test_transmission.py` | mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0). |
| `tests/chip/sensors/test_sensor.py` | mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0). |
| `tests/constraint/contact_rows/test_constraint_contact_elliptic.py` | mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0). |
| `tests/constraint/contact_rows/test_elliptic_slot_columns.py` | mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0). |
| `tests/constraint/contact_rows/test_frictionless_fixed_slot_columns.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/constraint/contact_rows/test_frictionless_slot_jac_pos.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/constraint/contact_rows/test_frictionless_slot_row.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/constraint/contact_rows/test_jacobian_storage_equivalence.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/constraint/core/test_constraint_equality_connect.py` | mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0). |
| `tests/constraint/core/test_constraint_equality_joint.py` | mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0). |
| `tests/constraint/core/test_constraint_equality_tendon.py` | mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0). |
| `tests/constraint/core/test_constraint_equality_weld.py` | mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0). |
| `tests/constraint/core/test_constraint_limit_joint.py` | mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0). |
| `tests/constraint/core/test_newton_limit_curvature_reference.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/constraint/forces/test_mixed_contact_dim_force.py` | src/engine/engine_core_constraint.c, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/contact/convex_ccd/test_narrowphase_box_box.py` | mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0). |
| `tests/contact/convex_ccd/test_narrowphase_plane_convex.py` | mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0). |
| `tests/contact/core/test_contact_assemble.py` | mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0). |
| `tests/contact/core/test_contact_compact.py` | mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0). |
| `tests/contact/core/test_contact_params.py` | mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0). |
| `tests/contact/core/test_contact_sensor_force_witness.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/contact/core/test_mesh.py` | mjx/mujoco/mjx/_src/mesh_test.py (MuJoCo 4.1.0). |
| `tests/contact/hfield/test_hfield_capsule_entry_reference.py` | src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `tests/contact/hfield/test_hfield_capsule_limit.py` | src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `tests/contact/hfield/test_hfield_capsule_pair_slots.py` | src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `tests/contact/hfield/test_hfield_capsule_retained_origin.py` | src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `tests/contact/hfield/test_hfield_sphere_boundary_sources.py` | src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0). |
| `tests/contact/narrowphase/test_narrowphase_capsule_capsule.py` |  |
| `tests/contact/narrowphase/test_narrowphase_plane_capsule.py` | mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0). |
| `tests/contact/narrowphase/test_narrowphase_plane_ellipsoid.py` | mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0). |
| `tests/contact/narrowphase/test_narrowphase_plane_sphere.py` | mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0). |
| `tests/contact/slots/test_capped_sparse_contact_row_velocity_reference.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/contact/slots/test_mixed_prefix_contact_address.py` | src/engine/engine_core_util.c (MuJoCo 4.1.0). |
| `tests/contact/slots/test_sparse_contact_transpose.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/primitives/test_ray_mesh.py` | mjx/mujoco/mjx/_src/ray_test.py (MuJoCo 4.1.0). |
| `tests/primitives/test_ray_prim.py` | mjx/mujoco/mjx/_src/ray_test.py (MuJoCo 4.1.0). |
| `tests/primitives/test_scan.py` | mjx/mujoco/mjx/_src/scan_test.py (MuJoCo 4.1.0). |
| `tests/primitives/test_support.py` | mjx/mujoco/mjx/_src/support_test.py (MuJoCo 4.1.0). |
| `tests/primitives/test_vector_math.py` | mjx/mujoco/mjx/_src/math_test.py (MuJoCo 4.1.0). |
| `tests/render/core/test_ray.py` | mjx/mujoco/mjx/_src/ray_test.py (MuJoCo 4.1.0). |
| `tests/rigid/core/test_boxstack_internal_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/rigid/core/test_com_vel.py` | mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0). |
| `tests/rigid/core/test_inverse.py` | mjx/mujoco/mjx/_src/inverse_test.py (MuJoCo 4.1.0). |
| `tests/rigid/core/test_passive.py` | mjx/mujoco/mjx/_src/passive_test.py (MuJoCo 4.1.0). |
| `tests/rigid/core/test_passive_gravcomp.py` | mjx/mujoco/mjx/_src/passive_test.py (MuJoCo 4.1.0). |
| `tests/rigid/core/test_postconstraint_force_handoff_behaviour.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/rigid/core/test_rne_post_external_sign.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/rigid/core/test_subtree_vel.py` | mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0). |
| `tests/rigid/integrators/test_integrate_rk4.py` | mjx/mujoco/mjx/_src/forward_test.py (MuJoCo 4.1.0). |
| `tests/rigid/integrators/test_rk4_contact_activation_preflight.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `tests/rigid/integrators/test_rk4_contact_next_step_input.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `tests/rigid/integrators/test_rk4_contact_warmstart_handoff.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `tests/rigid/integrators/test_rk4_final_state_behaviour.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `tests/rigid/integrators/test_rk4_transient_contact.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `tests/rigid/integrators/test_rk4_warmstart_commit.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `tests/rigid/tendons/test_spatial_tendon_body_force_behaviour.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/rigid/tendons/test_tendon.py` | mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0). |
| `tests/rigid/tendons/test_tendon_wrap.py` | mjx/mujoco/mjx/_src/support_test.py, mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0). |
| `tests/runtime/test_connect_jdotv_endpoints.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/runtime/test_layout_contact.py` | mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0). |
| `tests/runtime/test_point_jdot_velocity_reference.py` | src/engine/engine_core_util.c (MuJoCo 4.1.0). |
| `tests/runtime/test_postconstraint_connect_weld_tree.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/runtime/test_weld_jdotv_rotation.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/scenarios/test_equality_aref_velocity_parity.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_boxstack_mindist_force.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_contact_dual_reduction.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_contact_maxforce_refresh.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_contact_nearest_readout.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_contact_sensor_max_record.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_contact_sensor_none_capped.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_contact_sensor_reversed_pair.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_contact_sensor_torque_rows.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_opposite_contact_readings.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/sensors/contact/test_sensor_contact.py` | mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0). |
| `tests/sensors/core/test_sensor_acc_frame.py` | mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0). |
| `tests/sensors/core/test_sensor_acc_scalar.py` | mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0). |
| `tests/sensors/core/test_sensor_vel_scalar.py` | mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0). |
| `tests/solver/cg/test_cg_history_direction.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/cg/test_cg_iteration.py` | src/engine/engine_solver.c, mujoco_warp/_src/solver.py. |
| `tests/solver/cg/test_cg_round_handoff_behaviour.py` | src/engine/engine_solver.c, mujoco_warp/_src/solver.py (MuJoCo 4.1.0). |
| `tests/solver/cg/test_solve_cg_cases.py` | src/engine/engine_solver.c, mujoco_warp/_src/solver.py (MuJoCo 4.1.0). |
| `tests/solver/core/test_cg_warmstart_inputs.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `tests/solver/core/test_elliptic_search_delta.py` |  |
| `tests/solver/core/test_elliptic_two_point_sparse_force.py` | src/engine/engine_core_constraint.c, src/engine/engine_core_util.c (MuJoCo 4.1.0). |
| `tests/solver/core/test_mixed_dimension_constraint_force.py` | src/engine/engine_core_constraint.c, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/core/test_newton_cost_witness.py` |  |
| `tests/solver/core/test_newton_direction_witness.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/core/test_newton_initial_choice.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `tests/solver/core/test_newton_pyramidal_curvature.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/core/test_solver_common_behaviour.py` | mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0). |
| `tests/solver/core/test_solver_final_generalized_force_behaviour.py` | src/engine/engine_solver.c, src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_budget_batch_exit.py` |  |
| `tests/solver/linesearch/test_equality_pyramid_search_cost.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_humanoid_newton_row_rate.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_linesearch_batch.py` |  |
| `tests/solver/linesearch/test_linesearch_derivative_sum_behaviour.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_linesearch_mass_cost_replay.py` | src/engine/engine_solver.c. |
| `tests/solver/linesearch/test_linesearch_mass_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_linesearch_round_budget.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_linesearch_row_rate.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_linesearch_score_sum_replay.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_linesearch_trace.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_newton_accepted_cone_curvature_reference.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_newton_accepted_improvement_stop.py` |  |
| `tests/solver/linesearch/test_newton_equality_cone_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_newton_linesearch_budget.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_newton_pyramid_mixed_derivatives.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_search_eval_mask.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_search_mass_derivatives_behaviour.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_search_mass_derivatives_behaviour_2.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_search_row_slope_behaviour.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_second_direction_mass.py` | mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/linesearch/test_solver_linesearch.py` | mjx/mujoco/mjx/_src/solver_test.py (MuJoCo 4.1.0). |
| `tests/solver/newton/test_friction_pyramid_direction.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_accepted_curvature.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_budget_stop.py` |  |
| `tests/solver/newton/test_newton_commit_point.py` |  |
| `tests/solver/newton/test_newton_committed_gradient.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_equality_pyramid_direction_reference.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_equality_pyramid_next.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_friction_cone_direction.py` | src/engine/engine_core_constraint.c, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_friction_pyramid_next.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_initial_gradient_cases.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_limit_curvature.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_limit_elliptic.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_limit_trial.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_mixed_row_state.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_pyramid_curvature.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_pyramid_curvature_behaviour.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_search_row_rate.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_selected_start_gradient.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_sparse_frictionloss_curvature_reference.py` | src/engine/engine_core_constraint.c, src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton/test_newton_stop_replay.py` |  |
| `tests/solver/newton/test_solve_newton.py` | mjx/mujoco/mjx/_src/solver_test.py (MuJoCo 4.1.0). |
| `tests/solver/newton/test_sparse_newton_equality_curvature.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton_directions/test_humanoid_first_direction.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton_directions/test_humanoid_newton_first_direction.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton_directions/test_newton_accepted_limit_direction.py` |  |
| `tests/solver/newton_directions/test_newton_cone_direction.py` |  |
| `tests/solver/newton_directions/test_newton_cone_next_direction.py` |  |
| `tests/solver/newton_directions/test_newton_direction_behaviour.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton_directions/test_newton_equality_direction.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton_directions/test_newton_initial_limit_direction_behaviour.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton_directions/test_newton_initial_limit_direction_behaviour_2.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton_directions/test_newton_initial_limit_direction_behaviour_3.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/solver/newton_directions/test_newton_initial_limit_direction_behaviour_4.py` |  |
| `tests/solver/newton_directions/test_newton_mixed_next_direction.py` |  |
| `tests/solver/postconstraint/test_leaf_tendon_user_internal.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/solver/postconstraint/test_nonleaf_postconstraint_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/solver/postconstraint/test_post_leaf_force_balance.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/solver/postconstraint/test_postconstraint_internal_tree.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/solver/postconstraint/test_postconstraint_leaf_external_force.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/solver/postconstraint/test_tendon_user_body_wrench.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/support/cases/accepted_budget_witness.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/support/cases/cg_direction_cases.py` | src/engine/engine_solver.c (MuJoCo 4.1.0). |
| `tests/support/cases/material_cone.py` | src/engine/engine_forward.c (MuJoCo 4.1.0). |
| `tests/support/cases/postconstraint_acc_cases.py` | src/engine/engine_core_smooth.c (MuJoCo 4.1.0). |
| `tests/support/cases/random_material.py` |  |
| `tests/support/contact/contact_row_id_exchange.py` | src/engine/engine_core_constraint.c (MuJoCo 4.1.0). |
| `tests/support/mujoco_reference/boundary32.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0); src/mpr.c, src/vec3.c, src/ccd/vec3.h (libccd 2.1). |
| `tests/support/mujoco_reference/gjk32.py` | src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0). |
| `tests/support/mujoco_reference/metrics.py` | src/engine/engine_solver.c, src/engine/engine_core_util.c (MuJoCo 4.1.0). |
| `tests/support/mujoco_reference/solver32.py` | src/engine/engine_solver.c, src/engine/engine_core_constraint.c, src/engine/engine_forward.c, src/engine/engine_util_solve.c (MuJoCo 4.1.0). |
| `tests/support/sensors/contact_sensor_unreduced_geometry.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |
| `tests/support/sensors/contact_unreduced_force_writeback.py` | src/engine/engine_sensor.c (MuJoCo 4.1.0). |

## MuJoCo Warp

- Source: https://github.com/google-deepmind/mujoco_warp
- Upstream licence: Apache License 2.0
- Licence text: `LICENSES/Apache-2.0.txt`
- Copyright lines kept in the adapted files:
  - Copyright 2025 The Newton Developers
- Adapted files: 0 in the package, 3 in the tests (the tests are not part of the installed package)

| File | Upstream files |
|---|---|
| `tests/solver/cg/test_cg_iteration.py` | src/engine/engine_solver.c, mujoco_warp/_src/solver.py. |
| `tests/solver/cg/test_cg_round_handoff_behaviour.py` | src/engine/engine_solver.c, mujoco_warp/_src/solver.py (MuJoCo 4.1.0). |
| `tests/solver/cg/test_solve_cg_cases.py` | src/engine/engine_solver.c, mujoco_warp/_src/solver.py (MuJoCo 4.1.0). |

## libccd

- Source: https://github.com/danfis/libccd
- Upstream licence: BSD 3-Clause License
- Licence text: `LICENSES/BSD-3-Clause-libccd.txt`
- Copyright lines kept in the adapted files:
  - Copyright (c)2010 Daniel Fiser <danfis@danfis.cz>
  - Copyright (c)2010,2011 Daniel Fiser <danfis@danfis.cz>
  - Copyright (c)2010-2013 Daniel Fiser <danfis@danfis.cz>
- Adapted files: 0 in the package, 1 in the tests (the tests are not part of the installed package)

| File | Upstream files |
|---|---|
| `tests/support/mujoco_reference/boundary32.py` | src/engine/engine_collision_convex.c (MuJoCo 4.1.0); src/mpr.c, src/vec3.c, src/ccd/vec3.h (libccd 2.1). |

## Cycles

- Source: https://projects.blender.org/blender/cycles, https://github.com/blender/cycles
- Upstream licence: Apache License 2.0
- Licence text: `LICENSES/Apache-2.0.txt`
- Copyright lines kept in the adapted files:
  - Copyright 2011-2022 Blender Foundation
- Adapted files: 12 in the package, 0 in the tests (the tests are not part of the installed package)

| File | Upstream files |
|---|---|
| `neuron_sim/render/pathtrace/pathtrace/host.py` | intern/cycles/kernel/integrator/integrator_*.h (init from camera, intersect closest, shade surface, shade background, intersect shadow), intern/cycles/kernel/integrator/shade_surface.h, intern/cycles/kernel/integrator/path_state.h, intern/cycles/kernel/film/. |
| `neuron_sim/render/pathtrace/pathtrace_bsdf/kernel.py` | intern/cycles/kernel/closure/bsdf_diffuse.h, intern/cycles/kernel/closure/bsdf_microfacet.h, intern/cycles/kernel/closure/bsdf_principled_diffuse.h, intern/cycles/kernel/closure/bsdf.h. |
| `neuron_sim/render/pathtrace/pathtrace_bsdf/reference.py` | intern/cycles/kernel/closure/bsdf_diffuse.h, intern/cycles/kernel/closure/bsdf_microfacet.h, intern/cycles/kernel/closure/bsdf_principled_diffuse.h, intern/cycles/kernel/closure/bsdf.h. |
| `neuron_sim/render/pathtrace/pathtrace_environment/host.py` | intern/cycles/scene/light.cpp (background CDF), intern/cycles/kernel/light/background.h. |
| `neuron_sim/render/pathtrace/pathtrace_environment/kernel.py` | intern/cycles/kernel/light/background.h, intern/cycles/scene/light.cpp (background CDF). |
| `neuron_sim/render/pathtrace/pathtrace_environment/reference.py` | intern/cycles/kernel/light/background.h, intern/cycles/scene/light.cpp (background CDF). |
| `neuron_sim/render/pathtrace/pathtrace_integrate/kernel.py` | intern/cycles/kernel/integrator/shade_surface.h, intern/cycles/kernel/integrator/shade_background.h, intern/cycles/kernel/integrator/path_state.h, intern/cycles/kernel/light/common.h (power heuristic). |
| `neuron_sim/render/pathtrace/pathtrace_integrate/reference.py` | intern/cycles/kernel/integrator/shade_surface.h, intern/cycles/kernel/integrator/shade_background.h, intern/cycles/kernel/integrator/path_state.h, intern/cycles/kernel/light/common.h (power heuristic). |
| `neuron_sim/render/pathtrace/pathtrace_light_sample/kernel.py` | intern/cycles/kernel/light/sample.h, intern/cycles/kernel/light/point.h, intern/cycles/kernel/light/spot.h, intern/cycles/kernel/light/area.h, intern/cycles/kernel/light/distant.h. |
| `neuron_sim/render/pathtrace/pathtrace_light_sample/reference.py` | intern/cycles/kernel/light/sample.h, intern/cycles/kernel/light/point.h, intern/cycles/kernel/light/spot.h, intern/cycles/kernel/light/area.h, intern/cycles/kernel/light/distant.h. |
| `neuron_sim/render/pathtrace/pathtrace_math/kernel.py` | intern/cycles/kernel/closure/bsdf_microfacet.h, intern/cycles/kernel/closure/bsdf_util.h, intern/cycles/kernel/sample/mapping.h, intern/cycles/kernel/sample/mis.h, intern/cycles/util/math_float3.h, intern/cycles/kernel/geom/geom.h (ray offset). |
| `neuron_sim/render/pathtrace/pathtrace_math/reference.py` | intern/cycles/kernel/closure/bsdf_microfacet.h, intern/cycles/kernel/closure/bsdf_util.h, intern/cycles/kernel/sample/mapping.h, intern/cycles/kernel/sample/mis.h, intern/cycles/util/math_float3.h, intern/cycles/kernel/geom/geom.h (ray offset). |

## Model files

The model files under `neuron_sim/assets/models/` that were copied from MuJoCo without a header of their own are
listed, with their upstream paths, in `neuron_sim/assets/README.md`.
