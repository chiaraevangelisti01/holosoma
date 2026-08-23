"""
Mirror an H1 + dynamic-object retargeted trajectory about the robot root
sagittal plane.

Expected input qpos layout:
    [0:3]   root position          xyz
    [3:7]   root quaternion        wxyz
    [7:26]  H1 19 joint positions
    [26:29] object position        xyz
    [29:33] object quaternion      wxyz

The root pose is NOT changed.

The object is mirrored relative to the root frame:
    root-frame (x, y, z) -> (x, -y, z)

Robot joints are mirrored using H1 left/right symmetry.

Only qpos and fps are saved, since these are the fields required by
convert_data_format_mj.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


H1_DOF = 19

# Joint order used by the current H1 trajectory format.
H1_JOINT_NAMES = [
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_joint",
    "torso_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

# Reflection across the root x-z plane:
#
#     (x, y, z) -> (x, -y, z)
#
REFLECTION = np.diag([1.0, -1.0, 1.0])


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) from wxyz to rotation matrix."""
    q = np.asarray(q, dtype=np.float64)

    # scipy expects xyzw
    q_xyzw = np.concatenate(
        [q[..., 1:4], q[..., 0:1]],
        axis=-1,
    )

    return Rotation.from_quat(q_xyzw).as_matrix()


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix/matrices to quaternion(s) in wxyz order."""
    q_xyzw = Rotation.from_matrix(R).as_quat()

    return np.concatenate(
        [q_xyzw[..., 3:4], q_xyzw[..., 0:3]],
        axis=-1,
    )


def make_quaternions_continuous(q: np.ndarray) -> np.ndarray:
    """
    Remove arbitrary q / -q sign flips between consecutive frames.

    Both quaternions represent the same orientation, but continuity is useful
    for interpolation and debugging.
    """
    q = q.copy()

    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0.0:
            q[i] *= -1.0

    return q


def mirror_points_about_root(
    points_w: np.ndarray,
    root_pos_w: np.ndarray,
    root_rot_w: np.ndarray,
) -> np.ndarray:
    """
    Reflect world-frame points through the root sagittal plane.

    Steps:
        world -> root frame
        y -> -y
        root -> world
    """

    delta_w = points_w - root_pos_w

    # world -> root
    delta_root = np.einsum(
        "tji,tj->ti",
        root_rot_w,
        delta_w,
    )

    # sagittal reflection in root coordinates
    delta_root_mirrored = delta_root @ REFLECTION.T

    # root -> world
    delta_world_mirrored = np.einsum(
        "tij,tj->ti",
        root_rot_w,
        delta_root_mirrored,
    )

    return root_pos_w + delta_world_mirrored


def mirror_orientations_about_root(
    object_rot_w: np.ndarray,
    root_rot_w: np.ndarray,
) -> np.ndarray:
    """
    Mirror object orientations with respect to the root sagittal plane.

    First express object orientation relative to the root:

        R_ro = R_wr^T R_wo

    Then mirror that relative orientation:

        R_ro_m = M R_ro M

    Finally return to world coordinates:

        R_wo_m = R_wr R_ro_m
    """

    root_rot_T = np.swapaxes(root_rot_w, -1, -2)

    object_rot_root = root_rot_T @ object_rot_w

    object_rot_root_mirrored = (
        REFLECTION
        @ object_rot_root
        @ REFLECTION
    )

    return root_rot_w @ object_rot_root_mirrored


def mirror_h1_joints(q: np.ndarray) -> np.ndarray:
    """
    Mirror the H1 19-DOF configuration.

    Reflection is about the sagittal plane.

    Under this reflection:
        rotations around x -> sign inversion
        rotations around y -> same sign
        rotations around z -> sign inversion

    while corresponding left/right joints are exchanged.
    """

    if q.shape[-1] != H1_DOF:
        raise ValueError(
            f"Expected {H1_DOF} H1 joints, got {q.shape[-1]}"
        )

    qm = np.empty_like(q)

    # ----------------------------------------------------------
    # Legs
    # ----------------------------------------------------------

    # left <- right
    qm[:, 0] = -q[:, 5]   # hip yaw
    qm[:, 1] = -q[:, 6]   # hip roll
    qm[:, 2] = +q[:, 7]   # hip pitch
    qm[:, 3] = +q[:, 8]   # knee
    qm[:, 4] = +q[:, 9]   # ankle

    # right <- left
    qm[:, 5] = -q[:, 0]
    qm[:, 6] = -q[:, 1]
    qm[:, 7] = +q[:, 2]
    qm[:, 8] = +q[:, 3]
    qm[:, 9] = +q[:, 4]

    # ----------------------------------------------------------
    # Torso
    # ----------------------------------------------------------

    qm[:, 10] = -q[:, 10]

    # ----------------------------------------------------------
    # Arms
    # ----------------------------------------------------------

    # left <- right
    qm[:, 11] = +q[:, 15]  # shoulder pitch
    qm[:, 12] = -q[:, 16]  # shoulder roll
    qm[:, 13] = -q[:, 17]  # shoulder yaw
    qm[:, 14] = +q[:, 18]  # elbow

    # right <- left
    qm[:, 15] = +q[:, 11]
    qm[:, 16] = -q[:, 12]
    qm[:, 17] = -q[:, 13]
    qm[:, 18] = +q[:, 14]

    return qm


def root_motion_statistics(
    root_pos: np.ndarray,
    root_quat: np.ndarray,
) -> None:
    """Print how fixed the root actually is."""

    position_motion = np.linalg.norm(
        root_pos - root_pos[0],
        axis=1,
    )

    R = quat_wxyz_to_matrix(root_quat)
    R0 = R[0]

    relative = np.swapaxes(R0[None, ...], -1, -2) @ R

    traces = np.trace(relative, axis1=-2, axis2=-1)
    cos_angle = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
    angles = np.arccos(cos_angle)

    print(
        f"Maximum root translation from frame 0: "
        f"{position_motion.max():.8f} m"
    )
    print(
        f"Maximum root orientation change from frame 0: "
        f"{np.degrees(angles).max():.8f} deg"
    )


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(
        input_path.stem + "_symmetric" + input_path.suffix
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Retargeted H1 .npz file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path. Default: input filename with "
            "'_symmetric' appended."
        ),
    )

    args = parser.parse_args()

    input_path = args.input
    output_path = (
        args.output
        if args.output is not None
        else default_output_path(input_path)
    )

    data = np.load(input_path)

    if "qpos" not in data:
        raise KeyError(
            f"{input_path} does not contain a 'qpos' field."
        )

    qpos = np.asarray(data["qpos"], dtype=np.float64)

    expected_size = 7 + H1_DOF + 7

    if qpos.ndim != 2 or qpos.shape[1] != expected_size:
        raise ValueError(
            f"Expected qpos shape (T, {expected_size}), "
            f"got {qpos.shape}"
        )

    # ----------------------------------------------------------
    # Split trajectory
    # ----------------------------------------------------------

    root_pos = qpos[:, 0:3]
    root_quat = qpos[:, 3:7]

    joint_pos = qpos[:, 7:26]

    object_pos = qpos[:, 26:29]
    object_quat = qpos[:, 29:33]

    root_motion_statistics(root_pos, root_quat)

    # ----------------------------------------------------------
    # Root remains exactly unchanged
    # ----------------------------------------------------------

    root_pos_m = root_pos.copy()
    root_quat_m = root_quat.copy()

    root_rot = quat_wxyz_to_matrix(root_quat)

    # ----------------------------------------------------------
    # Mirror robot joints
    # ----------------------------------------------------------

    joint_pos_m = mirror_h1_joints(joint_pos)

    # ----------------------------------------------------------
    # Mirror object position around root sagittal plane
    # ----------------------------------------------------------

    object_pos_m = mirror_points_about_root(
        object_pos,
        root_pos,
        root_rot,
    )

    # ----------------------------------------------------------
    # Mirror object orientation around root sagittal plane
    # ----------------------------------------------------------

    object_rot = quat_wxyz_to_matrix(object_quat)

    object_rot_m = mirror_orientations_about_root(
        object_rot,
        root_rot,
    )

    object_quat_m = matrix_to_quat_wxyz(object_rot_m)
    object_quat_m = make_quaternions_continuous(object_quat_m)

    # ----------------------------------------------------------
    # Rebuild qpos
    # ----------------------------------------------------------

    qpos_m = np.concatenate(
        [
            root_pos_m,
            root_quat_m,
            joint_pos_m,
            object_pos_m,
            object_quat_m,
        ],
        axis=1,
    )

    # Converter only needs qpos and fps.
    if "fps" in data:
        fps = data["fps"]
    else:
        print(
            "[WARNING] Input has no 'fps' field. "
            "Using 30 FPS."
        )
        fps = 30

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez(
        output_path,
        qpos=qpos_m,
        fps=fps,
    )

    print()
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print(f"Frames: {qpos.shape[0]}")
    print("Symmetric trajectory written successfully.")


if __name__ == "__main__":
    main()