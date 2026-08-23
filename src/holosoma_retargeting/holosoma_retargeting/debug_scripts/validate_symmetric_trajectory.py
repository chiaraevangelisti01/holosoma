"""
Validate an original H1 trajectory against its symmetric counterpart.

The script automatically looks for:

    NAME.npz
    NAME_symmetric.npz

unless --symmetric is provided explicitly.

It supports:

1. Retargeter output:
       qpos
       fps

2. Converted output:
       joint_pos
       joint_vel
       body_pos_w
       body_quat_w
       body_names
       object_pos_w
       object_quat_w
       ...

For converted data it additionally verifies Cartesian left/right body
positions after MuJoCo FK.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


H1_DOF = 19

REFLECTION = np.diag([1.0, -1.0, 1.0])


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)

    q_xyzw = np.concatenate(
        [q[..., 1:4], q[..., 0:1]],
        axis=-1,
    )

    return Rotation.from_quat(q_xyzw).as_matrix()


def rotation_error_deg(
    R_expected: np.ndarray,
    R_actual: np.ndarray,
) -> np.ndarray:
    """Geodesic orientation error in degrees."""

    R_err = (
        np.swapaxes(R_expected, -1, -2)
        @ R_actual
    )

    trace = np.trace(
        R_err,
        axis1=-2,
        axis2=-1,
    )

    cos_angle = np.clip(
        (trace - 1.0) / 2.0,
        -1.0,
        1.0,
    )

    return np.degrees(np.arccos(cos_angle))


def mirror_points_about_root(
    points_w: np.ndarray,
    root_pos_w: np.ndarray,
    root_rot_w: np.ndarray,
) -> np.ndarray:
    """
    Reflect points through the root x-z plane.

    Supports:
        points_w: (T, 3)
    """

    delta_w = points_w - root_pos_w

    delta_root = np.einsum(
        "tji,tj->ti",
        root_rot_w,
        delta_w,
    )

    delta_root[:, 1] *= -1.0

    delta_world = np.einsum(
        "tij,tj->ti",
        root_rot_w,
        delta_root,
    )

    return root_pos_w + delta_world


def mirror_object_rotations(
    object_rot_w: np.ndarray,
    root_rot_w: np.ndarray,
) -> np.ndarray:

    root_rot_T = np.swapaxes(
        root_rot_w,
        -1,
        -2,
    )

    relative = root_rot_T @ object_rot_w

    relative_m = (
        REFLECTION
        @ relative
        @ REFLECTION
    )

    return root_rot_w @ relative_m


def mirror_h1_joints(q: np.ndarray) -> np.ndarray:

    qm = np.empty_like(q)

    qm[:, 0] = -q[:, 5]
    qm[:, 1] = -q[:, 6]
    qm[:, 2] = +q[:, 7]
    qm[:, 3] = +q[:, 8]
    qm[:, 4] = +q[:, 9]

    qm[:, 5] = -q[:, 0]
    qm[:, 6] = -q[:, 1]
    qm[:, 7] = +q[:, 2]
    qm[:, 8] = +q[:, 3]
    qm[:, 9] = +q[:, 4]

    qm[:, 10] = -q[:, 10]

    qm[:, 11] = +q[:, 15]
    qm[:, 12] = -q[:, 16]
    qm[:, 13] = -q[:, 17]
    qm[:, 14] = +q[:, 18]

    qm[:, 15] = +q[:, 11]
    qm[:, 16] = -q[:, 12]
    qm[:, 17] = -q[:, 13]
    qm[:, 18] = +q[:, 14]

    return qm


def find_symmetric_file(original: Path) -> Path:
    return original.with_name(
        original.stem + "_symmetric" + original.suffix
    )


def print_metric(
    name: str,
    values: np.ndarray,
    unit: str,
) -> float:

    values = np.asarray(values)

    mean = float(np.mean(values))
    maximum = float(np.max(values))

    print(
        f"{name:<42} "
        f"mean={mean:.8g} {unit:<4} "
        f"max={maximum:.8g} {unit}"
    )

    return maximum


def validate_retargeted(
    original: np.lib.npyio.NpzFile,
    symmetric: np.lib.npyio.NpzFile,
    pos_tol: float,
    joint_tol: float,
    rot_tol_deg: float,
) -> bool:

    print("\n=== RETARGETED QPOS VALIDATION ===\n")

    q = np.asarray(
        original["qpos"],
        dtype=np.float64,
    )

    qm = np.asarray(
        symmetric["qpos"],
        dtype=np.float64,
    )

    if q.shape != qm.shape:
        raise ValueError(
            f"Shape mismatch: {q.shape} vs {qm.shape}"
        )

    if q.shape[1] != 33:
        raise ValueError(
            f"Expected 33 qpos columns, got {q.shape[1]}"
        )

    root_pos = q[:, 0:3]
    root_quat = q[:, 3:7]
    joints = q[:, 7:26]
    object_pos = q[:, 26:29]
    object_quat = q[:, 29:33]

    root_pos_m = qm[:, 0:3]
    root_quat_m = qm[:, 3:7]
    joints_m = qm[:, 7:26]
    object_pos_m = qm[:, 26:29]
    object_quat_m = qm[:, 29:33]

    root_rot = quat_wxyz_to_matrix(root_quat)
    root_rot_m = quat_wxyz_to_matrix(root_quat_m)

    # ----------------------------------------------------------
    # Root should be exactly unchanged
    # ----------------------------------------------------------

    root_pos_err = np.linalg.norm(
        root_pos_m - root_pos,
        axis=1,
    )

    root_rot_err = rotation_error_deg(
        root_rot,
        root_rot_m,
    )

    max_root_pos = print_metric(
        "Root position error",
        root_pos_err,
        "m",
    )

    max_root_rot = print_metric(
        "Root orientation error",
        root_rot_err,
        "deg",
    )

    # ----------------------------------------------------------
    # Joint symmetry
    # ----------------------------------------------------------

    joints_expected = mirror_h1_joints(joints)

    joint_error = np.abs(
        joints_m - joints_expected
    )

    max_joint = print_metric(
        "Joint symmetry error",
        joint_error,
        "rad",
    )

    # ----------------------------------------------------------
    # Object position
    # ----------------------------------------------------------

    object_pos_expected = mirror_points_about_root(
        object_pos,
        root_pos,
        root_rot,
    )

    object_pos_err = np.linalg.norm(
        object_pos_m - object_pos_expected,
        axis=1,
    )

    max_obj_pos = print_metric(
        "Object position symmetry error",
        object_pos_err,
        "m",
    )

    # ----------------------------------------------------------
    # Object orientation
    # ----------------------------------------------------------

    object_rot = quat_wxyz_to_matrix(
        object_quat
    )

    object_rot_m = quat_wxyz_to_matrix(
        object_quat_m
    )

    object_rot_expected = mirror_object_rotations(
        object_rot,
        root_rot,
    )

    object_rot_err = rotation_error_deg(
        object_rot_expected,
        object_rot_m,
    )

    max_obj_rot = print_metric(
        "Object orientation symmetry error",
        object_rot_err,
        "deg",
    )

    passed = (
        max_root_pos <= pos_tol
        and max_root_rot <= rot_tol_deg
        and max_joint <= joint_tol
        and max_obj_pos <= pos_tol
        and max_obj_rot <= rot_tol_deg
    )

    return passed


def get_body_names(data: np.lib.npyio.NpzFile) -> list[str]:
    return [
        str(name)
        for name in data["body_names"].tolist()
    ]


def validate_converted(
    original: np.lib.npyio.NpzFile,
    symmetric: np.lib.npyio.NpzFile,
    pos_tol: float,
    joint_tol: float,
    rot_tol_deg: float,
    body_tol: float,
) -> bool:

    print("\n=== CONVERTED TRAJECTORY VALIDATION ===\n")

    joint_pos = np.asarray(
        original["joint_pos"],
        dtype=np.float64,
    )

    joint_pos_m = np.asarray(
        symmetric["joint_pos"],
        dtype=np.float64,
    )

    if joint_pos.shape != joint_pos_m.shape:
        raise ValueError(
            "joint_pos shapes differ: "
            f"{joint_pos.shape} vs {joint_pos_m.shape}"
        )

    # Converter saves:
    #
    # joint_pos =
    #   [root xyz, root quat wxyz, 19 joints]
    #
    root_pos = joint_pos[:, 0:3]
    root_quat = joint_pos[:, 3:7]
    joints = joint_pos[:, 7:26]

    root_pos_m = joint_pos_m[:, 0:3]
    root_quat_m = joint_pos_m[:, 3:7]
    joints_m = joint_pos_m[:, 7:26]

    root_rot = quat_wxyz_to_matrix(
        root_quat
    )

    root_rot_m = quat_wxyz_to_matrix(
        root_quat_m
    )

    # ----------------------------------------------------------
    # Root
    # ----------------------------------------------------------

    root_pos_err = np.linalg.norm(
        root_pos_m - root_pos,
        axis=1,
    )

    root_rot_err = rotation_error_deg(
        root_rot,
        root_rot_m,
    )

    max_root_pos = print_metric(
        "Root position error",
        root_pos_err,
        "m",
    )

    max_root_rot = print_metric(
        "Root orientation error",
        root_rot_err,
        "deg",
    )

    # ----------------------------------------------------------
    # Joints
    # ----------------------------------------------------------

    expected_joints = mirror_h1_joints(
        joints
    )

    joint_err = np.abs(
        joints_m - expected_joints
    )

    max_joint = print_metric(
        "Joint symmetry error",
        joint_err,
        "rad",
    )

    # ----------------------------------------------------------
    # Object position/orientation
    # ----------------------------------------------------------

    object_pos = np.asarray(
        original["object_pos_w"],
        dtype=np.float64,
    )

    object_pos_m = np.asarray(
        symmetric["object_pos_w"],
        dtype=np.float64,
    )

    expected_object_pos = mirror_points_about_root(
        object_pos,
        root_pos,
        root_rot,
    )

    object_pos_err = np.linalg.norm(
        object_pos_m - expected_object_pos,
        axis=1,
    )

    max_obj_pos = print_metric(
        "Object Cartesian position error",
        object_pos_err,
        "m",
    )

    object_quat = np.asarray(
        original["object_quat_w"],
        dtype=np.float64,
    )

    object_quat_m = np.asarray(
        symmetric["object_quat_w"],
        dtype=np.float64,
    )

    object_rot = quat_wxyz_to_matrix(
        object_quat
    )

    object_rot_m = quat_wxyz_to_matrix(
        object_quat_m
    )

    expected_object_rot = mirror_object_rotations(
        object_rot,
        root_rot,
    )

    object_rot_err = rotation_error_deg(
        expected_object_rot,
        object_rot_m,
    )

    max_obj_rot = print_metric(
        "Object Cartesian orientation error",
        object_rot_err,
        "deg",
    )

    # ----------------------------------------------------------
    # Cartesian body-position symmetry after FK
    # ----------------------------------------------------------

    body_pos = np.asarray(
        original["body_pos_w"],
        dtype=np.float64,
    )

    body_pos_m = np.asarray(
        symmetric["body_pos_w"],
        dtype=np.float64,
    )

    names = get_body_names(original)
    names_m = get_body_names(symmetric)

    if names != names_m:
        raise ValueError(
            "body_names differ between files."
        )

    name_to_idx = {
        name: i
        for i, name in enumerate(names)
    }

    pair_errors = []

    print("\nCartesian left/right body pairs:\n")

    for left_name in names:
        if not left_name.startswith("left_"):
            continue

        right_name = (
            "right_" + left_name[len("left_") :]
        )

        if right_name not in name_to_idx:
            continue

        li = name_to_idx[left_name]
        ri = name_to_idx[right_name]

        # symmetric LEFT should equal reflected original RIGHT
        expected_left = mirror_points_about_root(
            body_pos[:, ri, :],
            root_pos,
            root_rot,
        )

        err_left = np.linalg.norm(
            body_pos_m[:, li, :] - expected_left,
            axis=1,
        )

        # symmetric RIGHT should equal reflected original LEFT
        expected_right = mirror_points_about_root(
            body_pos[:, li, :],
            root_pos,
            root_rot,
        )

        err_right = np.linalg.norm(
            body_pos_m[:, ri, :] - expected_right,
            axis=1,
        )

        pair_error = np.concatenate(
            [err_left, err_right]
        )

        pair_errors.append(pair_error)

        print(
            f"{left_name:<35} <-> {right_name:<35} "
            f"max={pair_error.max():.8g} m"
        )

    if pair_errors:
        pair_errors = np.concatenate(pair_errors)

        max_body = print_metric(
            "\nOverall paired-body FK error",
            pair_errors,
            "m",
        )
    else:
        print(
            "[WARNING] No left_/right_ body pairs found."
        )
        max_body = np.inf

    passed = (
        max_root_pos <= pos_tol
        and max_root_rot <= rot_tol_deg
        and max_joint <= joint_tol
        and max_obj_pos <= pos_tol
        and max_obj_rot <= rot_tol_deg
        and max_body <= body_tol
    )

    return passed


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--original",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--symmetric",
        type=Path,
        default=None,
        help=(
            "Symmetric trajectory. If omitted, looks for "
            "ORIGINAL_STEM_symmetric.npz."
        ),
    )

    parser.add_argument(
        "--position-tolerance",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--joint-tolerance",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--rotation-tolerance-deg",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--body-position-tolerance",
        type=float,
        default=1e-4,
    )

    args = parser.parse_args()

    symmetric_path = (
        args.symmetric
        if args.symmetric is not None
        else find_symmetric_file(args.original)
    )

    if not args.original.exists():
        raise FileNotFoundError(args.original)

    if not symmetric_path.exists():
        raise FileNotFoundError(
            f"Could not find symmetric trajectory:\n"
            f"  {symmetric_path}"
        )

    print(f"Original:  {args.original}")
    print(f"Symmetric: {symmetric_path}")

    original = np.load(
        args.original,
        allow_pickle=True,
    )

    symmetric = np.load(
        symmetric_path,
        allow_pickle=True,
    )

    if "qpos" in original and "qpos" in symmetric:

        passed = validate_retargeted(
            original,
            symmetric,
            args.position_tolerance,
            args.joint_tolerance,
            args.rotation_tolerance_deg,
        )

    elif (
        "joint_pos" in original
        and "joint_pos" in symmetric
        and "body_pos_w" in original
        and "body_pos_w" in symmetric
    ):

        passed = validate_converted(
            original,
            symmetric,
            args.position_tolerance,
            args.joint_tolerance,
            args.rotation_tolerance_deg,
            args.body_position_tolerance,
        )

    else:
        raise ValueError(
            "Unsupported trajectory format.\n"
            f"Original keys: {list(original.keys())}"
        )

    print()

    if passed:
        print("H1 SYMMETRY VALIDATION PASSED")
    else:
        print("H1 SYMMETRY VALIDATION FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()