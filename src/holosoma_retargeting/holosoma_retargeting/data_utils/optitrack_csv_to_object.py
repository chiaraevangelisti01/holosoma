"""Convert an OptiTrack (Motive) CSV export into an object-pose .npy for object_interaction.

The dice in the capture is tracked as several rigid bodies, e.g. Dice corner 1/2/3.
This script:

  1. Reads the position of every matching rigid body each frame.
  2. Uses Kabsch alignment of those points to recover a clean 6-DoF pose.
  3. Optionally reads a calibration JSON containing true_center_ref.
  4. Computes the body-frame offset inside this script:
         offset_ref = true_center_ref - tracked_centroid_ref
  5. Applies:
         corrected_center_t = centroid_t + R_t @ offset_ref
  6. Downsamples and writes (T, 7) = [qw, qx, qy, qz, x, y, z].

Example:
    python data_utils/optitrack_csv_to_object.py \
        --csv /path/to/Traj1.csv \
        --output demo_data/dice/my_dice_seq_object.npy \
        --rigid-body-prefix "Dice corner" \
        --center-calib-json Traj1_center_offset.json \
        --downsample 2
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass

import numpy as np
import tyro
from scipy.spatial.transform import Rotation as R


@dataclass
class Config:
    csv: str
    """Path to the OptiTrack/Motive CSV export."""

    output: str
    """Output .npy path, shape (T, 7) = [qw, qx, qy, qz, x, y, z]."""

    rigid_body_prefix: str = "Dice corner"
    """Name prefix selecting the rigid bodies rigidly attached to the dice."""

    downsample: int = 2
    """Keep every Nth frame. MUST match the downsample used for the human data."""

    yup_to_zup: bool = False
    """Set True only if the CSV is Y-up. Your current Motive export seems already Z-up."""

    center_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Manual fallback offset in dice/reference body frame.

    Used only if center_calib_json is not provided.
    """

    center_calib_json: str | None = None
    """Optional calibration JSON containing true_center_ref.

    If provided, the script ignores center_offset and computes:

        offset_ref = true_center_ref - tracked_centroid_ref

    inside this script.
    """

    initial_center_frames: int = 60
    """Number of initial static frames used to compute the reference support geometry.

    Should match the calibration script.
    """

    header_rows: int = 7
    """Number of header lines before the first data row in the Motive export."""


def _find_rigid_body_position_columns(
    csv_path: str,
    prefix: str,
) -> dict[str, tuple[int, int, int]]:
    """Return {rigid_body_name: (col_x, col_y, col_z)} for matching rigid bodies."""

    rows = []
    with open(csv_path, newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            rows.append(row)
            if i >= 6:
                break

    type_row = rows[2]
    name_row = rows[3]
    chan_row = rows[5]
    axis_row = rows[6]

    out: dict[str, tuple[int, int, int]] = {}

    n = len(name_row)
    j = 0

    while j < n:
        name = name_row[j].strip()

        if not name:
            j += 1
            continue

        k = j
        while k < n and name_row[k] == name_row[j]:
            k += 1

        if type_row[j].strip() == "Rigid Body" and name.startswith(prefix):
            pos = {}

            for c in range(j, k):
                if chan_row[c].strip() == "Position":
                    axis = axis_row[c].strip()
                    if axis in {"X", "Y", "Z"}:
                        pos[axis] = c

            if {"X", "Y", "Z"}.issubset(pos):
                out[name] = (pos["X"], pos["Y"], pos["Z"])

        j = k

    if not out:
        raise ValueError(
            f"No rigid bodies with prefix {prefix!r} found in {csv_path}"
        )

    return out


def _load_data(csv_path: str, header_rows: int) -> np.ndarray:
    data = []

    with open(csv_path, newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if i < header_rows:
                continue

            if not row:
                continue

            values = []
            for x in row:
                x = x.strip()
                if x == "" or x.lower() == "nan":
                    values.append(np.nan)
                else:
                    values.append(float(x))

            data.append(values)

    return np.asarray(data, dtype=float)


def _forward_fill(a: np.ndarray) -> np.ndarray:
    """Fill NaNs forward, then backward, along time for a (T, ...) array."""

    out = a.copy()

    for t in range(1, out.shape[0]):
        m = np.isnan(out[t])
        out[t][m] = out[t - 1][m]

    for t in range(out.shape[0] - 2, -1, -1):
        m = np.isnan(out[t])
        out[t][m] = out[t + 1][m]

    return out


def _kabsch(ref_c: np.ndarray, cur_c: np.ndarray) -> np.ndarray:
    """Rotation R such that cur_c ~= (R @ ref_c.T).T."""

    h = ref_c.T @ cur_c
    u, _, vt = np.linalg.svd(h)

    d = np.sign(np.linalg.det(vt.T @ u.T))

    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def _load_true_center_ref_from_json(path: str) -> tuple[np.ndarray, dict]:
    """Load true_center_ref from calibration JSON."""

    with open(path, "r") as f:
        calib = json.load(f)

    if calib.get("status") != "ok":
        raise RuntimeError(
            f"Calibration JSON status is not ok: {calib.get('status')}"
        )

    if "true_center_ref" not in calib:
        raise RuntimeError(
            f"Calibration JSON does not contain 'true_center_ref': {path}"
        )

    true_center_ref = np.asarray(calib["true_center_ref"], dtype=float)

    if true_center_ref.shape != (3,):
        raise RuntimeError(
            f"true_center_ref must have shape (3,), got {true_center_ref.shape}"
        )

    return true_center_ref, calib


def _yup_to_zup_points(pts: np.ndarray) -> np.ndarray:
    """Convert points from Y-up to Z-up.

    (x, y, z)_zup = (x, z, -y)
    """

    return np.stack(
        [
            pts[..., 0],
            pts[..., 2],
            -pts[..., 1],
        ],
        axis=-1,
    )


def main(cfg: Config) -> None:
    cols = _find_rigid_body_position_columns(cfg.csv, cfg.rigid_body_prefix)

    # Default name order.
    names = sorted(cols)

    # If calibration JSON has dice_names, prefer that exact subset/order.
    calib = None
    true_center_ref = None

    if cfg.center_calib_json is not None:
        true_center_ref, calib = _load_true_center_ref_from_json(cfg.center_calib_json)

        if "dice_names" in calib:
            json_names = list(calib["dice_names"])

            missing = [nm for nm in json_names if nm not in cols]
            if missing:
                raise RuntimeError(
                    f"Calibration JSON refers to rigid bodies missing in this CSV: {missing}"
                )

            names = json_names

    print(f"Found {len(names)} rigid bodies used for object pose: {names}")

    arr = _load_data(cfg.csv, cfg.header_rows)

    # Shape: (T, N, 3)
    pts = np.stack([arr[:, list(cols[nm])] for nm in names], axis=1)
    pts = _forward_fill(pts)

    if np.isnan(pts).any():
        bad = np.argwhere(np.isnan(pts))
        raise RuntimeError(
            f"Rigid-body positions still contain NaNs after fill. "
            f"First bad index: {bad[0].tolist()}"
        )

    n_frames = pts.shape[0]

    if cfg.yup_to_zup:
        pts = _yup_to_zup_points(pts)

        if true_center_ref is not None:
            true_center_ref = _yup_to_zup_points(true_center_ref)

    # ------------------------------------------------------------------
    # Reference geometry
    # ------------------------------------------------------------------
    n0 = min(cfg.initial_center_frames, n_frames)

    # Use median initial pose, not only frame 0.
    # This should match your calibration script.
    ref = np.nanmedian(pts[:n0], axis=0)

    ref_centroid = ref.mean(axis=0)
    ref_c = ref - ref_centroid

    # ------------------------------------------------------------------
    # Center correction
    # ------------------------------------------------------------------
    if true_center_ref is not None:
        # This is the key correction:
        # JSON gives the true object center in the reference/world frame.
        # This script recomputes the tracked centroid from its own reference points.
        offset = true_center_ref - ref_centroid

        print("\nLoaded center calibration")
        print("-------------------------")
        print(f"center_calib_json: {cfg.center_calib_json}")
        print(f"initial_center_frames used: {n0}")
        print(f"ref_centroid:     {np.round(ref_centroid, 6)}")
        print(f"true_center_ref:  {np.round(true_center_ref, 6)}")
        print(f"offset_ref:       {np.round(offset, 6)}")
    else:
        offset = np.asarray(cfg.center_offset, dtype=float)

        print("\nNo center calibration JSON provided.")
        print("Using manual center_offset.")
        print(f"center_offset: {np.round(offset, 6)}")

    # ------------------------------------------------------------------
    # Build poses
    # ------------------------------------------------------------------
    poses = np.zeros((n_frames, 7), dtype=float)

    for t in range(n_frames):
        cur = pts[t]

        centroid = cur.mean(axis=0)
        cur_c = cur - centroid

        rot = _kabsch(ref_c, cur_c)

        quat_xyzw = R.from_matrix(rot).as_quat()  # [qx, qy, qz, qw]

        poses[t, :4] = quat_xyzw[[3, 0, 1, 2]]  # -> [qw, qx, qy, qz]

        # Important:
        # offset is in the reference/body frame, so rotate it every frame.
        poses[t, 4:7] = centroid + rot @ offset

    poses = poses[:: cfg.downsample]

    np.save(cfg.output, poses)

    print(
        f"\nSaved {poses.shape[0]} frames -> {cfg.output}\n"
        f"  pos[0]={np.round(poses[0, 4:7], 3)}  "
        f"quat[0]={np.round(poses[0, :4], 3)}\n"
        f"  pos range min={np.round(poses[:, 4:7].min(0), 3)} "
        f"max={np.round(poses[:, 4:7].max(0), 3)}"
    )


if __name__ == "__main__":
    main(tyro.cli(Config))