#!/usr/bin/env python3
"""Convert a Motive/OptiTrack skeleton CSV to Holosoma's existing `mocap` format.

Output .npz contains:
  - global_joint_positions: (T, 53, 3), ordered as Holosoma MOCAP_DEMO_JOINTS
  - height: scalar estimated from HeadTop marker and low foot/heel/toe markers

Usage:
  python prep_motive_csv_to_holosoma_mocap.py --csv Traj1.csv --out Traj1_new.npz

Notes:
  - Assumes the Motive CSV is already Z-up and in meters.
  - Uses Bone Position columns for the main skeleton.
  - Uses hand markers, if available, for Holosoma finger/contact target joints.
  - Fills LeftFootMod/RightFootMod by copying LeftFoot/RightFoot.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

HOLOSOMA_MOCAP_JOINTS = [
    "Hips",
    "Spine",
    "Spine1",
    "Neck",
    "Head",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumb1",
    "LeftHandThumb2",
    "LeftHandThumb3",
    "LeftHandIndex1",
    "LeftHandIndex2",
    "LeftHandIndex3",
    "LeftHandMiddle1",
    "LeftHandMiddle2",
    "LeftHandMiddle3",
    "LeftHandRing1",
    "LeftHandRing2",
    "LeftHandRing3",
    "LeftHandPinky1",
    "LeftHandPinky2",
    "LeftHandPinky3",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumb1",
    "RightHandThumb2",
    "RightHandThumb3",
    "RightHandIndex1",
    "RightHandIndex2",
    "RightHandIndex3",
    "RightHandMiddle1",
    "RightHandMiddle2",
    "RightHandMiddle3",
    "RightHandRing1",
    "RightHandRing2",
    "RightHandRing3",
    "RightHandPinky1",
    "RightHandPinky2",
    "RightHandPinky3",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "LeftToeBase",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "RightToeBase",
    "LeftFootMod",
    "RightFootMod",
]

MOTIVE_TO_HOLOSOMA = {
    "Hip": "Hips",
    "Ab": "Spine",
    "Chest": "Spine1",
    "Neck": "Neck",
    "Head": "Head",
    "LShoulder": "LeftShoulder",
    "LUArm": "LeftArm",
    "LFArm": "LeftForeArm",
    "LHand": "LeftHand",
    "RShoulder": "RightShoulder",
    "RUArm": "RightArm",
    "RFArm": "RightForeArm",
    "RHand": "RightHand",
    "LThigh": "LeftUpLeg",
    "LShin": "LeftLeg",
    "LFoot": "LeftFoot",
    "LToe": "LeftToeBase",
    "RThigh": "RightUpLeg",
    "RShin": "RightLeg",
    "RFoot": "RightFoot",
    "RToe": "RightToeBase",
}

# Preferred calculated fist-center markers.
FIST_CENTER_MARKERS = {
    "Left": "LFistCenter",
    "Right": "RFistCenter",
}

# Legacy marker candidates, used when fist centers are unavailable.
LEGACY_HAND_CONTACT_MARKERS = {
    "Left": ["LHandOut", "LWristOut", "LWristIn"],
    "Right": ["RHandOut", "RWristOut", "RWristIn"],
}

HAND_MODES = ("auto", "fist", "legacy", "bone")

# Use a real top-of-head marker if exported. The Head bone is usually near the head centre.
HEIGHT_MARKER_TOP = ["HeadTop"]



def strip_asset_prefix(name: str) -> str:
    return name.split(":", 1)[1] if ":" in name else name


def safe_float(x: str) -> float:
    x = x.strip()
    if not x:
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def find_frame_header_row(rows: list[list[str]]) -> int:
    for i, row in enumerate(rows):
        if len(row) >= 2 and row[0].strip() == "Frame" and "Time" in row[1]:
            return i
    raise RuntimeError("Could not find the 'Frame, Time (Seconds)' header row.")


def find_position_columns(rows: list[list[str]], frame_header_idx: int, accepted_types: set[str]) -> dict[str, dict[str, int]]:
    type_row = rows[frame_header_idx - 4]
    name_row = rows[frame_header_idx - 3]
    kind_row = rows[frame_header_idx - 1]
    axis_row = rows[frame_header_idx]

    out: dict[str, dict[str, int]] = {}
    for col_idx in range(2, len(axis_row)):
        typ = type_row[col_idx].strip() if col_idx < len(type_row) else ""
        raw_name = name_row[col_idx].strip() if col_idx < len(name_row) else ""
        kind = kind_row[col_idx].strip() if col_idx < len(kind_row) else ""
        axis = axis_row[col_idx].strip() if col_idx < len(axis_row) else ""
        if typ not in accepted_types or kind != "Position" or axis not in {"X", "Y", "Z"}:
            continue
        clean = strip_asset_prefix(raw_name)
        out.setdefault(clean, {})[axis] = col_idx
    return out


def load_rows(csv_path: Path) -> tuple[list[list[str]], int]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    return rows, find_frame_header_row(rows)


def xyz_from_cols(row: list[str], cols: dict[str, int]) -> np.ndarray | None:
    if not {"X", "Y", "Z"}.issubset(cols):
        return None
    xyz = np.asarray([safe_float(row[cols["X"]]), safe_float(row[cols["Y"]]), safe_float(row[cols["Z"]])], dtype=np.float32)
    if np.isnan(xyz).any():
        return None
    return xyz


def first_available_marker_xyz(row: list[str], marker_cols: dict[str, dict[str, int]], candidates: list[str]) -> tuple[np.ndarray | None, str | None]:
    for marker_name in candidates:
        xyz = xyz_from_cols(row, marker_cols.get(marker_name, {}))
        if xyz is not None:
            return xyz, marker_name
    return None, None


def resolve_hand_target(
    side: str,
    row: list[str],
    frame: np.ndarray,
    marker_cols: dict[str, dict[str, int]],
    hand_mode: str,
) -> tuple[np.ndarray | None, str]:
    """Resolve one side's hand/contact target according to hand_mode."""
    hand_name = f"{side}Hand"
    hand_idx = HOLOSOMA_MOCAP_JOINTS.index(hand_name)
    fist_marker = FIST_CENTER_MARKERS[side]

    if hand_mode in {"auto", "fist"}:
        fist_xyz = xyz_from_cols(row, marker_cols.get(fist_marker, {}))
        if fist_xyz is not None:
            return fist_xyz, fist_marker
        if hand_mode == "fist":
            frame_number = row[0].strip() if row else "unknown"
            raise RuntimeError(
                f"Required marker {fist_marker} is missing or NaN at frame {frame_number}."
            )

    if hand_mode in {"auto", "legacy"}:
        marker_xyz, marker_name = first_available_marker_xyz(
            row, marker_cols, LEGACY_HAND_CONTACT_MARKERS[side]
        )
        if marker_xyz is not None:
            return marker_xyz, marker_name or "unknown"

    if not np.isnan(frame[hand_idx]).any():
        return frame[hand_idx].copy(), f"{hand_name} bone fallback"

    return None, "none"


def side_finger_joint_names(side: str) -> list[str]:
    hand_prefix = f"{side}Hand"
    return [name for name in HOLOSOMA_MOCAP_JOINTS if name.startswith(hand_prefix) and name != hand_prefix]


def build_array(
    rows: list[list[str]],
    frame_header_idx: int,
    bone_cols: dict[str, dict[str, int]],
    marker_cols: dict[str, dict[str, int]],
    hand_mode: str,
) -> tuple[np.ndarray, list[int], np.ndarray, dict[str, str]]:
    data_rows = rows[frame_header_idx + 1:]
    frames = []
    frame_numbers = []
    times = []
    used_hand_sources: dict[str, set[str]] = {"Left": set(), "Right": set()}

    for row in data_rows:
        if len(row) < 2 or row[0].strip() == "":
            continue

        frame = np.full((len(HOLOSOMA_MOCAP_JOINTS), 3), np.nan, dtype=np.float32)

        # Main skeleton from Bone Position columns.
        for raw_name, canonical in MOTIVE_TO_HOLOSOMA.items():
            xyz = xyz_from_cols(row, bone_cols.get(raw_name, {}))
            if xyz is not None:
                frame[HOLOSOMA_MOCAP_JOINTS.index(canonical)] = xyz

        # Resolve hand targets independently for each side.
        for side in ["Left", "Right"]:
            contact_xyz, source = resolve_hand_target(
                side, row, frame, marker_cols, hand_mode
            )
            used_hand_sources[side].add(source)

            if contact_xyz is None:
                continue

            # A fist center represents the hand/contact point, so it overrides
            # the Hand joint as well as all finger/contact target joints.
            if source == FIST_CENTER_MARKERS[side]:
                hand_idx = HOLOSOMA_MOCAP_JOINTS.index(f"{side}Hand")
                frame[hand_idx] = contact_xyz

            for joint_name in side_finger_joint_names(side):
                frame[HOLOSOMA_MOCAP_JOINTS.index(joint_name)] = contact_xyz

        # Mod foot helpers used by some mocap logic: copy ordinary feet.
        for side in ["Left", "Right"]:
            src = f"{side}Foot"
            dst = f"{side}FootMod"
            src_idx = HOLOSOMA_MOCAP_JOINTS.index(src)
            dst_idx = HOLOSOMA_MOCAP_JOINTS.index(dst)
            if not np.isnan(frame[src_idx]).any():
                frame[dst_idx] = frame[src_idx]

        frames.append(frame)
        frame_numbers.append(int(float(row[0])))
        times.append(safe_float(row[1]))

    if not frames:
        raise RuntimeError("No frame data parsed.")
    used_hand_markers = {
        side: ", ".join(sorted(sources)) if sources else "none"
        for side, sources in used_hand_sources.items()
    }
    return np.stack(frames, axis=0), frame_numbers, np.asarray(times, dtype=np.float32), used_hand_markers


def collect_named_positions(rows: list[list[str]], frame_header_idx: int, cols_by_type: dict[str, dict[str, int]], names: list[str]) -> dict[str, np.ndarray]:
    data_rows = [r for r in rows[frame_header_idx + 1:] if len(r) >= 2 and r[0].strip()]
    result = {}
    for name in names:
        cols = cols_by_type.get(name, {})
        if not {"X", "Y", "Z"}.issubset(cols):
            continue
        out = []
        for row in data_rows:
            xyz = xyz_from_cols(row, cols)
            if xyz is None:
                out.append([np.nan, np.nan, np.nan])
            else:
                out.append(xyz)
        result[name] = np.asarray(out, dtype=np.float32)
    return result


def estimate_height_z(named: dict[str, np.ndarray], arr: np.ndarray) -> tuple[float, str]:
    del arr  # Kept in the signature for compatibility with the earlier script.
    top_candidates = [
        named[name][:, 2]
        for name in HEIGHT_MARKER_TOP
        if name in named and np.isfinite(named[name][:, 2]).any()
    ]
    if not top_candidates:
        raise RuntimeError(
            "Could not estimate height because HeadTop is missing or all NaN. "
            "Pass --height manually or export HeadTop in the CSV."
        )
    top_z = float(np.nanmedian(np.concatenate(top_candidates)))
    return abs(top_z), "HeadTop marker"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=float, default=None, help="Optional manual human height in meters. Overrides marker estimate.")
    parser.add_argument(
        "--hand-mode",
        choices=HAND_MODES,
        default="auto",
        help=(
            "auto: use fist centers when present, otherwise legacy markers, then hand bones; "
            "fist: require LFistCenter/RFistCenter; legacy: ignore fist centers; "
            "bone: use only LHand/RHand bones"
        ),
    )
    args = parser.parse_args()

    rows, frame_header_idx = load_rows(args.csv)
    bone_cols = find_position_columns(rows, frame_header_idx, {"Bone"})
    marker_cols = find_position_columns(rows, frame_header_idx, {"Marker"})

    arr, frame_numbers, times, used_hand_markers = build_array(
        rows, frame_header_idx, bone_cols, marker_cols, args.hand_mode
    )

    if args.height is not None:
        height = float(args.height)
        height_source = "manual --height override"
    else:
        height_named = collect_named_positions(
            rows, frame_header_idx, {**marker_cols, **bone_cols}, HEIGHT_MARKER_TOP
        )
        height, height_source = estimate_height_z(height_named, arr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        global_joint_positions=arr.astype(np.float32),
        height=np.array(height, dtype=np.float32),
        frame_numbers=np.asarray(frame_numbers, dtype=np.int32),
        times=times,
        joint_names=np.asarray(HOLOSOMA_MOCAP_JOINTS),
        raw_vertical_axis=np.asarray("z"),
        hand_contact_markers=np.asarray([used_hand_markers.get("Left", "none"), used_hand_markers.get("Right", "none")]),
        height_source=np.asarray(height_source),
    )

    missing = []
    for i, name in enumerate(HOLOSOMA_MOCAP_JOINTS):
        if np.isnan(arr[:, i, :]).all():
            missing.append(name)

    print("Saved:", args.out)
    print("global_joint_positions shape:", arr.shape)
    print("height used [m]:", f"{height:.3f}")
    print("height source:", height_source)
    print("raw vertical axis used: z")
    print("hand mode:", args.hand_mode)
    print("left hand contact source:", used_hand_markers.get("Left", "none"))
    print("right hand contact source:", used_hand_markers.get("Right", "none"))
    print("frame range:", frame_numbers[0], "->", frame_numbers[-1], "count:", len(frame_numbers))
    print("time range [s]:", f"{times[0]:.3f}", "->", f"{times[-1]:.3f}")
    print("all-NaN output joints:", missing if missing else "none")


if __name__ == "__main__":
    main()