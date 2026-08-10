#!/usr/bin/env python3
"""
Add virtual fist/sphere-center marker columns to a Motive CSV.

For each selected hand:

    H  = HandOut
    WO = WristOut
    WI = WristIn

    origin = H
    x = normalize(H - WO)
    y_raw = WI - WO
    y = normalize(y_raw - dot(y_raw, x) * x)
    z = normalize(cross(x, y))

    virtual_center = H + a*x + b*y + c*z

The output CSV keeps all original Motive columns and appends new marker-style
Position columns:

    Type: Marker, Marker, Marker
    Name: Chiara:RFistCenter, Chiara:RFistCenter, Chiara:RFistCenter
    Kind: Position, Position, Position
    Axis: X, Y, Z
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

DEBUG_FRAME_INDEX = 500

# ---------------------------------------------------------------------
# CSV parsing utilities
# ---------------------------------------------------------------------

def strip_asset_prefix(name: str) -> str:
    return name.split(":", 1)[1] if ":" in name else name


def get_asset_prefix_from_name(name: str) -> str:
    """
    Example:
        Chiara:RHandOut -> Chiara
    """
    return name.split(":", 1)[0] if ":" in name else ""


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
    raise RuntimeError("Could not find 'Frame, Time (Seconds)' header row.")


def load_rows(csv_path: Path) -> tuple[list[list[str]], int]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    return rows, find_frame_header_row(rows)


def find_position_columns(
    rows: list[list[str]],
    frame_header_idx: int,
    accepted_types: set[str],
) -> dict[str, dict[str, int]]:
    """
    Motive CSV structure in your files:

      frame_header_idx - 4 : Type row
      frame_header_idx - 3 : Name row
      frame_header_idx - 2 : ID row
      frame_header_idx - 1 : Position/Rotation row
      frame_header_idx     : Frame, Time, X, Y, Z...
    """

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

        if typ not in accepted_types:
            continue
        if kind != "Position":
            continue
        if axis not in {"X", "Y", "Z"}:
            continue

        clean_name = strip_asset_prefix(raw_name)
        out.setdefault(clean_name, {})[axis] = col_idx

    return out


def xyz_from_cols(row: list[str], cols: dict[str, int]) -> np.ndarray | None:
    if not {"X", "Y", "Z"}.issubset(cols):
        return None

    xyz = np.array(
        [
            safe_float(row[cols["X"]]),
            safe_float(row[cols["Y"]]),
            safe_float(row[cols["Z"]]),
        ],
        dtype=float,
    )

    if np.isnan(xyz).any():
        return None

    return xyz


# ---------------------------------------------------------------------
# Hand frame math
# ---------------------------------------------------------------------

def normalize(v: np.ndarray, eps: float = 1e-9) -> np.ndarray | None:
    n = np.linalg.norm(v)
    if n < eps or np.isnan(n):
        return None
    return v / n


def compute_hand_frame(
    hand_out: np.ndarray,
    wrist_out: np.ndarray,
    wrist_in: np.ndarray,
    force_z_up_from_markers: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """
    origin = HandOut

    x = WristOut -> HandOut
    y = WristOut -> WristIn, with x component removed
    z = x cross y
    """

    origin = hand_out

    x = normalize(hand_out - wrist_out)
    if x is None:
        return None

    y_raw = wrist_in - wrist_out

    # Remove x component so y is perpendicular to x.
    y_orth = y_raw - np.dot(y_raw, x) * x
    y = normalize(y_orth)
    if y is None:
        return None

    z = normalize(np.cross(x, y))
    if z is None:
        return None

    # Recompute y for exact orthonormality.
    y = normalize(np.cross(z, x))
    if y is None:
        return None

    # Optional sign convention. Use only if it helps your visualization.
    if force_z_up_from_markers and z[2] < 0:
        y = -y
        z = -z

    return origin, x, y, z


def apply_local_offset(
    origin: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    offset_local: np.ndarray,
) -> np.ndarray:
    a, b, c = offset_local
    return origin + a * x + b * y + c * z


def compute_virtual_center_for_row(
    row: list[str],
    marker_cols: dict[str, dict[str, int]],
    side: str,
    offset_local: np.ndarray,
    force_z_up_from_markers: bool = False,
) -> np.ndarray | None:
    if side == "Left":
        hand_out_name = "LHandOut"
        wrist_out_name = "LWristOut"
        wrist_in_name = "LWristIn"
    elif side == "Right":
        hand_out_name = "RHandOut"
        wrist_out_name = "RWristOut"
        wrist_in_name = "RWristIn"
    else:
        raise ValueError(side)

    H = xyz_from_cols(row, marker_cols.get(hand_out_name, {}))
    WO = xyz_from_cols(row, marker_cols.get(wrist_out_name, {}))
    WI = xyz_from_cols(row, marker_cols.get(wrist_in_name, {}))

    if H is None or WO is None or WI is None:
        return None

    frame = compute_hand_frame(
        hand_out=H,
        wrist_out=WO,
        wrist_in=WI,
        force_z_up_from_markers=force_z_up_from_markers,
    )

    if frame is None:
        return None

    origin, x, y, z = frame
    return apply_local_offset(origin, x, y, z, offset_local)


# ---------------------------------------------------------------------
# CSV writing
# ---------------------------------------------------------------------

def infer_asset_prefix(rows: list[list[str]], frame_header_idx: int, side: str) -> str:
    """
    Try to infer prefix such as 'Chiara' from existing names like 'Chiara:RHandOut'.
    """

    name_row = rows[frame_header_idx - 3]

    if side == "Left":
        candidates = ["LHandOut", "LWristOut", "LWristIn"]
    else:
        candidates = ["RHandOut", "RWristOut", "RWristIn"]

    for cell in name_row:
        clean = strip_asset_prefix(cell.strip())
        if clean in candidates and ":" in cell:
            return get_asset_prefix_from_name(cell.strip())

    return ""


def pad_all_rows_to_same_length(rows: list[list[str]]) -> None:
    max_len = max(len(r) for r in rows)
    for r in rows:
        if len(r) < max_len:
            r.extend([""] * (max_len - len(r)))


def append_virtual_marker_columns(
    rows: list[list[str]],
    frame_header_idx: int,
    marker_name: str,
    values_by_data_row: list[np.ndarray | None],
) -> None:
    """
    Append one Motive-style Marker Position XYZ column group.

    Header rows:
      Type row: Marker, Marker, Marker
      Name row: <marker_name>, <marker_name>, <marker_name>
      ID row: Generated, Generated, Generated
      Kind row: Position, Position, Position
      Axis row: X, Y, Z

    Data rows:
      value_x, value_y, value_z
      or blanks if value is missing.
    """

    type_idx = frame_header_idx - 4
    name_idx = frame_header_idx - 3
    id_idx = frame_header_idx - 2
    kind_idx = frame_header_idx - 1
    axis_idx = frame_header_idx

    pad_all_rows_to_same_length(rows)

    rows[type_idx].extend(["Marker", "Marker", "Marker"])
    rows[name_idx].extend([marker_name, marker_name, marker_name])
    rows[id_idx].extend(["Generated", "Generated", "Generated"])
    rows[kind_idx].extend(["Position", "Position", "Position"])
    rows[axis_idx].extend(["X", "Y", "Z"])

    data_row_i = 0

    for i in range(frame_header_idx + 1, len(rows)):
        row = rows[i]

        # Keep empty/footer rows structurally valid.
        if len(row) < 2 or not row[0].strip():
            row.extend(["", "", ""])
            continue

        value = values_by_data_row[data_row_i]
        data_row_i += 1

        if value is None or np.isnan(value).any():
            row.extend(["", "", ""])
        else:
            row.extend([
                f"{value[0]:.9f}",
                f"{value[1]:.9f}",
                f"{value[2]:.9f}",
            ])


def write_rows(out_csv: Path, rows: list[list[str]]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


# ---------------------------------------------------------------------
# Optional plotting for one frame
# ---------------------------------------------------------------------

def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    max_range = max(x_range, y_range, z_range)

    x_mid = np.mean(x_limits)
    y_mid = np.mean(y_limits)
    z_mid = np.mean(z_limits)

    ax.set_xlim3d([x_mid - max_range / 2, x_mid + max_range / 2])
    ax.set_ylim3d([y_mid - max_range / 2, y_mid + max_range / 2])
    ax.set_zlim3d([z_mid - max_range / 2, z_mid + max_range / 2])


def plot_one_frame(
    row: list[str],
    marker_cols: dict[str, dict[str, int]],
    side: str,
    offset_local: np.ndarray,
    force_z_up_from_markers: bool,
    axis_len: float,
    out_png: Path | None,
):
    if side == "Left":
        hand_out_name = "LHandOut"
        wrist_out_name = "LWristOut"
        wrist_in_name = "LWristIn"
    else:
        hand_out_name = "RHandOut"
        wrist_out_name = "RWristOut"
        wrist_in_name = "RWristIn"

    H = xyz_from_cols(row, marker_cols.get(hand_out_name, {}))
    WO = xyz_from_cols(row, marker_cols.get(wrist_out_name, {}))
    WI = xyz_from_cols(row, marker_cols.get(wrist_in_name, {}))

    if H is None or WO is None or WI is None:
        print(f"Cannot plot {side}: missing one of {hand_out_name}, {wrist_out_name}, {wrist_in_name}")
        return

    frame = compute_hand_frame(H, WO, WI, force_z_up_from_markers)
    if frame is None:
        print(f"Cannot plot {side}: degenerate hand frame")
        return

    origin, x, y, z = frame
    target = apply_local_offset(origin, x, y, z, offset_local)

    frame_number = int(float(row[0]))

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    pts = {
        hand_out_name: H,
        wrist_out_name: WO,
        wrist_in_name: WI,
        f"{side}FistCenter": target,
    }

    for name, p in pts.items():
        ax.scatter(p[0], p[1], p[2], s=60)
        ax.text(p[0], p[1], p[2], f"  {name}", fontsize=9)

    tri = np.stack([H, WO, WI, H], axis=0)
    ax.plot(tri[:, 0], tri[:, 1], tri[:, 2], linestyle="--")

    ax.quiver(*origin, *x, length=axis_len, normalize=True, color="r")
    ax.text(*(origin + axis_len * x), " +X", color="r")

    ax.quiver(*origin, *y, length=axis_len, normalize=True, color="g")
    ax.text(*(origin + axis_len * y), " +Y", color="g")

    ax.quiver(*origin, *z, length=axis_len, normalize=True, color="b")
    ax.text(*(origin + axis_len * z), " +Z", color="b")

    offset_vec = target - origin
    ax.quiver(*origin, *offset_vec, length=1.0, normalize=False, color="k")
    ax.text(*target, "  offset target", color="k")

    ax.set_title(f"{side} hand frame, Motive frame {frame_number}")
    ax.set_xlabel("Motive X [m]")
    ax.set_ylabel("Motive Y [m]")
    ax.set_zlabel("Motive Z [m]")

    set_axes_equal(ax)
    ax.view_init(elev=25, azim=-60)
    plt.tight_layout()

    if out_png is not None:
        fig.savefig(out_png, dpi=200)
        print("Saved plot:", out_png)

    plt.show()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)

    parser.add_argument(
        "--side",
        choices=["Left", "Right", "Both"],
        default="Both",
        help="Which virtual center columns to add.",
    )

    parser.add_argument(
        "--left-offset",
        type=float,
        nargs=3,
        default=None,
        help="Left local offset [a b c] in meters.",
    )

    parser.add_argument(
        "--right-offset",
        type=float,
        nargs=3,
        default=None,
        help="Right local offset [a b c] in meters.",
    )

    parser.add_argument(
        "--offset",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        help="Fallback offset [a b c] in meters if side-specific offset is not provided.",
    )

    parser.add_argument(
        "--force-z-up",
        action="store_true",
        help="Optionally flip frame so local +Z has positive Motive/world Z.",
    )

    parser.add_argument(
        "--plot-frame-index",
        type=int,
        default=None,
        help="Optionally plot a data-row index after computing the CSV.",
    )

    parser.add_argument(
        "--plot-side",
        choices=["Left", "Right"],
        default="Right",
        help="Side to plot if --plot-frame-index is given.",
    )

    parser.add_argument("--axis-len", type=float, default=0.07)
    parser.add_argument("--out-png", type=Path, default=None)

    args = parser.parse_args()

    rows, frame_header_idx = load_rows(args.csv)
    marker_cols = find_position_columns(rows, frame_header_idx, {"Marker"})

    data_rows = [
        r for r in rows[frame_header_idx + 1:]
        if len(r) >= 2 and r[0].strip()
    ]

    sides_to_process: list[str]
    if args.side == "Both":
        sides_to_process = ["Left", "Right"]
    else:
        sides_to_process = [args.side]

    fallback_offset = np.asarray(args.offset, dtype=float)

    for side in sides_to_process:
        if side == "Left":
            offset_local = np.asarray(
                args.left_offset if args.left_offset is not None else fallback_offset,
                dtype=float,
            )
            short_side = "L"
        else:
            offset_local = np.asarray(
                args.right_offset if args.right_offset is not None else fallback_offset,
                dtype=float,
            )
            short_side = "R"

        values: list[np.ndarray | None] = []

        for row_i, row in enumerate(data_rows):
            target = compute_virtual_center_for_row(
                row=row,
                marker_cols=marker_cols,
                side=side,
                offset_local=offset_local,
                force_z_up_from_markers=args.force_z_up,
            )
            values.append(target)

            if row_i == DEBUG_FRAME_INDEX and side == "Right":
                H = xyz_from_cols(row, marker_cols.get("RHandOut", {}))
                WO = xyz_from_cols(row, marker_cols.get("RWristOut", {}))
                WI = xyz_from_cols(row, marker_cols.get("RWristIn", {}))

                frame = compute_hand_frame(H, WO, WI, args.force_z_up)
                print("\n[DEBUG CSV fist center]")
                print("frame row index:", row_i)
                print("Motive frame:", row[0])
                print("RHandOut H:", H)
                print("RWristOut WO:", WO)
                print("RWristIn WI:", WI)

                if frame is not None:
                    origin, x, y, z = frame
                    print("local x world vector:", x)
                    print("local y world vector:", y)
                    print("local z world vector:", z)
                    print("offset_local:", offset_local)
                    print("target:", target)
                    print("target - H:", target - H)
                    print("components check:")
                    print("  dot(target-H, x):", np.dot(target - H, x))
                    print("  dot(target-H, y):", np.dot(target - H, y))
                    print("  dot(target-H, z):", np.dot(target - H, z))

        asset_prefix = infer_asset_prefix(rows, frame_header_idx, side)

        clean_marker_name = f"{short_side}FistCenter"
        if asset_prefix:
            marker_name = f"{asset_prefix}:{clean_marker_name}"
        else:
            marker_name = clean_marker_name

        append_virtual_marker_columns(
            rows=rows,
            frame_header_idx=frame_header_idx,
            marker_name=marker_name,
            values_by_data_row=values,
        )

        valid_count = sum(v is not None for v in values)
        print()
        print(f"Added marker columns: {marker_name}")
        print(f"Offset local [{side}] {offset_local}")
        print(f"Valid frames: {valid_count} / {len(values)}")

    write_rows(args.out_csv, rows)
    print()
    print("Saved augmented CSV:", args.out_csv)

    if args.plot_frame_index is not None:
        if args.plot_frame_index < 0 or args.plot_frame_index >= len(data_rows):
            raise IndexError(
                f"--plot-frame-index {args.plot_frame_index} out of range. "
                f"Valid range: 0 to {len(data_rows) - 1}"
            )

        plot_offset = (
            np.asarray(args.left_offset, dtype=float)
            if args.plot_side == "Left" and args.left_offset is not None
            else np.asarray(args.right_offset, dtype=float)
            if args.plot_side == "Right" and args.right_offset is not None
            else fallback_offset
        )

        plot_one_frame(
            row=data_rows[args.plot_frame_index],
            marker_cols=marker_cols,
            side=args.plot_side,
            offset_local=plot_offset,
            force_z_up_from_markers=args.force_z_up,
            axis_len=args.axis_len,
            out_png=args.out_png,
        )


if __name__ == "__main__":
    main()