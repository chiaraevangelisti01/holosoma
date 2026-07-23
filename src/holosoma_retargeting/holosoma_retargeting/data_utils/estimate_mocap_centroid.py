from __future__ import annotations

import csv
import json
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro


@dataclass
class Config:
    csv: str
    output_json: str = "cube_center_offset.json"

    rigid_body_prefix: str = "Dice corner"
    table_name: str = "Table"

    initial_frames: int = 60
    up_axis: int = 2  # X=0, Y=1, Z=2. Your Motive CSV seems Z-up.

    # Strongly recommended if known.
    # This should be the physical dice side length in metres.
    cube_side: float | None = None

    # If true, use table_z + cube_side / 2 for the vertical center
    # whenever cube_side is provided.
    use_table_for_z: bool = True

    # If cube_side is unknown, allow z center from table and highest support.
    allow_estimate_z_from_highest_support: bool = True

    # Penalty for assignments where an axis is not constrained by both signs.
    unresolved_axis_penalty: float = 0.05

    # Print all candidate assignments.
    verbose: bool = True


def _read_header_rows(csv_path: str, n: int = 7) -> list[list[str]]:
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            rows.append(row)
            if i >= n - 1:
                break
    return rows


def _load_data(csv_path: str, header_rows: int = 7) -> np.ndarray:
    data = []

    with open(csv_path, newline="") as f:
        reader = csv.reader(f)

        for i, row in enumerate(reader):
            if i < header_rows:
                continue
            if not row:
                continue

            vals = []
            for x in row:
                if x == "" or x.lower() == "nan":
                    vals.append(np.nan)
                else:
                    try:
                        vals.append(float(x))
                    except ValueError:
                        vals.append(np.nan)

            data.append(vals)

    return np.asarray(data, dtype=float)


def _forward_backward_fill(a: np.ndarray) -> np.ndarray:
    out = a.copy()

    for t in range(1, out.shape[0]):
        mask = np.isnan(out[t])
        out[t][mask] = out[t - 1][mask]

    for t in range(out.shape[0] - 2, -1, -1):
        mask = np.isnan(out[t])
        out[t][mask] = out[t + 1][mask]

    return out


def _find_rigid_body_position_columns(
    csv_path: str,
    rigid_body_prefix: str | None = None,
    exact_names: list[str] | None = None,
) -> dict[str, tuple[int, int, int]]:
    rows = _read_header_rows(csv_path, n=7)

    type_row = rows[2]
    name_row = rows[3]
    channel_row = rows[5]
    axis_row = rows[6]

    tmp: dict[str, dict[str, int]] = {}

    for j, (typ, name, channel, axis) in enumerate(
        zip(type_row, name_row, channel_row, axis_row)
    ):
        if typ != "Rigid Body":
            continue
        if channel != "Position":
            continue
        if axis not in ("X", "Y", "Z"):
            continue

        keep = False

        if rigid_body_prefix is not None and name.startswith(rigid_body_prefix):
            keep = True

        if exact_names is not None and name in exact_names:
            keep = True

        if not keep:
            continue

        if name not in tmp:
            tmp[name] = {}

        tmp[name][axis] = j

    out = {}
    for name, axis_to_col in tmp.items():
        if all(a in axis_to_col for a in ("X", "Y", "Z")):
            out[name] = (
                axis_to_col["X"],
                axis_to_col["Y"],
                axis_to_col["Z"],
            )

    return out


def _extract_positions(
    data: np.ndarray,
    cols: dict[str, tuple[int, int, int]],
) -> tuple[list[str], np.ndarray]:
    names = sorted(cols.keys())

    arr = []
    for name in names:
        ix, iy, iz = cols[name]
        arr.append(data[:, [ix, iy, iz]])

    arr = np.stack(arr, axis=1)
    arr = _forward_backward_fill(arr)

    return names, arr


def _cube_vertex_signs() -> list[np.ndarray]:
    """
    Returns the 8 possible cube corner signs:

        [-1, -1, -1]
        [-1, -1, +1]
        ...
        [+1, +1, +1]

    The model is:

        point_i = center + sign_i * half_extent

    For a perfect cube:
        half_extent = [L/2, L/2, L/2]

    For real support centroids, half_extent may be approximate.
    """
    return [
        np.asarray(s, dtype=float)
        for s in itertools.product([-1.0, 1.0], repeat=3)
    ]


def _estimate_center_for_assignment(
    P: np.ndarray,
    signs: np.ndarray,
    table_z: float | None,
    up_axis: int,
    cube_side: float | None,
    use_table_for_z: bool,
    allow_estimate_z_from_highest_support: bool,
    unresolved_axis_penalty: float,
) -> dict:
    """
    Estimate center for one assignment of support points to cube-corner signs.

    P:
        shape (N, 3), observed support positions.

    signs:
        shape (N, 3), each row one of [-1,+1]^3.
    """

    N = P.shape[0]

    center = np.zeros(3, dtype=float)
    half_extent = np.zeros(3, dtype=float)
    axis_status = []

    penalty = 0.0

    for ax in range(3):
        values = P[:, ax]
        s = signs[:, ax]

        pos_vals = values[s > 0]
        neg_vals = values[s < 0]

        has_pos = len(pos_vals) > 0
        has_neg = len(neg_vals) > 0

        # Best case: we observed both sides along this axis.
        # Then center is midpoint between the average + side and - side.
        if has_pos and has_neg:
            pos_mean = float(np.mean(pos_vals))
            neg_mean = float(np.mean(neg_vals))

            center[ax] = 0.5 * (pos_mean + neg_mean)
            half_extent[ax] = 0.5 * abs(pos_mean - neg_mean)
            axis_status.append("constrained_by_observed_both_sides")
            continue

        # If only one side is observed, need extra info.
        observed_sign = float(s[0])
        observed_mean = float(np.mean(values))

        if cube_side is not None:
            h = 0.5 * cube_side
            center[ax] = observed_mean - observed_sign * h
            half_extent[ax] = h
            axis_status.append("constrained_by_cube_side")
            continue

        # Special case for vertical axis: use table and highest support.
        if ax == up_axis and table_z is not None and allow_estimate_z_from_highest_support:
            highest = float(np.max(P[:, up_axis]))
            center[ax] = 0.5 * (table_z + highest)
            half_extent[ax] = abs(highest - center[ax])
            axis_status.append("estimated_from_table_and_highest_support")
            continue

        # Otherwise unresolved.
        # We can still place center at observed mean, but add a penalty.
        center[ax] = observed_mean
        half_extent[ax] = 0.0
        penalty += unresolved_axis_penalty
        axis_status.append("unresolved_single_side_observed")

    # Reconstruct points and compute fitting error.
    P_hat = center[None, :] + signs * half_extent[None, :]

    residuals = P - P_hat
    rms_error = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))

    # Cube consistency penalty:
    # for a real cube, half extents should be similar.
    # But because your rigid-body centroids are not exactly physical cube vertices,
    # keep this as a soft penalty only.
    positive_h = half_extent[half_extent > 1e-8]
    if len(positive_h) >= 2:
        cube_consistency = float(np.std(positive_h))
    else:
        cube_consistency = 0.0

    score = rms_error + cube_consistency + penalty

    return {
        "center": center,
        "half_extent": half_extent,
        "rms_error": rms_error,
        "cube_consistency": cube_consistency,
        "penalty": penalty,
        "score": score,
        "axis_status": axis_status,
        "P_hat": P_hat,
    }


def main(cfg: Config) -> None:
    data = _load_data(cfg.csv, header_rows=7)

    dice_cols = _find_rigid_body_position_columns(
        cfg.csv,
        rigid_body_prefix=cfg.rigid_body_prefix,
    )

    if len(dice_cols) < 3:
        raise RuntimeError(
            f"Expected at least 3 rigid bodies with prefix "
            f"{cfg.rigid_body_prefix!r}, found {len(dice_cols)}."
        )

    table_cols = _find_rigid_body_position_columns(
        cfg.csv,
        exact_names=[cfg.table_name],
    )

    if cfg.table_name not in table_cols:
        table_z = None
        table_ref = None
        print(f"WARNING: table rigid body {cfg.table_name!r} not found.")
    else:
        _, table_positions = _extract_positions(data, table_cols)
        n0_table = min(cfg.initial_frames, table_positions.shape[0])
        table_ref = np.nanmedian(table_positions[:n0_table, 0, :], axis=0)
        table_z = float(table_ref[cfg.up_axis])

    dice_names, dice_positions = _extract_positions(data, dice_cols)

    n0 = min(cfg.initial_frames, dice_positions.shape[0])

    # Initial reference support positions.
    P_ref = np.nanmedian(dice_positions[:n0], axis=0)

    tracked_centroid_ref = np.mean(P_ref, axis=0)

    print("\nInitial support positions")
    print("-------------------------")
    for name, p in zip(dice_names, P_ref):
        print(f"{name}: {p}")

    print(f"\nTracked centroid ref: {tracked_centroid_ref}")

    if table_ref is not None:
        print(f"Table ref: {table_ref}")
        print(f"Table height on up axis: {table_z}")

    # Use only first 3 rigid bodies if more exist.
    # If you have more than 3, this script still works, but assignment search grows.
    # For 3 supports: 8^3 = 512 candidates, easy.
    N = len(dice_names)

    vertex_signs = _cube_vertex_signs()

    candidates = []

    # Enumerate all possible sign assignments.
    # This allows the script to decide whether a support is on +X/-X, +Y/-Y, +Z/-Z side.
    for assignment in itertools.product(vertex_signs, repeat=N):
        signs = np.stack(assignment, axis=0)

        # Avoid all supports assigned to the exact same cube vertex.
        if len({tuple(s.tolist()) for s in signs}) < min(N, 2):
            continue

        result = _estimate_center_for_assignment(
            P=P_ref,
            signs=signs,
            table_z=table_z,
            up_axis=cfg.up_axis,
            cube_side=cfg.cube_side,
            use_table_for_z=cfg.use_table_for_z,
            allow_estimate_z_from_highest_support=cfg.allow_estimate_z_from_highest_support,
            unresolved_axis_penalty=cfg.unresolved_axis_penalty,
        )

        candidates.append(
            {
                "signs": signs,
                **result,
            }
        )

    candidates.sort(key=lambda c: c["score"])
    best = candidates[0]

    print("\nBest assignment")
    print("---------------")
    for name, sign in zip(dice_names, best["signs"]):
        print(f"{name}: sign {sign.astype(int).tolist()}")

    print(f"\nEstimated true center ref: {best['center']}")
    print(f"Estimated half extent:     {best['half_extent']}")
    print(f"RMS error:                 {best['rms_error']:.6f}")
    print(f"Cube consistency:          {best['cube_consistency']:.6f}")
    print(f"Penalty:                   {best['penalty']:.6f}")
    print(f"Score:                     {best['score']:.6f}")
    print(f"Axis status:               {best['axis_status']}")

    offset_ref = best["center"] - tracked_centroid_ref

    print("\nOffset")
    print("------")
    print(f"offset_ref = true_center_ref - tracked_centroid_ref")
    print(f"offset_ref: {offset_ref}")

    if cfg.verbose:
        print("\nTop 10 candidate scores")
        print("-----------------------")
        for k, cand in enumerate(candidates[:10]):
            print(
                f"{k:02d}: score={cand['score']:.6f}, "
                f"rms={cand['rms_error']:.6f}, "
                f"half_extent={cand['half_extent']}, "
                f"center={cand['center']}"
            )

    output = {
        "status": "ok",
        "csv": cfg.csv,
        "initial_frames_used": n0,
        "rigid_body_prefix": cfg.rigid_body_prefix,
        "table_name": cfg.table_name,
        "up_axis": cfg.up_axis,
        "cube_side": cfg.cube_side,
        "dice_names": dice_names,
        "P_ref": P_ref.tolist(),
        "tracked_centroid_ref": tracked_centroid_ref.tolist(),
        "table_ref": None if table_ref is None else table_ref.tolist(),
        "true_center_ref": best["center"].tolist(),
        "half_extent": best["half_extent"].tolist(),
        "offset_ref": offset_ref.tolist(),
        "assignment_signs": best["signs"].astype(int).tolist(),
        "axis_status": best["axis_status"],
        "score": best["score"],
        "rms_error": best["rms_error"],
        "cube_consistency": best["cube_consistency"],
        "penalty": best["penalty"],
    }

    Path(cfg.output_json).write_text(json.dumps(output, indent=2))

    print(f"\nSaved calibration JSON to: {cfg.output_json}")


if __name__ == "__main__":
    main(tyro.cli(Config))