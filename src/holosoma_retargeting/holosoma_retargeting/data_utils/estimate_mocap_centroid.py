from __future__ import annotations

import csv
import itertools
import json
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
    min_initial_valid_frames: int = 10

    up_axis: int = 2
    cube_side: float = 0.31
    table_surface_offset: float = 0.0

    zero_position_tolerance: float = 1e-8

    min_measured_half_extent: float = 0.02
    min_marker_direction_projection: float = 0.02
    min_marker_direction_confidence: float = 0.2

    max_horizontal_axis_ratio: float = 0.75

    unresolved_axis_penalty: float = 0.05
    verbose: bool = True


def _read_header_rows(
    csv_path: str,
    count: int = 7,
) -> list[list[str]]:
    rows: list[list[str]] = []

    with open(
        csv_path,
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.reader(file)

        for index, row in enumerate(reader):
            rows.append(row)

            if index >= count - 1:
                break

    if len(rows) < count:
        raise RuntimeError(
            f"Expected at least {count} CSV header rows, "
            f"found {len(rows)}."
        )

    return rows


def _load_data(
    csv_path: str,
    header_rows: int = 7,
) -> np.ndarray:
    data: list[list[float]] = []
    expected_columns: int | None = None

    with open(
        csv_path,
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.reader(file)

        for line_index, row in enumerate(reader):
            if line_index < header_rows:
                continue

            if not row:
                continue

            if expected_columns is None:
                expected_columns = len(row)

            if len(row) != expected_columns:
                raise RuntimeError(
                    f"Inconsistent CSV row length at line "
                    f"{line_index + 1}: expected "
                    f"{expected_columns}, got {len(row)}."
                )

            values: list[float] = []

            for value in row:
                text = value.strip()

                if text == "" or text.lower() == "nan":
                    values.append(np.nan)
                    continue

                try:
                    values.append(float(text))
                except ValueError:
                    values.append(np.nan)

            data.append(values)

    if not data:
        raise RuntimeError(
            "No numeric data rows were found in the CSV."
        )

    return np.asarray(
        data,
        dtype=float,
    )


def _find_position_columns(
    csv_path: str,
    point_type: str,
    prefix: str | None = None,
    exact_names: list[str] | None = None,
) -> dict[str, tuple[int, int, int]]:
    rows = _read_header_rows(
        csv_path,
        count=7,
    )

    type_row = rows[2]
    name_row = rows[3]
    channel_row = rows[5]
    axis_row = rows[6]

    column_count = min(
        len(type_row),
        len(name_row),
        len(channel_row),
        len(axis_row),
    )

    temporary: dict[str, dict[str, int]] = {}

    for column in range(column_count):
        if type_row[column].strip() != point_type:
            continue

        name = name_row[column].strip()

        prefix_match = (
            prefix is not None
            and name.startswith(prefix)
        )

        exact_match = (
            exact_names is not None
            and name in exact_names
        )

        if not prefix_match and not exact_match:
            continue

        if channel_row[column].strip() != "Position":
            continue

        axis = axis_row[column].strip()

        if axis not in {"X", "Y", "Z"}:
            continue

        temporary.setdefault(
            name,
            {},
        )[axis] = column

    output: dict[str, tuple[int, int, int]] = {}

    for name, axis_columns in temporary.items():
        if not {"X", "Y", "Z"}.issubset(axis_columns):
            continue

        output[name] = (
            axis_columns["X"],
            axis_columns["Y"],
            axis_columns["Z"],
        )

    return output


def _extract_positions(
    data: np.ndarray,
    columns: dict[str, tuple[int, int, int]],
) -> tuple[list[str], np.ndarray]:
    names = sorted(columns)

    if not names:
        raise RuntimeError(
            "No complete XYZ position channels were found."
        )

    positions = np.stack(
        [
            data[:, list(columns[name])]
            for name in names
        ],
        axis=1,
    )

    return names, positions


def _invalidate_zero_positions(
    positions: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    output = np.asarray(
        positions,
        dtype=float,
    ).copy()

    zero_mask = np.all(
        np.isclose(
            output,
            0.0,
            atol=tolerance,
            rtol=0.0,
        ),
        axis=-1,
    )

    output[zero_mask] = np.nan

    return output


def _reference_statistics(
    positions: np.ndarray,
    names: list[str],
    initial_frames: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    frame_count = min(
        initial_frames,
        positions.shape[0],
    )

    if frame_count < 1:
        raise RuntimeError(
            f"No frames are available for {label} "
            f"reference estimation."
        )

    interval = positions[:frame_count]

    reference = np.full(
        (positions.shape[1], 3),
        np.nan,
    )

    valid_counts = np.zeros(
        positions.shape[1],
        dtype=int,
    )

    print(f"\n{label} initial availability")
    print("-" * (len(label) + 21))
    print(
        f"Initial interval: frames 0 through "
        f"{frame_count - 1}"
    )

    for index, name in enumerate(names):
        valid = np.isfinite(
            interval[:, index, :]
        ).all(axis=1)

        count = int(valid.sum())
        valid_counts[index] = count

        print(
            f"{name}: {count}/{frame_count} "
            f"valid XYZ samples"
        )

        if count == 0:
            continue

        reference[index] = np.median(
            interval[:, index, :][valid],
            axis=0,
        )

    return reference, valid_counts, frame_count

def _initial_top_marker(
    data: np.ndarray,
    columns: dict[str, tuple[int, int, int]],
    initial_frames: int,
    up_axis: int,
    zero_tolerance: float,
) -> tuple[str, np.ndarray, dict[str, list[float]]]:
    names, positions = _extract_positions(
        data,
        columns,
    )

    positions = _invalidate_zero_positions(
        positions,
        tolerance=zero_tolerance,
    )

    reference, valid_counts, _ = _reference_statistics(
        positions=positions,
        names=names,
        initial_frames=initial_frames,
        label="Dice markers",
    )

    valid_reference = (
        np.isfinite(reference).all(axis=1)
        & (valid_counts > 0)
    )

    if not valid_reference.any():
        raise RuntimeError(
            "No valid labelled dice markers were found "
            "during the initial interval."
        )

    usable_indices = np.flatnonzero(
        valid_reference
    )

    top_index = int(
        usable_indices[
            np.argmax(
                reference[
                    usable_indices,
                    up_axis,
                ]
            )
        ]
    )

    marker_references = {
        name: point.tolist()
        for name, point, valid in zip(
            names,
            reference,
            valid_reference,
        )
        if valid
    }

    return (
        names[top_index],
        reference[top_index],
        marker_references,
    )

def _marker_reference_centroid(
    data: np.ndarray,
    columns: dict[str, tuple[int, int, int]],
    initial_frames: int,
    zero_tolerance: float,
) -> tuple[np.ndarray, list[str], dict[str, list[float]]]:
    names, positions = _extract_positions(
        data,
        columns,
    )

    positions = _invalidate_zero_positions(
        positions,
        tolerance=zero_tolerance,
    )

    reference, valid_counts, _ = _reference_statistics(
        positions=positions,
        names=names,
        initial_frames=initial_frames,
        label="Missing-support markers",
    )

    usable = np.isfinite(
        reference,
    ).all(axis=1)

    if not usable.any():
        raise RuntimeError(
            "No valid labelled raw markers were found for "
            "the missing support during the initial interval."
        )

    used_names = [
        name
        for name, keep in zip(names, usable)
        if keep
    ]

    used_reference = reference[usable]

    marker_centroid = np.mean(
        used_reference,
        axis=0,
    )

    marker_references = {
        name: point.tolist()
        for name, point in zip(
            used_names,
            used_reference,
        )
    }

    print("\nMissing-support marker reference")
    print("--------------------------------")
    print(f"Markers used: {used_names}")
    print(
        "Marker centroid: "
        f"{np.round(marker_centroid, 6)}"
    )

    for name, count in zip(
        names,
        valid_counts,
    ):
        if count > 0:
            print(
                f"{name}: {int(count)} valid initial samples"
            )

    return (
        marker_centroid,
        used_names,
        marker_references,
    )


def _cube_vertex_signs() -> list[np.ndarray]:
    return [
        np.asarray(
            signs,
            dtype=float,
        )
        for signs in itertools.product(
            [-1.0, 1.0],
            repeat=3,
        )
    ]


def _estimate_center_for_assignment(
    points: np.ndarray,
    signs: np.ndarray,
    unresolved_axis_penalty: float,
) -> dict:
    center = np.zeros(
        3,
        dtype=float,
    )

    half_extent = np.zeros(
        3,
        dtype=float,
    )

    axis_status: list[str] = []
    penalty = 0.0

    for axis in range(3):
        values = points[:, axis]
        axis_signs = signs[:, axis]

        positive_values = values[
            axis_signs > 0.0
        ]

        negative_values = values[
            axis_signs < 0.0
        ]

        if (
            len(positive_values) > 0
            and len(negative_values) > 0
        ):
            positive_mean = float(
                np.mean(positive_values)
            )

            negative_mean = float(
                np.mean(negative_values)
            )

            center[axis] = 0.5 * (
                positive_mean
                + negative_mean
            )

            half_extent[axis] = 0.5 * abs(
                positive_mean
                - negative_mean
            )

            axis_status.append(
                "constrained_by_observed_both_sides"
            )

            continue

        center[axis] = float(
            np.mean(values)
        )

        half_extent[axis] = 0.0
        penalty += unresolved_axis_penalty

        axis_status.append(
            "unresolved_single_side_observed"
        )

    predicted_points = (
        center[None, :]
        + signs * half_extent[None, :]
    )

    residual_vectors = (
        points
        - predicted_points
    )

    residual_norms = np.linalg.norm(
        residual_vectors,
        axis=1,
    )

    rms_error = float(
        np.sqrt(
            np.mean(
                residual_norms**2
            )
        )
    )

    positive_extents = half_extent[
        half_extent > 1e-8
    ]

    cube_consistency = (
        float(np.std(positive_extents))
        if len(positive_extents) >= 2
        else 0.0
    )

    score = (
        rms_error
        + cube_consistency
        + penalty
    )

    return {
        "center": center,
        "half_extent": half_extent,
        "residual_vectors": residual_vectors,
        "residual_norms": residual_norms,
        "rms_error": rms_error,
        "cube_consistency": cube_consistency,
        "penalty": penalty,
        "score": score,
        "axis_status": axis_status,
        "predicted_points": predicted_points,
    }


def _full_support_center(
    reference_points: np.ndarray,
    names: list[str],
    unresolved_axis_penalty: float,
) -> tuple[dict, list[dict]]:
    vertex_signs = _cube_vertex_signs()
    candidates: list[dict] = []

    for assignment in itertools.product(
        vertex_signs,
        repeat=len(names),
    ):
        signs = np.stack(
            assignment,
            axis=0,
        )

        unique_signs = {
            tuple(sign.tolist())
            for sign in signs
        }

        if len(unique_signs) < min(
            len(names),
            2,
        ):
            continue

        result = _estimate_center_for_assignment(
            points=reference_points,
            signs=signs,
            unresolved_axis_penalty=(
                unresolved_axis_penalty
            ),
        )

        candidates.append(
            {
                "signs": signs,
                **result,
            }
        )

    if not candidates:
        raise RuntimeError(
            "No valid support-sign assignments were generated."
        )

    candidates.sort(
        key=lambda candidate: candidate["score"]
    )

    return candidates[0], candidates


def _one_missing_support_center(
    data: np.ndarray,
    csv_path: str,
    dice_names: list[str],
    reference_points: np.ndarray,
    observed_indices: np.ndarray,
    missing_index: int,
    table_surface_z: float,
    center_z: float,
    half_extent_z: float,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    observed_points = reference_points[
        observed_indices
    ]

    if len(observed_points) != 2:
        raise RuntimeError(
            "The one-missing-support fallback requires "
            "exactly two observed supports."
        )

    horizontal_axes = [
        axis
        for axis in range(3)
        if axis != cfg.up_axis
    ]

    first_axis = horizontal_axes[0]
    second_axis = horizontal_axes[1]

    missing_support_name = dice_names[
        missing_index
    ]

    marker_columns = _find_position_columns(
        csv_path=csv_path,
        point_type="Marker",
        prefix=missing_support_name + ":Marker",
    )

    if not marker_columns:
        raise RuntimeError(
            f"No labelled raw-marker columns were found for "
            f"missing support {missing_support_name!r}."
        )

    (
        marker_centroid,
        used_marker_names,
        marker_references,
    ) = _marker_reference_centroid(
        data=data,
        columns=marker_columns,
        initial_frames=cfg.initial_frames,
        zero_tolerance=cfg.zero_position_tolerance,
    )

    observed_midpoint = np.mean(
        observed_points,
        axis=0,
    )

    separation = np.abs(
        observed_points[1]
        - observed_points[0]
    )

    first_separation = float(
        separation[first_axis]
    )

    second_separation = float(
        separation[second_axis]
    )

    larger_separation = max(
        first_separation,
        second_separation,
    )

    smaller_separation = min(
        first_separation,
        second_separation,
    )

    if larger_separation <= 0.0:
        raise RuntimeError(
            "The two observed supports have no measurable "
            "horizontal separation."
        )

    axis_ratio = (
        smaller_separation
        / larger_separation
    )

    center = observed_midpoint.copy()
    center[cfg.up_axis] = center_z

    half_extent = np.zeros(
        3,
        dtype=float,
    )
    half_extent[cfg.up_axis] = half_extent_z

    marker_direction = (
        marker_centroid
        - observed_midpoint
    )

    marker_projection = None
    marker_direction_confidence = None
    resolved_axis = None
    unresolved_axis = None
    geometry_mode = None
    candidate_negative = None
    candidate_positive = None
    negative_score = None
    positive_score = None

    if axis_ratio > cfg.max_horizontal_axis_ratio:
        geometry_mode = (
            "diagonal_observed_supports"
        )

        half_extent[first_axis] = (
            0.5 * first_separation
        )

        half_extent[second_axis] = (
            0.5 * second_separation
        )

        if (
            half_extent[first_axis]
            < cfg.min_measured_half_extent
            or half_extent[second_axis]
            < cfg.min_measured_half_extent
        ):
            raise RuntimeError(
                "The measured diagonal support half-extents "
                "are too small: "
                f"{half_extent[first_axis]:.6f} m and "
                f"{half_extent[second_axis]:.6f} m."
            )

        axis_status = [
            ""
            for _ in range(3)
        ]

        axis_status[first_axis] = (
            "midpoint_of_diagonally_opposite_supports"
        )

        axis_status[second_axis] = (
            "midpoint_of_diagonally_opposite_supports"
        )

    else:
        geometry_mode = (
            "axis_aligned_observed_supports"
        )

        if first_separation >= second_separation:
            resolved_axis = first_axis
            unresolved_axis = second_axis
        else:
            resolved_axis = second_axis
            unresolved_axis = first_axis

        measured_half_extent = (
            0.5 * separation[resolved_axis]
        )

        if (
            measured_half_extent
            < cfg.min_measured_half_extent
        ):
            raise RuntimeError(
                "The measured support half-extent is too "
                f"small: {measured_half_extent:.6f} m."
            )

        half_extent[resolved_axis] = (
            measured_half_extent
        )

        half_extent[unresolved_axis] = (
            measured_half_extent
        )

        marker_projection = float(
            marker_direction[unresolved_axis]
        )

        horizontal_direction_norm = float(
            np.linalg.norm(
                marker_direction[horizontal_axes]
            )
        )

        if horizontal_direction_norm <= 1e-12:
            raise RuntimeError(
                "The missing-support marker centroid does "
                "not provide a horizontal direction."
            )

        marker_direction_confidence = (
            abs(marker_projection)
            / horizontal_direction_norm
        )

        if (
            abs(marker_projection)
            < cfg.min_marker_direction_projection
        ):
            raise RuntimeError(
                "The missing-support marker centroid does "
                "not provide a sufficiently large projection "
                f"along axis {unresolved_axis}: "
                f"{marker_projection:.6f} m."
            )

        if (
            marker_direction_confidence
            < cfg.min_marker_direction_confidence
        ):
            raise RuntimeError(
                "The missing-support marker direction is "
                "ambiguous for the unresolved axis. "
                f"Direction confidence="
                f"{marker_direction_confidence:.6f}."
            )

        candidate_negative = (
            center.copy()
        )

        candidate_positive = (
            center.copy()
        )

        candidate_negative[
            unresolved_axis
        ] -= measured_half_extent

        candidate_positive[
            unresolved_axis
        ] += measured_half_extent

        negative_direction = (
            candidate_negative[unresolved_axis]
            - observed_midpoint[unresolved_axis]
        )

        positive_direction = (
            candidate_positive[unresolved_axis]
            - observed_midpoint[unresolved_axis]
        )

        negative_score = (
            marker_projection
            * negative_direction
        )

        positive_score = (
            marker_projection
            * positive_direction
        )

        center = (
            candidate_positive
            if positive_score > negative_score
            else candidate_negative
        )

        axis_status = [
            ""
            for _ in range(3)
        ]

        axis_status[resolved_axis] = (
            "midpoint_of_opposite_observed_support_sides"
        )

        axis_status[unresolved_axis] = (
            "measured_other_horizontal_half_extent_"
            "with_missing_support_marker_direction"
        )


    axis_status[cfg.up_axis] = (
        "midpoint_between_table_surface_and_highest_initial_marker"
    )

    diagnostics = {
        "geometry_mode": geometry_mode,
        "missing_support_name": (
            missing_support_name
        ),
        "observed_support_names": [
            dice_names[index]
            for index in observed_indices
        ],
        "used_missing_support_markers": (
            used_marker_names
        ),
        "missing_support_marker_references": (
            marker_references
        ),
        "missing_support_marker_centroid": (
            marker_centroid.tolist()
        ),
        "observed_support_midpoint": (
            observed_midpoint.tolist()
        ),
        "horizontal_axes": horizontal_axes,
        "horizontal_separation": (
            separation.tolist()
        ),
        "horizontal_axis_ratio": (
            axis_ratio
        ),
        "resolved_horizontal_axis": (
            resolved_axis
        ),
        "unresolved_horizontal_axis": (
            unresolved_axis
        ),
        "measured_horizontal_half_extents": {
            str(first_axis): float(
                half_extent[first_axis]
            ),
            str(second_axis): float(
                half_extent[second_axis]
            ),
        },
        "marker_direction": (
            marker_direction.tolist()
        ),
        "marker_direction_projection": (
            marker_projection
        ),
        "marker_direction_confidence": (
            marker_direction_confidence
        ),
        "candidate_negative": (
            None
            if candidate_negative is None
            else candidate_negative.tolist()
        ),
        "candidate_positive": (
            None
            if candidate_positive is None
            else candidate_positive.tolist()
        ),
        "candidate_negative_score": (
            negative_score
        ),
        "candidate_positive_score": (
            positive_score
        ),
        "axis_status": axis_status,
    }

    print("\nOne-missing-support fallback")
    print("----------------------------")
    print(
        f"Missing support: "
        f"{missing_support_name}"
    )
    print(
        "Observed supports: "
        f"{diagnostics['observed_support_names']}"
    )
    print(
        "Markers used: "
        f"{used_marker_names}"
    )
    print(
        "Geometry mode: "
        f"{geometry_mode}"
    )
    print(
        "Horizontal separation: "
        f"{np.round(separation[horizontal_axes], 6)} m"
    )
    print(
        "Horizontal axis ratio: "
        f"{axis_ratio:.6f}"
    )
    print(
        "Measured horizontal half-extents: "
        f"{np.round(half_extent[horizontal_axes], 6)} m"
    )

    if geometry_mode == "diagonal_observed_supports":
        print(
            "Both horizontal centre coordinates are "
            "the midpoint of the observed supports."
        )
        print(
            "Missing-support markers are diagnostic only; "
            "no horizontal direction correction is needed."
        )
    else:
        print(
            f"Resolved horizontal axis: "
            f"{resolved_axis}"
        )
        print(
            f"Unresolved horizontal axis: "
            f"{unresolved_axis}"
        )
        print(
            "Marker direction projection: "
            f"{marker_projection:.6f} m"
        )
        print(
            "Marker direction confidence: "
            f"{marker_direction_confidence:.6f}"
        )

    print(
        "Selected centre: "
        f"{np.round(center, 6)}"
    )

    return (
        center,
        half_extent,
        used_marker_names,
        diagnostics,
    )


def _json_vector(
    vector: np.ndarray,
) -> list[float | None]:
    return [
        None
        if not np.isfinite(value)
        else float(value)
        for value in vector
    ]


def _json_matrix(
    matrix: np.ndarray,
) -> list[list[float | None]]:
    return [
        _json_vector(row)
        for row in matrix
    ]


def main(
    cfg: Config,
) -> None:
    if cfg.initial_frames < 1:
        raise ValueError(
            "initial_frames must be at least 1."
        )

    if cfg.min_initial_valid_frames < 1:
        raise ValueError(
            "min_initial_valid_frames must be at least 1."
        )

    if cfg.cube_side <= 0.0:
        raise ValueError(
            f"cube_side must be positive, "
            f"got {cfg.cube_side}."
        )

    if cfg.up_axis not in {0, 1, 2}:
        raise ValueError(
            f"up_axis must be 0, 1 or 2, "
            f"got {cfg.up_axis}."
        )

    data = _load_data(
        cfg.csv,
        header_rows=7,
    )
    dice_rigid_body_columns = _find_position_columns(
            csv_path=cfg.csv,
            point_type="Rigid Body",
            prefix=cfg.rigid_body_prefix,
        )
    
    if len(dice_rigid_body_columns) < 3:
        raise RuntimeError(
            f"Expected at least three rigid bodies with prefix "
            f"{cfg.rigid_body_prefix!r}, found "
            f"{len(dice_rigid_body_columns)}."
        )

    all_dice_marker_columns = _find_position_columns(
    csv_path=cfg.csv,
    point_type="Marker",
    prefix=cfg.rigid_body_prefix,
)

    if not all_dice_marker_columns:
        raise RuntimeError(
            f"No labelled raw markers were found with prefix "
            f"{cfg.rigid_body_prefix!r}."
        )
    
    

    table_columns = _find_position_columns(
        csv_path=cfg.csv,
        point_type="Rigid Body",
        exact_names=[cfg.table_name],
    )

    if cfg.table_name not in table_columns:
        raise RuntimeError(
            f"Table rigid body {cfg.table_name!r} "
            f"was not found."
        )

    table_names, table_positions = (
        _extract_positions(
            data,
            table_columns,
        )
    )

    table_positions = (
        _invalidate_zero_positions(
            table_positions,
            tolerance=cfg.zero_position_tolerance,
        )
    )

    (
        table_reference,
        table_valid_counts,
        table_frame_count,
    ) = _reference_statistics(
        positions=table_positions,
        names=table_names,
        initial_frames=cfg.initial_frames,
        label="Table",
    )

    if (
        table_valid_counts[0]
        < cfg.min_initial_valid_frames
    ):
        raise RuntimeError(
            f"Table {cfg.table_name!r} has only "
            f"{int(table_valid_counts[0])} valid initial "
            f"samples; at least "
            f"{cfg.min_initial_valid_frames} are required."
        )

    table_ref = table_reference[0]

    table_rigid_body_z = float(
        table_ref[cfg.up_axis]
    )

    table_surface_z = (
        table_rigid_body_z
        + cfg.table_surface_offset
    )

    (
    top_marker_name,
    top_marker_reference,
    initial_dice_marker_references,
    ) = _initial_top_marker(
        data=data,
        columns=all_dice_marker_columns,
        initial_frames=cfg.initial_frames,
        up_axis=cfg.up_axis,
        zero_tolerance=cfg.zero_position_tolerance,
    )

    top_marker_z = float(
        top_marker_reference[cfg.up_axis]
    )

    marker_derived_height = (
        top_marker_z
        - table_surface_z
    )

    if marker_derived_height <= 0.0:
        raise RuntimeError(
            "The highest initial dice marker is not above "
            "the estimated table surface. "
            f"top_marker_z={top_marker_z:.6f} m, "
            f"table_surface_z={table_surface_z:.6f} m."
        )

    nominal_cube_top_z = (
        table_surface_z
        + cfg.cube_side
    )

    top_marker_above_nominal_cube_top = (
        top_marker_z
        - nominal_cube_top_z
    )

    marker_derived_half_extent_z = (
        0.5 * cfg.cube_side
    )

    marker_derived_center_z = (
        table_surface_z
        + marker_derived_half_extent_z
    )

    print("\nMarker-derived vertical geometry")
    print("--------------------------------")
    print(
        f"Highest initial marker: {top_marker_name}"
    )
    print(
        "Highest marker reference: "
        f"{np.round(top_marker_reference, 6)}"
    )
    print(
        f"Table surface Z:          "
        f"{table_surface_z:.6f} m"
    )
    print(
        f"Highest-marker height:    "
        f"{marker_derived_height:.6f} m"
    )
    print(
        f"Nominal cube side:        "
        f"{cfg.cube_side:.6f} m"
    )
    print(
        f"Marker above cube top:    "
        f"{top_marker_above_nominal_cube_top:.6f} m"
    )
    print(
        f"Selected half Z:          "
        f"{marker_derived_half_extent_z:.6f} m"
    )
    print(
        f"Selected centre Z:        "
        f"{marker_derived_center_z:.6f} m"
    )


    dice_names, dice_positions = (
        _extract_positions(
            data,
            dice_rigid_body_columns,
        )
    )

    dice_positions = (
        _invalidate_zero_positions(
            dice_positions,
            tolerance=cfg.zero_position_tolerance,
        )
    )

    (
        reference_points,
        dice_valid_counts,
        dice_frame_count,
    ) = _reference_statistics(
        positions=dice_positions,
        names=dice_names,
        initial_frames=cfg.initial_frames,
        label="Dice support",
    )

    observed_mask = (
        dice_valid_counts
        >= cfg.min_initial_valid_frames
    )

    observed_indices = np.flatnonzero(
        observed_mask
    )

    missing_indices = np.flatnonzero(
        ~observed_mask
    )

    print("\nSupport classification")
    print("----------------------")

    for name, count, observed in zip(
        dice_names,
        dice_valid_counts,
        observed_mask,
    ):
        status = (
            "observed"
            if observed
            else "missing"
        )

        print(
            f"{name}: {status}, "
            f"{int(count)}/{dice_frame_count}"
        )

    if len(missing_indices) > 1:
        raise RuntimeError(
            "Automatic centre calibration supports at "
            "most one missing rigid-body support. "
            f"Missing supports: "
            f"{[dice_names[i] for i in missing_indices]}."
        )

    full_support_result: dict | None = None
    candidates: list[dict] = []
    missing_support_diagnostics: dict | None = None

    if len(missing_indices) == 0:
        (
            full_support_result,
            candidates,
        ) = _full_support_center(
            reference_points=reference_points,
            names=dice_names,
            unresolved_axis_penalty=(
                cfg.unresolved_axis_penalty
            ),
        )

        center_from_support_geometry = (
            full_support_result[
                "center"
            ].copy()
        )

        half_extent = (
            full_support_result[
                "half_extent"
            ].copy()
        )

        final_center_ref = (
            center_from_support_geometry.copy()
        )

        final_center_ref[cfg.up_axis] = (
            marker_derived_center_z
        )

        half_extent[cfg.up_axis] = (
            marker_derived_half_extent_z
        )

        center_ref_source = (
            "three_support_horizontal_geometry_"
            "with_table_and_top_marker_height"
        )

        axis_status = list(
            full_support_result["axis_status"]
        )

        axis_status[cfg.up_axis] = (
            "midpoint_between_table_surface_"
            "and_highest_initial_marker"
        )

        assignment_signs = (
            full_support_result[
                "signs"
            ]
            .astype(int)
            .tolist()
        )

        axis_status = (
            full_support_result[
                "axis_status"
            ]
        )

        score = float(
            full_support_result[
                "score"
            ]
        )

        rms_error = float(
            full_support_result[
                "rms_error"
            ]
        )

        cube_consistency = float(
            full_support_result[
                "cube_consistency"
            ]
        )

        penalty = float(
            full_support_result[
                "penalty"
            ]
        )

        predicted_points = (
            full_support_result[
                "predicted_points"
            ]
        )

        residual_vectors = (
            full_support_result[
                "residual_vectors"
            ]
        )

        residual_norms = (
            full_support_result[
                "residual_norms"
            ]
        )

    else:
        missing_index = int(
            missing_indices[0]
        )

        (
            final_center_ref,
            half_extent,
            _,
            missing_support_diagnostics,
        ) = _one_missing_support_center(
            data=data,
            csv_path=cfg.csv,
            dice_names=dice_names,
            reference_points=reference_points,
            observed_indices=observed_indices,
            missing_index=missing_index,
            table_surface_z=table_surface_z,
            center_z=marker_derived_center_z,
            half_extent_z=marker_derived_half_extent_z,
            cfg=cfg,
        )

        center_from_support_geometry = (
            final_center_ref.copy()
        )

        center_ref_source = (
            "two_support_measured_extent_"
            "missing_support_marker_direction_"
            "table_height"
        )

        assignment_signs = None

        horizontal_axes = [
            axis
            for axis in range(3)
            if axis != cfg.up_axis
        ]

        axis_status = list(
            missing_support_diagnostics[
                "axis_status"
            ]
        )

        score = None
        rms_error = None
        cube_consistency = float(
            np.std(
                half_extent[
                    horizontal_axes
                ]
            )
        )
        penalty = None
        predicted_points = None
        residual_vectors = None
        residual_norms = None

    observed_reference_points = (
        reference_points[
            observed_indices
        ]
    )

    tracked_centroid_ref = np.mean(
        observed_reference_points,
        axis=0,
    )

    final_offset_ref = (
        final_center_ref
        - tracked_centroid_ref
    )

    nominal_cube_size_center = (
        center_from_support_geometry.copy()
    )

    nominal_cube_size_center[cfg.up_axis] = (
        table_surface_z
        + 0.5 * cfg.cube_side
    )

    nominal_minus_selected_center = (
        nominal_cube_size_center
        - final_center_ref
    )

    print("\nInitial support positions")
    print("-------------------------")

    for name, point in zip(
        dice_names,
        reference_points,
    ):
        print(
            f"{name}: "
            f"{np.round(point, 6)}"
        )

    print("\nFinal centre")
    print("------------")
    print(
        "Centre: "
        f"{np.round(final_center_ref, 6)}"
    )
    print(
        "Source: "
        f"{center_ref_source}"
    )
    print(
        "Estimated half extents: "
        f"{np.round(half_extent, 6)}"
    )
    print(
        "Observed-support centroid: "
        f"{np.round(tracked_centroid_ref, 6)}"
    )
    print(
        "Centre minus observed-support centroid: "
        f"{np.round(final_offset_ref, 6)}"
    )

    if (
        cfg.verbose
        and candidates
    ):
        print("\nTop 10 candidate scores")
        print("-----------------------")

        for index, candidate in enumerate(
            candidates[:10]
        ):
            print(
                f"{index:02d}: "
                f"score={candidate['score']:.6f}, "
                f"rms={candidate['rms_error']:.6f}, "
                f"half_extent="
                f"{np.round(candidate['half_extent'], 6)}, "
                f"center="
                f"{np.round(candidate['center'], 6)}"
            )

    output = {
        "status": "ok",
        "csv": cfg.csv,
        "initial_frames_requested": (
            cfg.initial_frames
        ),
        "initial_frames_used": (
            dice_frame_count
        ),
        "min_initial_valid_frames": (
            cfg.min_initial_valid_frames
        ),
        "rigid_body_prefix": (
            cfg.rigid_body_prefix
        ),
        "table_name": cfg.table_name,
        "up_axis": cfg.up_axis,
        "cube_side": cfg.cube_side,
        "zero_position_tolerance": (
            cfg.zero_position_tolerance
        ),
        "dice_names": dice_names,
        "dice_initial_valid_counts": {
            name: int(count)
            for name, count in zip(
                dice_names,
                dice_valid_counts,
            )
        },
        "observed_support_names": [
            dice_names[index]
            for index in observed_indices
        ],
        "missing_support_names": [
            dice_names[index]
            for index in missing_indices
        ],
        "P_ref": _json_matrix(
            reference_points
        ),
        "tracked_centroid_ref": (
            tracked_centroid_ref.tolist()
        ),
        "table_ref": (
            table_ref.tolist()
        ),
        "table_initial_frames_used": (
            table_frame_count
        ),
        "table_initial_valid_counts": {
            cfg.table_name: int(
                table_valid_counts[0]
            )
        },
        "table_rigid_body_z": (
            table_rigid_body_z
        ),
        "table_surface_offset": (
            cfg.table_surface_offset
        ),
        "table_surface_z": (
            table_surface_z
        ),
        "center_from_support_geometry": (
            center_from_support_geometry.tolist()
        ),
                "nominal_cube_size_center": (
            nominal_cube_size_center.tolist()
        ),
        "nominal_minus_selected_center": (
            nominal_minus_selected_center.tolist()
        ),
        "nominal_minus_selected_center_z": float(
            nominal_minus_selected_center[
                cfg.up_axis
            ]
        ),
        "top_marker_name": top_marker_name,
        "top_marker_reference": (
            top_marker_reference.tolist()
        ),
        "marker_derived_height": float(
            marker_derived_height
        ),
        "marker_derived_half_extent_z": float(
            marker_derived_half_extent_z
        ),
        "marker_derived_center_z": float(
            marker_derived_center_z
        ),
        "initial_dice_marker_references": (
            initial_dice_marker_references
        ),
        "true_center_ref": (
            final_center_ref.tolist()
        ),
        "center_ref_source": (
            center_ref_source
        ),
        "half_extent": (
            half_extent.tolist()
        ),
        "offset_ref": (
            final_offset_ref.tolist()
        ),
        "offset_ref_definition": (
            "true_center_ref minus centroid of observed "
            "initial rigid-body supports"
        ),
        "assignment_signs": (
            assignment_signs
        ),
        "axis_status": axis_status,
        "support_model_predicted_points": (
            None
            if predicted_points is None
            else predicted_points.tolist()
        ),
        "support_model_residual_vectors": (
            None
            if residual_vectors is None
            else residual_vectors.tolist()
        ),
        "support_model_residual_norms": (
            None
            if residual_norms is None
            else residual_norms.tolist()
        ),
        "score": score,
        "rms_error": rms_error,
        "cube_consistency": (
            cube_consistency
        ),
        "penalty": penalty,
        "missing_support_diagnostics": (
            missing_support_diagnostics
        ),
    }

    output_path = Path(
        cfg.output_json
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
            allow_nan=False,
        )
    )

    print(
        f"\nSaved calibration JSON to: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main(
        tyro.cli(Config)
    )