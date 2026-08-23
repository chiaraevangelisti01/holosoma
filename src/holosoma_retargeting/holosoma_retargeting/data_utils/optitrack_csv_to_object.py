"""Convert an OptiTrack/Motive CSV export into an object-pose trajectory.

Primary estimator:
    Support-balanced robust Kabsch using all selected points.

Independent comparison:
    Estimate each support pose from its own raw markers, propagate the
    calibrated cube pose from each support, and robustly fuse predictions.

Output pose format:
    (T, 7) = [qw, qx, qy, qz, x, y, z]

Recommended raw-marker usage:

    python optitrack_csv_to_object.py \
        --csv Traj1_fists.csv \
        --output Traj1_fists_object.npy \
        --point-type "Marker" \
        --point-prefix "Dice corner" \
        --center-calib-json Traj1_center_offset.json \
        --downsample 1 \
        --debug
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp


@dataclass
class Config:
    csv: str
    output: str

    point_type: str = "Marker"
    point_prefix: str = "Dice corner"

    downsample: int = 1
    yup_to_zup: bool = False

    center_offset: tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )
    center_calib_json: str | None = None

    initial_center_frames: int = 60
    min_reference_samples: int = 5
    header_rows: int = 7

    min_visible_points: int = 6
    min_represented_supports: int = 2

    robust_iterations: int = 4
    robust_tuning_constant: float = 4.685
    robust_scale_floor: float = 0.001
    hard_rejection_threshold: float = 0.020
    minimum_effective_weight: float = 0.02

    min_geometry_ratio: float = 0.05
    min_geometry_spread: float = 0.02

    use_reference_reliability: bool = True
    reliability_noise_floor: float = 0.0005
    reliability_min: float = 0.1
    reliability_max: float = 1.0

    enable_support_fusion: bool = True
    min_support_markers: int = 3
    support_fusion_translation_scale: float = 0.010
    support_fusion_rotation_scale_deg: float = 5.0

    max_interpolation_gap: int = 15

    cube_side_length: float | None = None

    debug: bool = False
    debug_worst_frames: int = 15


def _read_header(
    csv_path: str,
) -> list[list[str]]:
    rows: list[list[str]] = []

    with open(csv_path, newline="") as file:
        reader = csv.reader(file)

        for index, row in enumerate(reader):
            rows.append(row)

            if index >= 6:
                break

    if len(rows) < 7:
        raise RuntimeError(
            f"Expected at least 7 header rows, found {len(rows)}."
        )

    return rows


def _print_available_types_and_examples(
    csv_path: str,
    max_examples_per_type: int = 8,
) -> None:
    rows = _read_header(csv_path)

    type_row = rows[2]
    name_row = rows[3]

    found: dict[str, list[str]] = {}

    for point_type, name in zip(type_row, name_row):
        point_type = point_type.strip()
        name = name.strip()

        if not point_type or not name:
            continue

        names = found.setdefault(point_type, [])

        if (
            name not in names
            and len(names) < max_examples_per_type
        ):
            names.append(name)

    print("\nCSV data types")
    print("--------------")

    for point_type in sorted(found):
        print(f"{point_type!r}: {found[point_type]}")


def _find_position_columns(
    csv_path: str,
    point_type: str,
    prefix: str,
) -> dict[str, tuple[int, int, int]]:
    rows = _read_header(csv_path)

    type_row = rows[2]
    name_row = rows[3]
    channel_row = rows[5]
    axis_row = rows[6]

    n_columns = min(
        len(type_row),
        len(name_row),
        len(channel_row),
        len(axis_row),
    )

    grouped: dict[str, dict[str, int]] = {}

    for column in range(n_columns):
        current_type = type_row[column].strip()
        name = name_row[column].strip()
        channel = channel_row[column].strip()
        axis = axis_row[column].strip()

        if current_type != point_type:
            continue

        if not name.startswith(prefix):
            continue

        if channel != "Position":
            continue

        if axis not in {"X", "Y", "Z"}:
            continue

        grouped.setdefault(name, {})[axis] = column

    output: dict[str, tuple[int, int, int]] = {}

    for name, axes in grouped.items():
        if {"X", "Y", "Z"}.issubset(axes):
            output[name] = (
                axes["X"],
                axes["Y"],
                axes["Z"],
            )

    if not output:
        _print_available_types_and_examples(csv_path)

        raise RuntimeError(
            f"No position channels found for "
            f"point_type={point_type!r}, prefix={prefix!r}."
        )

    return output


def _load_data(
    csv_path: str,
    header_rows: int,
) -> np.ndarray:
    rows: list[list[float]] = []
    expected_columns: int | None = None

    with open(csv_path, newline="") as file:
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
                    f"Inconsistent row length at line "
                    f"{line_index + 1}: expected "
                    f"{expected_columns}, got {len(row)}."
                )

            values: list[float] = []

            for value in row:
                value = value.strip()

                if value == "" or value.lower() == "nan":
                    values.append(np.nan)
                else:
                    values.append(float(value))

            rows.append(values)

    if not rows:
        raise RuntimeError("No numeric rows found.")

    return np.asarray(rows, dtype=float)


def _yup_to_zup_points(
    points: np.ndarray,
) -> np.ndarray:
    return np.stack(
        [
            points[..., 0],
            points[..., 2],
            -points[..., 1],
        ],
        axis=-1,
    )


def _load_true_center_ref_from_json(
    path: str,
) -> tuple[np.ndarray, dict]:
    with open(path, "r") as file:
        calibration = json.load(file)

    if calibration.get("status") != "ok":
        raise RuntimeError(
            "Calibration status is not ok: "
            f"{calibration.get('status')}"
        )

    if "true_center_ref" not in calibration:
        raise RuntimeError(
            f"Calibration JSON does not contain "
            f"'true_center_ref': {path}"
        )

    center = np.asarray(
        calibration["true_center_ref"],
        dtype=float,
    )

    if center.shape != (3,):
        raise RuntimeError(
            f"true_center_ref must have shape (3,), "
            f"got {center.shape}."
        )

    return center, calibration


def _support_name(
    point_name: str,
) -> str:
    if ":Marker" in point_name:
        return point_name.split(":Marker", 1)[0].strip()

    return point_name


def _support_ids_from_names(
    names: list[str],
) -> tuple[list[str], np.ndarray]:
    support_names = [
        _support_name(name)
        for name in names
    ]

    unique_names: list[str] = []

    for name in support_names:
        if name not in unique_names:
            unique_names.append(name)

    support_ids = np.asarray(
        [
            unique_names.index(name)
            for name in support_names
        ],
        dtype=int,
    )

    return unique_names, support_ids


def _construct_reference(
    points: np.ndarray,
    names: list[str],
    initial_frames: int,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n0 = min(initial_frames, points.shape[0])

    reference = np.full(
        (points.shape[1], 3),
        np.nan,
    )

    valid_counts = np.zeros(
        points.shape[1],
        dtype=int,
    )

    static_noise = np.full(
        points.shape[1],
        np.nan,
    )

    for point_index, name in enumerate(names):
        samples = points[
            :n0,
            point_index,
            :,
        ]

        valid = np.isfinite(samples).all(axis=1)
        count = int(valid.sum())

        valid_counts[point_index] = count

        if count < min_samples:
            continue

        valid_samples = samples[valid]

        reference[point_index] = np.median(
            valid_samples,
            axis=0,
        )

        deviations = np.linalg.norm(
            valid_samples
            - reference[point_index],
            axis=1,
        )

        static_noise[point_index] = float(
            np.median(deviations)
        )

    return reference, valid_counts, static_noise


def _baseline_reliability(
    static_noise: np.ndarray,
    noise_floor: float,
    minimum: float,
    maximum: float,
) -> np.ndarray:
    denominator = np.maximum(
        static_noise,
        noise_floor,
    )

    reliability = (
        noise_floor / denominator
    ) ** 2

    reliability = np.clip(
        reliability,
        minimum,
        maximum,
    )

    reliability[~np.isfinite(reliability)] = minimum

    return reliability


def _normalise_weights_by_support(
    weights: np.ndarray,
    support_ids: np.ndarray,
) -> np.ndarray:
    output = np.asarray(
        weights,
        dtype=float,
    ).copy()

    for support_id in np.unique(support_ids):
        mask = (
            support_ids == support_id
        ) & (output > 0.0)

        total = float(output[mask].sum())

        if total > 0.0:
            output[mask] /= total

    return output


def _weighted_geometry_singular_values(
    reference: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    positive = weights > 0.0

    if positive.sum() < 3:
        return np.asarray(
            [np.nan, np.nan, np.nan],
            dtype=float,
        )

    selected_reference = reference[positive]
    selected_weights = weights[positive]

    selected_weights = (
        selected_weights
        / selected_weights.sum()
    )

    mean = np.sum(
        selected_reference
        * selected_weights[:, None],
        axis=0,
    )

    centered = (
        selected_reference - mean
    ) * np.sqrt(selected_weights[:, None])

    singular_values = np.linalg.svd(
        centered,
        compute_uv=False,
    )

    output = np.zeros(3, dtype=float)
    output[: len(singular_values)] = singular_values

    return output


def _geometry_is_acceptable(
    singular_values: np.ndarray,
    min_ratio: float,
    min_spread: float,
) -> bool:
    if not np.isfinite(singular_values[:2]).all():
        return False

    if singular_values[0] < min_spread:
        return False

    ratio = (
        singular_values[1]
        / singular_values[0]
    )

    return bool(ratio >= min_ratio)


def _weighted_kabsch_transform(
    reference: np.ndarray,
    current: np.ndarray,
    weights: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    if reference.shape != current.shape:
        raise ValueError(
            f"Shape mismatch: {reference.shape} "
            f"versus {current.shape}."
        )

    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError(
            f"Expected shape (N, 3), got {reference.shape}."
        )

    weights = np.asarray(
        weights,
        dtype=float,
    )

    usable = (
        np.isfinite(reference).all(axis=1)
        & np.isfinite(current).all(axis=1)
        & np.isfinite(weights)
        & (weights > 0.0)
    )

    if usable.sum() < 3:
        raise ValueError(
            "Weighted Kabsch requires at least 3 usable points."
        )

    reference_used = reference[usable]
    current_used = current[usable]
    weights_used = weights[usable]

    weights_used = (
        weights_used
        / weights_used.sum()
    )

    reference_mean = np.sum(
        reference_used
        * weights_used[:, None],
        axis=0,
    )

    current_mean = np.sum(
        current_used
        * weights_used[:, None],
        axis=0,
    )

    reference_centered = (
        reference_used - reference_mean
    )

    current_centered = (
        current_used - current_mean
    )

    covariance = (
        reference_centered.T
        @ (
            current_centered
            * weights_used[:, None]
        )
    )

    u, _, vt = np.linalg.svd(covariance)

    correction = np.eye(3)

    if np.linalg.det(vt.T @ u.T) < 0.0:
        correction[-1, -1] = -1.0

    rotation = (
        vt.T
        @ correction
        @ u.T
    )

    translation = (
        current_mean
        - rotation @ reference_mean
    )

    predicted = (
        rotation @ reference.T
    ).T + translation

    residual = np.linalg.norm(
        current - predicted,
        axis=1,
    )

    residual[~np.isfinite(current).all(axis=1)] = np.nan

    return rotation, translation, residual


def _robust_scale(
    residual: np.ndarray,
    floor: float,
) -> float:
    finite = residual[np.isfinite(residual)]

    if len(finite) == 0:
        return floor

    median = float(np.median(finite))

    mad = float(
        np.median(
            np.abs(finite - median)
        )
    )

    scale = 1.4826 * mad

    return max(
        scale,
        floor,
    )


def _tukey_weights(
    residual: np.ndarray,
    scale: float,
    tuning_constant: float,
) -> np.ndarray:
    cutoff = (
        tuning_constant * scale
    )

    if cutoff <= 0.0:
        return np.ones_like(residual)

    normalised = residual / cutoff

    weights = np.zeros_like(
        residual,
        dtype=float,
    )

    inside = (
        np.isfinite(normalised)
        & (np.abs(normalised) < 1.0)
    )

    weights[inside] = (
        1.0 - normalised[inside] ** 2
    ) ** 2

    return weights


def _robust_global_fit(
    reference: np.ndarray,
    current: np.ndarray,
    visible: np.ndarray,
    base_reliability: np.ndarray,
    support_ids: np.ndarray,
    cfg: Config,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
] | None:
    if visible.sum() < cfg.min_visible_points:
        return None

    represented_supports = np.unique(
        support_ids[visible]
    )

    if len(represented_supports) < cfg.min_represented_supports:
        return None

    weights = np.zeros(
        len(reference),
        dtype=float,
    )

    weights[visible] = base_reliability[visible]

    weights = _normalise_weights_by_support(
        weights,
        support_ids,
    )

    rotation = None
    translation = None
    residual = None

    for _ in range(cfg.robust_iterations):
        effective = (
            weights
            >= cfg.minimum_effective_weight
        )

        if effective.sum() < cfg.min_visible_points:
            return None

        if (
            len(np.unique(support_ids[effective]))
            < cfg.min_represented_supports
        ):
            return None

        singular_values = (
            _weighted_geometry_singular_values(
                reference,
                weights,
            )
        )

        if not _geometry_is_acceptable(
            singular_values,
            cfg.min_geometry_ratio,
            cfg.min_geometry_spread,
        ):
            return None

        try:
            (
                rotation,
                translation,
                residual,
            ) = _weighted_kabsch_transform(
                reference,
                current,
                weights,
            )
        except (
            ValueError,
            np.linalg.LinAlgError,
        ):
            return None

        scale = _robust_scale(
            residual[visible],
            cfg.robust_scale_floor,
        )

        robust_weights = _tukey_weights(
            residual,
            scale,
            cfg.robust_tuning_constant,
        )

        if cfg.hard_rejection_threshold > 0.0:
            robust_weights[
                residual
                > cfg.hard_rejection_threshold
            ] = 0.0

        new_weights = np.zeros_like(weights)

        new_weights[visible] = (
            base_reliability[visible]
            * robust_weights[visible]
        )

        new_weights = _normalise_weights_by_support(
            new_weights,
            support_ids,
        )

        if np.allclose(
            new_weights,
            weights,
            atol=1e-4,
            rtol=1e-3,
        ):
            weights = new_weights
            break

        weights = new_weights

    effective = (
        weights >= cfg.minimum_effective_weight
    )

    if effective.sum() < cfg.min_visible_points:
        return None

    if (
        len(np.unique(support_ids[effective]))
        < cfg.min_represented_supports
    ):
        return None

    singular_values = _weighted_geometry_singular_values(
        reference,
        weights,
    )

    if not _geometry_is_acceptable(
        singular_values,
        cfg.min_geometry_ratio,
        cfg.min_geometry_spread,
    ):
        return None

    try:
        (
            rotation,
            translation,
            residual,
        ) = _weighted_kabsch_transform(
            reference,
            current,
            weights,
        )
    except (
        ValueError,
        np.linalg.LinAlgError,
    ):
        return None

    return (
        rotation,
        translation,
        residual,
        weights,
        singular_values,
    )


def _fit_single_support(
    reference: np.ndarray,
    current: np.ndarray,
    visible: np.ndarray,
    reliability: np.ndarray,
    cfg: Config,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
] | None:
    if visible.sum() < cfg.min_support_markers:
        return None

    weights = np.zeros(
        len(reference),
        dtype=float,
    )

    weights[visible] = reliability[visible]

    rotation = None
    translation = None
    residual = None

    for _ in range(cfg.robust_iterations):
        effective = (
            weights
            >= cfg.minimum_effective_weight
        )

        if effective.sum() < cfg.min_support_markers:
            return None

        singular_values = (
            _weighted_geometry_singular_values(
                reference,
                weights,
            )
        )

        if not _geometry_is_acceptable(
            singular_values,
            cfg.min_geometry_ratio,
            cfg.min_geometry_spread,
        ):
            return None

        try:
            (
                rotation,
                translation,
                residual,
            ) = _weighted_kabsch_transform(
                reference,
                current,
                weights,
            )
        except (
            ValueError,
            np.linalg.LinAlgError,
        ):
            return None

        scale = _robust_scale(
            residual[visible],
            cfg.robust_scale_floor,
        )

        robust_weights = _tukey_weights(
            residual,
            scale,
            cfg.robust_tuning_constant,
        )

        if cfg.hard_rejection_threshold > 0.0:
            robust_weights[
                residual
                > cfg.hard_rejection_threshold
            ] = 0.0

        new_weights = np.zeros_like(weights)

        new_weights[visible] = (
            reliability[visible]
            * robust_weights[visible]
        )

        total = new_weights.sum()

        if total > 0.0:
            new_weights /= total

        if np.allclose(
            new_weights,
            weights,
            atol=1e-4,
            rtol=1e-3,
        ):
            weights = new_weights
            break

        weights = new_weights

    effective = (
        weights >= cfg.minimum_effective_weight
    )

    if effective.sum() < cfg.min_support_markers:
        return None

    try:
        (
            rotation,
            translation,
            residual,
        ) = _weighted_kabsch_transform(
            reference,
            current,
            weights,
        )
    except (
        ValueError,
        np.linalg.LinAlgError,
    ):
        return None

    return (
        rotation,
        translation,
        residual,
        weights,
    )


def _weighted_rotation_mean(
    rotations: list[np.ndarray],
    weights: np.ndarray,
) -> np.ndarray:
    quaternions = R.from_matrix(
        np.stack(rotations)
    ).as_quat()

    reference_quaternion = quaternions[0]

    for index in range(len(quaternions)):
        if (
            np.dot(
                quaternions[index],
                reference_quaternion,
            )
            < 0.0
        ):
            quaternions[index] *= -1.0

    accumulator = np.zeros(
        (4, 4),
        dtype=float,
    )

    normalised_weights = (
        weights / weights.sum()
    )

    for quaternion, weight in zip(
        quaternions,
        normalised_weights,
    ):
        accumulator += (
            weight
            * np.outer(
                quaternion,
                quaternion,
            )
        )

    eigenvalues, eigenvectors = np.linalg.eigh(
        accumulator
    )

    mean_quaternion = eigenvectors[
        :,
        np.argmax(eigenvalues),
    ]

    if mean_quaternion[3] < 0.0:
        mean_quaternion *= -1.0

    mean_quaternion /= np.linalg.norm(
        mean_quaternion
    )

    return R.from_quat(
        mean_quaternion
    ).as_matrix()


def _rotation_difference_degrees(
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    relative = (
        first @ second.T
    )

    return float(
        np.degrees(
            R.from_matrix(relative).magnitude()
        )
    )


def _robust_support_fusion(
    support_rotations: list[np.ndarray],
    support_centers: list[np.ndarray],
    support_quality: np.ndarray,
    cfg: Config,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
] | None:
    if len(support_centers) < cfg.min_represented_supports:
        return None

    centers = np.stack(
        support_centers,
    )

    quality = np.asarray(
        support_quality,
        dtype=float,
    )

    quality = np.clip(
        quality,
        1e-6,
        None,
    )

    center = np.average(
        centers,
        axis=0,
        weights=quality,
    )

    rotation = _weighted_rotation_mean(
        support_rotations,
        quality,
    )

    weights = quality.copy()

    for _ in range(3):
        translation_disagreement = np.linalg.norm(
            centers - center,
            axis=1,
        )

        rotation_disagreement = np.asarray(
            [
                _rotation_difference_degrees(
                    support_rotation,
                    rotation,
                )
                for support_rotation
                in support_rotations
            ],
            dtype=float,
        )

        translation_weights = 1.0 / (
            1.0
            + (
                translation_disagreement
                / cfg.support_fusion_translation_scale
            ) ** 2
        )

        rotation_weights = 1.0 / (
            1.0
            + (
                rotation_disagreement
                / cfg.support_fusion_rotation_scale_deg
            ) ** 2
        )

        weights = (
            quality
            * translation_weights
            * rotation_weights
        )

        if weights.sum() <= 0.0:
            return None

        center = np.average(
            centers,
            axis=0,
            weights=weights,
        )

        rotation = _weighted_rotation_mean(
            support_rotations,
            weights,
        )

    return rotation, center, weights


def _reference_geometry_report(
    reference: np.ndarray,
) -> None:
    centered = (
        reference
        - reference.mean(axis=0)
    )

    singular_values = np.linalg.svd(
        centered,
        compute_uv=False,
    )

    print("\nReference geometry")
    print("------------------")
    print(f"number of points: {len(reference)}")
    print(
        "singular values: "
        f"{np.round(singular_values, 8)}"
    )

    if singular_values[0] > 0.0:
        print(
            "s[1] / s[0]: "
            f"{singular_values[1] / singular_values[0]:.6f}"
        )

        if len(singular_values) >= 3:
            print(
                "s[2] / s[0]: "
                f"{singular_values[2] / singular_values[0]:.6f}"
            )


def _build_pair_list(
    n_points: int,
) -> np.ndarray:
    pairs = [
        (first, second)
        for first in range(n_points)
        for second in range(
            first + 1,
            n_points,
        )
    ]

    return np.asarray(
        pairs,
        dtype=int,
    )


def _pairwise_distance_diagnostics(
    points: np.ndarray,
    reference: np.ndarray,
    pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_frames = points.shape[0]
    n_pairs = len(pairs)

    distances = np.full(
        (n_frames, n_pairs),
        np.nan,
    )

    changes = np.full(
        (n_frames, n_pairs),
        np.nan,
    )

    reference_distances = np.linalg.norm(
        reference[pairs[:, 0]]
        - reference[pairs[:, 1]],
        axis=1,
    )

    for pair_index, (
        first,
        second,
    ) in enumerate(pairs):
        valid = (
            np.isfinite(
                points[:, first]
            ).all(axis=1)
            & np.isfinite(
                points[:, second]
            ).all(axis=1)
        )

        distances[
            valid,
            pair_index,
        ] = np.linalg.norm(
            points[valid, first]
            - points[valid, second],
            axis=1,
        )

        changes[
            valid,
            pair_index,
        ] = (
            distances[valid, pair_index]
            - reference_distances[pair_index]
        )

    return distances, changes


def _contiguous_true_runs(
    mask: np.ndarray,
) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None

    for index, value in enumerate(mask):
        if value and start is None:
            start = index

        if (
            start is not None
            and (
                not value
                or index == len(mask) - 1
            )
        ):
            end = (
                index
                if value
                and index == len(mask) - 1
                else index - 1
            )

            runs.append(
                (start, end)
            )

            start = None

    return runs


def _interpolate_pose_gaps(
    positions: np.ndarray,
    rotations: np.ndarray,
    max_gap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    output_positions = positions.copy()
    output_rotations = rotations.copy()

    valid = (
        np.isfinite(output_positions).all(axis=1)
        & np.isfinite(
            output_rotations
        ).all(axis=(1, 2))
    )

    interpolated = np.zeros(
        len(positions),
        dtype=bool,
    )

    if valid.sum() == 0:
        raise RuntimeError(
            "No valid object-pose frames were reconstructed."
        )

    first_valid = int(
        np.flatnonzero(valid)[0]
    )

    last_valid = int(
        np.flatnonzero(valid)[-1]
    )

    if (
        first_valid != 0
        or last_valid != len(positions) - 1
    ):
        raise RuntimeError(
            "Invalid leading or trailing pose frames. "
            f"Valid range is [{first_valid}, {last_valid}]."
        )

    for start, end in _contiguous_true_runs(~valid):
        gap_length = end - start + 1

        if (
            max_gap <= 0
            or gap_length > max_gap
        ):
            raise RuntimeError(
                f"Invalid gap [{start}, {end}] has "
                f"{gap_length} frames, exceeding "
                f"max_interpolation_gap={max_gap}."
            )

        left = start - 1
        right = end + 1

        interpolation_frames = np.arange(
            start,
            end + 1,
        )

        alpha = (
            interpolation_frames - left
        ) / (right - left)

        output_positions[
            start : end + 1
        ] = (
            (1.0 - alpha[:, None])
            * output_positions[left]
            + alpha[:, None]
            * output_positions[right]
        )

        key_times = np.asarray(
            [left, right],
            dtype=float,
        )

        key_rotations = R.from_matrix(
            np.stack(
                [
                    output_rotations[left],
                    output_rotations[right],
                ]
            )
        )

        slerp = Slerp(
            key_times,
            key_rotations,
        )

        output_rotations[
            start : end + 1
        ] = slerp(
            interpolation_frames.astype(float)
        ).as_matrix()

        interpolated[
            start : end + 1
        ] = True

    return (
        output_positions,
        output_rotations,
        interpolated,
    )


def _rotation_step_degrees(
    rotations: np.ndarray,
) -> np.ndarray:
    output = np.full(
        len(rotations),
        np.nan,
    )

    for frame in range(
        1,
        len(rotations),
    ):
        output[frame] = (
            _rotation_difference_degrees(
                rotations[frame],
                rotations[frame - 1],
            )
        )

    return output


def _print_worst(
    label: str,
    values: np.ndarray,
    count: int,
    units: str,
) -> None:
    finite = np.flatnonzero(
        np.isfinite(values)
    )

    if len(finite) == 0:
        print(f"{label}: no finite values")
        return

    count = min(
        count,
        len(finite),
    )

    order = finite[
        np.argsort(values[finite])[-count:]
    ][::-1]

    formatted = ", ".join(
        f"{int(frame)}:"
        f"{values[frame]:.6f}{units}"
        for frame in order
    )

    print(f"{label}: {formatted}")


def _save_debug_plot(
    path: Path,
    visible_count: np.ndarray,
    accepted_count: np.ndarray,
    represented_support_count: np.ndarray,
    fit_rms: np.ndarray,
    fit_max: np.ndarray,
    pairwise_max_abs_change: np.ndarray,
    fitted_reference_centroid_z: np.ndarray,
    rotated_center_offset_z: np.ndarray,
    center_z: np.ndarray,
    translation_step: np.ndarray,
    rotation_step_degrees: np.ndarray,
    primary_support_translation_difference: np.ndarray,
    primary_support_rotation_difference: np.ndarray,
    interpolated: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    frames = np.arange(
        len(center_z)
    )

    fig, axes = plt.subplots(
        6,
        1,
        figsize=(16, 20),
        sharex=True,
    )

    axes[0].plot(
        frames,
        visible_count,
        label="visible markers",
    )

    axes[0].plot(
        frames,
        accepted_count,
        label="effective markers",
    )

    axes[0].plot(
        frames,
        represented_support_count,
        label="represented supports",
    )

    axes[0].set_ylabel("count")
    axes[0].set_title(
        "Robust object-pose diagnostics"
    )
    axes[0].legend()

    axes[1].plot(
        frames,
        fit_rms,
        label="robust Kabsch RMS",
    )

    axes[1].plot(
        frames,
        fit_max,
        label="robust Kabsch maximum",
    )

    axes[1].set_ylabel("residual [m]")
    axes[1].legend()

    axes[2].plot(
        frames,
        pairwise_max_abs_change,
        label="maximum |pair distance - reference|",
    )

    axes[2].set_ylabel("distance [m]")
    axes[2].legend()

    axes[3].plot(
        frames,
        fitted_reference_centroid_z,
        label="fitted marker-centroid Z",
    )

    axes[3].plot(
        frames,
        rotated_center_offset_z,
        label="rotated centroid-to-center offset Z",
    )

    axes[3].plot(
        frames,
        center_z,
        label="final center Z",
        linewidth=2.0,
    )

    axes[3].set_ylabel("Z [m]")
    axes[3].legend()

    axes[4].plot(
        frames,
        translation_step,
        label="center translation step [m]",
    )

    axes[4].plot(
        frames,
        np.deg2rad(rotation_step_degrees),
        label="rotation step [rad]",
    )

    if interpolated.any():
        axes[4].scatter(
            frames[interpolated],
            np.zeros(interpolated.sum()),
            s=12,
            label="interpolated",
        )

    axes[4].set_ylabel("frame step")
    axes[4].legend()

    axes[5].plot(
        frames,
        primary_support_translation_difference,
        label="primary vs support-fusion position [m]",
    )

    axes[5].plot(
        frames,
        np.deg2rad(
            primary_support_rotation_difference
        ),
        label="primary vs support-fusion rotation [rad]",
    )

    axes[5].set_ylabel("estimator difference")
    axes[5].set_xlabel(
        "original frame index"
    )
    axes[5].legend()

    fig.tight_layout()
    fig.savefig(
        path,
        dpi=160,
    )

    plt.close(fig)


def main(
    cfg: Config,
) -> None:
    if cfg.downsample < 1:
        raise ValueError(
            "downsample must be >= 1."
        )

    if cfg.initial_center_frames < 1:
        raise ValueError(
            "initial_center_frames must be >= 1."
        )

    if cfg.min_visible_points < 3:
        raise ValueError(
            "min_visible_points must be >= 3."
        )

    if cfg.min_represented_supports < 1:
        raise ValueError(
            "min_represented_supports must be >= 1."
        )

    columns = _find_position_columns(
        cfg.csv,
        cfg.point_type,
        cfg.point_prefix,
    )

    names = sorted(columns)

    calibration = None
    true_center_ref = None

    if cfg.center_calib_json is not None:
        (
            true_center_ref,
            calibration,
        ) = _load_true_center_ref_from_json(
            cfg.center_calib_json
        )

        if "dice_names" in calibration:
            calibration_names = list(
                calibration["dice_names"]
            )

            if all(
                name in columns
                for name in calibration_names
            ):
                names = calibration_names

            elif cfg.point_type == "Rigid Body":
                missing = [
                    name
                    for name in calibration_names
                    if name not in columns
                ]

                raise RuntimeError(
                    "Calibration refers to missing rigid bodies: "
                    f"{missing}"
                )

            else:
                print(
                    "NOTE: calibration dice_names do not match "
                    "raw-marker names. All matching markers are used."
                )

    print("\nSelected object-pose points")
    print("---------------------------")
    print(f"point_type:   {cfg.point_type!r}")
    print(f"point_prefix: {cfg.point_prefix!r}")
    print(f"count:        {len(names)}")

    for point_index, name in enumerate(names):
        print(f"  [{point_index:02d}] {name}")

    data = _load_data(
        cfg.csv,
        cfg.header_rows,
    )

    points = np.stack(
        [
            data[
                :,
                list(columns[name]),
            ]
            for name in names
        ],
        axis=1,
    )

    if cfg.yup_to_zup:
        points = _yup_to_zup_points(
            points
        )

        if true_center_ref is not None:
            true_center_ref = (
                _yup_to_zup_points(
                    true_center_ref
                )
            )

    (
        reference,
        reference_counts,
        static_noise,
    ) = _construct_reference(
        points,
        names,
        cfg.initial_center_frames,
        cfg.min_reference_samples,
    )

    reference_valid = np.isfinite(
        reference
    ).all(axis=1)

    if not reference_valid.all():
        dropped = [
            names[index]
            for index
            in np.flatnonzero(
                ~reference_valid
            )
        ]

        print(
            "\nDropping points without enough valid "
            f"reference observations: {dropped}"
        )

        points = points[:, reference_valid]
        reference = reference[reference_valid]
        reference_counts = reference_counts[
            reference_valid
        ]
        static_noise = static_noise[
            reference_valid
        ]

        names = [
            name
            for index, name in enumerate(names)
            if reference_valid[index]
        ]

    n_frames, n_points, _ = points.shape

    if n_points < cfg.min_visible_points:
        raise RuntimeError(
            f"Only {n_points} reference points remain, "
            f"below min_visible_points="
            f"{cfg.min_visible_points}."
        )

    (
        support_names,
        support_ids,
    ) = _support_ids_from_names(
        names
    )

    print("\nSupport groups")
    print("--------------")

    for support_id, support_name in enumerate(
        support_names
    ):
        support_points = [
            names[index]
            for index
            in np.flatnonzero(
                support_ids == support_id
            )
        ]

        print(
            f"{support_name}: "
            f"{len(support_points)} points"
        )

    _reference_geometry_report(
        reference
    )

    reference_centroid = reference.mean(
        axis=0
    )

    if true_center_ref is None:
        center_offset = np.asarray(
            cfg.center_offset,
            dtype=float,
        )

        if center_offset.shape != (3,):
            raise RuntimeError(
                "center_offset must have shape (3,)."
            )

        true_center_ref = (
            reference_centroid
            + center_offset
        )

        print("\nUsing manual center offset.")
    else:
        center_offset = (
            true_center_ref
            - reference_centroid
        )

        print("\nUsing center calibration JSON.")
        print(
            f"JSON: {cfg.center_calib_json}"
        )

    print(
        "reference centroid: "
        f"{np.round(reference_centroid, 6)}"
    )

    print(
        "true center ref:    "
        f"{np.round(true_center_ref, 6)}"
    )

    print(
        "center offset:      "
        f"{np.round(center_offset, 6)}"
    )

    if cfg.use_reference_reliability:
        reliability = _baseline_reliability(
            static_noise,
            cfg.reliability_noise_floor,
            cfg.reliability_min,
            cfg.reliability_max,
        )
    else:
        reliability = np.ones(
            n_points,
            dtype=float,
        )

    print("\nReference reliability")
    print("---------------------")

    for name, count, noise, weight in zip(
        names,
        reference_counts,
        static_noise,
        reliability,
    ):
        print(
            f"{name}: samples={count}, "
            f"static_noise={noise:.6g} m, "
            f"weight={weight:.4f}"
        )

    if cfg.cube_side_length is not None:
        side = float(
            cfg.cube_side_length
        )

        if side <= 0.0:
            raise ValueError(
                "cube_side_length must be positive."
            )

        print("\nIdeal rigid-cube height changes")
        print("-------------------------------")
        print(
            "face to edge:   "
            f"{side / np.sqrt(2.0) - side / 2.0:.6f} m"
        )
        print(
            "face to corner: "
            f"{np.sqrt(3.0) * side / 2.0 - side / 2.0:.6f} m"
        )

    point_valid = np.isfinite(
        points
    ).all(axis=2)

    visible_count = point_valid.sum(
        axis=1
    )

    primary_rotations = np.full(
        (n_frames, 3, 3),
        np.nan,
    )

    primary_translations = np.full(
        (n_frames, 3),
        np.nan,
    )

    primary_centers = np.full(
        (n_frames, 3),
        np.nan,
    )

    point_residual = np.full(
        (n_frames, n_points),
        np.nan,
    )

    point_weight = np.zeros(
        (n_frames, n_points),
        dtype=float,
    )

    accepted_count = np.zeros(
        n_frames,
        dtype=int,
    )

    represented_support_count = np.zeros(
        n_frames,
        dtype=int,
    )

    fit_rms = np.full(
        n_frames,
        np.nan,
    )

    fit_max = np.full(
        n_frames,
        np.nan,
    )

    geometry_singular_values = np.full(
        (n_frames, 3),
        np.nan,
    )

    fitted_reference_centroid_z = np.full(
        n_frames,
        np.nan,
    )

    rotated_center_offset_z = np.full(
        n_frames,
        np.nan,
    )

    support_rotations_all = np.full(
        (
            n_frames,
            len(support_names),
            3,
            3,
        ),
        np.nan,
    )

    support_centers_all = np.full(
        (
            n_frames,
            len(support_names),
            3,
        ),
        np.nan,
    )

    support_fit_rms = np.full(
        (
            n_frames,
            len(support_names),
        ),
        np.nan,
    )

    support_fusion_rotations = np.full(
        (n_frames, 3, 3),
        np.nan,
    )

    support_fusion_centers = np.full(
        (n_frames, 3),
        np.nan,
    )

    support_fusion_weights = np.full(
        (
            n_frames,
            len(support_names),
        ),
        np.nan,
    )

    for frame in range(n_frames):
        global_result = _robust_global_fit(
            reference=reference,
            current=points[frame],
            visible=point_valid[frame],
            base_reliability=reliability,
            support_ids=support_ids,
            cfg=cfg,
        )

        if global_result is not None:
            (
                rotation,
                translation,
                residual,
                weights,
                singular_values,
            ) = global_result

            effective = (
                weights
                >= cfg.minimum_effective_weight
            )

            primary_rotations[frame] = rotation
            primary_translations[frame] = translation

            fitted_reference_centroid = (
                rotation @ reference_centroid
                + translation
            )

            rotated_center_offset = (
                rotation @ center_offset
            )

            primary_centers[frame] = (
                fitted_reference_centroid
                + rotated_center_offset
            )

            point_residual[frame] = residual
            point_weight[frame] = weights

            accepted_count[frame] = int(
                effective.sum()
            )

            represented_support_count[frame] = int(
                len(
                    np.unique(
                        support_ids[effective]
                    )
                )
            )

            finite_residual = residual[
                effective
                & np.isfinite(residual)
            ]

            if len(finite_residual):
                fit_rms[frame] = float(
                    np.sqrt(
                        np.mean(
                            finite_residual**2
                        )
                    )
                )

                fit_max[frame] = float(
                    np.max(finite_residual)
                )

            geometry_singular_values[
                frame
            ] = singular_values

            fitted_reference_centroid_z[
                frame
            ] = fitted_reference_centroid[2]

            rotated_center_offset_z[
                frame
            ] = rotated_center_offset[2]

        if (
            cfg.enable_support_fusion
            and cfg.point_type == "Marker"
        ):
            frame_support_rotations: list[
                np.ndarray
            ] = []

            frame_support_centers: list[
                np.ndarray
            ] = []

            frame_support_quality: list[
                float
            ] = []

            frame_support_indices: list[
                int
            ] = []

            for support_id in range(
                len(support_names)
            ):
                support_mask = (
                    support_ids == support_id
                )

                support_result = _fit_single_support(
                    reference=reference[
                        support_mask
                    ],
                    current=points[
                        frame,
                        support_mask,
                    ],
                    visible=point_valid[
                        frame,
                        support_mask,
                    ],
                    reliability=reliability[
                        support_mask
                    ],
                    cfg=cfg,
                )

                if support_result is None:
                    continue

                (
                    support_rotation,
                    support_translation,
                    support_residual,
                    support_weights,
                ) = support_result

                support_center = (
                    support_rotation
                    @ true_center_ref
                    + support_translation
                )

                effective_support = (
                    support_weights
                    >= cfg.minimum_effective_weight
                )

                finite_support_residual = (
                    support_residual[
                        effective_support
                        & np.isfinite(
                            support_residual
                        )
                    ]
                )

                if len(finite_support_residual) == 0:
                    continue

                support_rms = float(
                    np.sqrt(
                        np.mean(
                            finite_support_residual**2
                        )
                    )
                )

                support_quality = (
                    effective_support.sum()
                    / (
                        support_rms**2
                        + cfg.robust_scale_floor**2
                    )
                )

                support_rotations_all[
                    frame,
                    support_id,
                ] = support_rotation

                support_centers_all[
                    frame,
                    support_id,
                ] = support_center

                support_fit_rms[
                    frame,
                    support_id,
                ] = support_rms

                frame_support_rotations.append(
                    support_rotation
                )

                frame_support_centers.append(
                    support_center
                )

                frame_support_quality.append(
                    support_quality
                )

                frame_support_indices.append(
                    support_id
                )

            fusion_result = _robust_support_fusion(
                support_rotations=(
                    frame_support_rotations
                ),
                support_centers=(
                    frame_support_centers
                ),
                support_quality=np.asarray(
                    frame_support_quality,
                    dtype=float,
                ),
                cfg=cfg,
            )

            if fusion_result is not None:
                (
                    fused_rotation,
                    fused_center,
                    fused_weights,
                ) = fusion_result

                support_fusion_rotations[
                    frame
                ] = fused_rotation

                support_fusion_centers[
                    frame
                ] = fused_center

                for support_index, weight in zip(
                    frame_support_indices,
                    fused_weights,
                ):
                    support_fusion_weights[
                        frame,
                        support_index,
                    ] = weight

    directly_solved = np.isfinite(
        primary_centers
    ).all(axis=1)

    print("\nPrimary pose reconstruction")
    print("---------------------------")
    print(
        f"directly solved frames: "
        f"{directly_solved.sum()} / {n_frames}"
    )
    print(
        f"rejected frames: "
        f"{(~directly_solved).sum()}"
    )

    (
        primary_centers,
        primary_rotations,
        interpolated,
    ) = _interpolate_pose_gaps(
        primary_centers,
        primary_rotations,
        cfg.max_interpolation_gap,
    )

    primary_support_translation_difference = np.full(
        n_frames,
        np.nan,
    )

    primary_support_rotation_difference = np.full(
        n_frames,
        np.nan,
    )

    both_estimators_valid = (
        directly_solved
        & np.isfinite(
            support_fusion_centers
        ).all(axis=1)
        & np.isfinite(
            support_fusion_rotations
        ).all(axis=(1, 2))
    )

    for frame in np.flatnonzero(
        both_estimators_valid
    ):
        primary_support_translation_difference[
            frame
        ] = np.linalg.norm(
            primary_centers[frame]
            - support_fusion_centers[frame]
        )

        primary_support_rotation_difference[
            frame
        ] = _rotation_difference_degrees(
            primary_rotations[frame],
            support_fusion_rotations[frame],
        )

    translation_step = np.full(
        n_frames,
        np.nan,
    )

    translation_step[1:] = np.linalg.norm(
        np.diff(
            primary_centers,
            axis=0,
        ),
        axis=1,
    )

    rotation_step_degrees = _rotation_step_degrees(
        primary_rotations
    )

    pairs = _build_pair_list(
        n_points
    )

    (
        pair_distances,
        pair_distance_change,
    ) = _pairwise_distance_diagnostics(
        points,
        reference,
        pairs,
    )

    pairwise_max_abs_change = np.full(
        n_frames,
        np.nan,
    )

    for frame in range(n_frames):
        finite_changes = np.abs(
            pair_distance_change[frame]
        )

        finite_changes = finite_changes[
            np.isfinite(finite_changes)
        ]

        if len(finite_changes):
            pairwise_max_abs_change[
                frame
            ] = np.max(finite_changes)

    quaternions_xyzw = R.from_matrix(
        primary_rotations
    ).as_quat()

    poses_full = np.zeros(
        (n_frames, 7),
        dtype=float,
    )

    poses_full[:, :4] = quaternions_xyzw[
        :,
        [3, 0, 1, 2],
    ]

    poses_full[:, 4:] = primary_centers

    output_path = Path(
        cfg.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    poses = poses_full[
        :: cfg.downsample
    ]

    np.save(
        output_path,
        poses,
    )

    support_pose_path = output_path.with_name(
        output_path.stem
        + "_support_fusion.npy"
    )

    support_fusion_available = np.isfinite(
        support_fusion_centers
    ).all(axis=1)

    if support_fusion_available.all():
        support_quaternions = R.from_matrix(
            support_fusion_rotations
        ).as_quat()

        support_poses = np.zeros(
            (n_frames, 7),
            dtype=float,
        )

        support_poses[:, :4] = (
            support_quaternions[
                :,
                [3, 0, 1, 2],
            ]
        )

        support_poses[:, 4:] = (
            support_fusion_centers
        )

        np.save(
            support_pose_path,
            support_poses[
                :: cfg.downsample
            ],
        )

        print(
            f"Saved support-fusion trajectory -> "
            f"{support_pose_path}"
        )
    else:
        print(
            "Support-fusion trajectory was not saved as a "
            "complete NPY because some frames were unavailable. "
            "Partial results remain in the debug NPZ."
        )

    confidence_path = output_path.with_name(
        output_path.stem
        + "_confidence.npz"
    )

    np.savez_compressed(
        confidence_path,
        names=np.asarray(
            names,
            dtype=str,
        ),
        support_names=np.asarray(
            support_names,
            dtype=str,
        ),
        support_ids=support_ids,
        reference_points=reference,
        reference_counts=reference_counts,
        static_noise=static_noise,
        baseline_reliability=reliability,
        directly_solved=directly_solved,
        interpolated=interpolated,
        visible_count=visible_count,
        accepted_count=accepted_count,
        represented_support_count=(
            represented_support_count
        ),
        fit_rms=fit_rms,
        fit_max=fit_max,
        point_residual=point_residual,
        point_weight=point_weight,
        geometry_singular_values=(
            geometry_singular_values
        ),
        primary_support_translation_difference=(
            primary_support_translation_difference
        ),
        primary_support_rotation_difference_deg=(
            primary_support_rotation_difference
        ),
        support_fit_rms=support_fit_rms,
        support_fusion_weights=(
            support_fusion_weights
        ),
    )

    print(
        f"Saved confidence data -> "
        f"{confidence_path}"
    )

    if cfg.debug:
        print("\nWorst diagnostic frames")
        print("-----------------------")

        _print_worst(
            "robust Kabsch RMS",
            fit_rms,
            cfg.debug_worst_frames,
            " m",
        )

        _print_worst(
            "robust Kabsch maximum residual",
            fit_max,
            cfg.debug_worst_frames,
            " m",
        )

        _print_worst(
            "maximum pairwise-distance change",
            pairwise_max_abs_change,
            cfg.debug_worst_frames,
            " m",
        )

        _print_worst(
            "center frame-to-frame translation",
            translation_step,
            cfg.debug_worst_frames,
            " m",
        )

        _print_worst(
            "frame-to-frame rotation",
            rotation_step_degrees,
            cfg.debug_worst_frames,
            " deg",
        )

        _print_worst(
            "primary/support-fusion translation difference",
            primary_support_translation_difference,
            cfg.debug_worst_frames,
            " m",
        )

        _print_worst(
            "primary/support-fusion rotation difference",
            primary_support_rotation_difference,
            cfg.debug_worst_frames,
            " deg",
        )

        print("\nPer-point diagnostics")
        print("---------------------")

        for point_index, name in enumerate(names):
            observed = int(
                point_valid[
                    :,
                    point_index,
                ].sum()
            )

            residual_values = point_residual[
                :,
                point_index,
            ]

            finite_residual = residual_values[
                np.isfinite(residual_values)
            ]

            if len(finite_residual):
                residual_rms = float(
                    np.sqrt(
                        np.mean(
                            finite_residual**2
                        )
                    )
                )

                residual_max = float(
                    np.max(finite_residual)
                )
            else:
                residual_rms = np.nan
                residual_max = np.nan

            mean_weight = float(
                np.mean(
                    point_weight[
                        :,
                        point_index,
                    ]
                )
            )

            print(
                f"{name}: visible={observed}/{n_frames}, "
                f"residual_rms={residual_rms:.6g} m, "
                f"residual_max={residual_max:.6g} m, "
                f"mean_weight={mean_weight:.6g}"
            )

        debug_path = output_path.with_name(
            output_path.stem
            + "_debug.npz"
        )

        debug_plot_path = output_path.with_name(
            output_path.stem
            + "_debug.png"
        )

        np.savez_compressed(
            debug_path,
            names=np.asarray(
                names,
                dtype=str,
            ),
            support_names=np.asarray(
                support_names,
                dtype=str,
            ),
            support_ids=support_ids,
            reference_points=reference,
            true_center_ref=true_center_ref,
            center_offset=center_offset,
            source_points=points,
            point_valid=point_valid,
            visible_count=visible_count,
            accepted_count=accepted_count,
            represented_support_count=(
                represented_support_count
            ),
            baseline_reliability=reliability,
            point_residual=point_residual,
            point_weight=point_weight,
            fit_rms=fit_rms,
            fit_max=fit_max,
            pair_indices=pairs,
            pair_distances=pair_distances,
            pair_distance_change=(
                pair_distance_change
            ),
            pairwise_max_abs_change=(
                pairwise_max_abs_change
            ),
            directly_solved=directly_solved,
            interpolated=interpolated,
            primary_rotation_matrices=(
                primary_rotations
            ),
            primary_centers=primary_centers,
            support_rotation_matrices=(
                support_rotations_all
            ),
            support_centers=(
                support_centers_all
            ),
            support_fit_rms=support_fit_rms,
            support_fusion_rotations=(
                support_fusion_rotations
            ),
            support_fusion_centers=(
                support_fusion_centers
            ),
            support_fusion_weights=(
                support_fusion_weights
            ),
            fitted_reference_centroid_z=(
                fitted_reference_centroid_z
            ),
            rotated_center_offset_z=(
                rotated_center_offset_z
            ),
            translation_step=translation_step,
            rotation_step_deg=(
                rotation_step_degrees
            ),
            primary_support_translation_difference=(
                primary_support_translation_difference
            ),
            primary_support_rotation_difference_deg=(
                primary_support_rotation_difference
            ),
        )

        _save_debug_plot(
            path=debug_plot_path,
            visible_count=visible_count,
            accepted_count=accepted_count,
            represented_support_count=(
                represented_support_count
            ),
            fit_rms=fit_rms,
            fit_max=fit_max,
            pairwise_max_abs_change=(
                pairwise_max_abs_change
            ),
            fitted_reference_centroid_z=(
                fitted_reference_centroid_z
            ),
            rotated_center_offset_z=(
                rotated_center_offset_z
            ),
            center_z=primary_centers[:, 2],
            translation_step=translation_step,
            rotation_step_degrees=(
                rotation_step_degrees
            ),
            primary_support_translation_difference=(
                primary_support_translation_difference
            ),
            primary_support_rotation_difference=(
                primary_support_rotation_difference
            ),
            interpolated=interpolated,
        )

        print(
            f"Saved debug arrays -> {debug_path}"
        )

        print(
            f"Saved debug plot   -> "
            f"{debug_plot_path}"
        )

    print(
        f"\nSaved {len(poses)} frames -> "
        f"{output_path}\n"
        f"pos[0] = "
        f"{np.round(poses[0, 4:7], 6)}\n"
        f"quat[0] = "
        f"{np.round(poses[0, :4], 6)}\n"
        f"position min = "
        f"{np.round(poses[:, 4:7].min(axis=0), 6)}\n"
        f"position max = "
        f"{np.round(poses[:, 4:7].max(axis=0), 6)}\n"
        f"position range = "
        f"{np.round(np.ptp(poses[:, 4:7], axis=0), 6)}"
    )


if __name__ == "__main__":
    main(
        tyro.cli(Config)
    )