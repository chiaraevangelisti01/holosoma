#!/usr/bin/env python3

import csv
import numpy as np
import pandas as pd
import plotly.graph_objects as go


CSV_FILE = "/home/chiara/git/holosoma/src/holosoma_retargeting/holosoma_retargeting/intermediate_data/Traj18_fists.csv"

OUTPUT_DISTRIBUTION_HTML = "hand_wrist_distribution_3d.html"
OUTPUT_SINGLE_FRAME_HTML = "hand_wrist_single_frame_3d.html"

DOWNSAMPLE = 1

# Data-row index after the Motive header.
# Example: 0 means first data frame in the exported CSV.
SINGLE_FRAME_INDEX = 473

# If not None, this overrides SINGLE_FRAME_INDEX and selects by Motive frame number.
# Example: SINGLE_FRAME_NUMBER = 1050
SINGLE_FRAME_NUMBER = None

PLOT_HAND_FRAME_AXES = True
AXIS_LEN = 0.06

TARGETS = {
    "L wrist in":  "Skeleton:LWristIn",
    "L wrist out": "Skeleton:LWristOut",
    "L hand out":  "Skeleton:LHandOut",
    "L hand bone": "Skeleton:LHand",
    "L fist center": "Skeleton:LFistCenter",

    "R wrist in":  "Skeleton:RWristIn",
    "R wrist out": "Skeleton:RWristOut",
    "R hand out":  "Skeleton:RHandOut",
    "R hand bone": "Skeleton:RHand",
    "R fist center": "Skeleton:RFistCenter",
}

COLORS = {
    "L wrist in":  "blue",
    "L wrist out": "cyan",
    "L hand out":  "green",
    "L hand bone": "lime",
    "L fist center": "darkgreen",

    "R wrist in":  "red",
    "R wrist out": "orange",
    "R hand out":  "magenta",
    "R hand bone": "purple",
    "R fist center": "darkred",
}

CONNECTIONS = [
    ("L wrist in", "L wrist out"),
    ("L wrist out", "L hand out"),
    ("L wrist in", "L hand out"),
    ("L wrist in", "L hand bone"),
    ("L wrist out", "L hand bone"),
    ("L hand out", "L hand bone"),

    ("R wrist in", "R wrist out"),
    ("R wrist out", "R hand out"),
    ("R wrist in", "R hand out"),
    ("R wrist in", "R hand bone"),
    ("R wrist out", "R hand bone"),
    ("R hand out", "R hand bone"),
]


def read_motive_csv(path):
    header_rows = []

    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)

        for _ in range(30):
            try:
                header_rows.append(next(reader))
            except StopIteration:
                break

    coord_row = None
    for i, row in enumerate(header_rows):
        if len(row) > 0 and row[0].strip() == "Frame":
            coord_row = i
            break

    if coord_row is None:
        raise RuntimeError("Could not find row starting with 'Frame'.")

    axes = header_rows[coord_row]
    components = header_rows[coord_row - 1]

    expected_names = [
        "Skeleton:LWristIn",
        "Skeleton:LWristOut",
        "Skeleton:LHandOut",
        "Skeleton:LHand",
        "Skeleton:RWristIn",
        "Skeleton:RWristOut",
        "Skeleton:RHandOut",
        "Skeleton:RHand",
    ]

    best_row = None
    best_score = -1

    for i in range(coord_row):
        row = header_rows[i]
        score = sum(name in row for name in expected_names)

        if score > best_score:
            best_score = score
            best_row = i

    if best_row is None or best_score == 0:
        raise RuntimeError("Could not find the row containing Skeleton hand marker names.")

    names = header_rows[best_row]

    max_len = max(len(names), len(components), len(axes))
    names = names + [""] * (max_len - len(names))
    components = components + [""] * (max_len - len(components))
    axes = axes + [""] * (max_len - len(axes))

    data = pd.read_csv(
        path,
        header=None,
        skiprows=coord_row + 1,
        engine="python",
    )

    data = data.apply(pd.to_numeric, errors="coerce")

    return data, names, components, axes


def find_position_columns(names, components, axes, target_name):
    result = {}

    for col_idx, name in enumerate(names):
        if name != target_name:
            continue

        component = components[col_idx].strip()
        axis = axes[col_idx].strip()

        if component == "Position" and axis in ["X", "Y", "Z"]:
            result[axis] = col_idx

    if not all(axis in result for axis in ["X", "Y", "Z"]):
        available = {axes[i]: i for i, n in enumerate(names) if n == target_name}
        raise RuntimeError(
            f"Could not find complete Position X/Y/Z for {target_name}. "
            f"Found columns/axes: {available}"
        )

    return result["X"], result["Y"], result["Z"]


def xyz_from_row(row, cols):
    xcol, ycol, zcol = cols
    xyz = np.array([row.iloc[xcol], row.iloc[ycol], row.iloc[zcol]], dtype=float)

    if np.isnan(xyz).any():
        return None

    return xyz


def normalize(v, eps=1e-9):
    n = np.linalg.norm(v)
    if n < eps or np.isnan(n):
        return None
    return v / n


def compute_hand_frame(hand_out, wrist_out, wrist_in):
    origin = hand_out

    x = normalize(hand_out - wrist_out)
    if x is None:
        return None

    y_raw = wrist_in - wrist_out
    y_orth = y_raw - np.dot(y_raw, x) * x

    y = normalize(y_orth)
    if y is None:
        return None

    z = normalize(np.cross(x, y))
    if z is None:
        return None

    y = normalize(np.cross(z, x))
    if y is None:
        return None

    return origin, x, y, z


def add_point_cloud(fig, df, label, cols, color):
    xcol, ycol, zcol = cols

    xyz = df.iloc[::DOWNSAMPLE, [xcol, ycol, zcol]].dropna()
    if xyz.empty:
        print(f"Skipping {label}: no valid XYZ data")
        return

    fig.add_trace(
        go.Scatter3d(
            x=xyz.iloc[:, 0],
            y=xyz.iloc[:, 1],
            z=xyz.iloc[:, 2],
            mode="markers",
            name=label,
            marker=dict(
                size=3,
                color=color,
                opacity=0.65,
            ),
            hovertemplate=(
                f"{label}<br>"
                "x=%{x:.4f} m<br>"
                "y=%{y:.4f} m<br>"
                "z=%{z:.4f} m"
                "<extra></extra>"
            ),
        )
    )


def add_mean_connections(fig, df, cols_by_label):
    for a, b in CONNECTIONS:
        if a not in cols_by_label or b not in cols_by_label:
            continue

        a_xyz = df.iloc[:, list(cols_by_label[a])].dropna().mean()
        b_xyz = df.iloc[:, list(cols_by_label[b])].dropna().mean()

        fig.add_trace(
            go.Scatter3d(
                x=[a_xyz.iloc[0], b_xyz.iloc[0]],
                y=[a_xyz.iloc[1], b_xyz.iloc[1]],
                z=[a_xyz.iloc[2], b_xyz.iloc[2]],
                mode="lines",
                name=f"{a} to {b} mean",
                line=dict(width=6, color="gray"),
                opacity=0.25,
                showlegend=False,
                hoverinfo="skip",
            )
        )


def make_distribution_plot(df, cols_by_label):
    fig = go.Figure()

    for label, cols in cols_by_label.items():
        add_point_cloud(fig, df, label, cols, COLORS[label])

    add_mean_connections(fig, df, cols_by_label)

    fig.update_layout(
        title="3D distribution of wrist/hand landmarks, both hands",
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Z (m)",
            aspectmode="data",
        ),
        width=2500,
        height=2000,
        legend=dict(itemsizing="constant"),
    )

    fig.write_html(OUTPUT_DISTRIBUTION_HTML)
    print(f"Saved interactive distribution plot to: {OUTPUT_DISTRIBUTION_HTML}")

    return fig


def get_single_frame_row(df):
    if SINGLE_FRAME_NUMBER is not None:
        matches = df.index[df.iloc[:, 0] == SINGLE_FRAME_NUMBER].tolist()
        if not matches:
            raise RuntimeError(f"Motive frame number {SINGLE_FRAME_NUMBER} not found.")
        return matches[0], df.iloc[matches[0]]

    if SINGLE_FRAME_INDEX < 0 or SINGLE_FRAME_INDEX >= len(df):
        raise RuntimeError(
            f"SINGLE_FRAME_INDEX={SINGLE_FRAME_INDEX} out of range. "
            f"Valid range: 0 to {len(df) - 1}"
        )

    return SINGLE_FRAME_INDEX, df.iloc[SINGLE_FRAME_INDEX]


def add_single_point(fig, name, p, color, size=8):
    fig.add_trace(
        go.Scatter3d(
            x=[p[0]],
            y=[p[1]],
            z=[p[2]],
            mode="markers+text",
            name=name,
            text=[name],
            textposition="top center",
            marker=dict(
                size=size,
                color=color,
                opacity=1.0,
            ),
            hovertemplate=(
                f"{name}<br>"
                "x=%{x:.4f} m<br>"
                "y=%{y:.4f} m<br>"
                "z=%{z:.4f} m"
                "<extra></extra>"
            ),
        )
    )


def add_single_connection(fig, a_name, b_name, points):
    if a_name not in points or b_name not in points:
        return

    a = points[a_name]
    b = points[b_name]

    fig.add_trace(
        go.Scatter3d(
            x=[a[0], b[0]],
            y=[a[1], b[1]],
            z=[a[2], b[2]],
            mode="lines",
            name=f"{a_name} to {b_name}",
            line=dict(width=5, color="gray"),
            opacity=0.65,
            showlegend=False,
            hoverinfo="skip",
        )
    )


def add_vector(fig, origin, vec, name, color):
    end = origin + vec

    fig.add_trace(
        go.Scatter3d(
            x=[origin[0], end[0]],
            y=[origin[1], end[1]],
            z=[origin[2], end[2]],
            mode="lines+text",
            name=name,
            text=["", name],
            textposition="top center",
            line=dict(width=7, color=color),
            showlegend=True,
            hoverinfo="skip",
        )
    )


def add_hand_frame_axes(fig, side, points):
    if side == "L":
        hand_out = points.get("L hand out")
        wrist_out = points.get("L wrist out")
        wrist_in = points.get("L wrist in")
    else:
        hand_out = points.get("R hand out")
        wrist_out = points.get("R wrist out")
        wrist_in = points.get("R wrist in")

    if hand_out is None or wrist_out is None or wrist_in is None:
        return

    frame = compute_hand_frame(hand_out, wrist_out, wrist_in)
    if frame is None:
        return

    origin, x, y, z = frame

    add_vector(fig, origin, AXIS_LEN * x, f"{side} local +x", "red")
    add_vector(fig, origin, AXIS_LEN * y, f"{side} local +y", "green")
    add_vector(fig, origin, AXIS_LEN * z, f"{side} local +z", "blue")


def make_single_frame_plot(df, cols_by_label):
    frame_idx, row = get_single_frame_row(df)

    motive_frame = int(row.iloc[0]) if not pd.isna(row.iloc[0]) else frame_idx
    time_sec = float(row.iloc[1]) if not pd.isna(row.iloc[1]) else np.nan

    points = {}

    for label, cols in cols_by_label.items():
        p = xyz_from_row(row, cols)
        if p is not None:
            points[label] = p

    fig = go.Figure()

    for label, p in points.items():
        add_single_point(fig, label, p, COLORS[label], size=9)

    for a, b in CONNECTIONS:
        add_single_connection(fig, a, b, points)

    # Add centroid markers for each hand marker triangle, useful for checking if the bone is near the centroid.
    for side in ["L", "R"]:
        labels = [f"{side} wrist in", f"{side} wrist out", f"{side} hand out"]
        if all(lbl in points for lbl in labels):
            centroid = np.mean([points[lbl] for lbl in labels], axis=0)
            cname = f"{side} marker triangle centroid"
            add_single_point(fig, cname, centroid, "black", size=6)

            for lbl in labels:
                fig.add_trace(
                    go.Scatter3d(
                        x=[centroid[0], points[lbl][0]],
                        y=[centroid[1], points[lbl][1]],
                        z=[centroid[2], points[lbl][2]],
                        mode="lines",
                        name=f"{cname} to {lbl}",
                        line=dict(width=2, color="black", dash="dot"),
                        opacity=0.45,
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )

    if PLOT_HAND_FRAME_AXES:
        add_hand_frame_axes(fig, "L", points)
        add_hand_frame_axes(fig, "R", points)

    title = (
        f"Single-frame relative hand landmark layout"
        f"<br>data row index={frame_idx}, Motive frame={motive_frame}, time={time_sec:.4f}s"
    )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Z (m)",
            aspectmode="data",
        ),
        width=2500,
        height=2000,
        legend=dict(itemsizing="constant"),
    )

    fig.write_html(OUTPUT_SINGLE_FRAME_HTML)
    print(f"Saved single-frame plot to: {OUTPUT_SINGLE_FRAME_HTML}")

    return fig


def main():
    df, names, components, axes = read_motive_csv(CSV_FILE)

    cols_by_label = {}

    for label, motive_name in TARGETS.items():
        try:
            cols = find_position_columns(names, components, axes, motive_name)
        except RuntimeError as e:
            print(e)
            continue

        cols_by_label[label] = cols

    distribution_fig = make_distribution_plot(df, cols_by_label)
    single_frame_fig = make_single_frame_plot(df, cols_by_label)

    distribution_fig.show()
    single_frame_fig.show()


if __name__ == "__main__":
    main()