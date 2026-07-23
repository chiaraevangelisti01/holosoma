#!/usr/bin/env python3
# viser_player.py
from __future__ import annotations

import sys
import time
import os
import csv
from pathlib import Path

import numpy as np
import tyro
import viser  # type: ignore[import-not-found]  # pip install viser
import yourdfpy  # type: ignore[import-untyped]  # pip install yourdfpy
from viser.extras import ViserUrdf  # type: ignore[import-not-found]

src_root = Path(__file__).resolve().parent.parent
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))
from holosoma_retargeting.config_types.viser import ViserConfig  # noqa: E402
from holosoma_retargeting.src.viser_utils import create_motion_control_sliders  # noqa: E402

def quat_wxyz_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    """WXYZ quaternion -> rotation matrix."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q

    return np.array(
        [
            [1.0 - 2.0 * y * y - 2.0 * z * z, 2.0 * x * y - 2.0 * z * w, 2.0 * x * z + 2.0 * y * w],
            [2.0 * x * y + 2.0 * z * w, 1.0 - 2.0 * x * x - 2.0 * z * z, 2.0 * y * z - 2.0 * x * w],
            [2.0 * x * z - 2.0 * y * w, 2.0 * y * z + 2.0 * x * w, 1.0 - 2.0 * x * x - 2.0 * y * y],
        ],
        dtype=np.float64,
    )


def try_get_urdf_transform(urdf: yourdfpy.URDF, link_name: str) -> np.ndarray:
    """Get transform from URDF root to link."""
    try:
        return np.asarray(urdf.get_transform(link_name), dtype=np.float64)
    except TypeError:
        return np.asarray(urdf.get_transform(frame_to=link_name), dtype=np.float64)


def get_joint_names_from_limits(joint_limits) -> list:
    """Extract actuated joint names from ViserUrdf.get_actuated_joint_limits()."""
    if isinstance(joint_limits, dict):
        return list(joint_limits.keys())

    raise RuntimeError(
        "Expected vr.get_actuated_joint_limits() to return a dict-like object. "
        f"Got {type(joint_limits)}. Print joint_limits to inspect it."
    )


def dump_holosoma_root_debug(
    robot_urdf_y: yourdfpy.URDF,
    qpos: np.ndarray,
    frame: int,
    robot_dof: int,
    joint_names: list[str],
    link_names: list[str],
    contains_object: bool,
    out_csv: str,
):
    """
    Dump root-local positions from the Holosoma/Viser URDF replay.

    qpos layout:
      [0:3]             robot root position xyz, world
      [3:7]             robot root quaternion wxyz, world
      [7:7+robot_dof]   robot joints
      [7+robot_dof:]    optional object xyz + quat wxyz
    """
    q = qpos[frame]

    root_pos_w = np.asarray(q[0:3], dtype=np.float64)
    root_quat_wxyz = np.asarray(q[3:7], dtype=np.float64)
    root_R_w = quat_wxyz_to_rotmat(root_quat_wxyz)

    joint_q = np.asarray(q[7 : 7 + robot_dof], dtype=np.float64)
    cfg = {name: float(val) for name, val in zip(joint_names, joint_q)}

    robot_urdf_y.update_cfg(cfg)

    rows = []

    print("\n[Holosoma/Viser root-origin debug]")
    print(f"frame: {frame}")
    print(f"root_pos_w: {root_pos_w}")
    print(f"root_quat_wxyz: {root_quat_wxyz}")
    print(f"robot_dof: {robot_dof}")
    print("\nSelected links:")

    for link_name in link_names:
        T_root_link = try_get_urdf_transform(robot_urdf_y, link_name)

        link_pos_root = T_root_link[:3, 3].copy()
        link_pos_world = root_pos_w + root_R_w @ link_pos_root

        row = {
            "frame": int(frame),
            "type": "link",
            "name": link_name,
            "world_x": float(link_pos_world[0]),
            "world_y": float(link_pos_world[1]),
            "world_z": float(link_pos_world[2]),
            "root_local_x": float(link_pos_root[0]),
            "root_local_y": float(link_pos_root[1]),
            "root_local_z": float(link_pos_root[2]),
        }
        rows.append(row)

        print(f"\nLINK {link_name}")
        print(f"  pos_world:      {link_pos_world}")
        print(f"  pos_root_local: {link_pos_root}")

    if contains_object:
        obj_start = 7 + robot_dof

        if q.shape[0] >= obj_start + 7:
            obj_pos_w = np.asarray(q[obj_start : obj_start + 3], dtype=np.float64)
            obj_quat_wxyz = np.asarray(q[obj_start + 3 : obj_start + 7], dtype=np.float64)

            obj_pos_root = root_R_w.T @ (obj_pos_w - root_pos_w)

            row = {
                "frame": int(frame),
                "type": "object",
                "name": "object",
                "world_x": float(obj_pos_w[0]),
                "world_y": float(obj_pos_w[1]),
                "world_z": float(obj_pos_w[2]),
                "root_local_x": float(obj_pos_root[0]),
                "root_local_y": float(obj_pos_root[1]),
                "root_local_z": float(obj_pos_root[2]),
            }
            rows.append(row)

            print("\nOBJECT")
            print(f"  object_pos_world:      {obj_pos_w}")
            print(f"  object_quat_wxyz:      {obj_quat_wxyz}")
            print(f"  object_pos_root_local: {obj_pos_root}")

            print("\n[Object relative to selected links, root-local]")
            for r in rows:
                if r["type"] != "link":
                    continue

                link_pos_root = np.array(
                    [r["root_local_x"], r["root_local_y"], r["root_local_z"]],
                    dtype=np.float64,
                )
                print(f"  object - {r['name']}: {obj_pos_root - link_pos_root}")
        else:
            print("\n[WARN] contains_object=True, but qpos does not seem to contain object xyz+quat after robot joints.")

    if rows:
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        print(f"\n[Holosoma/Viser root-origin debug] wrote CSV: {out_csv}")

    return rows

def load_npz(npz_path: str):
    data = np.load(npz_path, allow_pickle=True)
    # expected: qpos [T, ?], and optional fps
    qpos = data["qpos"]
    fps = int(data["fps"]) if "fps" in data else 30
    return qpos, fps


def make_player(
    config: ViserConfig,
    qpos: np.ndarray,
    fps: int | None = None,
):
    """
    qpos layout (MuJoCo order):
      [0:3]   robot base position (xyz)
      [3:7]   robot base quat (wxyz)
      [7:7+R] robot joint positions (R = actuated dof)
      [end-7:end-4] (optional) object position (xyz)
      [end-4:end]   (optional) object quat (wxyz)

    We'll infer R from the robot URDF's actuated joints in ViserUrdf.
    """
    server = viser.ViserServer()

    # Root frames
    robot_root = server.scene.add_frame("/robot", show_axes=False)
    object_root = server.scene.add_frame("/object", show_axes=False)

    # URDFs (using yourdfpy so meshes show up)
    robot_urdf_y = yourdfpy.URDF.load(config.robot_urdf, load_meshes=True, build_scene_graph=True)
    vr = ViserUrdf(server, urdf_or_path=robot_urdf_y, root_node_name="/robot")

    vo = None
    if config.object_urdf:
        object_urdf_y = yourdfpy.URDF.load(config.object_urdf, load_meshes=True, build_scene_graph=True)
        vo = ViserUrdf(server, urdf_or_path=object_urdf_y, root_node_name="/object")

    # A tiny grid
    server.scene.add_grid("/grid", width=config.grid_width, height=config.grid_height, position=(0.0, 0.0, 0.0))

    # Figure robot DOF from actuated limits in ViserUrdf
    joint_limits = vr.get_actuated_joint_limits()
    robot_dof = len(joint_limits)

        # Figure robot DOF from actuated limits in ViserUrdf
    joint_limits = vr.get_actuated_joint_limits()
    robot_dof = len(joint_limits)
    joint_names = get_joint_names_from_limits(joint_limits)

    # ------------------------------------------------------------
    # Optional root-origin debug dump
    # ------------------------------------------------------------
    # Usage example:
    #   HOLOSOMA_DEBUG_PRINT_LINKS=1 python viser_player.py ...
    #
    # Then choose link names and run:
    #   HOLOSOMA_DEBUG_FRAME=0 \
    #   HOLOSOMA_DEBUG_LINKS="torso_link,left_elbow_link,right_elbow_link" \
    #   HOLOSOMA_DEBUG_CSV="holosoma_h1_dice_frame0_root_debug.csv" \
    #   python viser_player.py ...
    # ------------------------------------------------------------
    debug_print_links = os.environ.get("HOLOSOMA_DEBUG_PRINT_LINKS", "0") == "1"
    debug_links_env = os.environ.get("HOLOSOMA_DEBUG_LINKS", "")
    debug_frame = int(os.environ.get("HOLOSOMA_DEBUG_FRAME", "0"))
    debug_csv = os.environ.get("HOLOSOMA_DEBUG_CSV", "holosoma_viser_root_debug.csv")

    if debug_print_links or debug_links_env:
        print("\n[Holosoma/Viser debug] Available URDF links:")
        for link_name in robot_urdf_y.link_map.keys():
            print(" ", link_name)

    if debug_links_env:
        links_to_check = [x.strip() for x in debug_links_env.split(",") if x.strip()]

        dump_holosoma_root_debug(
            robot_urdf_y=robot_urdf_y,
            qpos=qpos,
            frame=debug_frame,
            robot_dof=robot_dof,
            joint_names=joint_names,
            link_names=links_to_check,
            contains_object=config.assume_object_in_qpos,
            out_csv=debug_csv,
        )

    # Use fps from config if not provided, otherwise use the one from npz file
    actual_fps = fps if fps is not None else config.fps

    # Use fps from config if not provided, otherwise use the one from npz file
    actual_fps = fps if fps is not None else config.fps

    # Set initial mesh visibility
    vr.show_visual = config.show_meshes
    if vo is not None:
        vo.show_visual = config.show_meshes

    # ---------- Additional GUI controls (mesh visibility) ----------
    with server.gui.add_folder("Display"):
        show_meshes_cb = server.gui.add_checkbox("Show meshes", initial_value=config.show_meshes)

    @show_meshes_cb.on_update
    def _(_):
        vr.show_visual = bool(show_meshes_cb.value)
        if vo is not None:
            vo.show_visual = bool(show_meshes_cb.value)

    # ---------- Use reusable motion control sliders from viser_utils ----------
    create_motion_control_sliders(
        server=server,
        viser_robot=vr,
        robot_base_frame=robot_root,
        motion_sequence=qpos,
        robot_dof=robot_dof,
        viser_object=vo if config.assume_object_in_qpos else None,
        object_base_frame=object_root if config.assume_object_in_qpos else None,
        contains_object_in_qpos=config.assume_object_in_qpos,
        initial_fps=actual_fps,
        initial_interp_mult=config.visual_fps_multiplier,
        loop=config.loop,
    )
    n_frames = int(qpos.shape[0])
    print(
        f"[viser_player] Loaded {n_frames} frames | robot_dof={robot_dof} | "
        f"object={'yes' if (config.object_urdf and config.assume_object_in_qpos) else 'no'}"
    )
    print("Open the viewer URL printed above. Close the process (Ctrl+C) to exit.")
    return server


def main(cfg: ViserConfig) -> None:
    """Main function for viser player."""
    qpos, fps = load_npz(cfg.qpos_npz)
    make_player(
        config=cfg,
        qpos=qpos,
        fps=fps,
    )

    # keep process alive
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    cfg = tyro.cli(ViserConfig)
    main(cfg)
