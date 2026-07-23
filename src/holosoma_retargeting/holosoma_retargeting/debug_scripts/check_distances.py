import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

# -------------------------
# Paths
# -------------------------
MOTION_NPZ = "demo_data/dice/Traj1_internal.npz"
OBJECT_NPY = "demo_data/dice/Traj1_internal_object.npy"
RETARGET_NPZ = "demo_results/h1/object_interaction/dice_done/Traj1_internal_original.npz"
MUJOCO_XML = "models/h1/h1_19dof_w_dice.xml"

# -------------------------
# Robot / demo settings
# -------------------------
ROBOT_HEIGHT = 1.805
FOOT_NAMES = ["LeftToeBase", "RightToeBase"]

# demo human joints to compare directly
DEMO_JOINTS_TO_CHECK = [
    "LeftHand",
    "RightHand",
    "LeftHandMiddle3",
    "RightHandMiddle3",
]

# robot body links to compare
# H1 does not have separate fingers in your mapping, so finger markers are approximated with hand links.
ROBOT_LINK_FOR_DEMO_JOINT = {
    "LeftHand": "left_hand_link",
    "RightHand": "right_hand_link",
    "LeftHandMiddle3": "left_hand_link",
    "RightHandMiddle3": "right_hand_link",
}

# -------------------------
# Virtual palm centers
# -------------------------
# These are diagnostic points computed from mocap joints.
# They are NOT automatically used by the retargeter unless you add them to the mapping/pipeline.
PALM_CENTER_DEFS = {
    "LeftPalmCenter": [
        "LeftHand",
        "LeftHandIndex1",
        "LeftHandMiddle1",
        "LeftHandRing1",
        "LeftHandPinky1",
    ],
    "RightPalmCenter": [
        "RightHand",
        "RightHandIndex1",
        "RightHandMiddle1",
        "RightHandRing1",
        "RightHandPinky1",
    ],
}

ROBOT_LINK_FOR_PALM_CENTER = {
    "LeftPalmCenter": "left_hand_link",
    "RightPalmCenter": "right_hand_link",
}


def quat_wxyz_to_matrix(q):
    """q = [qw, qx, qy, qz]"""
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def object_in_facing_frame(root_pos, object_pos):
    """
    Build a simple horizontal frame:
    x-axis points from root/base to object in XY.
    """
    v = object_pos[:2] - root_pos[:2]
    norm = np.linalg.norm(v)
    if norm < 1e-9:
        return np.array([np.nan, np.nan, np.nan])

    x_axis_2d = v / norm
    x_axis = np.array([x_axis_2d[0], x_axis_2d[1], 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    R_world_from_frame = np.column_stack([x_axis, y_axis, z_axis])
    return R_world_from_frame.T @ (object_pos - root_pos)


def get_virtual_point(joints_array, joint_names, names):
    """
    Compute virtual point as the mean of several mocap joints.

    joints_array: shape [T, J, 3]
    names: list of joint names to average
    """
    missing = [n for n in names if n not in joint_names]
    if missing:
        raise ValueError(f"Missing joints for virtual point: {missing}")

    idxs = [joint_names.index(n) for n in names]
    return joints_array[:, idxs, :].mean(axis=1)


def summarize_distances(label, raw_point, scaled_point, robot_point, object_raw_pos, object_scaled_pos, object_robot_pos):
    raw_dist = np.linalg.norm(raw_point - object_raw_pos, axis=1)
    scaled_dist = np.linalg.norm(scaled_point - object_scaled_pos, axis=1)
    robot_dist = np.linalg.norm(robot_point - object_robot_pos, axis=1)

    print(f"\n{label}")
    print("raw demo distance     mean/min/max:", raw_dist.mean(), raw_dist.min(), raw_dist.max())
    print("scaled demo distance  mean/min/max:", scaled_dist.mean(), scaled_dist.min(), scaled_dist.max())
    print("retargeted distance   mean/min/max:", robot_dist.mean(), robot_dist.min(), robot_dist.max())
    print("robot/raw mean ratio:   ", robot_dist.mean() / raw_dist.mean())
    print("robot/scaled mean ratio:", robot_dist.mean() / scaled_dist.mean())


# -------------------------
# Load raw demo data
# -------------------------
motion = np.load(MOTION_NPZ, allow_pickle=True)
human_raw = motion["global_joint_positions"].copy()
joint_names = [str(x) for x in motion["joint_names"]]

object_raw_pose = np.load(OBJECT_NPY).copy()
object_raw_pos = object_raw_pose[:, 4:7]  # object pose format: [qw,qx,qy,qz,x,y,z]

human_height = float(motion["height"])
scale = ROBOT_HEIGHT / human_height

toe_indices = [joint_names.index(FOOT_NAMES[0]), joint_names.index(FOOT_NAMES[1])]
raw_z_min = human_raw[:, toe_indices, 2].min()
used_z_min = raw_z_min - 0.1 if raw_z_min >= 0.1 else raw_z_min

print("\n=== Scale information ===")
print("human_height:", human_height)
print("robot_height:", ROBOT_HEIGHT)
print("scale:", scale)
print("raw_z_min:", raw_z_min)
print("used_z_min:", used_z_min)

# -------------------------
# Construct scaled demo exactly like preprocess_motion_data()
# -------------------------
# In preprocess_motion_data(), human Z is shifted by z_min, then all human coordinates
# are scaled by the same scale factor. For object_interaction + mocap,
# object X/Y are scaled, and object Z is shifted by the same z_min and scaled.
# This matches the code path in utils.py. [2](https://aistmail-my.sharepoint.com/personal/chiara_evangelisti_aist_go_jp/Documents/Microsoft%20Copilot%20Chat%20Files/utils.py)
human_scaled = human_raw.copy()
human_scaled[:, :, 2] -= used_z_min
human_scaled *= scale

object_scaled_pose = object_raw_pose.copy()
object_scaled_pose[:, -3:-1] = object_scaled_pose[:, -3:-1] * scale
object_scaled_pose[:, -1] = (object_scaled_pose[:, -1] - used_z_min) * scale
object_scaled_pos = object_scaled_pose[:, 4:7]

# -------------------------
# Load retargeted qpos
# -------------------------
res = np.load(RETARGET_NPZ, allow_pickle=True)
qpos = res["qpos"]

T = min(human_raw.shape[0], object_raw_pos.shape[0], qpos.shape[0])
human_raw = human_raw[:T]
human_scaled = human_scaled[:T]
object_raw_pos = object_raw_pos[:T]
object_scaled_pos = object_scaled_pos[:T]
qpos = qpos[:T]

# final retargeted object position in MuJoCo qpos
# qpos tail is [x,y,z,qw,qx,qy,qz]
object_robot_pos = qpos[:, -7:-4]

# -------------------------
# MuJoCo model for robot body positions
# -------------------------
model = mujoco.MjModel.from_xml_path(MUJOCO_XML)
data = mujoco.MjData(model)


def get_body_position(q, body_name):
    data.qpos[:] = q
    mujoco.mj_forward(model, data)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id == -1:
        raise ValueError(f"Body not found in model: {body_name}")

    return data.xpos[body_id].copy()


# Precompute robot hand-link positions once
robot_link_positions_cache = {}
for link_name in set(list(ROBOT_LINK_FOR_DEMO_JOINT.values()) + list(ROBOT_LINK_FOR_PALM_CENTER.values())):
    robot_link_positions_cache[link_name] = np.array([
        get_body_position(q, link_name)
        for q in qpos
    ])

# -------------------------
# Compare direct hand/object distances
# -------------------------
print("\n=== Direct mocap joint/object center distances ===")

for demo_joint in DEMO_JOINTS_TO_CHECK:
    if demo_joint not in joint_names:
        print(f"\nSkipping {demo_joint}: not in raw joint_names")
        continue

    robot_link = ROBOT_LINK_FOR_DEMO_JOINT[demo_joint]
    jidx = joint_names.index(demo_joint)

    raw_point = human_raw[:, jidx, :]
    scaled_point = human_scaled[:, jidx, :]
    robot_point = robot_link_positions_cache[robot_link]

    summarize_distances(
        label=f"{demo_joint} -> robot link: {robot_link}",
        raw_point=raw_point,
        scaled_point=scaled_point,
        robot_point=robot_point,
        object_raw_pos=object_raw_pos,
        object_scaled_pos=object_scaled_pos,
        object_robot_pos=object_robot_pos,
    )

# -------------------------
# Compare virtual palm-center/object distances
# -------------------------
print("\n=== Virtual palm-center/object center distances ===")

for palm_name, palm_joint_names in PALM_CENTER_DEFS.items():
    robot_link = ROBOT_LINK_FOR_PALM_CENTER[palm_name]

    raw_palm = get_virtual_point(human_raw, joint_names, palm_joint_names)
    scaled_palm = get_virtual_point(human_scaled, joint_names, palm_joint_names)
    robot_hand = robot_link_positions_cache[robot_link]

    summarize_distances(
        label=f"{palm_name} from {palm_joint_names} -> robot link: {robot_link}",
        raw_point=raw_palm,
        scaled_point=scaled_palm,
        robot_point=robot_hand,
        object_raw_pos=object_raw_pos,
        object_scaled_pos=object_scaled_pos,
        object_robot_pos=object_robot_pos,
    )

# -------------------------
# Compare root/base -> object front distance
# -------------------------
print("\n=== Root/base to object distances ===")

root_idx = joint_names.index("Hips")

root_raw = human_raw[:, root_idx, :]
root_scaled = human_scaled[:, root_idx, :]

robot_base = qpos[:, :3]

raw_root_obj = np.linalg.norm(object_raw_pos[:, :2] - root_raw[:, :2], axis=1)
scaled_root_obj = np.linalg.norm(object_scaled_pos[:, :2] - root_scaled[:, :2], axis=1)
robot_base_obj = np.linalg.norm(object_robot_pos[:, :2] - robot_base[:, :2], axis=1)

print("raw demo root-object XY       mean/min/max:", raw_root_obj.mean(), raw_root_obj.min(), raw_root_obj.max())
print("scaled demo root-object XY    mean/min/max:", scaled_root_obj.mean(), scaled_root_obj.min(), scaled_root_obj.max())
print("retarget robot base-object XY mean/min/max:", robot_base_obj.mean(), robot_base_obj.min(), robot_base_obj.max())

print("\nFirst-frame object in facing frames:")
print("raw demo:    ", object_in_facing_frame(root_raw[0], object_raw_pos[0]))
print("scaled demo: ", object_in_facing_frame(root_scaled[0], object_scaled_pos[0]))
print("robot result:", object_in_facing_frame(robot_base[0], object_robot_pos[0]))

import trimesh
from scipy.spatial.transform import Rotation as R

# -------------------------
# Object mesh for surface distance
# -------------------------
OBJECT_MESH = "models/dice/dice_supercube.obj"
SURFACE_SAMPLE_COUNT = 5000


def quat_wxyz_to_rotmat(q):
    """q = [qw, qx, qy, qz]"""
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def sample_object_surface_points(mesh_path, sample_count=5000, seed=42):
    """
    Sample local-frame points on object mesh surface.
    Approximate surface-distance is point-to-nearest sampled surface point.
    """
    np.random.seed(seed)
    mesh = trimesh.load(mesh_path, force="mesh")

    if not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    points_local, _ = trimesh.sample.sample_surface(mesh, sample_count)
    return np.asarray(points_local, dtype=float)


def closest_surface_distance_for_points(
    query_points_world,
    object_poses,
    surface_points_local,
    pose_order="quat_pos",
):
    """
    Compute approximate closest distance from one query point per frame
    to object surface.

    query_points_world:
        shape [T, 3]

    object_poses:
        if pose_order == "quat_pos":
            shape [T, 7] = [qw, qx, qy, qz, x, y, z]
        if pose_order == "pos_quat":
            shape [T, 7] = [x, y, z, qw, qx, qy, qz]

    surface_points_local:
        local mesh samples, shape [N, 3]

    Returns:
        distances, shape [T]
    """
    T = min(query_points_world.shape[0], object_poses.shape[0])
    distances = np.zeros(T, dtype=float)

    for t in range(T):
        if pose_order == "quat_pos":
            quat = object_poses[t, :4]
            trans = object_poses[t, 4:7]
        elif pose_order == "pos_quat":
            trans = object_poses[t, :3]
            quat = object_poses[t, 3:7]
        else:
            raise ValueError(f"Unknown pose_order: {pose_order}")

        rot = quat_wxyz_to_rotmat(quat)

        surface_world = surface_points_local @ rot.T + trans
        diff = surface_world - query_points_world[t]
        distances[t] = np.linalg.norm(diff, axis=1).min()

    return distances


def summarize_surface_distances(
    label,
    raw_point,
    scaled_point,
    robot_point,
    object_raw_pose,
    object_scaled_pose,
    qpos,
    surface_local_physical,
    scale,
):
    """
    Compare closest point-to-mesh surface distances.

    Raw/scaled object poses are [qw,qx,qy,qz,x,y,z].
    Robot qpos object pose is tail [x,y,z,qw,qx,qy,qz].
    """

    # Physical mesh for raw demo
    raw_surface_dist = closest_surface_distance_for_points(
        raw_point,
        object_raw_pose,
        surface_local_physical,
        pose_order="quat_pos",
    )

    # Physical mesh for scaled demo object pose
    scaled_physical_surface_dist = closest_surface_distance_for_points(
        scaled_point,
        object_scaled_pose,
        surface_local_physical,
        pose_order="quat_pos",
    )

    # Scaled source/demo mesh, matching object_points_local_demo = points * smpl_scale
    surface_local_scaled_demo = surface_local_physical * scale
    scaled_source_surface_dist = closest_surface_distance_for_points(
        scaled_point,
        object_scaled_pose,
        surface_local_scaled_demo,
        pose_order="quat_pos",
    )

    # Physical mesh for retargeted robot/object qpos
    object_robot_pose_pos_quat = qpos[:, -7:]
    robot_surface_dist = closest_surface_distance_for_points(
        robot_point,
        object_robot_pose_pos_quat,
        surface_local_physical,
        pose_order="pos_quat",
    )

    print(f"\n{label}")
    print("raw demo -> physical mesh surface      mean/min/max:",
          raw_surface_dist.mean(), raw_surface_dist.min(), raw_surface_dist.max())
    print("scaled demo -> physical mesh surface   mean/min/max:",
          scaled_physical_surface_dist.mean(), scaled_physical_surface_dist.min(), scaled_physical_surface_dist.max())
    print("scaled demo -> scaled source mesh surf mean/min/max:",
          scaled_source_surface_dist.mean(), scaled_source_surface_dist.min(), scaled_source_surface_dist.max())
    print("robot -> physical mesh surface         mean/min/max:",
          robot_surface_dist.mean(), robot_surface_dist.min(), robot_surface_dist.max())

    print("robot/raw surface mean ratio:",
          robot_surface_dist.mean() / raw_surface_dist.mean())
    print("robot/scaled physical surface mean ratio:",
          robot_surface_dist.mean() / scaled_physical_surface_dist.mean())
    print("robot/scaled source surface mean ratio:",
          robot_surface_dist.mean() / scaled_source_surface_dist.mean())
    
    # -------------------------
# Surface distance diagnostics
# -------------------------
print("\n=== Surface distance diagnostics ===")
surface_local_physical = sample_object_surface_points(
    OBJECT_MESH,
    sample_count=SURFACE_SAMPLE_COUNT,
    seed=42,
)

print("sampled surface points:", surface_local_physical.shape)
print("surface local bounds min:", surface_local_physical.min(axis=0))
print("surface local bounds max:", surface_local_physical.max(axis=0))

print("\n=== Direct mocap joint/object SURFACE distances ===")

for demo_joint in DEMO_JOINTS_TO_CHECK:
    if demo_joint not in joint_names:
        print(f"\nSkipping {demo_joint}: not in raw joint_names")
        continue

    robot_link = ROBOT_LINK_FOR_DEMO_JOINT[demo_joint]
    jidx = joint_names.index(demo_joint)

    raw_point = human_raw[:, jidx, :]
    scaled_point = human_scaled[:, jidx, :]
    robot_point = robot_link_positions_cache[robot_link]

    summarize_surface_distances(
        label=f"{demo_joint} -> robot link: {robot_link}",
        raw_point=raw_point,
        scaled_point=scaled_point,
        robot_point=robot_point,
        object_raw_pose=object_raw_pose[:T],
        object_scaled_pose=object_scaled_pose[:T],
        qpos=qpos,
        surface_local_physical=surface_local_physical,
        scale=scale,
    )


print("\n=== Virtual palm-center/object SURFACE distances ===")

for palm_name, palm_joint_names in PALM_CENTER_DEFS.items():
    robot_link = ROBOT_LINK_FOR_PALM_CENTER[palm_name]

    raw_palm = get_virtual_point(human_raw, joint_names, palm_joint_names)
    scaled_palm = get_virtual_point(human_scaled, joint_names, palm_joint_names)
    robot_hand = robot_link_positions_cache[robot_link]

    summarize_surface_distances(
        label=f"{palm_name} from {palm_joint_names} -> robot link: {robot_link}",
        raw_point=raw_palm,
        scaled_point=scaled_palm,
        robot_point=robot_hand,
        object_raw_pose=object_raw_pose[:T],
        object_scaled_pose=object_scaled_pose[:T],
        qpos=qpos,
        surface_local_physical=surface_local_physical,
        scale=scale,
    )