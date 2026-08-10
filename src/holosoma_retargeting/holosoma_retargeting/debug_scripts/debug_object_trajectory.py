import numpy as np

primary_path = "/home/chiara/git/holosoma/src/holosoma_retargeting/holosoma_retargeting/demo_data/dice/Traj18_object.npy"
support_path = "/home/chiara/git/holosoma/src/holosoma_retargeting/holosoma_retargeting/demo_data/dice/Traj18_object_support_fusion.npy"

table_z = 0.820431
half_z = 0.155
expected_z = table_z + half_z

primary = np.load(primary_path)
support = np.load(support_path)

def report(name, poses):
    z = poses[:, 6]
    print(name)
    print("  z first:    ", z[0])
    print("  z min:      ", z.min())
    print("  z max:      ", z.max())
    print("  z range:    ", np.ptp(z))
    print("  min error:  ", z.min() - expected_z)
    print("  max error:  ", z.max() - expected_z)
    print("  worst low frame:", int(np.argmin(z)))
    print("  worst high frame:", int(np.argmax(z)))
    print()

report("primary global Kabsch", primary)
report("support fusion", support)

diff = np.linalg.norm(primary[:, 4:7] - support[:, 4:7], axis=1)
print("primary vs support-fusion position difference")
print("  mean:", diff.mean())
print("  max: ", diff.max())
print("  worst frame:", int(np.argmax(diff)))

print()
print("z difference primary - support")
z_diff = primary[:, 6] - support[:, 6]
print("  mean:", z_diff.mean())
print("  min: ", z_diff.min())
print("  max: ", z_diff.max())
print("  worst abs frame:", int(np.argmax(np.abs(z_diff))))