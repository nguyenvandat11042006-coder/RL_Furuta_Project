import struct
import numpy as np

stl_path = r"C:\RL_Furuta_Project\rotary-inverted-pendulum\model\meshes\pendulum.stl"
with open(stl_path, "rb") as f:
    f.read(80)
    num_tri = struct.unpack("<I", f.read(4))[0]
    verts = []
    for _ in range(num_tri):
        f.read(12)
        for _ in range(3):
            verts.append(struct.unpack("<fff", f.read(12)))
        f.read(2)
verts = np.array(verts)

# In mesh coordinates:
# The boss is at the bottom (around Z=0).
# The rod is between Z=10 and Z=50.
# The paddle is at Z=50 to Z=80.

mask_boss = (verts[:, 2] >= -5) & (verts[:, 2] <= 5)
mask_rod = (verts[:, 2] >= 20) & (verts[:, 2] <= 40)
mask_paddle = (verts[:, 2] >= 60) & (verts[:, 2] <= 80)

print("Boss (Z ~ 0):")
print("  X range:", verts[mask_boss, 0].min(), verts[mask_boss, 0].max(), "mean:", verts[mask_boss, 0].mean())
print("  Y range:", verts[mask_boss, 1].min(), verts[mask_boss, 1].max(), "mean:", verts[mask_boss, 1].mean())

print("Rod (Z ~ 30):")
print("  X range:", verts[mask_rod, 0].min(), verts[mask_rod, 0].max(), "mean:", verts[mask_rod, 0].mean())
print("  Y range:", verts[mask_rod, 1].min(), verts[mask_rod, 1].max(), "mean:", verts[mask_rod, 1].mean())

print("Paddle (Z ~ 70):")
print("  X range:", verts[mask_paddle, 0].min(), verts[mask_paddle, 0].max(), "mean:", verts[mask_paddle, 0].mean())
print("  Y range:", verts[mask_paddle, 1].min(), verts[mask_paddle, 1].max(), "mean:", verts[mask_paddle, 1].mean())
