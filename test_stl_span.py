import struct
import numpy as np

stl_path = r"C:\RL_Furuta_Project\rotary-inverted-pendulum\model\meshes\pendulum.stl"
with open(stl_path, "rb") as f:
    f.read(80)
    num_tri = struct.unpack("<I", f.read(4))[0]
    tris = []
    for _ in range(num_tri):
        f.read(12)
        v = []
        for _ in range(3):
            v.append(struct.unpack("<fff", f.read(12)))
        f.read(2)
        tris.append(v)
tris = np.array(tris) # shape: (num_tri, 3, 3)

# Check if any triangle spans across Z=20
z_min = tris[:, :, 2].min(axis=1)
z_max = tris[:, :, 2].max(axis=1)
spanning = (z_min < 15) & (z_max > 40)
print("Triangles spanning from bottom (<15) to top (>40):", np.sum(spanning))
span_tris = tris[spanning]
for i in range(min(5, len(span_tris))):
    print(f"Triangle {i}:")
    for j in range(3):
        print(f"  v{j}: X={span_tris[i, j, 0]:.2f}, Y={span_tris[i, j, 1]:.2f}, Z={span_tris[i, j, 2]:.2f}")
