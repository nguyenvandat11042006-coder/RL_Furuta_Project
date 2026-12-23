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

print("Unique Z rounded to integer:", np.unique(np.round(verts[:, 2], 0)))
print("Z min, max:", verts[:, 2].min(), verts[:, 2].max())
print("Histogram of Z:")
hist, bin_edges = np.histogram(verts[:, 2], bins=10)
for i in range(len(hist)):
    print(f"  [{bin_edges[i]:.1f}, {bin_edges[i+1]:.1f}]: {hist[i]} vertices")
