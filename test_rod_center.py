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
tris = np.array(tris)

z_min = tris[:, :, 2].min(axis=1)
z_max = tris[:, :, 2].max(axis=1)
spanning = (z_min < 15) & (z_max > 40)
span_tris = tris[spanning]

xs = span_tris[:, :, 0]
ys = span_tris[:, :, 1]
print(f"Rod X: min={xs.min():.3f}, max={xs.max():.3f}, center={(xs.min()+xs.max())/2:.3f}")
print(f"Rod Y: min={ys.min():.3f}, max={ys.max():.3f}, center={(ys.min()+ys.max())/2:.3f}")
print(f"Rod radius: {(xs.max()-xs.min())/2:.3f} mm")
