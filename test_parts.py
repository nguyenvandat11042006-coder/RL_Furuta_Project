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

# Boss: vertices where Z < 0
v_boss = tris[tris[:, :, 2] < 0]
# Paddle: vertices where Z > 60
v_paddle = tris[tris[:, :, 2] > 60]

print("Boss: X center =", (v_boss[:, 0].min() + v_boss[:, 0].max())/2, "Y center =", (v_boss[:, 1].min() + v_boss[:, 1].max())/2)
print("Paddle: X center =", (v_paddle[:, 0].min() + v_paddle[:, 0].max())/2, "Y center =", (v_paddle[:, 1].min() + v_paddle[:, 1].max())/2)
print("Boss Y min, max:", v_boss[:, 1].min(), v_boss[:, 1].max())
print("Paddle Y min, max:", v_paddle[:, 1].min(), v_paddle[:, 1].max())
