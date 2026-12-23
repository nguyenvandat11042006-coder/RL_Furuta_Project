# Let's also check if there is an angle offset in the visual tag itself:
# <link name="pendulum">
#   <visual>
#     <origin xyz="0 0 0" rpy="3.14159265 0 -1.57079633" />
#     <geometry>
#       <mesh filename="meshes/pendulum.stl" scale="0.001 0.001 0.001" />
#     </geometry>
#     <material name="pendulum_red" />
#   </visual>
# </link>
#
# Let's check the STL mesh itself:
# Does the rod in pendulum.stl go along exact Z axis?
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

# Find center of vertices at various Z heights (e.g. at Z=10, Z=40, Z=70):
for z_target in [10, 30, 50, 70]:
    mask = np.abs(verts[:, 2] - z_target) < 1.0
    v_slice = verts[mask]
    if len(v_slice) > 0:
        mean_x = np.mean(v_slice[:, 0])
        mean_y = np.mean(v_slice[:, 1])
        print(f"At Z={z_target}: mean X={mean_x:.4f}, mean Y={mean_y:.4f}")
