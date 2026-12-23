import numpy as np

# RPY of pendulum visual in URDF: 3.14159265 0 -1.57079633
# Roll = pi, Pitch = 0, Yaw = -pi/2
cr = np.cos(np.pi); sr = np.sin(np.pi)
cp = 1.0; sp = 0.0
cy = np.cos(-np.pi/2); sy = np.sin(-np.pi/2)

Rx = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
Rz = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
# URDF standard RPY is Rz * Ry * Rx
R = Rz @ Rx
print("Rotation matrix R (takes mesh vector to link frame):")
print(R)

# Mesh points:
# Pivot boss is at mesh (0, 0, 0)
# Rod goes from mesh Z=0 up to Z=80
rod_mesh = np.array([0, 0, 80])
rod_link = R @ rod_mesh
print("Rod top in link frame at angle 0:", rod_link)

# Paddle flat normal: mesh is flat plate in x-z plane, so normal is Y axis:
normal_mesh = np.array([0, 1, 0])
normal_link = R @ normal_mesh
print("Paddle normal in link frame:", normal_link)

# Joint origin in arm: xyz = 0.062, 0, 0.014
# Joint axis = 1, 0, 0 (along arm X!)
print("When joint angle = pi (upright):")
# Rotation about link X by pi:
Rx_pi = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
rod_link_upright = Rx_pi @ rod_link
print("Rod top in arm frame when joint = pi:", rod_link_upright)
print("Normal in arm frame when joint = pi:", Rx_pi @ normal_link)
