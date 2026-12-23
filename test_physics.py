import numpy as np

# In furuta_isaac.urdf:
# link pendulum:
# inertial origin: xyz = [0, 0, -0.051]
# When joint angle = pi (upright):
# rotation about joint axis (arm X axis) by angle pi:
# [x, y, z] -> [x, -y, -z]
# [0, 0, -0.051] -> [0, 0, +0.051]
# Notice COM has x=0, y=0!
# At joint angle = pi, COM is at [0, 0, +0.051], which is directly above the pivot!
# Torque due to gravity: tau = m * g * r_com_y
# At angle = pi, r_com_y = 0. So upright is indeed theta = pi.

# Now why did the terminal say:
# "Độ lệch góc Pendulum TB: 10.74 độ | Vị trí Arm TB: 24.09 độ"?
# If the pendulum is leaning at 10.74 degrees, gravity produces an overturning torque:
# tau = m * g * L * sin(10.74 deg)
# m = 0.014 kg, g = 9.81, L = 0.051 m
tau = 0.014 * 9.81 * 0.051 * np.sin(np.radians(10.74))
print("Overturning torque at 10.74 deg:", tau, "Nm")
print("Why would a pendulum stay leaning at 10.74 degrees without falling?!")
