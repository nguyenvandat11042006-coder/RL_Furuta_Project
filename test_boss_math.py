import numpy as np

# Let's test the boss orientation under rpy:
# Mesh boss center: [0, 5.5, 0] mm
# Under R (roll=pi, pitch=0, yaw=-pi/2):
# R = [[ 0, -1,  0],
#      [-1,  0,  0],
#      [ 0,  0, -1]]
boss_mesh = np.array([0, 5.5, 0])
boss_link = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]) @ boss_mesh
print("Boss in link frame:", boss_link) # [-5.5, 0, 0]

# Now, joint origin on arm: [0.062, 0, 0.014] m = [62, 0, 14] mm.
# Arm link:
# Motor shaft is at [0, 0, 0].
# Arm extends along +X from 0 to 62 mm.
# The bearing pocket on the arm is at X = 62 mm.
# If boss in link frame has X = -5.5 mm:
# Then in arm frame: 62 + (-5.5) = 56.5 mm (INBOARD, toward the motor shaft)!
# So the boss extends back towards the motor shaft, INTO the bearing pocket of the arm!
# And the rod is at X = 62 mm (at the tip of the arm)!
#
# Now, what if yaw was +pi/2 instead?
# Then R would be:
# [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
# Then boss would be at +5.5 mm (OUTBOARD, past 62 mm to 67.5 mm)!
# In the CAD: the bearing is at 62 mm, and the boss must sit in the bearing (56.5 to 62 mm)!
# So rpy="3.14159265 0 -1.57079633" is mathematically and physically EXACT!
