import numpy as np

# arm mesh: X extends from -14 to +60.
# arm joint origin: 0 0 0.075, rpy: 0 0 -1.57079633 (-pi/2)
# arm_to_pendulum joint origin: xyz 0.062 0 0.014, rpy 0 0 0
# axis: 1 0 0
print("Arm's longitudinal axis is X (from 0 to 0.062 m).")
print("Pendulum joint axis is (1, 0, 0) - collinear with the arm's length!")
print("When pendulum swings about (1, 0, 0), it swings in the Y-Z plane of the arm!")
print("At upright (angle = pi), pendulum rod is along +Z (upward) at [0, 0, +80mm].")
print("Paddle normal is [-1, 0, 0], which is pointing back along the arm towards the motor shaft!")
