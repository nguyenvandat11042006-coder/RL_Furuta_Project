import numpy as np

# In furuta_isaac.urdf:
# base_to_arm joint origin: xyz="0 0 0.075" rpy="0 0 -1.57079633"
# At joint angle 0 rad:
# Arm points in direction of -pi/2 yaw (along negative Y in base frame!)
# Arm joint origin is (0, 0, 0.075).
# So the tip of the arm (where the pendulum sits) is at:
# X = 0.062 * cos(-pi/2) = 0.0 m
# Y = 0.062 * sin(-pi/2) = -0.062 m
# Z = 0.075 + 0.014 = 0.089 m
#
# AND the paddle normal is pointing back towards the motor:
# Along the arm, from tip back to base (along +Y in base frame)!
# So the flat paddle faces along +Y (towards the base) and -Y (away from the base)!
# To view the paddle flat from the FRONT:
# The camera should be at negative Y looking in the +Y direction!
# For example:
# eye = (0.0, -0.40, 0.16)
# lookat = (0.0, -0.04, 0.09)
# From this angle, you are looking directly down the arm onto the flat face of the red paddle!
# Just like the web demo photo!
print("Optimal direct front camera view:")
print("eye = (0.0, -0.38, 0.16), lookat = (0.0, -0.04, 0.09)")
