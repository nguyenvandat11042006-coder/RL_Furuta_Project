# LOOK AT THAT OUTPUT:
# Boss:   X center = 0.0, Y center = +5.5 mm  (Y from -3.0 to +14.0 mm)
# Paddle: X center = 0.0, Y center = 0.0 mm   (Y from -3.0 to +3.0 mm)
# Rod:    X center = 0.0, Y center = 0.0 mm   (Y from -3.0 to +3.0 mm)
#
# IN MESH COORDINATES:
# The rod and paddle are centered at Y = 0.0!
# The boss (vòng bi/chốt cắm vào thanh xanh) extends from Y = -3.0 to Y = +14.0 mm, centered at Y = +5.5 mm!
#
# NOW LOOK AT URDF ROTATION MATRIX:
# R = [[ 0, -1,  0],
#      [-1,  0,  0],
#      [ 0,  0, -1]]
# In the link frame:
# Vector in mesh [X_mesh, Y_mesh, Z_mesh]:
# X_link = -Y_mesh !
# Y_link = -X_mesh !
# Z_link = -Z_mesh !
#
# LOOK AT THIS:
# X_link = -Y_mesh!
# In the mesh, the boss has Y = +5.5 mm (an offset along mesh Y)!
# Therefore, in the link frame, the boss has X = -5.5 mm!
# BUT THE ROD AND PADDLE HAVE Y_mesh = 0.0, so in the link frame, X_link = 0.0!
#
# AND WHAT IS THE JOINT AXIS?!
# The joint axis is X!
# So the pivot axis is along X!
# But the boss is at X = -5.5 mm while the rod is at X = 0.0 mm!
# That is an offset along X of 5.5 mm (the length of the bearing pin)!
#
# Now what about the angle?!
# Why was the pendulum tilted by ~10-15 degrees in Photo 1 and Photo 2?!
# Let's check play_ppo.py when running with the loaded model!
