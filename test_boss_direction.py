# Wait, is there ALSO a visual mounting offset?
# Let's check:
# In `furuta_isaac.urdf`:
# arm_to_pendulum joint origin: xyz="0.062 0 0.014" rpy="0 0 0"
# In model.urdf:
# arm_to_pendulum joint origin: xyz="0.062 0 0.014" rpy="0 0 0"
#
# BUT what about the mesh visual origin?
# In `furuta_isaac.urdf`:
# <link name="pendulum">
#   <visual>
#     <origin xyz="0 0 0" rpy="3.14159265 0 -1.57079633" />
#     <geometry>
#       <mesh filename="meshes/pendulum.stl" scale="0.001 0.001 0.001" />
#
# In test_parts.py:
# Boss:   X center = 0.0, Y center = +5.5 mm  (Y from -3.0 to +14.0 mm)
# Paddle: X center = 0.0, Y center = 0.0 mm
# Rod:    X center = 0.0, Y center = 0.0 mm
#
# Wait! Look at the URDF comment in model.urdf:
# "The mesh is a flat plate in its own x-z plane, rod along +z,
#  pivoting about an 8.1 mm boss whose axis runs along the mesh's
#  *y* through mesh (x=0, z=0). The origin already sits on that
#  axis, so no translation is needed — only a rotation taking
#  mesh y onto this link's x (the hinge) and mesh z onto -z, so
#  the rod hangs at joint angle zero. Yaw is -pi/2 rather than
#  +pi/2 because the boss points inboard, toward the motor: its
#  9.5 mm could not otherwise reach the arm's bearing pocket."
#
# Look at that comment:
# "Yaw is -pi/2 rather than +pi/2 because the boss points inboard, toward the motor:
# its 9.5 mm could not otherwise reach the arm's bearing pocket."
#
# But look at Photo 1 and Photo 2:
# The boss (vòng bi đỏ) is pointing OUTBOARD or INBOARD?!
# In Photo 1: the boss is on the side facing AWAY from the arm body!
# Wait! Look at Photo 1:
# The blue arm has a bearing hole at the end.
# In Photo 1: the red boss is on the OUTSIDE!
# If the boss points OUTBOARD instead of INBOARD, the red rod is shifted away from the arm!
