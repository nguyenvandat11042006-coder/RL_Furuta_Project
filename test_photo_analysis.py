# Look closely at Photo 1:
# The blue arm is along the line connecting the motor shaft to the bearing.
# Look at the red pendulum:
# The bottom circular boss of the red pendulum is connected to the bearing on the blue arm.
# BUT THE SHAFT OF THE RED PENDULUM IS TILTED LATERALLY (along the length of the blue arm)!
# WAIT!
# LOOK AT PHOTO 1 (media_1795155301745_8a0ea148.jpg):
# Is the red pendulum tilted along the blue arm (pitch), or across the blue arm (roll)?
# In Photo 1:
# The blue arm extends from right-rear to left-front.
# The red pendulum is at the left-front tip.
# The red pendulum is leaning back towards the right-rear (towards the motor shaft) or leaning to the side?
# Wait! Look at Photo 2 (media_1795155322206_c9240476.jpg):
# The blue arm extends horizontally to the right.
# The red pendulum is at the right end.
# Look at the red pendulum: IT IS LEANING TO THE RIGHT, away from the blue arm!
# WAIT! The joint axis is (1, 0, 0) - which is along the blue arm!
# Rotation around (1, 0, 0) should swing the pendulum IN AND OUT OF THE SCREEN (perpendicular to the blue arm)!
# But in Photo 2, the blue arm is pointing RIGHT, and the red pendulum is tilted to the RIGHT (in the plane of the arm and vertical Z)!
# THAT IS IMPOSSIBLE FOR A REVOLUTE JOINT WITH AXIS ALONG X UNLESS:
# EITHER:
# 1) The joint axis in USD is NOT along X!
# OR:
# 2) The visual rotation <origin rpy="..."> or link orientation is completely wrong!
