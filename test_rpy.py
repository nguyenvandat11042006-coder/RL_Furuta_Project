# LOOK AT PHOTO 2 (media_1795155322206_c9240476.jpg) AGAIN VERY CAREFULLY:
# Base is dark grey box.
# On top of base is blue arm.
# The blue arm is horizontal, pointing to the right.
# At the right end of the blue arm:
# The red pendulum is mounted.
# The red pendulum has a circular boss at the bottom, a neck/rod, and a circular paddle at the top.
# Look at the rod connecting the boss to the paddle:
# IS IT VERTICAL?
# NO! It is leaning to the right by about 5-8 degrees!
# Why is it leaning to the right (outward, away from the base)?
# Wait, why would it lean to the right?
# If the joint axis is along the blue arm (horizontal axis pointing right),
# rotating around that axis can ONLY rotate the pendulum into the screen or out of the screen!
# It CANNOT lean to the right or left in the 2D projection plane of Photo 2!
# BUT IN PHOTO 2 IT IS LEANING TO THE RIGHT!
# How can a 3D object rotate around an axis pointing right and appear to lean to the right?
# ONLY IF:
# The mesh itself or the visual frame has an initial pitch/yaw tilt!
# Let's check the visual frame in furuta_isaac.urdf:
# <origin xyz="0 0 0" rpy="3.14159265 0 -1.57079633" />
# In model.urdf:
# <origin xyz="0 0 0" rpy="3.14159265 0 -1.57079633" />
# Wait! Let's check what 3.14159265 0 -1.57079633 does to the STL!
