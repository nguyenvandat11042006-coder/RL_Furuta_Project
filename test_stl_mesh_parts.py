# LOOK AT THAT HISTOGRAM:
# Vertices are at [-9, 8] and [44, 80]!
# THERE ARE 0 VERTICES BETWEEN 8.8 and 44.4 in the STL file!
# WHY?!
# Because the physical pendulum consists of:
# 1) A 3D-printed bottom hub/boss (that fits the 608 bearing): Z from -9 to +8 mm!
# 2) A 3D-printed top paddle (with coin slot): Z from 44 to 80 mm!
# 3) Between them (from 8 to 44 mm):
# In reality it is a CARBON FIBER TUBE or METAL ROD inserted between the hub and the paddle!
# Wait, or in the STL, the cylinder connecting them is separate or what?
# Let's inspect the triangles of the STL!
import struct
import numpy as np

stl_path = r"C:\RL_Furuta_Project\rotary-inverted-pendulum\model\meshes\pendulum.stl"
with open(stl_path, "rb") as f:
    f.read(80)
    num_tri = struct.unpack("<I", f.read(4))[0]
    print(f"Num triangles: {num_tri}")
