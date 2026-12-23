# Now look at Photo 2 (media_1795155322206_c9240476.jpg) and Photo 1 (media_1795155301745_8a0ea148.jpg):
# Why does the user say:
# "nó bị méo rõ luôn chứ không phải tại góc nhìn đâu, với con lắc chắc chắn đang bị vấn đề j r chứ nó di chuyển kh đúng với thực tế"
# Look at the evidence:
# 1. "nó bị méo rõ luôn chứ không phải tại góc nhìn đâu":
#    In Photo 2:
#    Look at the blue arm: it is horizontal.
#    Look at the red pendulum: the red shaft is literally tilted by ~10 degrees relative to the vertical Z axis!
#    The user calls this "méo / lệch".
#    They don't mean the plastic rod is bent like a banana.
#    They mean: "Why is the pendulum standing at an angle of 10 degrees instead of being straight up at 90 degrees to the arm / vertical, and why is it frozen there without falling?!"
#
# 2. "với con lắc chắc chắn đang bị vấn đề j r chứ nó di chuyển kh đúng với thực tế":
#    EXACTLY! An inverted pendulum leaning at 10 degrees CANNOT stay frozen in mid-air in real life!
#    Gravity MUST pull it down immediately!
#    The reason it didn't fall is the HUGE STATIC FRICTION (0.001 N.m) in the URDF + previous ActuatorCfg damping!
#
# Let's verify what happens when we fix:
# 1) In furuta_isaac.urdf: set friction to 0.00002 and damping to 0.00001 (matching the real sysid).
# 2) In furuta_env.py: ensure USD conversion uses zero joint drive, and passive joint has zero effort.
