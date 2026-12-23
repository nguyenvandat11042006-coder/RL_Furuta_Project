# Now look at the user's second complaint and photos:
# Photo 1 (media_1795155301745_8a0ea148.jpg):
# Look at the blue arm.
# Look at the red pendulum.
# The red pendulum is attached to the tip of the blue arm.
# The axis of the blue arm is horizontal.
# The red pendulum: the round paddle is at the top. The round boss is at the bottom.
# Is the red pendulum perpendicular to the blue arm?
# Notice: the red pendulum rod is tilted relative to the vertical line of the base!
# In Photo 1: the base is a square cube sitting on the ground plane.
# The vertical edges of the base cube go straight up.
# The blue arm is horizontal.
# BUT the red pendulum is tilted to the left by ~12 degrees!
# And in Photo 2 (media_1795155322206_c9240476.jpg):
# The camera is looking straight along the blue arm.
# The base cube is upright.
# The red pendulum is tilted to the right by ~8 degrees!
# Why is the red pendulum leaning?!
# Because in simulation, the joint angle `arm_to_pendulum` is NOT 180.0 degrees (pi rad)!
# It is at 190.74 degrees (or 169.26 degrees) - i.e. 10.74 degrees off vertical!
# Why is it staying at 10.74 degrees instead of 0 degrees (vertical)?
# 1. In furuta_env.py:
#    `theta = wrap_angle_to_pi(pend_raw_pos - math.pi) + self.env_theta_bias`
#    `dr_theta_bias_max_rad = 0.03`
# 2. But during training:
#    In compute_furuta_rewards:
#    `theta = wrap_angle_to_pi(pend_raw_pos - math.pi)`
# 3. And why did the policy stop at 10.74 degrees instead of 0 degrees?
#    BECAUSE OF FRICTION!
#    In a system with huge Coulomb friction (0.001 Nm), there is a wide "deadband"
#    around upright where gravity cannot overcome static friction!
#    Inside this deadband [-11 deg, +11 deg], the pendulum DOES NOT FALL even if you don't move the arm!
#    So the RL policy learned: "I just need to move the arm until the pendulum enters the friction deadband,
#    and then I can stop moving the arm, because friction will hold the pendulum upright for me!"
