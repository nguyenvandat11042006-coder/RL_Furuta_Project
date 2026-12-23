# The mesh itself is laser-straight (mean X=0.00, mean Y=0.00).
# So the mesh is NOT crooked!
# Why does it look tilted in the photos?
# LOOK AT THE PHOTOS media_1795155301745_8a0ea148.jpg and media_1795155322206_c9240476.jpg:
# In Photo 1:
# The pendulum is rotated away from vertical by about 10-12 degrees!
# Because joint position theta is NOT at 180 degrees (vertical), it's at ~191 degrees!
# And why is it standing there at 191 degrees instead of falling down?
# Because:
# 1) When train_ppo.py was run, it trained with the old URDF / old env where friction was huge (0.001) or joint drive was present!
# 2) Let's check verify_phase1_sim.py or run a quick test to see:
# If we drop the pendulum freely from 10 degrees, what happens now without any policy?
print("Mesh is perfectly straight. The tilt is 100% the joint angle itself!")
