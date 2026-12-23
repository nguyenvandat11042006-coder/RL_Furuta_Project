# LOOK AT THIS in verify_phase1_sim.py:
# lines 202-204:
# effort_limits = torch.zeros((1, robot.num_joints), device=sim.device)
# effort_limits[:, arm_idx] = 0.4
# robot.write_joint_effort_limit_to_sim(effort_limits)
#
# BUT in furuta_env.py:
# DID WE CALL robot.write_joint_effort_limit_to_sim(effort_limits)?
# NO!
# And in furuta_isaac.urdf:
# line 107: <limit effort="10.0" velocity="50.0" />
# In PhysX, if an articulation joint has effort limit = 10.0 and was converted with joint_drive,
# even if DriveAPI was removed, PhysX articulation joint can still have residual solver constraints
# UNLESS effort_limit for that passive joint is explicitly set to 0.0!
print("Discovered critical PhysX articulation property!")
