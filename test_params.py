# In furuta_env.py __init__:
# We should set effort limits:
# effort_limits = torch.zeros((self.num_envs, self.robot.num_joints), device=self.device)
# effort_limits[:, self._arm_dof_idx] = 0.4
# effort_limits[:, self._pend_dof_idx] = 0.0 # ZERO torque allowed on pendulum!
# self.robot.write_joint_effort_limit_to_sim(effort_limits)
#
# ALSO look at furuta_isaac.urdf:
# line 106: <dynamics damping="0.002" friction="0.001" />
# In reality from sysid_params_rig1.json:
# coulomb_friction: 0.000018 Nm
# viscous_friction: 0.000010 N*m*s/rad
# So damping="0.00001" friction="0.00002"!
# That was 100x exaggerated in the URDF!
