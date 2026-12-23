# LOOK AT sysid_params_rig1.json:
# coulomb_friction_N_m: 1.846467096315846e-05 (0.000018 Nm!)
# viscous_friction_N_m_s: 9.899130726538984e-06 (0.0000099 Nm*s/rad!)
#
# BUT in furuta_isaac.urdf:
# damping="0.002" (200 TIMES BIGGER than reality!)
# friction="0.001" (55 TIMES BIGGER than reality!)
# AND in furuta_env.py before:
# damping=0.002, friction=0.001!
#
# With damping=0.002 and friction=0.001 on a 14-gram pendulum:
# The joint friction is 55-200 times higher than the real 608 ball bearing!
# The real bearing has almost ZERO friction (coulomb ~ 0.000018 Nm).
# When friction is 0.001, at 10 degrees (torque 0.0013 Nm), friction almost completely locks the pendulum in place!
# That explains EXACTLY why "nó cứ đứng im trên đó như bị cứng khớp hoặc kh có tí trọng lực thực tế nào"!
print("Root cause 1 found: Friction and damping in URDF/env were 100x too large!")
