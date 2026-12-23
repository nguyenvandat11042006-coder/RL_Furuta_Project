# In furuta_isaac.urdf:
# line 106: <dynamics damping="0.002" friction="0.001" />
# tau = 0.0013 Nm!
# Notice friction = 0.001 Nm!
# Coulomb friction = 0.001 Nm!
# If Coulomb static friction is 0.001 Nm, and gravity overturning torque at 10 deg is 0.0013 Nm,
# static friction can almost completely stop the 14-gram pendulum from falling!
# Even worse: in UrdfConverterCfg:
# joint_drive=UrdfConverterCfg.JointDriveCfg(
#     drive_type="force",
#     target_type="velocity",
#     gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.002),
# )
# And in ensure_furuta_usd_exists:
# When URDF was converted to USD, what drive was baked into the USD asset?
print("Investigating friction and baked USD drive...")
