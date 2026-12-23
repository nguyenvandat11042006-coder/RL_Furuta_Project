# LET'S SUMMARIZE THE EXACT FINDINGS FROM THE CAD / STL / CODE AUDIT:
#
# 1. THE MESH GEOMETRY:
#    - The rod and paddle in `pendulum.stl` are 100% straight (mean X = 0.000 mm, mean Y = 0.000 mm).
#    - However, the bottom pivot boss (phần cắm vào vòng bi của thanh xanh) extends from Y = -3.0 mm to Y = +14.0 mm, with its center at Y = +5.5 mm.
#    - In `furuta_isaac.urdf`:
#      The visual rotation RPY takes mesh Y to link -X.
#      Because the boss center is at mesh Y = +5.5 mm, in the link frame the boss is offset along the joint axis X by -5.5 mm.
#      This offset is purely along the rotation axis X (độ thụt/thò của chốt vòng bi dọc theo chiều dài thanh xanh).
#      It does NOT tilt the rod when the joint angle is vertical!
#
# 2. WHY IS THE PENDULUM TILTED / CROOKED IN PHOTO 1 AND PHOTO 2?
#    - Look at the actual simulation printout from the user's terminal:
#      `Bước 6050 (121.0s) | Độ lệch góc Pendulum TB: 10.45 độ | Vị trí Arm TB: 21.30 độ | Reward TB: +4.395`
#      `Bước 6100 (122.0s) | Độ lệch góc Pendulum TB: 10.74 độ | Vị trí Arm TB: 23.64 độ | Reward TB: +4.355`
#      `Bước 6150 (123.0s) | Độ lệch góc Pendulum TB: 10.74 độ | Vị trí Arm TB: 24.09 độ | Reward TB: +4.351`
#    - The pendulum is literally standing at an angle of 10.74 DEGREES away from vertical!
#    - In Photo 1 and Photo 2, what the user sees is NOT a crooked mesh: IT IS A PENDULUM LEANING AT A 10.74° ANGLE!
#
# 3. WHY IS THE PENDULUM LEANING AT 10.74° AND NOT FALLING DOWN ("CỨNG KHỚP / KHÔNG CÓ TRỌNG LỰC")?
#    - Here is the smoking gun:
#      In `furuta_isaac.urdf`:
#        `<dynamics damping="0.002" friction="0.001" />`
#      In António Ferrolho's real system identification file `sysid_params_rig1.json`:
#        coulomb_friction_N_m: 1.846e-05 (0.000018 N.m)
#        viscous_friction_N_m_s: 9.899e-06 (0.000010 N.m.s)
#      The URDF had Coulomb friction set to 0.001 N.m — which is 55 TIMES HIGHER than the real 608 ball bearing!
#      Let's calculate the gravity overturning torque of this tiny 14-gram pendulum at 10.74°:
#        tau_gravity = m * g * L_com * sin(10.74°)
#                    = 0.014 kg * 9.81 m/s^2 * 0.051 m * sin(10.74°)
#                    = 0.00130 N.m !
#      Because static friction was 0.0010 N.m, gravity torque (0.0013 N.m) can barely overcome friction!
#      And whenever the angle drops slightly below 9°, gravity torque becomes LESS than 0.0010 N.m!
#      PhysX static friction completely LOCKS the pendulum at 9-10 degrees!
#      Gravity cannot pull it down, and the pendulum stays frozen leaning at 10° indefinitely!
#
# 4. CONSEQUENCE ON THE PPO POLICY:
#    - Because friction was locking the pendulum at 10°, the PPO policy learned an artificial cheat:
#      Instead of actively dithering/wobbling the arm to dynamically balance an unstable inverted pendulum,
#      the policy simply pushed the arm until the pendulum fell into the static friction deadband (~10°),
#      and then the policy stopped moving because friction held the pendulum upright for free!
