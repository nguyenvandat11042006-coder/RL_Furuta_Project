# Tên file: C:\RL_Furuta_Project\test_drop_90_3d.py
# Chức năng: Mở cửa sổ 3D Isaac Sim, giữ cánh tay đứng yên và thả con lắc từ góc 90 độ (nằm ngang)
#            ở tốc độ thời gian thực (1x) để kiểm chứng trọng lực, hướng rơi và chu kỳ dao động.

import argparse
import math
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Kiểm chứng thả rơi con lắc từ 90 độ trên 3D Isaac Sim.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

PROJECT_DIR = r"C:\RL_Furuta_Project"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from furuta_env import FurutaEnv, FurutaEnvCfg


def main():
    cfg = FurutaEnvCfg()
    cfg.scene.num_envs = 1
    cfg.enable_domain_randomization = False
    cfg.enable_random_pushes = False
    cfg.episode_length_s = 9999.0
    cfg.sim.use_fabric = False
    cfg.sim.device = "cpu"  # Cho chạy 30 giây liên tục không tự reset

    env = FurutaEnv(cfg=cfg)
    # Đặt góc nhìn camera cận cảnh vào con lắc
    env.sim.set_camera_view(eye=[0.26, 0.26, 0.20], target=[0.0, 0.0, 0.08])

    env.reset()

    # Đặt cánh tay đứng yên tại 0 độ, con lắc nằm ngang đúng 90 độ (pi/2 rad) so với phương treo xuôi
    joint_pos = torch.zeros((1, env.robot.num_joints), device=env.device)
    joint_vel = torch.zeros((1, env.robot.num_joints), device=env.device)
    joint_pos[0, env._arm_dof_idx] = 0.0
    joint_pos[0, env._pend_dof_idx] = math.radians(90.0)
    env.robot.write_joint_state_to_sim(joint_pos, joint_vel)
    env.motor_pos_target[:] = 0.0
    env.motor_vel_cmd[:] = 0.0

    print("\n" + "=" * 72)
    print(" KIỂM CHỨNG 3D: THẢ CON LẮC TỪ GÓC +90.0 ĐỘ (NẰM NGANG) - TỐC ĐỘ THỰC 1x")
    print(" Kỳ vọng: Con lắc rơi xuống qua đáy 0°, văng sang -90° với chu kỳ ~0.55s")
    print("=" * 72)

    zero_action = torch.zeros((1, 1), device=env.device)

    # Giữ yên 1 giây đầu cho bạn kịp nhìn rõ góc 90 độ trên màn hình 3D
    for _ in range(35):
        simulation_app.update()
        time.sleep(env.step_dt)

    # Thả rơi tự do trong 10 giây (350 bước ở 35 Hz) ở tốc độ thời gian thực
    step = 0
    while simulation_app.is_running():
        step += 1
        if not simulation_app.is_running():
            break

        t_start = time.perf_counter()
        env.step(zero_action)
        simulation_app.update()

        if step % 5 == 0 or step == 1:
            t_sim = step * env.step_dt
            arm_deg = math.degrees(env.robot.data.joint_pos[0, env._arm_dof_idx].item())
            pend_deg = math.degrees(env.robot.data.joint_pos[0, env._pend_dof_idx].item())
            pend_vel = env.robot.data.joint_vel[0, env._pend_dof_idx].item()
            print(f"t = {t_sim:5.2f}s | Arm = {arm_deg:+6.2f}° | Pendulum = {pend_deg:+7.2f}° | Vận tốc = {pend_vel:+7.2f} rad/s")

        # Chờ cho khớp thời gian thực 1x (28.57 ms/bước) để mắt dễ quan sát
        elapsed = time.perf_counter() - t_start
        if elapsed < env.step_dt:
            time.sleep(env.step_dt - elapsed)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()