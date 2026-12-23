import math
import sys
import time

from isaaclab.app import AppLauncher

app_launcher = AppLauncher({"headless": False, "visualizer": ["kit"]})
simulation_app = app_launcher.app

import torch
from furuta_env import FurutaEnv, FurutaEnvCfg

def test_physics():
    cfg = FurutaEnvCfg()
    cfg.scene.num_envs = 1
    cfg.enable_domain_randomization = False
    cfg.termination_theta_rad = 1000.0  # Tắt hẳn reset
    cfg.episode_length_s = 10000.0
    env = FurutaEnv(cfg=cfg)

    # Đặt góc ban đầu của con lắc lệch 90 độ (nằm ngang) để xem rơi tự do
    joint_pos = env.robot.data.joint_pos.clone()
    joint_vel = env.robot.data.joint_vel.clone()
    joint_pos[:, env._arm_dof_idx] = 0.0
    joint_pos[:, env._pend_dof_idx] = 1.5708  # 90 độ (nằm ngang)
    joint_vel[:] = 0.0
    env.robot.write_joint_state_to_sim(joint_pos, joint_vel)

    print("\n" + "=" * 70)
    print(" BẮT ĐẦU TEST RƠI TỰ DO DƯỚI TRỌNG LỰC (RENDER REAL-TIME MAX SPEED)")
    print("=" * 70)

    # Đặt góc nhìn Camera để quan sát
    cam_eye = (0.28, -0.28, 0.22)
    cam_lookat = (0.0, -0.04, 0.09)
    env.sim.set_camera_view(eye=cam_eye, target=cam_lookat)

    step_dt = env.step_dt  # 0.02s (50 Hz)
    action = torch.zeros((1, 1), device=env.device)

    start_sim_time = time.time()
    steps_total = 0

    while simulation_app.is_running():
        # KHÔNG DÙNG time.sleep() ĐỂ CARD MÀN HÌNH VÀ VẬT LÝ CHẠY HẾT CÔNG SUẤT
        env.step(action)
        simulation_app.update()
        steps_total += 1

        if steps_total % 25 == 0:
            pos = env.robot.data.joint_pos[0, env._pend_dof_idx].item()
            vel = env.robot.data.joint_vel[0, env._pend_dof_idx].item()
            pos_deg = math.degrees(pos)
            real_fps = steps_total / max(0.001, (time.time() - start_sim_time))
            print(f"Bước {steps_total:4d} | FPS thực tế: {real_fps:5.1f} | Góc con lắc: {pos_deg:+6.1f}° | Vận tốc góc: {vel:+6.2f} rad/s")

    env.close()

if __name__ == "__main__":
    try:
        test_physics()
    finally:
        simulation_app.close()
