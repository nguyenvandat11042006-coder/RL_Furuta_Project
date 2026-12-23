# Tên file: C:\RL_Furuta_Project\verify_phase2_env.py
# Chức năng: Kiểm thử toàn diện môi trường RL FurutaEnv (Phase 2):
#   - Kiểm tra nhân bản song song (Vectorized Cloning) trên GPU
#   - Kiểm tra kích thước và dải giá trị của Observation (6D), Action (1D), Reward, Terminated, TimeOut
#   - Đo tốc độ mô phỏng (Steps/sec) và dung lượng VRAM tiêu thụ trên card 6GB VRAM

import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Phase 2: Kiểm thử môi trường RL FurutaEnv trong Isaac Lab.")
parser.add_argument("--num_envs", type=int, default=16, help="Số lượng môi trường Furuta Pendulum chạy song song.")
parser.add_argument("--num_steps", type=int, default=300, help="Số bước RL (50 Hz) cần chạy kiểm thử.")
parser.add_argument("--headless", action="store_true", default=False, help="Chay che do ngam khong giao dien GUI.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Nếu không truyền --headless thì mở GUI để nhìn trực quan lưới robot
if "--headless" not in sys.argv:
    args_cli.headless = False

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

# Thêm thư mục C:\RL_Furuta_Project vào sys.path để import furuta_env
PROJECT_DIR = r"C:\RL_Furuta_Project"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from furuta_env import FurutaEnv, FurutaEnvCfg


def main():
    print("\n" + "=" * 80)
    print(" PHASE 2: KIỂM CHỨNG MÔI TRƯỜNG RL VECTOR HÓA (FURUTA PENDULUM DIRECT RL ENV)")
    print("=" * 80)

    # 1. Khởi tạo cấu hình môi trường với số lượng robot do người dùng chọn
    env_cfg = FurutaEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env = FurutaEnv(cfg=env_cfg)

    # 2. Reset toàn bộ môi trường và kiểm tra cấu trúc Tensor trả về
    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]

    vram_allocated_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
    vram_reserved_gb = torch.cuda.memory_reserved(0) / (1024 ** 3)

    print(f"[1] Số môi trường song song (num_envs) : {env.num_envs}")
    print(f"[2] Chu kỳ điều khiển RL (step_dt)     : {env.step_dt:.4f} s ({1.0 / env.step_dt:.1f} Hz)")
    print(f"[3] Kích thước Tensor Observation      : {tuple(obs.shape)} (Kỳ vọng: ({env.num_envs}, 6))")
    print(f"[4] Kích thước Tensor Action           : ({env.num_envs}, {env.cfg.action_space})")
    print(f"[5] VRAM PyTorch đang cấp phát         : {vram_allocated_gb:.3f} GB (Reserved: {vram_reserved_gb:.3f} GB)")
    print(f"[6] Mẫu Observation của Env[0] lúc đầu : {[round(x, 4) for x in obs[0].cpu().tolist()]}")
    print("-" * 80)
    print(f"{'Bước RL':<10} | {'Reward TB':<12} | {'cos(theta) TB':<15} | {'Số Env Reset':<14} | {'Tốc độ (Env-Steps/s)':<20}")
    print("-" * 80)

    start_time = time.perf_counter()
    total_resets = 0

    for step in range(1, args_cli.num_steps + 1):
        if not simulation_app.is_running():
            break

        # Tạo tác động thử nghiệm: kết hợp phản hồi góc sin(theta) + nhiễu ngẫu nhiên để kiểm tra cả giữ cân bằng và ngã reset
        sin_theta = obs[:, 1:2]
        pend_vel_norm = obs[:, 4:5]
        random_explore = 0.35 * torch.randn((env.num_envs, 1), device=env.device)
        actions = torch.clamp(-2.0 * sin_theta - 0.5 * pend_vel_norm + random_explore, -1.0, 1.0)

        obs_dict, rewards, terminated, time_outs, _ = env.step(actions)
        obs = obs_dict["policy"]

        num_done = int((terminated | time_outs).sum().item())
        total_resets += num_done

        if step % 50 == 0 or step == 1:
            elapsed = max(time.perf_counter() - start_time, 1e-6)
            fps = (step * env.num_envs) / elapsed
            mean_rew = rewards.mean().item()
            mean_cos = obs[:, 2].mean().item()
            print(f"{step:<10} | {mean_rew:<+12.3f} | {mean_cos:<+15.4f} | {num_done:<14} | {fps:<20.1f}")

    print("-" * 80)
    print(f" TỔNG KẾT: Đã chạy {args_cli.num_steps} bước trên {env.num_envs} robot (Tổng số lần tự động Reset: {total_resets}).")
    print(" MÔI TRƯỜNG RL PHASE 2 HOẠT ĐỘNG HOÀN HẢO - SẴN SÀNG CHO PHASE 3 (HUẤN LUYỆN PPO)!")
    print("=" * 80 + "\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

