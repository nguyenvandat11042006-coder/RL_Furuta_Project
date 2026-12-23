# Tên file: C:\RL_Furuta_Project\play_ppo.py
# Đặt tại thư mục: C:\RL_Furuta_Project\
# Chức năng: Nạp Checkpoint best_model.pt và mở giao diện 3D Isaac Sim để xem Policy giữ cân bằng thực tế

import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Chạy thử trực quan Policy PPO đã huấn luyện trên Furuta Pendulum.")
parser.add_argument("--checkpoint", type=str, default=r"C:\RL_Furuta_Project\logs\furuta_ppo\best_model.pt", help="Đường dẫn tới file checkpoint .pt")
parser.add_argument("--num_envs", type=int, default=1, help="Số lượng robot hiển thị trên màn hình 3D (mặc định 1 con để nhẹ máy).")
parser.add_argument("--num_steps", type=int, default=0, help="Số bước chạy (0 để chạy liên tục không giới hạn).")
parser.add_argument("--push_interval", type=int, default=150, help="Số bước định kỳ tạo lực đẩy con lắc (150 bước = 3s đẩy 1 lần). Nhập 0 để tắt.")
parser.add_argument("--push_strength", type=float, default=1.8, help="Độ mạnh của cú đẩy (rad/s).")
parser.add_argument("--headless", action="store_true", default=False, help="Chạy chế độ headless (không mở cửa sổ 3D).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Đảm bảo bật giao diện trực quan 3D (Kit Viewport) nếu không truyền --headless
if args_cli.headless:
    args_cli.visualizer = None
elif not getattr(args_cli, "visualizer", None):
    args_cli.visualizer = ["kit"]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

# --- Patch: Tránh lỗi xung đột import torch._dynamo ---
try:
    import torch._dynamo.utils as _dynamo_utils
    if not hasattr(_dynamo_utils, 'NP_SUPPORTED_MODULES'):
        _dynamo_utils.NP_SUPPORTED_MODULES = ()
        _dynamo_utils.NP_TO_TNP_MODULE = {}
except Exception:
    pass
# --- Hết Patch ---

PROJECT_DIR = r"C:\RL_Furuta_Project"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from furuta_env import FurutaEnv, FurutaEnvCfg
from ppo_furuta import ActorCriticMLP


def main():
    if not os.path.isfile(args_cli.checkpoint):
        raise FileNotFoundError(f"Không tìm thấy checkpoint tại: {args_cli.checkpoint}. Hãy chạy train_ppo.py trước!")

    env_cfg = FurutaEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    # Tắt Domain Randomization khi xem trực quan để con lắc chạy sạch
    env_cfg.enable_domain_randomization = False

    # Thêm cấu hình KitVisualizer để gắn Viewport và camera vào scene
    # Góc nhìn căn chỉnh trực diện giống web MuJoCo: mặt dẹt của thanh đỏ hướng thẳng vào camera
    cam_eye = (0.10, -0.36, 0.18)
    cam_lookat = (0.0, -0.04, 0.09)

    if not args_cli.headless:
        from isaaclab.visualizers import VisualizerCfg
        from isaaclab_visualizers.kit import KitBackendCfg
        env_cfg.sim.visualizer_cfgs = [
            VisualizerCfg(
                backend=KitBackendCfg(),
                eye=cam_eye,
                lookat=cam_lookat,
            )
        ]

    env = FurutaEnv(cfg=env_cfg)
    device = env.device

    ckpt = torch.load(args_cli.checkpoint, map_location=device, weights_only=False)
    policy = ActorCriticMLP(
        obs_dim=ckpt.get("obs_dim", 6),
        action_dim=ckpt.get("action_dim", 1),
        hidden_dims=ckpt.get("hidden_dims", (64, 64)),
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    print("\n" + "=" * 80)
    print(f" ĐÃ NẠP CHECKPOINT TỪ ITERATION {ckpt['iteration']} (Kỷ lục Reward: {ckpt['mean_reward']:+.2f})")
    print(" Bấm đóng cửa sổ Isaac Sim 3D hoặc Ctrl+C trong Terminal để dừng.")
    print("=" * 80)

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]

    # Đặt góc nhìn camera quan sát sau khi đã reset môi trường
    env.sim.set_camera_view(eye=cam_eye, target=cam_lookat)

    # Khởi động vài frame giao diện để nạp shader và vật liệu lên màn hình
    if not args_cli.headless:
        for _ in range(15):
            simulation_app.update()

    import time
    import random
    dt = env.step_dt  # 0.02s (50 Hz)
    step = 0

    print(f"\n[INFO] Đã bật chế độ Real-Time 50 Hz cho 1 robot.")
    if args_cli.push_interval > 0:
        print(f"[INFO] Định kỳ mỗi {args_cli.push_interval * dt:.1f}s sẽ tác động một lực đẩy ngẫu nhiên (lắc qua lại để giữ thăng bằng).\n")

    while simulation_app.is_running():
        start_time = time.time()
        step += 1
        if args_cli.num_steps > 0 and step > args_cli.num_steps:
            break

        # Tác động lực đẩy (Perturbation / Push) ngẫu nhiên vào con lắc để quan sát phản xạ phục hồi
        if args_cli.push_interval > 0 and step % args_cli.push_interval == 0:
            push_sign = 1.0 if random.random() > 0.5 else -1.0
            push_delta = push_sign * args_cli.push_strength
            joint_pos = env.robot.data.joint_pos.clone()
            joint_vel = env.robot.data.joint_vel.clone()
            joint_vel[:, env._pend_dof_idx] += push_delta
            env.robot.write_joint_state_to_sim(joint_pos, joint_vel)
            print(f">>> [TÁC ĐỘNG NGOẠI LỰC] Đẩy con lắc vận tốc: {push_delta:+.2f} rad/s tại bước {step}!")

        with torch.no_grad():
            actions = policy.act_deterministic(obs)

        obs_dict, rewards, terminated, time_outs, _ = env.step(actions)
        obs = obs_dict["policy"]

        # Bơm sự kiện giao diện và vẽ khung hình 3D lên Viewport (chống Not Responding và màn hình đen)
        if not args_cli.headless:
            simulation_app.update()

        if step % 50 == 0 or step == 1:
            # In góc lệch trung bình của con lắc so với phương thẳng đứng (tính từ sin(theta), cos(theta))
            theta_deg = torch.rad2deg(torch.atan2(obs[:, 1], obs[:, 2])).abs().mean().item()
            arm_deg = (obs[:, 0] * 135.0).abs().mean().item()
            print(
                f"Bước {step:<4} ({step * 0.02:<4.1f}s) | Độ lệch góc Pendulum TB: {theta_deg:<5.2f} độ | "
                f"Vị trí Arm TB: {arm_deg:<5.2f} độ | Reward TB: {rewards.mean().item():+.3f}"
            )

        # Điều tiết nhịp chạy thời gian thực (50 Hz) để giao diện đồ họa Kit phản hồi mượt mà, không bị Not Responding
        sleep_time = dt - (time.time() - start_time)
        if sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()