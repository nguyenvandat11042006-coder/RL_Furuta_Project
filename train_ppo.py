# Tên file: C:\RL_Furuta_Project\train_ppo.py
# Đặt tại thư mục: C:\RL_Furuta_Project\
# Chức năng: Kịch bản huấn luyện chính PPO cho Furuta Pendulum trên Isaac Lab,
#            ghi log TensorBoard + CSV và tự động lưu Checkpoint (best_model.pt, latest_model.pt)

import argparse
from collections import deque
import csv
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Phase 3: Huấn luyện PPO cho Furuta Pendulum trong Isaac Lab.")
parser.add_argument("--num_envs", type=int, default=128, help="Số môi trường chạy song song (128 hoặc 256 cho 6GB VRAM).")
parser.add_argument("--max_iterations", type=int, default=300, help="Tổng số vòng lặp (Iterations) huấn luyện PPO.")
parser.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên (Random Seed).")
parser.add_argument("--log_dir", type=str, default=r"C:\RL_Furuta_Project\logs\furuta_ppo", help="Thư mục lưu Checkpoint và TensorBoard.")
parser.add_argument("--resume", action="store_true", help="Tiếp tục huấn luyện từ latest_model.pt (Resume Training).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Mặc định bật chế độ --headless khi train để tiết kiệm VRAM và tăng tốc độ gấp 5-10 lần
if "--gui" not in sys.argv and "--headless" not in sys.argv:
    args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

# --- Patch: Kit extensions có thể làm hỏng import chain của torch._dynamo ---
# Đảm bảo NP_SUPPORTED_MODULES tồn tại trước khi optimizer sử dụng torch.compile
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
from ppo_furuta import ActorCriticMLP, PPOConfig, PPOTrainer, RolloutBuffer

# Thử nạp SummaryWriter của TensorBoard nếu đã cài đặt
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False


def main():
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)

    os.makedirs(args_cli.log_dir, exist_ok=True)
    best_ckpt_path = os.path.join(args_cli.log_dir, "best_model.pt")
    latest_ckpt_path = os.path.join(args_cli.log_dir, "latest_model.pt")
    csv_log_path = os.path.join(args_cli.log_dir, "training_metrics.csv")

    writer = SummaryWriter(log_dir=args_cli.log_dir) if HAS_TENSORBOARD else None

    print("\n" + "=" * 95)
    print(" PHASE 3: BẮT ĐẦU HUẤN LUYỆN PPO CHO FURUTA PENDULUM (ESP32 + STEPPER DRV8825 + AS5600)")
    print("=" * 95)

    # 1. Khởi tạo môi trường FurutaEnv
    env_cfg = FurutaEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env = FurutaEnv(cfg=env_cfg)
    device = env.device

    # 2. Khởi tạo mạng Actor-Critic, RolloutBuffer và PPOTrainer
    ppo_cfg = PPOConfig()
    policy = ActorCriticMLP(
        obs_dim=env_cfg.observation_space,
        action_dim=env_cfg.action_space,
        hidden_dims=ppo_cfg.hidden_dims,
        init_noise_std=ppo_cfg.init_noise_std,
    ).to(device)

    buffer = RolloutBuffer(
        num_envs=env.num_envs,
        num_steps=ppo_cfg.num_steps_per_env,
        obs_dim=env_cfg.observation_space,
        action_dim=env_cfg.action_space,
        device=device,
    )
    trainer = PPOTrainer(policy=policy, cfg=ppo_cfg, device=device)

    # --- Resume Training: load checkpoint cũ nếu có flag --resume ---
    start_iteration = 0
    if args_cli.resume and os.path.isfile(latest_ckpt_path):
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt: trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iteration = ckpt.get("iteration", 0)
        best_mean_reward_loaded = ckpt.get("mean_reward", -float("inf"))
        print(f"\n[RESUME] Đã nạp checkpoint từ iteration {start_iteration}, reward = {ckpt.get('mean_reward', 'N/A')}")
        print(f"[RESUME] Sẽ train thêm {args_cli.max_iterations} iterations (từ {start_iteration + 1} đến {start_iteration + args_cli.max_iterations})\n")
    elif args_cli.resume:
        print(f"\n[RESUME] Không tìm thấy {latest_ckpt_path}, bắt đầu train mới.\n")
    # --- Hết Resume ---

    actor_params = sum(p.numel() for p in policy.actor.parameters())
    total_params = sum(p.numel() for p in policy.parameters())
    print(f"[1] Số môi trường song song (num_envs) : {env.num_envs}")
    print(f"[2] Số bước Rollout / Iteration        : {ppo_cfg.num_steps_per_env} ({env.num_envs * ppo_cfg.num_steps_per_env} mẫu/iter)")
    print(f"[3] Kiến trúc mạng Actor (nhúng ESP32) : 6 -> 64 -> 64 -> 1 ({actor_params} tham số, tổng Actor+Critic: {total_params})")
    print(f"[4] Thư mục lưu Checkpoint & Log       : {args_cli.log_dir}")
    print(f"[5] Trạng thái TensorBoard             : {'ĐÃ BẬT' if HAS_TENSORBOARD else 'GHI FILE CSV (training_metrics.csv)'}")
    print("-" * 95)
    print(
        f"{'Iter':<6} | {'Reward TB':<10} | {'Len TB (Max 250)':<16} | {'Policy Loss':<12} | "
        f"{'Value Loss':<11} | {'Expl.Var':<9} | {'Std':<6} | {'FPS':<8} | {'Trạng thái'}"
    )
    print("-" * 95)

    # Bộ đệm theo dõi kết quả của 100 Episode gần nhất
    ep_reward_Queue = deque(maxlen=100)
    ep_length_Queue = deque(maxlen=100)
    cur_ep_reward = torch.zeros(env.num_envs, device=device)
    cur_ep_length = torch.zeros(env.num_envs, device=device)

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    best_mean_reward = -float("inf")
    if args_cli.resume and 'best_mean_reward_loaded' in dir():
        best_mean_reward = best_mean_reward_loaded

    csv_mode = "a" if (args_cli.resume and start_iteration > 0) else "w"
    with open(csv_log_path, mode=csv_mode, newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        if csv_mode == "w":
            csv_writer.writerow(
            [
                "iteration",
                "total_steps",
                "mean_episode_reward",
                "mean_episode_length",
                "policy_loss",
                "value_loss",
                "entropy",
                "explained_variance",
                "kl_div",
                "learning_rate",
                "noise_std",
                "fps",
            ]
            )

        for iteration in range(start_iteration + 1, start_iteration + args_cli.max_iterations + 1):
            if not simulation_app.is_running():
                break

            iter_start_time = time.perf_counter()
            buffer.clear()

            # GIAI ĐOẠN 1: Thu thập dữ liệu (Rollout) trên GPU
            for _ in range(ppo_cfg.num_steps_per_env):
                with torch.no_grad():
                    actions, log_probs, values = policy.act(obs)
                    mu = policy.actor(obs)
                    sigma = torch.exp(torch.clamp(policy.log_std, -2.5, 0.5)).expand_as(mu)

                next_obs_dict, rewards, terminated, time_outs, _ = env.step(actions)
                next_obs = next_obs_dict["policy"]
                dones = terminated | time_outs

                # Cộng dồn phần thưởng thực tế; nếu kết thúc do hết giờ (time_out), cộng bù giá trị bootstrap V(s_{t+1})
                effective_rewards = rewards.clone()
                if time_outs.any():
                    with torch.no_grad():
                        next_vals = policy.critic(next_obs).squeeze(-1)
                    effective_rewards += ppo_cfg.gamma * next_vals * time_outs.float()

                buffer.add(
                    obs=obs,
                    actions=actions,
                    rewards=effective_rewards,
                    dones=dones,
                    values=values,
                    log_probs=log_probs,
                    mu=mu,
                    sigma=sigma,
                )

                # Thống kê Episode Reward và Episode Length thực tế
                cur_ep_reward += rewards
                cur_ep_length += 1
                done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
                if len(done_indices) > 0:
                    for idx in done_indices:
                        ep_reward_Queue.append(cur_ep_reward[idx].item())
                        ep_length_Queue.append(cur_ep_length[idx].item())
                    cur_ep_reward[done_indices] = 0.0
                    cur_ep_length[done_indices] = 0.0

                obs = next_obs

            # GIAI ĐOẠN 2: Tính toán GAE và cập nhật mạng PPO
            with torch.no_grad():
                last_values = policy.critic(obs)
            buffer.compute_returns_and_advantages(
                last_values=last_values,
                gamma=ppo_cfg.gamma,
                gae_lambda=ppo_cfg.gae_lambda,
            )

            metrics = trainer.update(buffer)

            iter_time = max(time.perf_counter() - iter_start_time, 1e-6)
            steps_per_iter = env.num_envs * ppo_cfg.num_steps_per_env
            total_steps = iteration * steps_per_iter
            fps = steps_per_iter / iter_time

            mean_rew = float(np.mean(ep_reward_Queue)) if len(ep_reward_Queue) > 0 else 0.0
            mean_len = float(np.mean(ep_length_Queue)) if len(ep_length_Queue) > 0 else 0.0

            # Lưu Checkpoint mới nhất và kiểm tra kỷ lục mới để lưu best_model.pt
            ckpt_data = {
                "iteration": iteration,
                "total_steps": total_steps,
                "model_state_dict": policy.state_dict(),
                "actor_state_dict": policy.actor.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "mean_reward": mean_rew,
                "mean_length": mean_len,
                "obs_dim": env_cfg.observation_space,
                "action_dim": env_cfg.action_space,
                "hidden_dims": ppo_cfg.hidden_dims,
            }
            torch.save(ckpt_data, latest_ckpt_path)

            status_note = ""
            if len(ep_reward_Queue) >= 10 and mean_rew > best_mean_reward:
                best_mean_reward = mean_rew
                torch.save(ckpt_data, best_ckpt_path)
                status_note = "* LƯU BEST *"

            # Ghi vào TensorBoard và CSV
            if writer is not None:
                writer.add_scalar("Reward/mean_episode_reward", mean_rew, iteration)
                writer.add_scalar("Reward/mean_episode_length", mean_len, iteration)
                writer.add_scalar("Loss/policy_loss", metrics["policy_loss"], iteration)
                writer.add_scalar("Loss/value_loss", metrics["value_loss"], iteration)
                writer.add_scalar("Loss/entropy", metrics["entropy"], iteration)
                writer.add_scalar("Diagnostics/explained_variance", metrics["explained_variance"], iteration)
                writer.add_scalar("Diagnostics/kl_divergence", metrics["kl_div"], iteration)
                writer.add_scalar("Diagnostics/learning_rate", metrics["learning_rate"], iteration)
                writer.add_scalar("Diagnostics/noise_std", metrics["noise_std"], iteration)

            csv_writer.writerow(
                [
                    iteration,
                    total_steps,
                    round(mean_rew, 3),
                    round(mean_len, 2),
                    round(metrics["policy_loss"], 5),
                    round(metrics["value_loss"], 5),
                    round(metrics["entropy"], 5),
                    round(metrics["explained_variance"], 4),
                    round(metrics["kl_div"], 5),
                    round(metrics["learning_rate"], 6),
                    round(metrics["noise_std"], 4),
                    round(fps, 1),
                ]
            )
            csv_file.flush()

            if iteration % 5 == 0 or iteration == 1 or status_note != "":
                print(
                    f"{iteration:<6} | {mean_rew:<+10.2f} | {mean_len:<16.1f} | "
                    f"{metrics['policy_loss']:<+12.4f} | {metrics['value_loss']:<11.4f} | "
                    f"{metrics['explained_variance']:<+9.3f} | {metrics['noise_std']:<6.3f} | "
                    f"{fps:<8.0f} | {status_note}"
                )

    if writer is not None:
        writer.close()

    print("-" * 95)
    print(f" HOÀN TẤT HUẤN LUYỆN! Kỷ lục Reward TB cao nhất: {best_mean_reward:+.2f}")
    print(f" Checkpoint tốt nhất đã được lưu tại: {best_ckpt_path}")
    print("=" * 95 + "\n")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()