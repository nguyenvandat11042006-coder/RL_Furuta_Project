# Tên file: C:\RL_Furuta_Project\ppo_furuta.py
# Đặt tại thư mục: C:\RL_Furuta_Project\
# Chức năng: Cài đặt đầy đủ thuật toán PPO (Actor-Critic MLP, Rollout Buffer trên GPU, GAE, Clipped Loss)

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


@dataclass
class PPOConfig:
    """Cấu hình Hyperparameters chuẩn của PPO cho bài toán Furuta Pendulum (Swing-Up 35 Hz)."""

    num_steps_per_env: int = 128         # <-- ĐÃ SỬA TỪ 64 THÀNH 128 (~3.66 giây/rollout ở 35 Hz)
    num_learning_epochs: int = 5         # Số epoch học trên Rollout Buffer
    num_mini_batches: int = 16            # Số mini-batch chia ra trong mỗi epoch
    gamma: float = 0.99                  # Hệ số chiết khấu phần thưởng tương lai
    gae_lambda: float = 0.95             # Hệ số làm mượt GAE
    clip_param: float = 0.2              # Ngưỡng cắt tỉ số xác suất PPO (epsilon)
    value_loss_coef: float = 1.0         # Trọng số hàm mất mát Critic (c1)
    entropy_coef: float = 0.0005           # <-- ĐÃ SỬA TỪ 0.005 THÀNH 0.01 (tăng thăm dò để văng lên đỉnh)
    learning_rate: float = 3e-4          # Tốc độ học khởi tạo của Adam
    max_grad_norm: float = 1.0           # Ngưỡng cắt chuẩn Gradient chống bùng nổ đạo hàm
    desired_kl: float = 0.0             # Ngưỡng KL-Divergence mục tiêu
    hidden_dims: tuple[int, int] = (64, 64)  # Kiến trúc 2 lớp ẩn 64x64
    init_noise_std: float = 0.5          # Độ lệch chuẩn thăm dò ban đầu

def orthogonal_init(module: nn.Module, gain: float = 1.0) -> nn.Module:
    """Khởi tạo trọng số trực giao (Orthogonal Initialization) giúp mạng RL hội tụ nhanh và ổn định."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    return module


class ActorCriticMLP(nn.Module):
    """Mạng Actor-Critic tách biệt với hàm kích hoạt ELU trơn cho điều khiển liên tục."""

    def __init__(
        self,
        obs_dim: int = 6,
        action_dim: int = 1,
        hidden_dims: tuple[int, int] = (64, 64),
        init_noise_std: float = 0.5,
    ):
        super().__init__()
        h1, h2 = hidden_dims

        # 1. Mạng Actor (Policy pi_theta): Nhận Observation (6D) -> Xuất Action trung bình mu (1D)
        #    Lớp cuối khởi tạo với gain nhỏ (0.01) để lúc mới bắt đầu train, lệnh vận tốc đặt gần 0
        self.actor = nn.Sequential(
            orthogonal_init(nn.Linear(obs_dim, h1), gain=math.sqrt(2.0)),
            nn.ELU(),
            orthogonal_init(nn.Linear(h1, h2), gain=math.sqrt(2.0)),
            nn.ELU(),
            orthogonal_init(nn.Linear(h2, action_dim), gain=0.01),
        )

        # 2. Mạng Critic (Value V_phi): Nhận Observation (6D) -> Ước lượng giá trị trạng thái V(s) (1D)
        self.critic = nn.Sequential(
            orthogonal_init(nn.Linear(obs_dim, h1), gain=math.sqrt(2.0)),
            nn.ELU(),
            orthogonal_init(nn.Linear(h1, h2), gain=math.sqrt(2.0)),
            nn.ELU(),
            orthogonal_init(nn.Linear(h2, 1), gain=1.0),
        )

        # Tham số log độ lệch chuẩn (log_std) của phân phối Gaussian dùng để thăm dò khi train
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(init_noise_std)))

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dùng trong giai đoạn Rollout: lấy mẫu hành động ngẫu nhiên từ phân phối Gaussian."""
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5)).expand_as(mean)
        dist = Normal(mean, std)
        actions = dist.sample()
        log_probs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        values = self.critic(obs)
        return actions, log_probs, values

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        """Dùng khi Đánh giá (Evaluation) và triển khai Sim-to-Real: xuất trực tiếp giá trị trung bình."""
        return torch.clamp(self.actor(obs), -1.0, 1.0)

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dùng trong giai đoạn PPO Update: tính lại log_prob, entropy, value và phân phối hiện tại."""
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5)).expand_as(mean)
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        values = self.critic(obs)
        return log_probs, entropy, values, mean, std


class RolloutBuffer:
    """Bộ đệm lưu trữ dữ liệu quỹ đạo (Rollout) nằm hoàn toàn trên VRAM của GPU."""

    def __init__(self, num_envs: int, num_steps: int, obs_dim: int, action_dim: int, device: torch.device):
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device

        self.observations = torch.zeros((num_steps, num_envs, obs_dim), device=device)
        self.actions = torch.zeros((num_steps, num_envs, action_dim), device=device)
        self.rewards = torch.zeros((num_steps, num_envs, 1), device=device)
        self.dones = torch.zeros((num_steps, num_envs, 1), device=device)
        self.values = torch.zeros((num_steps, num_envs, 1), device=device)
        self.log_probs = torch.zeros((num_steps, num_envs, 1), device=device)
        self.mu = torch.zeros((num_steps, num_envs, action_dim), device=device)
        self.sigma = torch.zeros((num_steps, num_envs, action_dim), device=device)

        self.advantages = torch.zeros((num_steps, num_envs, 1), device=device)
        self.returns = torch.zeros((num_steps, num_envs, 1), device=device)
        self.step = 0

    def add(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        values: torch.Tensor,
        log_probs: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
    ) -> None:
        self.observations[self.step].copy_(obs)
        self.actions[self.step].copy_(actions)
        self.rewards[self.step].copy_(rewards.unsqueeze(-1))
        self.dones[self.step].copy_(dones.float().unsqueeze(-1))
        self.values[self.step].copy_(values)
        self.log_probs[self.step].copy_(log_probs)
        self.mu[self.step].copy_(mu)
        self.sigma[self.step].copy_(sigma)
        self.step += 1

    def clear(self) -> None:
        self.step = 0

    def compute_returns_and_advantages(
        self, last_values: torch.Tensor, gamma: float, gae_lambda: float
    ) -> None:
        """Tính toán GAE (Generalized Advantage Estimation) và Value Targets V_target."""
        gae = torch.zeros((self.num_envs, 1), device=self.device)
        for step in reversed(range(self.num_steps)):
            if step == self.num_steps - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_non_terminal = 1.0 - self.dones[step]
            # Sai số TD: delta_t = r_t + gamma * V(s_{t+1}) * (1 - done) - V(s_t)
            delta = self.rewards[step] + gamma * next_values * next_non_terminal - self.values[step]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[step] = gae

        self.returns = self.advantages + self.values


class PPOTrainer:
    """Bộ huấn luyện PPO thực hiện cập nhật Mini-batch, Clipped Surrogate Loss và Adaptive LR."""

    def __init__(self, policy: ActorCriticMLP, cfg: PPOConfig, device: torch.device):
        self.policy = policy.to(device)
        self.cfg = cfg
        self.device = device
        self.learning_rate = cfg.learning_rate
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.learning_rate)

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        """Cập nhật mạng Actor và Critic trên dữ liệu trong RolloutBuffer."""
        # Trải phẳng dữ liệu từ (T, N, D) thành (T * N, D)
        flat_obs = buffer.observations.flatten(0, 1)
        flat_actions = buffer.actions.flatten(0, 1)
        flat_old_log_probs = buffer.log_probs.flatten(0, 1)
        flat_old_values = buffer.values.flatten(0, 1)
        flat_returns = buffer.returns.flatten(0, 1)
        flat_advantages = buffer.advantages.flatten(0, 1)
        flat_old_mu = buffer.mu.flatten(0, 1)
        flat_old_sigma = buffer.sigma.flatten(0, 1)

        # Chuẩn hóa Advantage về trung bình 0, độ lệch chuẩn 1 để ổn định bước nhảy Gradient
        flat_advantages = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1e-8)

        total_samples = flat_obs.shape[0]
        mini_batch_size = total_samples // self.cfg.num_mini_batches

        policy_losses = []
        value_losses = []
        entropies = []
        kl_divs = []

        for _ in range(self.cfg.num_learning_epochs):
            perm = torch.randperm(total_samples, device=self.device)
            for start in range(0, total_samples, mini_batch_size):
                end = start + mini_batch_size
                mb_idx = perm[start:end]

                mb_obs = flat_obs[mb_idx]
                mb_actions = flat_actions[mb_idx]
                mb_old_log_probs = flat_old_log_probs[mb_idx]
                mb_old_values = flat_old_values[mb_idx]
                mb_returns = flat_returns[mb_idx]
                mb_advantages = flat_advantages[mb_idx]
                mb_old_mu = flat_old_mu[mb_idx]
                mb_old_sigma = flat_old_sigma[mb_idx]

                new_log_probs, entropy, new_values, new_mu, new_sigma = self.policy.evaluate(mb_obs, mb_actions)

                # Tính độ phân kỳ KL giữa phân phối Gaussian mới và cũ để điều chỉnh Learning Rate thích nghi
                with torch.no_grad():
                    kl = torch.sum(
                        torch.log(new_sigma / (mb_old_sigma + 1e-8) + 1e-8)
                        + (torch.square(mb_old_sigma) + torch.square(mb_old_mu - new_mu))
                        / (2.0 * torch.square(new_sigma) + 1e-8)
                        - 0.5,
                        dim=-1,
                    ).mean()
                    kl_divs.append(kl.item())

                    if self.cfg.desired_kl > 0.0:
                        if kl.item() > self.cfg.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl.item() < self.cfg.desired_kl / 2.0 and kl.item() > 0.0:
                            self.learning_rate = min(1e-3, self.learning_rate * 1.5)
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate

                # 1. Hàm mục tiêu Clipped Surrogate của Actor (L^CLIP)
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # 2. Hàm mất mát Clipped Value của Critic (L^VF)
                value_clipped = mb_old_values + torch.clamp(
                    new_values - mb_old_values, -self.cfg.clip_param, self.cfg.clip_param
                )
                value_loss_1 = torch.square(new_values - mb_returns)
                value_loss_2 = torch.square(value_clipped - mb_returns)
                value_loss = 0.5 * torch.max(value_loss_1, value_loss_2).mean()

                # 3. Thành phần thưởng Entropy (H)
                entropy_loss = -entropy.mean()

                # Tổng hợp hàm mất mát L_total
                loss = (
                    policy_loss
                    + self.cfg.value_loss_coef * value_loss
                    + self.cfg.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.cfg.max_grad_norm)
                nn.utils.clip_grad_norm_([self.policy.log_std], self.cfg.max_grad_norm)
                nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.mean().item())

        # Tính chỉ số Explained Variance: EV = 1 - Var(V_target - V_pred) / Var(V_target)
        # EV tiến về 1.0 chứng tỏ mạng Critic dự đoán chính xác phần thưởng tương lai
        with torch.no_grad():
            y_pred = flat_old_values
            y_true = flat_returns
            var_y = torch.var(y_true)
            explained_var = (
                1.0 - torch.var(y_true - y_pred) / (var_y + 1e-8) if var_y > 1e-8 else torch.tensor(0.0)
            ).item()

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "kl_div": float(np.mean(kl_divs)),
            "explained_variance": float(explained_var),
            "learning_rate": float(self.learning_rate),
            "noise_std": float(torch.exp(self.policy.log_std).mean().item()),
        }