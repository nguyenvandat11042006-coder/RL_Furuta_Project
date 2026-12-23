import math
import sys
import torch
import torch.nn as nn
from isaaclab.app import AppLauncher

app = AppLauncher({"headless": True}).app

sys.path.insert(0, r"C:\RL_Furuta_Project")
from furuta_env import FurutaEnv, FurutaEnvCfg
from ppo_furuta import ActorCriticMLP

cfg = FurutaEnvCfg()
cfg.scene.num_envs = 256
cfg.enable_domain_randomization = True
env = FurutaEnv(cfg)
dev = env.device

ckpt = torch.load(
    r"C:\RL_Furuta_Project\logs\furuta_ppo\best_model_balance.pt",
    map_location=dev,
    weights_only=False,
)
teacher_bal = ActorCriticMLP(6, 1, (64, 64)).to(dev)
teacher_bal.load_state_dict(ckpt["model_state_dict"])
teacher_bal.eval()


def teacher_act(obs_t: torch.Tensor) -> torch.Tensor:
    th = torch.atan2(obs_t[:, 1], obs_t[:, 2])
    pv = env.robot.data.joint_vel[:, 1]
    ap = env.robot.data.joint_pos[:, 0]
    E = 0.5 * (pv / 12.52) ** 2 + torch.cos(th)
    kick = torch.where(
        (pv.abs() < 0.5) & (torch.cos(th).abs() > 0.8),
        torch.ones_like(pv),
        torch.where(pv * torch.cos(th) >= 0.0, 1.0, -1.0),
    )
    u_sw = torch.clamp(2.0 * torch.clamp(1.0 - E, min=0.25) * kick - 0.30 * ap, -1.0, 1.0).unsqueeze(-1)
    with torch.no_grad():
        u_bal = teacher_bal.act_deterministic(obs_t)
    return torch.where((th.abs() < 0.55).unsqueeze(-1), u_bal, u_sw)


print("[1/3] Dang thu thap 153,600 mau tu Thay giao Hybrid (256 envs)...")
obs_list, act_list = [], []
obs = env.reset()[0]["policy"]

for s in range(600):
    if s % 150 == 0:
        jp = torch.zeros((256, 2), device=dev)
        jp[:, 0] = torch.rand(256, device=dev) * 2.0 - 1.0
        jp[:64, 1] = math.pi + (torch.rand(64, device=dev) * 0.6 - 0.3)
        jp[64:192, 1] = torch.rand(128, device=dev) * 0.2 - 0.1
        jp[192:, 1] = torch.rand(64, device=dev) * 2.0 * math.pi - math.pi
        jv = torch.zeros((256, 2), device=dev)
        jv[192:, 1] = torch.rand(64, device=dev) * 10.0 - 5.0
        env.robot.write_joint_state_to_sim(jp, jv)
        env.motor_pos_target[:] = jp[:, 0:1]
        env.motor_vel_cmd.zero_()
        env.actions.zero_()
        env.prev_actions.zero_()
        obs = env._get_observations()["policy"]
    u = teacher_act(obs)
    obs_list.append(obs.clone())
    act_list.append(u.clone())
    obs = env.step(u)[0]["policy"]

X = torch.cat(obs_list, dim=0)
Y = torch.cat(act_list, dim=0)
print(f"[2/3] Chung cat vao 1 MANG DUY NHAT ({X.shape[0]} mau, 80 epochs)...")

student = ActorCriticMLP(6, 1, (64, 64)).to(dev)
student.critic.load_state_dict(teacher_bal.critic.state_dict())
with torch.no_grad():
    student.log_std.fill_(math.log(0.15))

opt = torch.optim.Adam(student.actor.parameters(), lr=3e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-4)
bs = 4096

for ep in range(1, 81):
    perm = torch.randperm(X.shape[0], device=dev)
    tot = 0.0
    n_b = 0
    for i in range(0, X.shape[0], bs):
        idx = perm[i : i + bs]
        pred = student.act_deterministic(X[idx])
        loss = nn.functional.mse_loss(pred, Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item()
        n_b += 1
    sched.step()
    if ep in (1, 20, 50, 80):
        print(f"  Epoch {ep:2d}/80 | MSE Loss: {tot / n_b:.6f}")

student.eval()
save_dict = {
    "iteration": 0,
    "mean_reward": 0.0,
    "obs_dim": 6,
    "action_dim": 1,
    "hidden_dims": (64, 64),
    "model_state_dict": student.state_dict(),
}
torch.save(save_dict, r"C:\RL_Furuta_Project\logs\furuta_ppo\best_model.pt")
torch.save(save_dict, r"C:\RL_Furuta_Project\logs\furuta_ppo\latest_model.pt")

print("[3/3] Kiem tra 1 MANG DUY NHAT tu day dung im (KHONG dung Thay giao)...")
env.cfg.enable_domain_randomization = False
env.reset()
env.robot.write_joint_state_to_sim(torch.zeros((256, 2), device=dev), torch.zeros((256, 2), device=dev))
env.motor_pos_target.zero_()
env.motor_vel_cmd.zero_()
env.actions.zero_()
env.prev_actions.zero_()
obs = env._get_observations()["policy"]

mx, up = 0.0, 0
for _ in range(280):
    with torch.no_grad():
        act = student.act_deterministic(obs)
    obs = env.step(act)[0]["policy"]
    ang = abs(math.degrees(math.atan2(math.sin(env.robot.data.joint_pos[0, 1].item()), math.cos(env.robot.data.joint_pos[0, 1].item()))))
    mx = max(mx, ang)
    if ang > 165.0:
        up += 1

print(f"1 MANG DUY NHAT -> MAX GOC: {mx:.1f} do | TREN DINH: {up}/280 | CUOI: {ang:.1f} do")
env.close()
app.close()
