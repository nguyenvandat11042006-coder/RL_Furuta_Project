import math
import sys
import torch
from isaaclab.app import AppLauncher

app = AppLauncher({"headless": True}).app

sys.path.insert(0, r"C:\RL_Furuta_Project")
from furuta_env import FurutaEnv, FurutaEnvCfg
from ppo_furuta import ActorCriticMLP

CKPT_PATH = r"C:\RL_Furuta_Project\logs\furuta_ppo\best_model.pt"
N_ENVS = 64

cfg = FurutaEnvCfg()
cfg.scene.num_envs = N_ENVS
env = FurutaEnv(cfg)
dev = env.device

ckpt = torch.load(CKPT_PATH, map_location=dev, weights_only=False)
pol = ActorCriticMLP(
    obs_dim=ckpt.get("obs_dim", 6),
    action_dim=ckpt.get("action_dim", 1),
    hidden_dims=ckpt.get("hidden_dims", (64, 64)),
).to(dev)
pol.load_state_dict(ckpt["model_state_dict"])
pol.eval()


def run_eval(name, dr_on, start_upright=False, lag_range=(0.0, 0.03), bias_max=0.05, accel_range=(110.0, 190.0), vel_noise=0.05, push_vel=0.0):
    env.cfg.enable_domain_randomization = dr_on
    env.cfg.dr_action_lag_tau_range = lag_range
    env.cfg.dr_theta_bias_max_rad = bias_max
    env.cfg.dr_accel_range = accel_range
    env.cfg.dr_obs_noise_vel_std = vel_noise
    env.cfg.enable_random_pushes = False

    env.reset()
    jp = torch.zeros((N_ENVS, 2), device=dev)
    jp[:, 0] = (torch.rand(N_ENVS, device=dev) * 0.6 - 0.3) if not start_upright else (torch.rand(N_ENVS, device=dev) * 0.2 - 0.1)
    jp[:, 1] = (math.pi + torch.rand(N_ENVS, device=dev) * 0.1 - 0.05) if start_upright else (torch.rand(N_ENVS, device=dev) * 0.1 - 0.05)
    jv = torch.zeros((N_ENVS, 2), device=dev)
    env.robot.write_joint_state_to_sim(jp, jv)
    env.motor_pos_target[:] = jp[:, 0:1]
    env.motor_vel_cmd.zero_()
    env.actions.zero_()
    env.prev_actions.zero_()
    env.lagged_actions.zero_()
    env.arm_vel_filtered.zero_()
    env.pend_vel_filtered.zero_()
    obs = env._get_observations()["policy"]

    first_up_step = torch.full((N_ENVS,), -1, dtype=torch.long, device=dev)
    up_steps = torch.zeros(N_ENVS, device=dev)
    err_sum = torch.zeros(N_ENVS, device=dev)
    err_cnt = torch.zeros(N_ENVS, device=dev)
    max_arm_deg = torch.zeros(N_ENVS, device=dev)
    hit_wall = torch.zeros(N_ENVS, dtype=torch.bool, device=dev)

    for s in range(280):
        if push_vel > 0.0 and s in (70, 175):
            sign = torch.where(torch.rand(N_ENVS, device=dev) > 0.5, 1.0, -1.0)
            cjp = env.robot.data.joint_pos.clone()
            cjv = env.robot.data.joint_vel.clone()
            cjv[:, 1] += sign * push_vel
            env.robot.write_joint_state_to_sim(cjp, cjv)

        with torch.no_grad():
            act = pol.act_deterministic(obs)
        obs_dict, _, term, _, _ = env.step(act)
        obs = obs_dict["policy"]
        hit_wall |= term

        ppos = env.robot.data.joint_pos[:, 1]
        apos = env.robot.data.joint_pos[:, 0]
        theta = torch.atan2(torch.sin(ppos - math.pi), torch.cos(ppos - math.pi)).abs()
        theta_deg = torch.rad2deg(theta)
        arm_deg = torch.rad2deg(apos.abs())
        max_arm_deg = torch.maximum(max_arm_deg, arm_deg)

        is_up = theta_deg < 15.0
        up_steps += is_up.float()
        newly_up = is_up & (first_up_step < 0)
        first_up_step = torch.where(newly_up, torch.full_like(first_up_step, s), first_up_step)
        if s >= 140:
            err_sum += torch.where(is_up, theta_deg, torch.zeros_like(theta_deg))
            err_cnt += is_up.float()

    success = (up_steps >= 140) & (~hit_wall)
    succ_rate = success.float().mean().item() * 100.0
    valid_t = first_up_step[first_up_step >= 0].float() * env.step_dt
    avg_t = valid_t.mean().item() if valid_t.numel() > 0 else float("nan")
    avg_err = (err_sum.sum() / torch.clamp(err_cnt.sum(), min=1.0)).item()
    avg_arm = max_arm_deg.mean().item()
    wall_rate = hit_wall.float().mean().item() * 100.0
    print(f"{name:<32} | OK: {succ_rate:5.1f}% | T_up: {avg_t:4.2f}s | Err: {avg_err:4.2f} deg | MaxArm: {avg_arm:5.1f} deg | Wall: {wall_rate:4.1f}%")


print("\n" + "=" * 105)
print(f" PHASE 4: DANH GIA DINH LUONG & STRESS-TEST SIM-TO-REAL ({N_ENVS} envs/bai, Checkpoint iter {ckpt.get('iteration','?')})")
print("=" * 105)
run_eval("1. Chuan (Day -> Dinh, No DR)", dr_on=False)
run_eval("2. Thuc te (Lag 0-40ms, DR)", dr_on=True, lag_range=(0.0, 0.040), bias_max=0.05)
run_eval("3. Khac nghiet (Lag 40-70ms)", dr_on=True, lag_range=(0.040, 0.070), bias_max=0.08, accel_range=(90.0, 200.0), vel_noise=0.10)
run_eval("4. Chong day +-2.5 rad/s (Dinh)", dr_on=True, start_upright=True, push_vel=2.5)
print("=" * 105 + "\n")

env.close()
app.close()
