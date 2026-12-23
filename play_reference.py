import argparse
import io
import math
import os
import re
import sys
import time
import zipfile
import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Chạy thử policy tham chiếu mẫu đã train thành công trong Isaac Sim.")
parser.add_argument("--num_envs", type=int, default=1, help="Số robot (1 con để nhẹ).")
parser.add_argument("--num_steps", type=int, default=0, help="Số bước chạy (0 = vô hạn).")
parser.add_argument("--push_interval", type=int, default=150, help="Chu kỳ đẩy con lắc.")
parser.add_argument("--push_strength", type=float, default=1.8, help="Độ mạnh lực đẩy.")
parser.add_argument("--mode", type=str, choices=["student", "teacher"], default="student", help="Chế độ policy: student (5->16->16->1) hoặc teacher (SAC 6->256->256->1).")
parser.add_argument("--headless", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.headless:
    args_cli.visualizer = None
elif not getattr(args_cli, "visualizer", None):
    args_cli.visualizer = ["kit"]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_DIR = r"C:\RL_Furuta_Project"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from furuta_env import FurutaEnv, FurutaEnvCfg


def load_student_model(header_path: str):
    with open(header_path, "r", encoding="utf-8") as f:
        text = f.read()

    def extract_floats(block):
        return [float(x.replace("f", "").strip()) for x in re.findall(r"[-+]?\d*\.\d+(?:e[-+]?\d+)?f?", block) if x]

    w1_match = re.search(r"POLICY_W1\[16\]\[5\][^{]*\{([^;]+)\};", text)
    b1_match = re.search(r"POLICY_B1\[16\][^{]*\{([^;]+)\};", text)
    w2_match = re.search(r"POLICY_W2\[16\]\[16\][^{]*\{([^;]+)\};", text)
    b2_match = re.search(r"POLICY_B2\[16\][^{]*\{([^;]+)\};", text)
    w3_match = re.search(r"POLICY_W3\[1\]\[16\][^{]*\{([^;]+)\};", text)
    b3_match = re.search(r"POLICY_B3\[1\][^{]*\{([^;]+)\};", text)

    w1 = torch.tensor(extract_floats(w1_match.group(1)), dtype=torch.float32).reshape(16, 5)
    b1 = torch.tensor(extract_floats(b1_match.group(1)), dtype=torch.float32)
    w2 = torch.tensor(extract_floats(w2_match.group(1)), dtype=torch.float32).reshape(16, 16)
    b2 = torch.tensor(extract_floats(b2_match.group(1)), dtype=torch.float32)
    w3 = torch.tensor(extract_floats(w3_match.group(1)), dtype=torch.float32).reshape(1, 16)
    b3 = torch.tensor(extract_floats(b3_match.group(1)), dtype=torch.float32)

    class StudentNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(5, 16)
            self.fc2 = nn.Linear(16, 16)
            self.fc3 = nn.Linear(16, 1)

            self.fc1.weight.data.copy_(w1)
            self.fc1.bias.data.copy_(b1)
            self.fc2.weight.data.copy_(w2)
            self.fc2.bias.data.copy_(b2)
            self.fc3.weight.data.copy_(w3)
            self.fc3.bias.data.copy_(b3)

        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return torch.tanh(self.fc3(x))

    model = StudentNet()
    model.eval()
    return model


def load_teacher_model(zip_path: str):
    z = zipfile.ZipFile(zip_path)
    weights = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu")

    class TeacherNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(6, 256)
            self.fc2 = nn.Linear(256, 256)
            self.mu = nn.Linear(256, 1)

            self.fc1.weight.data.copy_(weights["actor.latent_pi.0.weight"])
            self.fc1.bias.data.copy_(weights["actor.latent_pi.0.bias"])
            self.fc2.weight.data.copy_(weights["actor.latent_pi.2.weight"])
            self.fc2.bias.data.copy_(weights["actor.latent_pi.2.bias"])
            self.mu.weight.data.copy_(weights["actor.mu.weight"])
            self.mu.bias.data.copy_(weights["actor.mu.bias"])

        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return torch.tanh(self.mu(x))

    model = TeacherNet()
    model.eval()
    return model


def main():
    header_path = r"C:\RL_Furuta_Project\reference_rlcontrol\policy_weights.h"
    teacher_path = r"C:\RL_Furuta_Project\reference_train_rl\policy_sim_35hz.zip"

    env_cfg = FurutaEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.enable_domain_randomization = False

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

    if args_cli.mode == "teacher":
        policy_model = load_teacher_model(teacher_path).to(device)
        print("\n" + "=" * 80)
        print(" [THÀNH CÔNG] ĐÃ NẠP TEACHER SAC (6->256->256->1) TỪ POLICY_SIM_35HZ.ZIP")
        print("=" * 80)
    else:
        policy_model = load_student_model(header_path).to(device)
        print("\n" + "=" * 80)
        print(" [THÀNH CÔNG] ĐÃ NẠP STUDENT (5->16->16->1) TỪ POLICY_WEIGHTS.H")
        print("=" * 80)

    obs_dict, _ = env.reset()
    env.sim.set_camera_view(eye=cam_eye, target=cam_lookat)

    if not args_cli.headless:
        for _ in range(15):
            simulation_app.update()

    dt = env.step_dt
    step = 0
    motor_target_rad = torch.zeros((env.num_envs, 1), device=device)
    last_action = torch.zeros((env.num_envs, 1), device=device)

    # IIR velocity filter state (14 Hz filter @ 50 Hz control: alpha = 0.638)
    # alpha = dt / (RC + dt), RC = 1/(2*pi*14) = 0.011368
    vel_alpha = dt / (0.011368 + dt)
    motor_vel_f = torch.zeros((env.num_envs, 1), device=device)
    pen_vel_f = torch.zeros((env.num_envs, 1), device=device)

    prev_arm_pos = env.robot.data.joint_pos[:, env._arm_dof_idx : env._arm_dof_idx + 1].clone()
    prev_pend_pos = env.robot.data.joint_pos[:, env._pend_dof_idx : env._pend_dof_idx + 1].clone()

    MAX_ACTION_DELTA_RAD = 0.10
    MOTOR_SAFE_LIMIT_RAD = 2.18166

    import random

    while simulation_app.is_running():
        start_time = time.time()
        step += 1
        if args_cli.num_steps > 0 and step > args_cli.num_steps:
            break

        if args_cli.push_interval > 0 and step % args_cli.push_interval == 0:
            push_sign = 1.0 if random.random() > 0.5 else -1.0
            push_delta = push_sign * args_cli.push_strength
            joint_pos = env.robot.data.joint_pos.clone()
            joint_vel = env.robot.data.joint_vel.clone()
            joint_vel[:, env._pend_dof_idx] += push_delta
            env.robot.write_joint_state_to_sim(joint_pos, joint_vel)
            print(f">>> [TÁC ĐỘNG NGOẠI LỰC] Đẩy con lắc: {push_delta:+.2f} rad/s tại bước {step}!")

        # Lấy trạng thái từ PhysX
        joint_pos = env.robot.data.joint_pos
        arm_pos = joint_pos[:, env._arm_dof_idx : env._arm_dof_idx + 1]
        pend_pos = joint_pos[:, env._pend_dof_idx : env._pend_dof_idx + 1]

        # Finite-difference + IIR low-pass giống hệt RLControl.ino & run_policy.py
        inst_motor_vel = (arm_pos - prev_arm_pos) / dt
        inst_pen_vel = (pend_pos - prev_pend_pos) / dt
        motor_vel_f += vel_alpha * (inst_motor_vel - motor_vel_f)
        pen_vel_f += vel_alpha * (inst_pen_vel - pen_vel_f)
        prev_arm_pos = arm_pos.clone()
        prev_pend_pos = pend_pos.clone()

        theta = torch.atan2(torch.sin(pend_pos - math.pi), torch.cos(pend_pos - math.pi))

        if args_cli.mode == "teacher":
            # Teacher SAC input: [motor_pos, sin(theta), cos(theta), motor_vel, pen_vel, prev_action]
            obs = torch.cat(
                [arm_pos, torch.sin(theta), torch.cos(theta), motor_vel_f, pen_vel_f, last_action],
                dim=-1,
            )
        else:
            # Student input: [motor_pos, sin(theta), cos(theta), motor_vel, pen_vel]
            obs = torch.cat(
                [arm_pos, torch.sin(theta), torch.cos(theta), motor_vel_f, pen_vel_f],
                dim=-1,
            )

        with torch.no_grad():
            raw_action = policy_model(obs)

        raw_action = torch.clamp(raw_action, -1.0, 1.0)
        last_action = raw_action.clone()

        # Tích lũy vị trí theo cơ chế Delta-Position của RLControl.ino
        motor_target_rad += raw_action * MAX_ACTION_DELTA_RAD
        motor_target_rad = torch.clamp(motor_target_rad, -MOTOR_SAFE_LIMIT_RAD, MOTOR_SAFE_LIMIT_RAD)

        # Điều khiển cánh tay xanh bám theo vị trí motor_target_rad
        # Dùng vận tốc tương đương (P-control) để bộ tích hợp PhysX di chuyển mượt mà
        desired_arm_vel = (motor_target_rad - arm_pos) / dt
        desired_arm_vel = torch.clamp(desired_arm_vel, -env.cfg.max_arm_vel, env.cfg.max_arm_vel)

        # Chuẩn hóa về thang [-1, 1] cho env.step()
        action_env = desired_arm_vel / env.cfg.max_arm_vel
        env.step(action_env)

        if not args_cli.headless:
            simulation_app.update()

        if step % 50 == 0 or step == 1:
            theta_deg = torch.rad2deg(theta).abs().mean().item()
            arm_deg = torch.rad2deg(arm_pos).abs().mean().item()
            print(
                f"Bước {step:<4} ({step * dt:<4.1f}s) | Góc lệch Pendulum: {theta_deg:<5.2f}° | "
                f"Vị trí Arm: {arm_deg:<5.2f}° | Target: {torch.rad2deg(motor_target_rad).item():+.1f}° | Action: {raw_action.mean().item():+.3f}"
            )

        sleep_time = dt - (time.time() - start_time)
        if sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        input("Bấm phím bất kỳ để tiếp tục...")
    finally:
        simulation_app.close()
