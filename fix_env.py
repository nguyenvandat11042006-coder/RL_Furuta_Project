code = '''# Tên file: C:\\RL_Furuta_Project\\furuta_env.py
# Chức năng: Môi trường Reinforcement Learning chuẩn DirectRLEnv cho Furuta Pendulum
#            Tối ưu hóa cho phần cứng: ESP32 + Stepper Motor (NEMA17) + DRV8825 + AS5600 (50 Hz)

from __future__ import annotations

from collections.abc import Sequence
import math
import os
import torch
import omni.usd
from pxr import UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform


def ensure_furuta_usd_exists(urdf_path: str, usd_dir: str) -> str:
    """Đảm bảo tệp furuta_pendulum.usd đã tồn tại; nếu chưa có thì tự động chuyển đổi từ URDF."""
    usd_path = os.path.join(usd_dir, "furuta_pendulum.usd")
    if os.path.isfile(usd_path):
        return usd_path

    os.makedirs(usd_dir, exist_ok=True)
    converter_cfg = UrdfConverterCfg(
        asset_path=urdf_path,
        usd_dir=usd_dir,
        usd_file_name="furuta_pendulum.usd",
        fix_base=True,
        merge_fixed_joints=True,
        self_collision=False,
        collision_from_visuals=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="none",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
    )
    converter = UrdfConverter(converter_cfg)
    return converter.usd_path


@configclass
class FurutaEnvCfg(DirectRLEnvCfg):
    """Cấu hình toàn diện cho môi trường RL Furuta Pendulum (50 Hz Control Loop)."""

    # 1. Cấu hình tần số điều khiển:
    #    dt_sim = 0.005s (200 Hz), decimation = 4 -> Chu kỳ điều khiển RL dt_step = 0.020s (50 Hz)
    decimation: int = 4
    episode_length_s: float = 5.0  # 5.0 giây = 250 bước điều khiển mỗi episode

    # 2. Kích thước không gian Observation và Action cho mạng PPO Actor-Critic
    action_space: int = 1
    observation_space: int = 6
    state_space: int = 0

    # 3. Cấu hình bộ giải vật lý PhysX 5 trên GPU
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=decimation,
        gravity=(0.0, 0.0, -9.81),
    )

    # 4. Cấu hình Scene nhân bản môi trường
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=256,
        env_spacing=0.35,
        replicate_physics=False,
    )

    # 5. Đường dẫn tài nguyên 3D
    urdf_path: str = r"C:\\RL_Furuta_Project\\rotary-inverted-pendulum\\model\\furuta_isaac.urdf"
    usd_dir: str = r"C:\\RL_Furuta_Project\\usd"

    # Tên khớp trong URDF/USD
    arm_joint_name: str = "base_to_arm"
    pendulum_joint_name: str = "arm_to_pendulum"

    # 6. Thông số truyền động thực tế của cụm ESP32 + Stepper NEMA17 + DRV8825
    max_arm_vel: float = 3.5                  # Vận tốc góc tối đa (rad/s) tương đương ~33.4 RPM
    nominal_max_arm_accel: float = 150.0      # Gia tốc góc tối đa (rad/s^2) để tránh mất bước
    arm_limit_rad: float = math.radians(135.0)       # Giới hạn cơ khí trong URDF (2.3562 rad)
    arm_safe_limit_rad: float = math.radians(125.0)  # Giới hạn an toàn cắt episode (2.1817 rad)
    max_pendulum_vel: float = 15.0            # Hằng số chuẩn hóa vận tốc góc con lắc (rad/s)

    # 7. Ngưỡng góc kết thúc Episode và khởi tạo trạng thái đầu (Reset)
    #    Lưu ý: theta = 0 là vị trí thẳng đứng hướng lên (tương ứng q_pend = pi trong URDF)
    termination_theta_rad: float = math.radians(45.0)  # Ngã quá ±45 độ (0.7854 rad) thì reset
    initial_arm_pos_range: tuple[float, float] = (-0.30, 0.30)      # rad (±17.2 độ)
    initial_arm_vel_range: tuple[float, float] = (-0.50, 0.50)      # rad/s
    initial_theta_range: tuple[float, float] = (-0.20, 0.20)        # rad (±11.5 độ quanh đỉnh đứng)
    initial_pendulum_vel_range: tuple[float, float] = (-0.50, 0.50) # rad/s

    # 8. Trọng số hàm phần thưởng (Reward Weights)
    rew_alive: float = 2.0
    rew_upright_bonus: float = 3.0
    rew_upright_sharpness: float = 5.0
    rew_scale_theta: float = 1.0
    rew_scale_theta_vel: float = 0.002
    rew_scale_arm_pos: float = 0.5
    rew_scale_arm_vel: float = 0.01
    rew_scale_action: float = 0.05
    rew_scale_action_rate: float = 0.10
    rew_termination_penalty: float = 10.0

    # 9. Cấu hình Domain Randomization (DR) hỗ trợ Sim-to-Real
    enable_domain_randomization: bool = True
    dr_accel_range: tuple[float, float] = (110.0, 190.0)   # Ngẫu nhiên hóa gia tốc cực đại DRV8825
    dr_action_gain_range: tuple[float, float] = (0.85, 1.15)  # Sai số hệ số vận tốc ±15%
    dr_theta_bias_max_rad: float = 0.03                    # Sai số căn chỉnh gốc cảm biến AS5600 (±1.7 độ)
    dr_obs_noise_pos_std: float = 0.005                    # Nhiễu đọc góc AS5600 (rad)
    dr_obs_noise_vel_std: float = 0.05                     # Nhiễu ước lượng vận tốc góc (rad/s)
    enable_random_pushes: bool = True
    push_interval_steps: int = 100                         # Mỗi 100 bước (2.0 giây) búng nhẹ 1 lần
    push_vel_max_rad_s: float = 1.2                        # Biên độ xung nhiễu vận tốc lên con lắc


class FurutaEnv(DirectRLEnv):
    """Môi trường RL Furuta Pendulum chạy song song trên GPU trong NVIDIA Isaac Lab."""

    cfg: FurutaEnvCfg

    def __init__(self, cfg: FurutaEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Lấy chỉ số khớp (DOF indices) của cánh tay và thanh con lắc
        arm_idx_list, _ = self.robot.find_joints(self.cfg.arm_joint_name)
        pend_idx_list, _ = self.robot.find_joints(self.cfg.pendulum_joint_name)
        self._arm_dof_idx = arm_idx_list[0]
        self._pend_dof_idx = pend_idx_list[0]

        # Khởi tạo các bộ đệm (Buffers) trên GPU cho toàn bộ num_envs robot
        self.actions = torch.zeros((self.num_envs, 1), device=self.device)
        self.prev_actions = torch.zeros((self.num_envs, 1), device=self.device)
        self.current_vel_cmd = torch.zeros((self.num_envs, 1), device=self.device)

        # Các biến lưu thông số Domain Randomization riêng cho từng robot
        self.env_max_accel = torch.full(
            (self.num_envs, 1), self.cfg.nominal_max_arm_accel, device=self.device
        )
        self.env_action_gain = torch.ones((self.num_envs, 1), device=self.device)
        self.env_theta_bias = torch.zeros((self.num_envs, 1), device=self.device)

        # Ngẫu nhiên hóa khối lượng vật rắn (+/- 15%) một lần khi khởi tạo cảnh nếu bật DR
        if self.cfg.enable_domain_randomization:
            self._randomize_link_masses()

    def _setup_scene(self) -> None:
        """Khởi tạo tài nguyên USD, mặt sàn, ánh sáng và nhân bản (clone) ra num_envs môi trường."""
        usd_path = ensure_furuta_usd_exists(self.cfg.urdf_path, self.cfg.usd_dir)

        robot_cfg = ArticulationCfg(
            prim_path="/World/envs/env_.*/FurutaPendulum",
            spawn=sim_utils.UsdFileCfg(
                usd_path=usd_path,
                activate_contact_sensors=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    max_depenetration_velocity=5.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=1,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                joint_pos={
                    "base_to_arm": 0.0,
                    "arm_to_pendulum": math.pi,  # Mặc định hướng thẳng đứng lên trời (pi rad)
                },
                joint_vel={".*": 0.0},
            ),
            actuators={
           "stepper_arm": ImplicitActuatorCfg(
               joint_names_expr=["base_to_arm"],
               actuator_effort_limit=0.4,       # Mô-men giữ cực đại NEMA17 (0.4 N.m)
               actuator_velocity_limit=10.0,    # Giới hạn tốc độ góc an toàn
               stiffness=0.0,
               damping=2.0,
           ),
           "pendulum_passive": ImplicitActuatorCfg(
               joint_names_expr=["arm_to_pendulum"],
               actuator_effort_limit=0.0,       # Khớp tự do hoàn toàn, không tạo mô-men
               actuator_velocity_limit=100.0,
               stiffness=0.0,
               damping=0.0,
           ),
       },
        )

        self.robot = Articulation(robot_cfg)

        # Tạo mặt phẳng sàn
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        # Đăng ký robot vào scene
        self.scene.articulations["robot"] = self.robot

        # Gỡ bỏ UsdPhysics.DriveAPI trên khớp bị động arm_to_pendulum để tránh xung đột GPU PhysX
        stage = omni.usd.get_context().get_stage()
        for prim in stage.Traverse():
            if prim.GetName() == "arm_to_pendulum" and prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
                prim.RemoveAPI(UsdPhysics.DriveAPI, "angular")

        # Thêm nguồn sáng DomeLight
        if not stage.GetPrimAtPath("/World/Light").IsValid():
            light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.95))
            light_cfg.func("/World/Light", light_cfg)

    def _randomize_link_masses(self) -> None:
        """Ngẫu nhiên hóa khối lượng của cánh tay và thanh con lắc ±15% trên từng môi trường."""
        try:
            masses = self.robot.root_physx_view.get_masses().clone()
            scale = sample_uniform(0.85, 1.15, masses.shape, device=torch.device("cpu"))
            masses[:, 1:] = masses[:, 1:] * scale[:, 1:]
            env_indices = torch.arange(self.num_envs, dtype=torch.int32, device="cpu")
            self.robot.root_physx_view.set_masses(masses, env_indices)
        except Exception as exc:
            print(f"[Lưu ý DR] Bỏ qua ngẫu nhiên hóa khối lượng trực tiếp: {exc}")

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Nhận Action từ mạng PPO ở tần số 50 Hz trước khi bước vào 4 bước tích phân PhysX."""
        self.prev_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -1.0, 1.0)

        if (
            self.cfg.enable_domain_randomization
            and self.cfg.enable_random_pushes
            and self.common_step_counter > 0
            and (self.common_step_counter % self.cfg.push_interval_steps == 0)
        ):
            self._apply_random_pendulum_push()

    def _apply_action(self) -> None:
        """Chạy ở mỗi bước vật lý 200 Hz (4 lần mỗi bước RL):
        Mô phỏng bộ tạo xung DRV8825 với giới hạn gia tốc cực đại a_max để chống mất bước."""
        desired_vel = self.actions * self.cfg.max_arm_vel * self.env_action_gain
        max_delta_vel = self.env_max_accel * self.physics_dt

        self.current_vel_cmd = torch.clamp(
            desired_vel,
            self.current_vel_cmd - max_delta_vel,
            self.current_vel_cmd + max_delta_vel,
        )

        vel_targets = torch.zeros((self.num_envs, self.robot.num_joints), device=self.device)
        vel_targets[:, self._arm_dof_idx] = self.current_vel_cmd.squeeze(-1)
        self.robot.set_joint_velocity_target(vel_targets)

    def _apply_random_pendulum_push(self) -> None:
        """Tác dụng một xung vận tốc ngẫu nhiên lên thanh con lắc để rèn khả năng chống nhiễu."""
        joint_pos = self.robot.data.joint_pos.clone()
        joint_vel = self.robot.data.joint_vel.clone()
        delta_vel = sample_uniform(
            -self.cfg.push_vel_max_rad_s,
            self.cfg.push_vel_max_rad_s,
            (self.num_envs,),
            self.device,
        )
        joint_vel[:, self._pend_dof_idx] += delta_vel
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        """Xây dựng Vector Observation 6 chiều đã chuẩn hóa cho mạng PPO."""
        joint_pos = self.robot.data.joint_pos
        joint_vel = self.robot.data.joint_vel

        arm_pos = joint_pos[:, self._arm_dof_idx : self._arm_dof_idx + 1]
        pend_raw_pos = joint_pos[:, self._pend_dof_idx : self._pend_dof_idx + 1]
        arm_vel = joint_vel[:, self._arm_dof_idx : self._arm_dof_idx + 1]
        pend_vel = joint_vel[:, self._pend_dof_idx : self._pend_dof_idx + 1]

        theta = wrap_angle_to_pi(pend_raw_pos - math.pi) + self.env_theta_bias

        if self.cfg.enable_domain_randomization:
            theta = theta + torch.randn_like(theta) * self.cfg.dr_obs_noise_pos_std
            arm_pos = arm_pos + torch.randn_like(arm_pos) * self.cfg.dr_obs_noise_pos_std
            pend_vel = pend_vel + torch.randn_like(pend_vel) * self.cfg.dr_obs_noise_vel_std
            arm_vel = arm_vel + torch.randn_like(arm_vel) * self.cfg.dr_obs_noise_vel_std

        obs = torch.cat(
            (
                torch.clamp(arm_pos / self.cfg.arm_limit_rad, -1.5, 1.5),
                torch.sin(theta),
                torch.cos(theta),
                torch.clamp(arm_vel / self.cfg.max_arm_vel, -2.0, 2.0),
                torch.clamp(pend_vel / self.cfg.max_pendulum_vel, -2.0, 2.0),
                self.actions,
            ),
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        """Tính toán phần thưởng trên GPU bằng hàm JIT-compiled."""
        joint_pos = self.robot.data.joint_pos
        joint_vel = self.robot.data.joint_vel

        arm_pos = joint_pos[:, self._arm_dof_idx]
        pend_raw_pos = joint_pos[:, self._pend_dof_idx]
        arm_vel = joint_vel[:, self._arm_dof_idx]
        pend_vel = joint_vel[:, self._pend_dof_idx]

        return compute_furuta_rewards(
            rew_alive=self.cfg.rew_alive,
            rew_upright_bonus=self.cfg.rew_upright_bonus,
            rew_upright_sharpness=self.cfg.rew_upright_sharpness,
            rew_scale_theta=self.cfg.rew_scale_theta,
            rew_scale_theta_vel=self.cfg.rew_scale_theta_vel,
            rew_scale_arm_pos=self.cfg.rew_scale_arm_pos,
            rew_scale_arm_vel=self.cfg.rew_scale_arm_vel,
            rew_scale_action=self.cfg.rew_scale_action,
            rew_scale_action_rate=self.cfg.rew_scale_action_rate,
            rew_termination_penalty=self.cfg.rew_termination_penalty,
            arm_pos=arm_pos,
            pend_raw_pos=pend_raw_pos,
            arm_vel=arm_vel,
            pend_vel=pend_vel,
            actions=self.actions.squeeze(-1),
            prev_actions=self.prev_actions.squeeze(-1),
            reset_terminated=self.reset_terminated,
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Xác định những môi trường nào bị ngã/vượt giới hạn (terminated) hoặc hết giờ (time_out)."""
        joint_pos = self.robot.data.joint_pos
        arm_pos = joint_pos[:, self._arm_dof_idx]
        pend_raw_pos = joint_pos[:, self._pend_dof_idx]

        theta = wrap_angle_to_pi(pend_raw_pos - math.pi)

        pendulum_fallen = torch.abs(theta) > self.cfg.termination_theta_rad
        arm_out_of_bounds = torch.abs(arm_pos) > self.cfg.arm_safe_limit_rad
        terminated = pendulum_fallen | arm_out_of_bounds

        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """Reset độc lập các môi trường trong danh sách env_ids và lấy mẫu lại thông số DR."""
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)

        num_resets = len(env_ids)
        joint_pos = torch.zeros((num_resets, self.robot.num_joints), device=self.device)
        joint_vel = torch.zeros((num_resets, self.robot.num_joints), device=self.device)

        joint_pos[:, self._arm_dof_idx] = sample_uniform(
            self.cfg.initial_arm_pos_range[0],
            self.cfg.initial_arm_pos_range[1],
            (num_resets,),
            self.device,
        )
        joint_pos[:, self._pend_dof_idx] = math.pi + sample_uniform(
            self.cfg.initial_theta_range[0],
            self.cfg.initial_theta_range[1],
            (num_resets,),
            self.device,
        )
        joint_vel[:, self._arm_dof_idx] = sample_uniform(
            self.cfg.initial_arm_vel_range[0],
            self.cfg.initial_arm_vel_range[1],
            (num_resets,),
            self.device,
        )
        joint_vel[:, self._pend_dof_idx] = sample_uniform(
            self.cfg.initial_pendulum_vel_range[0],
            self.cfg.initial_pendulum_vel_range[1],
            (num_resets,),
            self.device,
        )

        # Ghi trạng thái khớp xuống bộ giải PhysX (không gọi write_root_* vì đế robot cố định)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        # Xóa bộ đệm lịch sử hành động của các môi trường vừa reset
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.current_vel_cmd[env_ids] = joint_vel[:, self._arm_dof_idx : self._arm_dof_idx + 1]

        # Lấy mẫu lại thông số Domain Randomization cho các môi trường vừa reset
        if self.cfg.enable_domain_randomization:
            self.env_max_accel[env_ids] = sample_uniform(
                self.cfg.dr_accel_range[0],
                self.cfg.dr_accel_range[1],
                (num_resets, 1),
                self.device,
            )
            self.env_action_gain[env_ids] = sample_uniform(
                self.cfg.dr_action_gain_range[0],
                self.cfg.dr_action_gain_range[1],
                (num_resets, 1),
                self.device,
            )
            self.env_theta_bias[env_ids] = sample_uniform(
                -self.cfg.dr_theta_bias_max_rad,
                self.cfg.dr_theta_bias_max_rad,
                (num_resets, 1),
                self.device,
            )


@torch.jit.script
def wrap_angle_to_pi(angle: torch.Tensor) -> torch.Tensor:
    """Chuẩn hóa góc bất kỳ về đoạn [-pi, +pi] liên tục bằng hàm lượng giác."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


@torch.jit.script
def compute_furuta_rewards(
    rew_alive: float,
    rew_upright_bonus: float,
    rew_upright_sharpness: float,
    rew_scale_theta: float,
    rew_scale_theta_vel: float,
    rew_scale_arm_pos: float,
    rew_scale_arm_vel: float,
    rew_scale_action: float,
    rew_scale_action_rate: float,
    rew_termination_penalty: float,
    arm_pos: torch.Tensor,
    pend_raw_pos: torch.Tensor,
    arm_vel: torch.Tensor,
    pend_vel: torch.Tensor,
    actions: torch.Tensor,
    prev_actions: torch.Tensor,
    reset_terminated: torch.Tensor,
) -> torch.Tensor:
    """Hàm tính phần thưởng biên dịch bằng TorchScript chạy trực tiếp trên GPU."""
    theta = wrap_angle_to_pi(pend_raw_pos - math.pi)

    alive_reward = rew_alive * (1.0 - reset_terminated.float())
    upright_bonus = rew_upright_bonus * torch.exp(-rew_upright_sharpness * torch.square(theta))

    cost_theta = rew_scale_theta * torch.square(theta)
    cost_theta_vel = rew_scale_theta_vel * torch.square(pend_vel)
    cost_arm_pos = rew_scale_arm_pos * torch.square(arm_pos)
    cost_arm_vel = rew_scale_arm_vel * torch.square(arm_vel)
    cost_action = rew_scale_action * torch.square(actions)
    cost_action_rate = rew_scale_action_rate * torch.square(actions - prev_actions)

    termination_penalty = rew_termination_penalty * reset_terminated.float()

    total_reward = (
        alive_reward
        + upright_bonus
        - cost_theta
        - cost_theta_vel
        - cost_arm_pos
        - cost_arm_vel
        - cost_action
        - cost_action_rate
        - termination_penalty
    )
    return total_reward
'''

with open(r"C:\RL_Furuta_Project\furuta_env.py", "w", encoding="utf-8") as f:
    f.write(code)
print("DA GHI TEP furuta_env.py THANH CONG (CHUAN THUT LE 100%)!")