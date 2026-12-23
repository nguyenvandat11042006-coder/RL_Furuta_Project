# Tên file: C:\RL_Furuta_Project\furuta_env.py
# Chức năng: Môi trường RL Furuta Pendulum (Swing-Up + Balance) trong Isaac Lab 3.0
#            ĐÃ ĐỒNG BỘ 100% VỚI rotary-pendulum-rl-training (MuJoCo/SysID) & rotary-pendulum-firmware (ESP32 35 Hz)

from __future__ import annotations

from collections.abc import Sequence
import math
import os
import torch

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
    """Đảm bảo tệp furuta_pendulum.usd đã tồn tại và đồng bộ với URDF mới nhất."""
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
    """Cấu hình môi trường Furuta Pendulum đồng bộ 35.0 Hz với phần cứng ESP32 + DRV8825 + AS5600."""

    # 1. Tần số điều khiển chính xác 35.0 Hz (28,571 us khớp RLControl.ino & pendulum_env.py):
    #    dt_sim = 1/280 s (280 Hz), decimation = 8 -> step_dt = 8/280 = 1/35 s (35.0 Hz)
    decimation: int = 16
    episode_length_s: float = 8.0  # 8.0 giây = 280 bước điều khiển ở 35 Hz

    # 2. Kích thước không gian Observation (6D) & Action (1D)
    action_space: int = 1
    observation_space: int = 6
    state_space: int = 0

    # 3. Bộ giải vật lý PhysX 5 trên GPU
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 560.0,
        render_interval=decimation,
        gravity=(0.0, 0.0, -9.81),
    )

    # 4. Cấu hình nhân bản môi trường
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=128,
        env_spacing=0.35,
        replicate_physics=True,
    )

    # 5. Đường dẫn tài nguyên 3D
    urdf_path: str = r"C:\RL_Furuta_Project\rotary-inverted-pendulum\model\furuta_isaac.urdf"
    usd_dir: str = r"C:\RL_Furuta_Project\usd"
    arm_joint_name: str = "base_to_arm"
    pendulum_joint_name: str = "arm_to_pendulum"

    # 6. Chế độ điều khiển & Thông số động cơ bước
    action_mode: str = "delta_pos"
    max_arm_vel: float = 5.0
    nominal_max_arm_accel: float = 150.0
    max_action_delta_rad: float = 0.15
    arm_limit_rad: float = math.radians(135.0)
    arm_safe_limit_rad: float = math.radians(125.0)
    max_pendulum_vel: float = 20.0

    # 7. Thông số cảm biến AS5600 & Bộ lọc vận tốc EMA từ RLControl.ino
    encoder_lsb_rad: float = (2.0 * math.pi) / 4096.0
    vel_filter_cutoff_hz: float = 14.0

    # 8. Cấu hình Swing-Up + Hybrid Reset cho PPO
    upright_reset_prob: float = 0.25
    terminate_on_hard_stop: bool = True
    hard_stop_penalty: float = 10.0

    # 9. Trọng số hàm phần thưởng
    rew_upright_cos: float = 1.5
    rew_upright_gauss: float = 2.5
    rew_scale_theta: float = 1.0
    rew_scale_pen_vel: float = 0.001
    rew_scale_motor_pos: float = 0.5
    rew_scale_motor_vel: float = 0.005
    rew_scale_action: float = 0.20
    rew_scale_action_rate: float = 0.05

    # 10. Domain Randomization
    enable_domain_randomization: bool = True
    dr_mass_frac: float = 0.10
    dr_accel_range: tuple[float, float] = (90.0, 200.0)
    dr_action_lag_tau_range: tuple[float, float] = (0.0, 0.070)
    dr_theta_bias_max_rad: float = 0.08
    dr_obs_noise_pos_std: float = 0.005
    dr_obs_noise_vel_std: float = 0.10
    enable_random_pushes: bool = True
    push_interval_steps: int = 105
    push_vel_max_rad_s: float = 2.0


class FurutaEnv(DirectRLEnv):
    """Môi trường RL Furuta Pendulum chạy song song trên GPU trong Isaac Lab 3.0 (35.0 Hz)."""

    cfg: FurutaEnvCfg

    def __init__(self, cfg: FurutaEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        arm_idx_list, _ = self.robot.find_joints(self.cfg.arm_joint_name)
        pend_idx_list, _ = self.robot.find_joints(self.cfg.pendulum_joint_name)
        self._arm_dof_idx = arm_idx_list[0]
        self._pend_dof_idx = pend_idx_list[0]

        self.actions = torch.zeros((self.num_envs, 1), device=self.device)
        self.prev_actions = torch.zeros((self.num_envs, 1), device=self.device)
        self.lagged_actions = torch.zeros((self.num_envs, 1), device=self.device)
        self.motor_vel_cmd = torch.zeros((self.num_envs, 1), device=self.device)
        self.motor_pos_target = torch.zeros((self.num_envs, 1), device=self.device)

        rc = 1.0 / (2.0 * math.pi * self.cfg.vel_filter_cutoff_hz)
        self.vel_ema_alpha = self.step_dt / (rc + self.step_dt)
        self.arm_vel_filtered = torch.zeros((self.num_envs, 1), device=self.device)
        self.pend_vel_filtered = torch.zeros((self.num_envs, 1), device=self.device)

        self.env_max_accel = torch.full(
            (self.num_envs, 1), self.cfg.nominal_max_arm_accel, device=self.device
        )
        self.env_action_lag_tau = torch.zeros((self.num_envs, 1), device=self.device)
        self.env_theta_bias = torch.zeros((self.num_envs, 1), device=self.device)

        if self.cfg.enable_domain_randomization:
            self._randomize_link_masses()

    def _setup_scene(self) -> None:
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics
        import omni.usd

        usd_path = ensure_furuta_usd_exists(self.cfg.urdf_path, self.cfg.usd_dir)
        stage = omni.usd.get_context().get_stage()

        # 1. Tạo /World/envs/env_0 và spawn robot mẫu vào env_0
        UsdGeom.Xform.Define(stage, "/World/envs")
        env0_xform = UsdGeom.Xform.Define(stage, "/World/envs/env_0")
        env0_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))

        spawn_cfg = sim_utils.UsdFileCfg(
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
        )
        spawn_cfg.func("/World/envs/env_0/FurutaPendulum", spawn_cfg, translation=(0.0, 0.0, 0.0))

        # 2. Gỡ DriveAPI mặc định trên khớp bị động arm_to_pendulum trước khi nhân bản
        for prim in stage.Traverse():
            if prim.GetName() == "arm_to_pendulum" and prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
                prim.RemoveAPI(UsdPhysics.DriveAPI, "angular")
            if prim.GetName() == "pendulum":
                mass_api = UsdPhysics.MassAPI.Apply(prim)
                sc = prim.GetAttribute("xformOp:scale")
                s = float(sc.Get()[2]) if (sc and sc.Get() is not None) else 1.0
                mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, +0.051 / s))
                mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(8.27363e-6, 8.27363e-6, 8.27363e-6))

        # 3. Nhân bản env_0 -> env_1 ... env_{num_envs-1} bằng Sdf.ChangeBlock
        num_envs = self.cfg.scene.num_envs
        spacing = self.cfg.scene.env_spacing
        num_per_row = int(math.ceil(math.sqrt(num_envs)))
        root_layer = stage.GetRootLayer()

        with Sdf.ChangeBlock():
            for i in range(1, num_envs):
                Sdf.CopySpec(root_layer, Sdf.Path("/World/envs/env_0"), root_layer, Sdf.Path(f"/World/envs/env_{i}"))

        for i in range(num_envs):
            row = i // num_per_row
            col = i % num_per_row
            x_pos = float((row - (num_per_row - 1) / 2.0) * spacing)
            y_pos = float((col - (num_per_row - 1) / 2.0) * spacing)
            xform = UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/envs/env_{i}"))
            translate_ops = [op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
            if translate_ops:
                translate_ops[0].Set(Gf.Vec3d(x_pos, y_pos, 0.0))
            else:
                xform.AddTranslateOp().Set(Gf.Vec3d(x_pos, y_pos, 0.0))

        # 4. Khởi tạo Articulation gắn vào các prim đã spawn (spawn=None để không spawn đè)
        robot_cfg = ArticulationCfg(
            prim_path="/World/envs/env_.*/FurutaPendulum",
            spawn=None,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                joint_pos={
                    "base_to_arm": 0.0,
                    "arm_to_pendulum": 0.0,
                },
                joint_vel={".*": 0.0},
            ),
            actuators={
                "stepper_arm": ImplicitActuatorCfg(
                    joint_names_expr=["base_to_arm"],
                    actuator_effort_limit=0.4,
                    actuator_velocity_limit=10.0,
                    stiffness=0.0,
                    damping=0.05,
                ),
                "pendulum_passive": ImplicitActuatorCfg(
                    joint_names_expr=["arm_to_pendulum"],
                    actuator_effort_limit=1.0,
                    actuator_velocity_limit=100.0,
                    stiffness=0.0,
                    damping=9.574199e-6,
                ),
            },
        )
        self.robot = Articulation(robot_cfg)

        # 5. Tạo mặt phẳng sàn, đăng ký robot và thêm ánh sáng
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

        self.scene.articulations["robot"] = self.robot

        if not stage.GetPrimAtPath("/World/Light").IsValid():
            light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.95))
            light_cfg.func("/World/Light", light_cfg)

    def _randomize_link_masses(self) -> None:
        """Ngẫu nhiên hóa khối lượng ±10% (tương thích cả PyTorch Tensor và Warp Array trên Isaac Lab 3.0)."""
        try:
            raw_masses = self.robot.root_physx_view.get_masses()
            if hasattr(raw_masses, "numpy") and not isinstance(raw_masses, torch.Tensor):
                masses_t = torch.from_numpy(raw_masses.numpy()).clone()
            else:
                masses_t = raw_masses.clone().cpu()

            low = 1.0 - self.cfg.dr_mass_frac
            high = 1.0 + self.cfg.dr_mass_frac
            scale = sample_uniform(low, high, masses_t.shape, device=torch.device("cpu"))
            masses_t[:, 1:] = masses_t[:, 1:] * scale[:, 1:]
            env_indices = torch.arange(self.num_envs, dtype=torch.int32, device="cpu")
            self.robot.root_physx_view.set_masses(masses_t, env_indices)
        except Exception as exc:
            print(f"[Thông báo DR] Bỏ qua chỉnh khối lượng runtime (vẫn bật đầy đủ DR khác): {exc}")

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -1.0, 1.0)

        if self.cfg.enable_domain_randomization:
            lag_alpha = self.step_dt / (self.env_action_lag_tau + self.step_dt)
            self.lagged_actions = self.lagged_actions + lag_alpha * (self.actions - self.lagged_actions)
        else:
            self.lagged_actions[:] = self.actions

        if self.cfg.action_mode == "delta_pos":
            self.motor_pos_target = torch.clamp(
                self.motor_pos_target + self.lagged_actions * self.cfg.max_action_delta_rad,
                -self.cfg.arm_safe_limit_rad,
                self.cfg.arm_safe_limit_rad,
            )

        if (
            self.cfg.enable_domain_randomization
            and self.cfg.enable_random_pushes
            and self.common_step_counter > 0
            and (self.common_step_counter % self.cfg.push_interval_steps == 0)
        ):
            self._apply_random_pendulum_push()

    def _apply_action(self) -> None:
        if self.cfg.action_mode == "accel":
            accel_cmd = self.lagged_actions * self.cfg.nominal_max_arm_accel
            accel_cmd = torch.clamp(accel_cmd, -self.env_max_accel, self.env_max_accel)
            self.motor_vel_cmd = torch.clamp(
                self.motor_vel_cmd + accel_cmd * self.physics_dt,
                -self.cfg.max_arm_vel,
                self.cfg.max_arm_vel,
            )
            arm_pos = self.robot.data.joint_pos[:, self._arm_dof_idx : self._arm_dof_idx + 1]
            at_pos_lim = (arm_pos >= self.cfg.arm_safe_limit_rad) & (self.motor_vel_cmd > 0.0)
            at_neg_lim = (arm_pos <= -self.cfg.arm_safe_limit_rad) & (self.motor_vel_cmd < 0.0)
            self.motor_vel_cmd = torch.where(at_pos_lim | at_neg_lim, torch.zeros_like(self.motor_vel_cmd), self.motor_vel_cmd)
        else:
            arm_pos = self.robot.data.joint_pos[:, self._arm_dof_idx : self._arm_dof_idx + 1]
            desired_vel = torch.clamp(
                (self.motor_pos_target - arm_pos) / self.step_dt,
                -self.cfg.max_arm_vel,
                self.cfg.max_arm_vel,
            )
            max_dv = self.env_max_accel * self.physics_dt
            self.motor_vel_cmd = torch.clamp(
                desired_vel,
                self.motor_vel_cmd - max_dv,
                self.motor_vel_cmd + max_dv,
            )

        vel_targets = torch.zeros((self.num_envs, self.robot.num_joints), device=self.device)
        vel_targets[:, self._arm_dof_idx] = self.motor_vel_cmd.squeeze(-1)
        self.robot.set_joint_velocity_target(vel_targets)
        # Ap dung ma sat vong bi thuc nghiem tu sysid_params.json len khop con lac (viscous + Coulomb)
        pvel = self.robot.data.joint_vel[:, self._pend_dof_idx]
        eff = torch.zeros((self.num_envs, self.robot.num_joints), device=self.device)
        eff[:, self._pend_dof_idx] = -9.5742e-6 * pvel - 2.9312e-5 * torch.tanh(20.0 * pvel)
        self.robot.set_joint_effort_target(eff)

    def _apply_random_pendulum_push(self) -> None:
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
        joint_pos = self.robot.data.joint_pos
        joint_vel = self.robot.data.joint_vel

        arm_pos = joint_pos[:, self._arm_dof_idx : self._arm_dof_idx + 1]
        pend_raw_pos = joint_pos[:, self._pend_dof_idx : self._pend_dof_idx + 1]
        arm_vel_raw = joint_vel[:, self._arm_dof_idx : self._arm_dof_idx + 1]
        pend_vel_raw = joint_vel[:, self._pend_dof_idx : self._pend_dof_idx + 1]

        self.arm_vel_filtered = self.arm_vel_filtered + self.vel_ema_alpha * (arm_vel_raw - self.arm_vel_filtered)
        self.pend_vel_filtered = self.pend_vel_filtered + self.vel_ema_alpha * (pend_vel_raw - self.pend_vel_filtered)

        pend_quantized = torch.round(pend_raw_pos / self.cfg.encoder_lsb_rad) * self.cfg.encoder_lsb_rad
        theta = wrap_angle_to_pi(pend_quantized - math.pi) + self.env_theta_bias

        arm_vel_obs = self.arm_vel_filtered
        pend_vel_obs = self.pend_vel_filtered

        if self.cfg.enable_domain_randomization:
            theta = theta + torch.randn_like(theta) * self.cfg.dr_obs_noise_pos_std
            arm_pos = arm_pos + torch.randn_like(arm_pos) * self.cfg.dr_obs_noise_pos_std
            arm_vel_obs = arm_vel_obs + torch.randn_like(arm_vel_obs) * self.cfg.dr_obs_noise_vel_std
            pend_vel_obs = pend_vel_obs + torch.randn_like(pend_vel_obs) * self.cfg.dr_obs_noise_vel_std

        obs = torch.cat(
            (
                torch.clamp(arm_pos / self.cfg.arm_limit_rad, -1.5, 1.5),
                torch.sin(theta),
                torch.cos(theta),
                torch.clamp(arm_vel_obs / self.cfg.max_arm_vel, -2.0, 2.0),
                torch.clamp(pend_vel_obs / self.cfg.max_pendulum_vel, -2.0, 2.0),
                self.actions,
            ),
            dim=-1,
        )
        return {"policy": torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)}

    def _get_rewards(self) -> torch.Tensor:
        joint_pos = self.robot.data.joint_pos
        joint_vel = self.robot.data.joint_vel

        arm_pos = joint_pos[:, self._arm_dof_idx]
        pend_raw_pos = joint_pos[:, self._pend_dof_idx]
        arm_vel = joint_vel[:, self._arm_dof_idx]
        pend_vel = joint_vel[:, self._pend_dof_idx]

        return compute_furuta_swingup_rewards(
            rew_upright_cos=self.cfg.rew_upright_cos,
            rew_upright_gauss=self.cfg.rew_upright_gauss,
            rew_scale_theta=self.cfg.rew_scale_theta,
            rew_scale_pen_vel=self.cfg.rew_scale_pen_vel,
            rew_scale_motor_pos=self.cfg.rew_scale_motor_pos,
            rew_scale_motor_vel=self.cfg.rew_scale_motor_vel,
            rew_scale_action=self.cfg.rew_scale_action,
            rew_scale_action_rate=self.cfg.rew_scale_action_rate,
            hard_stop_penalty=self.cfg.hard_stop_penalty,
            arm_pos=arm_pos,
            pend_raw_pos=pend_raw_pos,
            arm_vel=arm_vel,
            pend_vel=pend_vel,
            actions=self.actions.squeeze(-1),
            prev_actions=self.prev_actions.squeeze(-1),
            reset_terminated=self.reset_terminated,
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        arm_pos = self.robot.data.joint_pos[:, self._arm_dof_idx]
        if self.cfg.terminate_on_hard_stop:
            pend_pos = self.robot.data.joint_pos[:, self._pend_dof_idx]
            terminated = (torch.abs(arm_pos) >= self.cfg.arm_safe_limit_rad) | torch.isnan(arm_pos) | torch.isnan(pend_pos)
        else:
            terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        num_resets = len(env_ids)
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = torch.zeros_like(self.robot.data.default_joint_vel[env_ids])

        arm_init_lim = 0.7 * self.cfg.arm_safe_limit_rad
        joint_pos[:, self._arm_dof_idx] = sample_uniform(-arm_init_lim, arm_init_lim, (num_resets,), self.device)

        is_upright_start = torch.rand((num_resets,), device=self.device) < 0.20
        bottom_phi = sample_uniform(-0.05, 0.05, (num_resets,), self.device)
        top_phi = math.pi + sample_uniform(-0.25, 0.25, (num_resets,), self.device)
        joint_pos[:, self._pend_dof_idx] = torch.where(is_upright_start, top_phi, bottom_phi)

        top_arm = sample_uniform(-0.30, 0.30, (num_resets,), self.device)
        joint_pos[:, self._arm_dof_idx] = torch.where(is_upright_start, top_arm, joint_pos[:, self._arm_dof_idx])

        # Robot de co dinh: khong dich root_pose khi reset
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.lagged_actions[env_ids] = 0.0
        self.motor_vel_cmd[env_ids] = 0.0
        self.motor_pos_target[env_ids] = joint_pos[:, self._arm_dof_idx : self._arm_dof_idx + 1]
        self.arm_vel_filtered[env_ids] = 0.0
        self.pend_vel_filtered[env_ids] = 0.0

        if self.cfg.enable_domain_randomization:
            self.env_max_accel[env_ids] = sample_uniform(
                self.cfg.dr_accel_range[0], self.cfg.dr_accel_range[1], (num_resets, 1), self.device
            )
            self.env_action_lag_tau[env_ids] = sample_uniform(
                self.cfg.dr_action_lag_tau_range[0], self.cfg.dr_action_lag_tau_range[1], (num_resets, 1), self.device
            )
            self.env_theta_bias[env_ids] = sample_uniform(
                -self.cfg.dr_theta_bias_max_rad, self.cfg.dr_theta_bias_max_rad, (num_resets, 1), self.device
            )


@torch.jit.script
def wrap_angle_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


@torch.jit.script
def compute_furuta_swingup_rewards(
    rew_upright_cos: float,
    rew_upright_gauss: float,
    rew_scale_theta: float,
    rew_scale_pen_vel: float,
    rew_scale_motor_pos: float,
    rew_scale_motor_vel: float,
    rew_scale_action: float,
    rew_scale_action_rate: float,
    hard_stop_penalty: float,
    arm_pos: torch.Tensor,
    pend_raw_pos: torch.Tensor,
    arm_vel: torch.Tensor,
    pend_vel: torch.Tensor,
    actions: torch.Tensor,
    prev_actions: torch.Tensor,
    reset_terminated: torch.Tensor,
) -> torch.Tensor:
    theta = wrap_angle_to_pi(pend_raw_pos - math.pi)

    # 1. Thưởng sống sót (+0.5/bước) + Thưởng Swing-Up theo cos(theta) (0 ở đáy -> 1.5 ở đỉnh)
    #    + Thưởng Gaussian sắc nét tại đỉnh cân bằng (0 ở đáy -> 2.5 tại theta = 0)
    alive_bonus = 0.2 * (1.0 - reset_terminated.float())
    norm_energy = 0.5 * torch.square(pend_vel / 12.52) + torch.cos(theta)
    upright_cos_reward = 1.5 * torch.clamp(1.0 - 0.5 * torch.abs(norm_energy - 1.0), 0.0, 1.0)
    upright_gauss_reward = 4.0 * torch.exp(-6.0 * torch.square(theta)) * torch.exp(-0.15 * torch.square(pend_vel))

    # 2. Phạt nhẹ vị trí cánh tay, vận tốc và độ giật action (không phạt theta^2 âm nặng ở đáy)
    cost = (
        0.03 * torch.square(arm_pos)
        + 0.0005 * torch.square(pend_vel)
        + 0.002 * torch.square(arm_vel)
        + 0.01 * torch.square(actions)
        + 0.01 * torch.square(actions - prev_actions)
    )

    # 3. Tổng thưởng luôn dương khi sống sót, phạt nặng -50.0 nếu đập vào giới hạn ±125 độ
    total_reward = (
        alive_bonus
        + upright_cos_reward
        + upright_gauss_reward
        - cost
        - hard_stop_penalty * reset_terminated.float()
    )
    return torch.clamp(torch.nan_to_num(total_reward, nan=0.0, posinf=10.0, neginf=-10.0), -20.0, 10.0)