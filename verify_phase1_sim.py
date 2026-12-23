# Tên file: C:\RL_Furuta_Project\verify_phase1_sim.py
# Chức năng:
#   1. Chuyển đổi furuta_isaac.urdf sang định dạng USD chuẩn của Isaac Sim / Isaac Lab.
#   2. Khởi tạo Articulation Furuta Pendulum với cấu hình động cơ bước (DRV8825) + khớp con lắc bị động.
#   3. Kiểm tra và in toàn bộ thông số Rigid Bodies, Joints, Masses, Limits từ PhysX 5.
#   4. Chạy 2 bài kiểm chứng vật lý:
#      - free_swing : Nâng con lắc lên góc 150 độ (2.618 rad) và thả rơi tự do để kiểm tra trọng lực & dao động.
#      - motor_test : Phát lệnh vận tốc hình sin vào khớp motor để kiểm tra trục quay Z và lực quán tính.

import argparse
import math
import os
import shutil

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Phase 1: Import URDF sang USD và kiểm chứng vật lý Furuta Pendulum.")
parser.add_argument(
    "--mode",
    type=str,
    default="free_swing",
    choices=["free_swing", "motor_test"],
    help="Chế độ kiểm tra: 'free_swing' (thả rơi tự do con lắc) hoặc 'motor_test' (quay thử động cơ bước).",
)
parser.add_argument(
    "--num_steps",
    type=int,
    default=800,
    help="Số bước mô phỏng vật lý cần chạy (mỗi bước dt = 0.005s -> 800 bước = 4.0 giây).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Ở Phase 1, nếu bạn không truyền --headless thì chúng ta ép mở GUI (headless=False) để quan sát trực quan 3D
if "--headless" not in os.sys.argv:
    args_cli.headless = False

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sim import SimulationContext
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg


def convert_urdf_to_usd(urdf_path: str, usd_dir: str) -> str:
    """Chuyển đổi tệp furuta_isaac.urdf sang định dạng USD của Isaac Sim."""
    if not os.path.isfile(urdf_path):
        raise FileNotFoundError(
            f"Không tìm thấy tệp URDF tại: {urdf_path}\n"
            "Hãy chắc chắn bạn đã tạo tệp furuta_isaac.urdf ở Bước 1!"
        )

    # Xóa thư mục usd cũ nếu có để tránh Isaac Lab 3.0 tự tạo thư mục đánh số _1, _2...
    if os.path.exists(usd_dir):
        shutil.rmtree(usd_dir)
    os.makedirs(usd_dir, exist_ok=True)

    converter_cfg = UrdfConverterCfg(
        asset_path=urdf_path,
        usd_dir=usd_dir,
        usd_file_name="furuta_pendulum.usd",
        fix_base=True,               # Khóa cố định đế robot vào mặt đất
        merge_fixed_joints=True,     # Gộp khâu lid vào base thành 1 Rigid Body duy nhất
        self_collision=False,        # Tắt tự va chạm giữa các lưới STL ở sát ổ trục
        collision_from_visuals=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="none",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
    )
    converter = UrdfConverter(converter_cfg)
    return converter.usd_path


def create_furuta_articulation_cfg(usd_path: str) -> ArticulationCfg:
    """Thiết lập cấu hình ArticulationCfg cho hệ ESP32 + Stepper DRV8825 + AS5600."""
    return ArticulationCfg(
        prim_path="/World/FurutaPendulum",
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
                "arm_to_pendulum": 0.0,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            # Khớp 1: Động cơ bước NEMA17 điều khiển qua DRV8825 ở chế độ vận tốc (Velocity Servo)
            # Trong chế độ điều khiển vận tốc của ImplicitActuator: stiffness = 0.0, damping đóng vai trò hệ số khuếch đại vận tốc Kv
            "stepper_arm": ImplicitActuatorCfg(
                joint_names_expr=["base_to_arm"],
                actuator_effort_limit=0.4,       # Mô-men giữ cực đại của NEMA17 17HS4023 (0.4 N.m)
                actuator_velocity_limit=10.0,    # Giới hạn vận tốc góc an toàn (rad/s)
                stiffness=0.0,              # Bằng 0 vì điều khiển theo vận tốc đặt (velocity target)
                damping=2.0,                # Hệ số bám vận tốc cứng đặc trưng của động cơ bước
            ),
            
        },
    )


def main():
    urdf_path = r"C:\RL_Furuta_Project\rotary-inverted-pendulum\model\furuta_isaac.urdf"
    usd_dir = r"C:\RL_Furuta_Project\usd"

    print("\n" + "=" * 75)
    print(" PHASE 1: CHUYỂN ĐỔI URDF -> USD VÀ KIỂM CHỨNG VẬT LÝ FURUTA PENDULUM")
    print("=" * 75)

    # 1. Chuyển đổi URDF sang USD
    usd_path = convert_urdf_to_usd(urdf_path, usd_dir)
    print(f"[1] Đã xuất tệp USD thành công tại : {usd_path}")

    # 2. Khởi tạo SimulationContext với bước thời gian vật lý dt = 0.005s (200 Hz) và trọng lực chuẩn
    sim_cfg = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=1,
        gravity=(0.0, 0.0, -9.81),
        device="cuda:0",
    )
    sim = SimulationContext(sim_cfg)
    # Đặt góc nhìn Camera trong cửa sổ Isaac Sim nhìn cận cảnh vào mô hình (cao ~15 cm)
    sim.set_camera_view(eye=[0.25, 0.25, 0.22], target=[0.0, 0.0, 0.08])

    # 3. Tạo mặt sàn và nguồn sáng trong cảnh 3D
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.95))
    light_cfg.func("/World/Light", light_cfg)

    # 4. Nạp Robot Furuta Pendulum vào cảnh
    robot_cfg = create_furuta_articulation_cfg(usd_path)
    robot = Articulation(robot_cfg)

    # Khởi động bộ giải PhysX
    sim.reset()
    robot.update(sim.cfg.dt)

    # 5. In thông tin kiểm tra cấu trúc Robot từ PhysX
    print(f"[2] Danh sách Rigid Bodies ({robot.num_bodies} khâu) : {robot.body_names}")
    print(f"[3] Danh sách Joints       ({robot.num_joints} khớp) : {robot.joint_names}")
    masses = robot.root_physx_view.get_masses()[0].list()
    for name, m in zip(robot.body_names, masses):
        print(f"    - Khối lượng khâu '{name:<10}' : {m:.4f} kg")

    joint_limits = robot.data.soft_joint_pos_limits[0].cpu().tolist()
    for name, lim in zip(robot.joint_names, joint_limits):
        print(f"    - Giới hạn khớp '{name:<16}' : [{lim[0]:.4f}, {lim[1]:.4f}] rad")

    arm_idx = robot.find_joints("base_to_arm")[0][0]
    pend_idx = robot.find_joints("arm_to_pendulum")[0][0]

    # 6. Thiết lập trạng thái ban đầu tùy theo chế độ kiểm tra
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()

    if args_cli.mode == "free_swing":
        # Đưa con lắc lên góc 150 độ (2.618 rad, tức cách đỉnh thẳng đứng pi đúng 30 độ) rồi thả rơi
        joint_pos[:, arm_idx] = 0.0
        joint_pos[:, pend_idx] = math.radians(150.0)
        print("\n[4] BẮT ĐẦU BÀI TEST 1 (FREE-SWING):")
        print("    - Khóa cánh tay ở 0 rad, nâng con lắc lên +150.0 độ (2.618 rad) và thả rơi tự do.")
        print("    - Kỳ vọng: Trọng lực kéo con lắc rơi xuống qua đáy 0.0 rad sang phía âm và đung đưa.")
    else:
        # Để con lắc ở đáy 0.0 rad, lắc cánh tay motor theo hình sin
        joint_pos[:, arm_idx] = 0.0
        joint_pos[:, pend_idx] = 0.0
        print("\n[4] BẮT ĐẦU BÀI TEST 2 (MOTOR DRIVE TEST):")
        print("    - Con lắc bắt đầu ở vị trí rủ xuống (0.0 rad).")
        print("    - Phát lệnh vận tốc hình sin v_cmd = 2.5 * sin(4*t) rad/s vào khớp base_to_arm.")
        print("    - Kỳ vọng: Cánh tay quay qua lại quanh trục Z và lực quán tính làm con lắc văng lên.")

    import omni.usd
    from pxr import UsdPhysics
    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        if prim.GetName() == "arm_to_pendulum" and prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
            prim.RemoveAPI(UsdPhysics.DriveAPI, "angular")

    sim.reset()
    robot.reset()

    # Tắt hoàn toàn lực phanh/giữ trên khớp con lắc (pend_idx), chỉ giữ mô-men 0.4 N.m cho động cơ (arm_idx)
    effort_limits = torch.zeros((1, robot.num_joints), device=sim.device)
    effort_limits[:, arm_idx] = 0.4
    robot.write_joint_effort_limit_to_sim(effort_limits)

    # Đặt góc ban đầu (150 độ cho free_swing hoặc 0 độ cho motor_test) SAU KHI đã reset xong
    robot.write_joint_state_to_sim(joint_pos, joint_vel)

    print("-" * 75)
    print(f"{'Thời gian (s)':<14} | {'Góc Arm (độ)':<15} | {'Vận tốc Arm (rad/s)':<20} | {'Góc Pendulum (độ)':<18}")
    print("-" * 75)

    # 7. Vòng lặp mô phỏng
    dt = sim.cfg.dt
    for step in range(args_cli.num_steps):
        if not simulation_app.is_running():
            break

        t = step * dt
        if args_cli.mode == "free_swing":
            # Chỉ giữ vận tốc đặt của riêng khớp cánh tay (arm_idx) bằng 0, thả tự do hoàn toàn khớp con lắc
            arm_vel_cmd = torch.zeros((1, 1), device=sim.device)
        else:
            # Phát vận tốc góc hình sin chỉ cho riêng khớp cánh tay (arm_idx)
            arm_vel_cmd = torch.tensor([[2.5 * math.sin(4.0 * t)]], device=sim.device)

        robot.set_joint_velocity_target(arm_vel_cmd, joint_ids=[arm_idx])

        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)

        # In trạng thái mỗi 0.25 giây (50 bước vật lý)
        if step % 50 == 0:
            arm_deg = math.degrees(robot.data.joint_pos[0, arm_idx].item())
            arm_vel = robot.data.joint_vel[0, arm_idx].item()
            pend_deg = math.degrees(robot.data.joint_pos[0, pend_idx].item())
            print(f"{t:<14.2f} | {arm_deg:<+15.2f} | {arm_vel:<+20.3f} | {pend_deg:<+18.2f}")

    print("-" * 75)
    print(" HOÀN TẤT KIỂM TRA PHASE 1!")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
    simulation_app.close()

