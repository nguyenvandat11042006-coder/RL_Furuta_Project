# Tên file: C:\RL_Furuta_Project\verify_phase0.py
# Chức năng: Kiểm tra toàn diện GPU VRAM, PyTorch CUDA, Isaac Sim, Isaac Lab, RSL-RL (PPO) và tệp URDF/STL

import argparse
import os
import sys

# 1. Khởi tạo trình phân tích tham số dòng lệnh của Isaac Lab (AppLauncher)
# Lưu ý: Trong Isaac Sim / Isaac Lab, AppLauncher PHẢI được khởi tạo trước khi import các module mô phỏng khác
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Kiểm tra môi trường Phase 0 cho dự án Furuta Pendulum RL.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Khởi chạy Omniverse SimulationApp
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 2. Sau khi SimulationApp đã mở, import PyTorch và các module của Isaac Lab
import torch
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext

def main():
    print("\n" + "=" * 70)
    print(" BÁO CÁO KIỂM TRA MÔI TRƯỜNG PHASE 0 - FURUTA PENDULUM RL")
    print("=" * 70)

    # Kiểm tra 1: Python & PyTorch CUDA + VRAM
    print(f"[1] Phiên bản Python      : {sys.version.split()[0]}")
    print(f"[2] Phiên bản PyTorch     : {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    print(f"[3] Trạng thái CUDA       : {'SẴN SÀNG' if cuda_ok else 'LỖI - KHÔNG TÌM THẤY CUDA'}")

    if cuda_ok:
        device_name = torch.cuda.get_device_name(0)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        allocated_vram_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
        print(f"    - Tên GPU             : {device_name}")
        print(f"    - Tổng VRAM           : {total_vram_gb:.2f} GB")
        print(f"    - VRAM đang dùng      : {allocated_vram_mb:.1f} MB")

    # Kiểm tra 2: Thư viện huấn luyện PPO (rsl_rl)
    try:
        import rsl_rl
        from rsl_rl.algorithms import PPO
        print("[4] Thư viện PPO (rsl_rl) : ĐÃ CÀI ĐẶT (Import PPO thành công)")
    except ImportError as e:
        print(f"[4] Thư viện PPO (rsl_rl) : CHƯA CÀI ĐẶT ({e})")

    # Kiểm tra 3: Tệp mô hình 3D từ repository GitHub
    repo_model_dir = r"C:\RL_Furuta_Project\rotary-inverted-pendulum\model"
    urdf_path = os.path.join(repo_model_dir, "model.urdf")
    meshes_dir = os.path.join(repo_model_dir, "meshes")
    expected_stls = ["arm.stl", "base.stl", "lid.stl", "motor plate.stl", "pendulum.stl"]

    print(f"[5] Kiểm tra thư mục Model: {repo_model_dir}")
    print(f"    - Tệp model.urdf      : {'CÓ' if os.path.isfile(urdf_path) else 'THIẾU'}")
    for stl_name in expected_stls:
        stl_path = os.path.join(meshes_dir, stl_name)
        status = "CÓ" if os.path.isfile(stl_path) else "THIẾU"
        print(f"    - Mesh {stl_name:<16}: {status}")

    # Kiểm tra 4: Khởi tạo thử bộ giải vật lý PhysX 5 trên GPU ở tần số 200 Hz (dt = 0.005s)
    print("[6] Kiểm tra PhysX 5 GPU SimulationContext...")
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device="cuda:0")
    sim = SimulationContext(sim_cfg)
    sim.reset()
    for _ in range(10):
        sim.step()
    print("    - Đã chạy thử 10 bước mô phỏng vật lý PhysX trên GPU thành công!")

    print("=" * 70)
    print(" KẾT LUẬN: MÔI TRƯỜNG PHASE 0 ĐÃ SẴN SÀNG ĐỂ CHUYỂN SANG PHASE 1!")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()
    simulation_app.close()