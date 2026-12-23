# RL_Furuta_Project — Furuta Rotary Inverted Pendulum (Isaac Sim PPO + ESP32 Deployment)

End-to-end reinforcement learning project for a physical Furuta (rotary inverted) pendulum: custom Isaac Sim/Lab PPO training, policy distillation, C-header weight export, and multiple ESP32 firmware variants (baseline RL, Energy Swing-Up, Kalman/EKF state estimation, and WiFi WebSocket UI).

---

## Repository Structure

```text
├── esp32_deploy/                           # All ESP32 Arduino deployment sketches
│   ├── RLControl/                          # Baseline RL balancing sketch + policy_weights.h
│   ├── RLControl_Backup_BalanceOK/         # Verified balance-only backup sketch
│   ├── RLControl_SwingEnergy/              # Energy-based swing-up + RL balance handoff
│   ├── RLControl_done_1/                   # Updated SwingEnergy variant (Dec 2026)
│   ├── RLControl_Kalman/RLControl_EKF/     # EKF state-estimation RL controller
│   ├── RLControl_EKF_1/RLControl_EKF_1/    # EKF revision 1
│   ├── RLControl_EKF_2/EKF_2/              # EKF revision 2 (latest, Dec 2026)
│   └── RLControl_EKF_WiFi/                 # EKF + WiFi AP/STA + WebSocket live UI (web_ui.h)
├── logs/furuta_ppo/                        # Trained PPO checkpoints (.pt), metrics CSV, tfevents
├── rotary-inverted-pendulum/model/         # URDFs (furuta_isaac.urdf, model.urdf) & STL meshes
├── usd/ & usd_v2/                          # Isaac Sim USD configs (.usda, config.yaml)
├── reference_rlcontrol/                    # Reference ATmega328 firmware (see companion repo)
├── reference_train_rl/                     # Reference SAC/MuJoCo training scripts (runs/ omitted; see companion repo)
├── furuta_env.py                           # Custom Isaac Lab/Sim environment
├── ppo_furuta.py                           # PPO network and algorithm implementation
├── train_ppo.py                            # Main PPO training script
├── play_ppo.py                             # Policy playback / visualization
├── play_reference.py                       # Reference SAC policy playback
├── distill_ppo.py                          # Policy distillation for microcontroller deployment
├── eval_phase4.py                          # Evaluation script
├── export_esp32.py                         # Export distilled PyTorch weights to ESP32 C header
├── verify_phase0.py / 1_sim / 2_env        # Staged verification scripts
├── fix_env.py / patch_scene.py             # Environment/USD setup utilities
├── test_*.py / check_*.py / parse_weights.py # Physics, geometry, STL & debugging scripts
└── run_*.bat                               # Windows helper launchers
```

---

## Companion Repositories

- Full reference SAC/MuJoCo training suite (including `runs/` checkpoints): https://github.com/nguyenvandat11042006-coder/rotary-pendulum-rl-training
- Reference ATmega328 Arduino firmware: https://github.com/nguyenvandat11042006-coder/rotary-pendulum-firmware

---

## Notes

- **WiFi credentials redacted:** In `esp32_deploy/RLControl_EKF_WiFi/RLControl_EKF_WiFi.ino`, `STA_SSID` and `STA_PASS` are replaced with placeholders (`YOUR_WIFI_SSID` / `YOUR_WIFI_PASSWORD`). Set your own 2.4 GHz network credentials before flashing.
- **USD payloads omitted:** `usd/furuta_isaac/payloads/*` and `usd_v2/furuta_isaac/payloads/*` could not be copied due to local Windows ACL permissions (`Access denied`); the source URDF and STL meshes are included under `rotary-inverted-pendulum/model/` and top-level `.usda` / `config.yaml` files are preserved.
