import os, sys, numpy as np, torch
sys.path.insert(0, r"C:\RL_Furuta_Project")
from ppo_furuta import ActorCriticMLP

CKPT = r"C:\RL_Furuta_Project\logs\furuta_ppo\best_model.pt"
OUT = r"C:\RL_Furuta_Project\esp32_deploy\RLControl"
os.makedirs(OUT, exist_ok=True)

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
pol = ActorCriticMLP(ckpt.get("obs_dim", 6), ckpt.get("action_dim", 1), ckpt.get("hidden_dims", (64, 64)))
pol.load_state_dict(ckpt["model_state_dict"])
pol.eval()

sd = pol.actor.state_dict()
W0, b0 = sd["0.weight"].numpy().astype(np.float32), sd["0.bias"].numpy().astype(np.float32)
W1, b1 = sd["2.weight"].numpy().astype(np.float32), sd["2.bias"].numpy().astype(np.float32)
W2, b2 = sd["4.weight"].numpy().astype(np.float32), sd["4.bias"].numpy().astype(np.float32)

def cpp_infer(x):
    h1 = W0 @ x + b0
    h1 = np.where(h1 > 0.0, h1, np.exp(h1) - 1.0).astype(np.float32)
    h2 = W1 @ h1 + b1
    h2 = np.where(h2 > 0.0, h2, np.exp(h2) - 1.0).astype(np.float32)
    return max(-1.0, min(1.0, float((W2 @ h2 + b2)[0])))

rng = np.random.default_rng(42)
max_err = 0.0
for _ in range(100):
    x = rng.uniform(-1.0, 1.0, size=(6,)).astype(np.float32)
    with torch.no_grad():
        y_pt = float(pol.act_deterministic(torch.from_numpy(x).unsqueeze(0)).item())
    max_err = max(max_err, abs(y_pt - cpp_infer(x)))

print(f"[VERIFY] PyTorch vs C++ Max Abs Error (100 tests): {max_err:.2e}")
assert max_err < 1e-5

def f1(a, n):
    return f"static const float {n}[{a.size}] = {{\n  " + ", ".join(f"{v:.7e}f" for v in a.flatten()) + "\n};\n"

def f2(a, n):
    rows = [f"  {{{', '.join(f'{v:.7e}f' for v in r)}}}" for r in a]
    return f"static const float {n}[{a.shape[0]}][{a.shape[1]}] = {{\n" + ",\n".join(rows) + "\n};\n"

footer = r"""
static inline float elu_f(float x) { return (x > 0.0f) ? x : (expf(x) - 1.0f); }
static inline float clamp_f(float x, float lo, float hi) { return (x < lo) ? lo : ((x > hi) ? hi : x); }

static inline float policy_infer(const float obs[6]) {
  float h1[64], h2[64];
  for (int i = 0; i < 64; ++i) {
    float a = B0[i];
    for (int j = 0; j < 6; ++j) a += W0[i][j] * obs[j];
    h1[i] = elu_f(a);
  }
  for (int i = 0; i < 64; ++i) {
    float a = B1[i];
    for (int j = 0; j < 64; ++j) a += W1[i][j] * h1[j];
    h2[i] = elu_f(a);
  }
  float out = B2[0];
  for (int j = 0; j < 64; ++j) out += W2[0][j] * h2[j];
  return clamp_f(out, -1.0f, 1.0f);
}
"""

hp = os.path.join(OUT, "policy_weights.h")
with open(hp, "w", encoding="utf-8") as f:
    f.write(f"// PPO 6->64(ELU)->64(ELU)->1 | Iter {ckpt.get('iteration','?')} | Reward {ckpt.get('mean_reward',0.0):+.2f}\n")
    f.write("#pragma once\n#include <math.h>\n\n")
    f.write(f2(W0, "W0") + f1(b0, "B0") + f2(W1, "W1") + f1(b1, "B1") + f2(W2, "W2") + f1(b2, "B2") + footer)

print(f"[OK] Da xuat: {hp} ({os.path.getsize(hp)/1024:.1f} KB)")
