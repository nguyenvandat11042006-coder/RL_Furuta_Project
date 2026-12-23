import zipfile
import json

path = r"C:\Users\Nnguyen Van Dat\Downloads\train rl-20261120T090403Z-1-001\train rl\policy_sim_35hz.zip"
with zipfile.ZipFile(path) as z:
    data = json.loads(z.read("data").decode("utf-8"))
    print("observation_space:", data.get("observation_space"))
    print("action_space:", data.get("action_space"))
    print("policy_kwargs:", data.get("policy_kwargs"))
    print("env_kwargs:")
    for k, v in data.items():
        if "env" in k or "freq" in k or "accel" in k or "step" in k:
            print(f"  {k}: {v}")
