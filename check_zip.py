import zipfile
import json

path = r"C:\Users\Nnguyen Van Dat\Downloads\train rl-20261120T090403Z-1-001\train rl\policy_sim_35hz.zip"
with zipfile.ZipFile(path) as z:
    for name in z.namelist():
        print(name)
        if name == "data":
            content = z.read(name).decode("utf-8", errors="ignore")
            # look for observation_space or action_space
            for line in content.split("\n"):
                if any(k in line for k in ["observation_space", "action_space", "control_freq", "learning_rate", "gamma", "batch_size"]):
                    print("  ", line[:120])
