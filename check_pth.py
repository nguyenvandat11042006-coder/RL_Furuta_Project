import zipfile
import torch

path = r"C:\Users\Nnguyen Van Dat\Downloads\train rl-20261120T090403Z-1-001\train rl\policy_sim_35hz.zip"
with zipfile.ZipFile(path) as z:
    with z.open("policy.pth") as f:
        sd = torch.load(f, map_location="cpu", weights_only=False)
        print("Keys in policy.pth:")
        for k, v in sd.items():
            print(f"  {k}: shape={v.shape}")
