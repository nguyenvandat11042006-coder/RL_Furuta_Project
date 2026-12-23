# Let's clean temporary check scripts
import os
for f in ["check_zip.py", "check_zip2.py", "check_pth.py"]:
    p = os.path.join(r"C:\RL_Furuta_Project", f)
    if os.path.exists(p):
        os.remove(p)
