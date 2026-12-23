import os

urdf = r"C:\RL_Furuta_Project\rotary-inverted-pendulum\model\furuta_isaac.urdf"
usd = r"C:\RL_Furuta_Project\usd\furuta_isaac\furuta_isaac.usda"
print("URDF mtime:", os.path.getmtime(urdf))
print("USD mtime: ", os.path.getmtime(usd))
print("URDF newer than USD:", os.path.getmtime(urdf) > os.path.getmtime(usd))
