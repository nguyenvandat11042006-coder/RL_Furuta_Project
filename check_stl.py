import struct

for name in ["base", "lid", "arm", "pendulum"]:
    stl_path = rf"C:\RL_Furuta_Project\rotary-inverted-pendulum\model\meshes\{name}.stl"
    with open(stl_path, "rb") as f:
        f.read(80)
        num_tri = struct.unpack("<I", f.read(4))[0]
        xs, ys, zs = [], [], []
        for _ in range(num_tri):
            f.read(12)
            for _ in range(3):
                x, y, z = struct.unpack("<fff", f.read(12))
                xs.append(x)
                ys.append(y)
                zs.append(z)
            f.read(2)
        print(f"[{name}]")
        print(f"  X: min={min(xs):.3f}, max={max(xs):.3f}, center={(min(xs)+max(xs))/2:.3f}")
        print(f"  Y: min={min(ys):.3f}, max={max(ys):.3f}, center={(min(ys)+max(ys))/2:.3f}")
        print(f"  Z: min={min(zs):.3f}, max={max(zs):.3f}, center={(min(zs)+max(zs))/2:.3f}")
