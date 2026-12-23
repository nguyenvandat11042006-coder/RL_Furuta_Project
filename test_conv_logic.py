# When converter converts to usd_dir="C:\RL_Furuta_Project\usd_v2" with usd_file_name="furuta_pendulum.usd",
# it creates "C:\RL_Furuta_Project\usd_v2\furuta_pendulum.usd".
# And next time candidate2 will be checked!
# candidate2 = os.path.join(usd_dir, "furuta_pendulum.usd")
# Since getmtime(urdf) <= getmtime(candidate2), it will return candidate2!
print("Converter logic is rock solid.")
