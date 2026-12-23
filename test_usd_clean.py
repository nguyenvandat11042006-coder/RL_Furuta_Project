# Earlier, icacls on C:\RL_Furuta_Project\usd failed with "Access is denied"!
# If shutil.rmtree(usd_dir) runs, it will fail because usd_dir had file permission lock!
# Let's check how usd_dir is used:
# Can we output to C:\RL_Furuta_Project\usd_clean ?
# That avoids any permission issue on the old locked usd directory!
