@echo off
REM === Launcher chay truc quan Policy mau da train thanh cong tu Downloads ===

set ISAAC_SIM_PATH=C:\IsaacLab\_isaac_sim
set ISAAC_PATH=%ISAAC_SIM_PATH%

set PYTHONPATH=%ISAAC_SIM_PATH%\python_packages;%ISAAC_SIM_PATH%\exts\isaacsim.simulation_app;%ISAAC_SIM_PATH%\kit\python;%ISAAC_SIM_PATH%\site;%PYTHONPATH%
set TORCHDYNAMO_DISABLE=1

echo ===================================================================
echo [INFO] Dang khoi dong giao dien 3D Isaac Sim...
echo [INFO] Chay Policy tham chieu mau (Teacher SAC / Student MLP)
echo ===================================================================
echo.

call "%ISAAC_SIM_PATH%\kit\python.bat" C:\RL_Furuta_Project\play_reference.py --viz kit %*

pause
