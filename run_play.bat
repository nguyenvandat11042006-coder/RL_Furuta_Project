@echo off
REM === Launcher xem mo hinh 3D Isaac Sim cho Furuta Pendulum ===

set ISAAC_SIM_PATH=C:\IsaacLab\_isaac_sim
set ISAAC_PATH=%ISAAC_SIM_PATH%

set PYTHONPATH=%ISAAC_SIM_PATH%\python_packages;%ISAAC_SIM_PATH%\exts\isaacsim.simulation_app;%ISAAC_SIM_PATH%\kit\python;%ISAAC_SIM_PATH%\site;%PYTHONPATH%
set TORCHDYNAMO_DISABLE=1

echo ===================================================================
echo [INFO] Dang khoi dong giao dien 3D Isaac Sim...
echo [INFO] Mo hinh se tu dong load Checkpoint tot nhat (best_model.pt)
echo ===================================================================
echo.

REM Goi kit\python.bat de chay play_ppo.py voi che do truc quan 3D (--viz kit)
call "%ISAAC_SIM_PATH%\kit\python.bat" C:\RL_Furuta_Project\play_ppo.py --viz kit %*

pause
