@echo off
REM === Test roi tu do duoi trong luc cua con lac Furuta ===

set ISAAC_SIM_PATH=C:\IsaacLab\_isaac_sim
set ISAAC_PATH=%ISAAC_SIM_PATH%

set PYTHONPATH=%ISAAC_SIM_PATH%\python_packages;%ISAAC_SIM_PATH%\exts\isaacsim.simulation_app;%ISAAC_SIM_PATH%\kit\python;%ISAAC_SIM_PATH%\site;%PYTHONPATH%
set TORCHDYNAMO_DISABLE=1

echo ===================================================================
echo [INFO] Dang chay bai test con lac tha roi tu do 90 do duoi trong luc...
echo ===================================================================
echo.

call "%ISAAC_SIM_PATH%\kit\python.bat" C:\RL_Furuta_Project\test_gravity_swing.py %*

pause
