@echo off
REM === Launcher cho training PPO Furuta Pendulum ===
REM Dung kit\python.bat de thiet lap day du moi truong Isaac Sim (CARB_APP_PATH, PYTHONPATH, v.v.)

set ISAAC_SIM_PATH=C:\IsaacLab\_isaac_sim
set ISAAC_PATH=%ISAAC_SIM_PATH%

REM Them cac duong dan IsaacLab vao PYTHONPATH
set PYTHONPATH=%ISAAC_SIM_PATH%\python_packages;%ISAAC_SIM_PATH%\exts\isaacsim.simulation_app;%ISAAC_SIM_PATH%\kit\python;%ISAAC_SIM_PATH%\site;%PYTHONPATH%

REM Tat Torch Dynamo de tranh loi xung dot phien ban torch._dynamo
set TORCHDYNAMO_DISABLE=1

echo [INFO] Bat dau training PPO Furuta Pendulum...
echo.

REM Goi kit\python.bat - no tu dong set CARB_APP_PATH va goi python.exe
call "%ISAAC_SIM_PATH%\kit\python.bat" C:\RL_Furuta_Project\train_ppo.py %*

pause
