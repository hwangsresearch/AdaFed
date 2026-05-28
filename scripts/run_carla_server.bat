@echo off
echo Starting CARLA 0.9.16 Server...
echo.
echo Quality: Low (use -quality-level=Epic for final evaluation)
echo Port: 2000
echo.
cd /d "d:\coding\Heterogeneous Autonomous Vehicle FL\CARLA_0.9.16"
CarlaUE4.exe -carla-rpc-port=2000 -quality-level=Low -windowed -ResX=800 -ResY=600
