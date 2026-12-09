@echo off
title 城市路网 · 汉密尔顿路径
cd /d "%~dp0"
set PYTHONPATH=

set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=py -3

set BUSY=0
for /f "delims=" %%i in ('netstat -ano ^| findstr /c:"127.0.0.1:8000" ^| findstr /c:"LISTENING"') do set BUSY=1

if "%BUSY%"=="1" (
  echo 服务已经在运行，直接打开页面…
  start "" http://127.0.0.1:8000/
  timeout /t 2 >nul
  exit /b 0
)

echo 正在启动服务，2 秒后自动打开浏览器…
start "" /b cmd /c "timeout /t 2 >nul & start "" http://127.0.0.1:8000/"
%PY% app.py
echo.
echo 服务已退出。按任意键关闭窗口。
pause >nul