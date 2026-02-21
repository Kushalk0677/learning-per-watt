@echo off
echo.
echo  LpW Learning Study Tool
echo  ------------------------
echo.
python --version >nul 2>&1 || (echo ERROR: Python not found. Get it at python.org & pause & exit /b)
pip install requests psutil pynvml -q 2>nul
python study.py
pause
