@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

cd /d %~dp0

python --version >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay Python. Hay cai Python 3.10 tro len.
    pause
    exit /b 1
)

if not exist best_yolov8m_v3_cctv_opt.pt (
    echo [LOI] Chua thay file model best_yolov8m_v3_cctv_opt.pt trong thu muc app.
    pause
    exit /b 1
)

echo [1/2] Kiem tra va cai thu vien can thiet...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [LOI] Khong cai duoc thu vien. Hay kiem tra Internet hoac moi truong Python.
    pause
    exit /b 1
)

echo [2/2] Khoi dong ung dung...
python -m streamlit run app.py
pause
