@echo off
cd /d "%~dp0"
python -m pip install -r web_requirements.txt
python app.py
pause
