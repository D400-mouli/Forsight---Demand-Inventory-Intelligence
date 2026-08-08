@echo off
cd /d "%~dp0.."
python.exe -m streamlit run src/dashboard.py
