@echo off
rem Starts the Streamlit dashboard. Double-click this file or run it from a terminal.
cd /d "%~dp0dashboard"
streamlit run app.py
if errorlevel 1 pause
