@echo off
echo Starting Volatility Expansion Scanner...
cd /d %~dp0
streamlit run vol_scanner_app.py --server.port 8502 --server.headless false --browser.gatherUsageStats false
pause
