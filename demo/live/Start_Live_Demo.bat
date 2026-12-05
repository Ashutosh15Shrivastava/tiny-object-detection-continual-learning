@echo off
rem BTP live demo: starts the server in WSL and opens the browser
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8765"
wsl -e bash -lc "bash ~/btp_live/start_demo.sh"
pause
