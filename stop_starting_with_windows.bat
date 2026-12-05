@echo off
rem Raqib - stop starting automatically with Windows.
del "%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Raqib.lnk" 2>nul && echo Raqib no longer starts with Windows. || echo Raqib was not set to start with Windows.
pause
