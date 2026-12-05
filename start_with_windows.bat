@echo off
rem Raqib - start automatically when you sign in to Windows (for the attendance camera).
rem Puts a shortcut in your own Startup folder. Undo with stop_starting_with_windows.bat.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$s = (New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Startup') + '\Raqib.lnk');" ^
  "$s.TargetPath = '%~dp0run.bat'; $s.WorkingDirectory = '%~dp0'; $s.WindowStyle = 7; $s.Description = 'Raqib CCTV'; $s.Save()"
if errorlevel 1 ( echo Could not add Raqib to Startup. ) else ( echo Raqib will start when you sign in to Windows. Cameras marked "Start with Raqib" begin watching by themselves. )
pause
