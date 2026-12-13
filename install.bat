@echo off
setlocal
title TRELLIS.2 Windows Installer

where wsl.exe >nul 2>&1
if errorlevel 1 (
    echo WSL2 is not installed. Run "wsl --install" in an Admin PowerShell, reboot, then run install.bat again.
    pause
    exit /b 1
)

echo Running WSL2 setup script...
set "SCRIPT_WIN=%~dp0scripts\setup_wsl.sh"
wsl.exe -- bash -c "tr -d '\r' < \"$(wslpath -u '%SCRIPT_WIN%')\" | bash"
if errorlevel 1 (
    echo.
    echo Setup encountered an error. Review the output above.
    pause
    exit /b 1
)

echo.
set /p MKSHORT="Create a Desktop shortcut to launch TRELLIS.2? (Y/N): "
if /i "%MKSHORT%"=="Y" (
    powershell -NoProfile -Command "$d=[Environment]::GetFolderPath('Desktop'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'Start TRELLIS 2.lnk')); $s.TargetPath='%~dp0run.bat'; $s.WorkingDirectory='%~dp0'; $s.Save()"
    echo Desktop shortcut created.
)
pause
