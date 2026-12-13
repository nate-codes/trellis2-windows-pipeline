@echo off
setlocal enabledelayedexpansion
title TRELLIS.2 PBR Bake & Export

set "BLENDER_EXE="
for /d %%D in ("C:\Program Files\Blender Foundation\Blender *") do (
    if exist "%%~D\blender.exe" set "BLENDER_EXE=%%~D\blender.exe"
)

if not defined BLENDER_EXE (
    echo Could not find Blender in "C:\Program Files\Blender Foundation\".
    echo Install Blender 4.2+ / 5.x or set BLENDER_EXE manually in bake.bat.
    pause
    exit /b 1
)

echo Using Blender: "%BLENDER_EXE%"

if "%~1"=="" (
    echo Batch-processing all assets in raw_3d\ ...
    "%BLENDER_EXE%" --background --python "%~dp0scripts\bake_and_polish_pbr.py" -- --preset generic
) else (
    echo Processing dropped file: "%~1"
    "%BLENDER_EXE%" --background --python "%~dp0scripts\bake_and_polish_pbr.py" -- --input "%~1" --preset generic
)

echo.
echo Done! Check the exports\ folder for your finished .glb and PBR textures.
pause
