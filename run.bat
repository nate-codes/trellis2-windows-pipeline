@echo off
title TRELLIS.2 Local Server
echo Starting TRELLIS.2 in WSL2... Your browser will open automatically once the server is ready.
echo Keep this window open while generating 3D assets.
echo.

start "" /b powershell -NoProfile -WindowStyle Hidden -Command "while ($true) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:7860' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:7860'; break } } catch {} Start-Sleep -Seconds 2 }"

wsl.exe -- bash -c "source ~/miniconda3/etc/profile.d/conda.sh && conda activate trellis2 && cd ~/ai-3d/TRELLIS.2 && export PYTHONNOUSERSITE=1 OPENCV_IO_ENABLE_OPENEXR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && python app.py"
pause
