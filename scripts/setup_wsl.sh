#!/usr/bin/env bash
set -e

echo "=== [1/6] Installing Ubuntu build tools (enter your WSL password if prompted) ==="
sudo apt-get update && sudo apt-get install -y git build-essential libjpeg-dev wget

echo "=== [2/6] Checking Miniconda ==="
if [ ! -d "$HOME/miniconda3" ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
    rm -f /tmp/miniconda.sh
    "$HOME/miniconda3/bin/conda" init bash
fi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda tos accept 2>/dev/null || true

echo "=== [3/6] Creating trellis2 Conda env (Python 3.10 + CUDA 12.4 + GCC 12) ==="
if ! conda env list | grep -q "^trellis2 "; then
    conda create -y -n trellis2 python=3.10
fi
conda activate trellis2
conda install -y -c "nvidia/label/cuda-12.4.0" -c conda-forge cuda-toolkit gcc=12 gxx=12 ninja
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

echo "=== [4/6] Cloning TRELLIS.2 and compiling CUDA extensions ==="
mkdir -p "$HOME/ai-3d"
if [ ! -d "$HOME/ai-3d/TRELLIS.2" ]; then
    git clone -b main https://github.com/microsoft/TRELLIS.2.git --recursive "$HOME/ai-3d/TRELLIS.2"
fi
cd "$HOME/ai-3d/TRELLIS.2"
git submodule update --init --recursive

GPU_ARCH=$(python -c "import torch; maj, min = torch.cuda.get_device_capability(0); print(f'{maj}.{min}')")
echo "Detected GPU compute capability: $GPU_ARCH"

export PYTHONNOUSERSITE=1
export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
export CC="$(which gcc)"
export CXX="$(which g++)"
export CUDAHOSTCXX="$CXX"
export CPATH="$CONDA_PREFIX/include:$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib/stubs:$CONDA_PREFIX/lib/stubs:$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LIBRARY_PATH"
export LDFLAGS="-L$CONDA_PREFIX/targets/x86_64-linux/lib/stubs -L$CONDA_PREFIX/lib/stubs -L$CONDA_PREFIX/targets/x86_64-linux/lib -L$CONDA_PREFIX/lib -L/usr/lib/wsl/lib"
export TORCH_CUDA_ARCH_LIST="$GPU_ARCH"
export MAX_JOBS=2

pip install packaging ninja psutil wheel
. ./setup.sh --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm || true

python -c "import flash_attn" 2>/dev/null || pip install flash-attn==2.7.3 --no-build-isolation --no-cache-dir
python -c "from nvdiffrec_render.light import EnvironmentLight" 2>/dev/null || pip install --no-build-isolation /tmp/extensions/nvdiffrec

echo "=== [5/6] Pinning OpenCV 4.x (EXR support) & Transformers 4.57 (DINOv3 fix) ==="
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless 2>/dev/null || true
pip install "opencv-python-headless<5" "transformers==4.57.0"

echo "=== [6/6] Verifying installation & Hugging Face login ==="
python -c "import torch, flash_attn, nvdiffrast.torch, cumesh, o_voxel, flex_gemm; from nvdiffrec_render.light import EnvironmentLight; print('ALL OK:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo ""
echo "IMPORTANT: Before logging in, accept access on these two free Hugging Face models:"
echo "  1. https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m"
echo "  2. https://huggingface.co/briaai/RMBG-2.0"
echo "Then paste a Read token from https://huggingface.co/settings/tokens below:"
if command -v hf >/dev/null 2>&1; then
    hf auth login
else
    huggingface-cli login
fi
echo "Setup complete! Double-click run.bat to start TRELLIS.2."