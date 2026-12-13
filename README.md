# TRELLIS.2 Windows One-Click Pipeline (Image to 3D `.glb` + PBR Bake)

Turn any 2D image into a 3D `.glb` model locally on your Windows PC using Microsoft **TRELLIS.2**, with an optional one-click **Blender Cycles PBR bake** for game-ready assets (Godot, Unity, Unreal, and Mixamo).

---

## Before You Start (Requirements)

- **Windows 10 (21H2+) or Windows 11**
- **NVIDIA RTX GPU** with up-to-date Windows drivers
  - **16-24 GB VRAM (recommended):** Supports `1024` and `1536` high-detail modes
  - **12 GB VRAM:** Use `512` resolution mode
- **~25 GB free disk space** (for CUDA 12.4, Python environment, and AI weights)
- **A free Hugging Face account** (used to download Microsoft's model weights)
- *(Optional)* **Blender 4.2 - 5.x** installed in the default `C:\Program Files\Blender Foundation\` folder (only needed if you want to run the `bake.bat` PBR upgrade step)

---

## One-Time Installation

### 1. Turn on WSL2 (Ubuntu)
*(Skip this if you already have Ubuntu installed in WSL2.)*
1. Click the Windows Start button, type **PowerShell**, right-click **Windows PowerShell**, and click **Run as administrator**.
2. Run:
~~~powershell
wsl --install
~~~
3. **Restart your PC.** When Windows boots back up, an Ubuntu terminal will open and ask you to create a Linux username and password. (Typing your password looks blank—that is normal. Press Enter when done.)

### 2. Unlock the 2 Free Hugging Face Models & Copy a Token
TRELLIS.2 uses two free permission-gated companion models. Approve both so your download does not get blocked:
1. Create or sign into a free account at [huggingface.co](https://huggingface.co/).
2. Open [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and click **Agree / Submit**.
3. Open [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) and click **Agree / Submit**.
4. Open [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), click **+ Create new token**, choose **Read**, name it `trellis2`, and copy the token starting with `hf_...`.

### 3. Download & Unzip This Tool
1. Go to the [**Releases**](https://github.com/nate-codes/trellis2-windows-pipeline/releases) page and download the latest `.zip` file.
2. Right-click the `.zip` -> **Extract All...** and unzip it anywhere you like (for example, `C:\TRELLIS2\` or `D:\TRELLIS2\`).

### 4. Run the One-Click Installer
1. Open the unzipped folder and double-click **`install.bat`**.
2. Enter your Ubuntu password if prompted. The script automatically installs Miniconda, CUDA 12.4, PyTorch, and compiles TRELLIS.2 for your specific NVIDIA GPU (**takes ~15 minutes**).
3. At the end, paste your `hf_...` Hugging Face token when asked (right-click in the terminal window to paste, then press Enter).
4. Type `Y` if you want a **Start TRELLIS 2** shortcut added to your Desktop.

---

## How to Use It

### Generating a 3D `.glb` Model
1. Double-click **`run.bat`** (or your **Start TRELLIS 2** Desktop shortcut).
   - *First launch takes a few minutes while the AI weights download automatically. Every launch after that takes ~30-60 seconds.*
2. Leave the black terminal window open. Your web browser will automatically open `http://127.0.0.1:7860` once it is ready.
3. Drag and drop your image into **Image Prompt** (clear front-facing images on plain backgrounds work best).
4. Pick a **Resolution** (`512` for fast tests, `1024` for high detail) and click **Generate**.
5. Once the 3D preview appears on the right:
   - Set **Decimation Target** (`100000` for lighter game meshes, `500000` for high-detail baking) and **Texture Size** (`2048` or `4096`).
   - Click **Extract GLB**, then click **Download GLB**.
6. Close the black terminal window when you are finished to free up your GPU memory.

### Optional: Upgrade Materials & Bake PBR Maps in Blender (`bake.bat`)
If you want sharper micro-detail, deeper crease shadows (AO), and game-engine PBR maps (Albedo, Normal, and packed ORM):

- **Best Detail (High-to-Low Bake):** From the *same* TRELLIS.2 generation, export two `.glb` files into the `raw_3d\` folder:
  - `<name>_high.glb` (e.g., `knight_high.glb` at `500000` faces, `4096` texture)
  - `<name>_base.glb` (e.g., `knight_base.glb` at `100000` faces, `4096` texture)
  - Double-click **`bake.bat`**.
- **Quick Single-Mesh Polish:** Drop any single `.glb` into `raw_3d\` and double-click **`bake.bat`**—or simply **drag and drop** a `.glb` file directly onto **`bake.bat`**.
- **Output:** Your polished `.glb` files and 2K PBR textures appear automatically inside `exports\<name>\`.
- *(Armored Visors)* For helmeted characters that need a separate reflective visor glass slot, run:
~~~powershell
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python scripts\bake_and_polish_pbr.py -- --preset tactical-visor
~~~

---

## Troubleshooting

- **`401` or `403` error when launching `run.bat`:** Accept access on both gated Hugging Face models (`dinov3` and `RMBG-2.0`) linked in Step 2 above, and confirm your token is a **Read** token.
- **Out of Memory (OOM) crash:** Close other GPU-heavy apps (games, extra browser tabs) and lower **Resolution** to `512`.
- **Browser does not open automatically:** Wait until the terminal prints `Running on local URL: http://127.0.0.1:7860`, then manually open that address in Chrome or Edge.
