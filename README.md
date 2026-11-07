# MDwizard



| Part | Platform | Purpose |
|---|---|---|
| [Linux Runner](#1-linux-runner) | Linux | Runs the simulations prepared on another computer |
| [Linux GUI](#2-mdwizard-gui-on-linux) | Linux | GUI |
| [Windows GUI](#3-mdwizard-gui-on-windows) | Windows | GUI |

## Contents

- [1. Linux Runner](#1-linux-runner)
- [2. MDWizard GUI on Linux](#2-mdwizard-gui-on-linux)
- [3. MDWizard GUI on Windows](#3-mdwizard-gui-on-windows)
- [Troubleshooting](#troubleshooting)
- [Contact](#contact)

---

## 1. Linux Runner

Use this when you prepare the configuration (CONFIG) on one computer and run the simulation (RUNNER) on another.

### What you need

- Linux x86_64 with a conda installation
- An NVIDIA GPU and driver for CUDA (optional; the CPU also works, but is much slower)
- The `DATAX` folder from MDWizard (the CONFIG), which holds the `.sdf` and `.pdb` files of the complex topology and md_settings.txt


### Option A: Build the environment yourself

1. Create the conda environment:
   ```bash
   conda env create -f environment.yaml
   ```
2. Edit `run.sh` so it activates the environment before it calls `analysis.py`. Add this line near the top:
   ```bash
   conda activate mdwizard_server
   ```
3. Ensure execute permission to script (may already be set):
   ```bash
   chmod u+x ./run.sh
   ```
4. Put these in the same folder:
   - the `DATAX` folder
   - Above files received from MDwizard GUI
5. Start the run. `RUNMD.py` needs no extra Python libraries:
   ```bash
   python RUNMD.py
   ```
NOTE: You can rename the folder which has completed MD simulation to other name by not including 'DATAX' in the folder name. 'DATAX' named folder is prefix recognized by the script, changing it will avoid unnecessary duplicate runs.

### Option B: One-click package

If the environment is difficult to build:

1. Download the ready-made `.tar.gz` from **[https://drive.google.com/file/d/1UUP8ngVE0P2TifOgbPuv93LPMM26BmQR/view?usp=sharing]**, or email muzammil.kabier2@mail.dcu.ie to ask for it.
2. Extract it and give permissions:
   ```bash
   tar -xzf <file>.tar.gz
   chmod -R 755 <extracted_folder>
   ```
3. Add the CONFIG files, which is the `DATAX` folder to the same folder.
4. Run:
   ```bash
   python RUNMD.py
   ```

NOTE: You can rename the folder which has completed MD simulation to other name by not including 'DATAX' in the folder name. 'DATAX' named folder is prefix recognized by the script, changing it will avoid unnecessary duplicate runs.

### Folder layout

```
runner/
├── RUNMD.py
├── run.sh
├── analysis.py
└── DATAX/            # received from MDWizard as CONFIG (contains .sdf and .pdb files, md_settings.txt)
```

---

## 2. MDWizard GUI on Linux

### Requirements

- Debian 12+ or Ubuntu 22.04+ (WSL2 with Ubuntu also works)
- Python 3.10 or newer
- A desktop session (X11, or Wayland with XWayland)

### Installation

1. Download MDWizard from **[https://drive.google.com/file/d/1ENWS33qldsAJCA33rHZm8uNf-UrJL5jM/view?usp=drive_link]** and extract it:
   ```bash
   tar -xzf MDWizard.tar.gz
   cd MDWizard
   ```
2. Install the system libraries (once):
   ```bash
   sudo apt update
   sudo apt install -y \
     libgl1 libegl1 libopengl0 libglu1-mesa \
     libxcb-cursor0 libxcb-xinerama0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
     libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxkbcommon-x11-0 \
     libfontconfig1 libdbus-1-3 xwayland
   ```
3. Create a Python 3 virtual environment and install the requirements:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
4. Give permissions to all the files:
   ```bash
   chmod -R 755 .
   ```

### Run

```bash
source venv/bin/activate
python launcher.py
```

On WSL2, or if the 3D view is blank, use software OpenGL:

```bash
LIBGL_ALWAYS_SOFTWARE=1 python launcher.py
```

### GPU (CUDA)

- Install the NVIDIA driver. On WSL2, install it on the Windows side only. (if nvidia-smi doesnt work or CUDA is not available)
- In the app, open **MD Settings** and press **Check again**. "Usable on this computer: CUDA, CPU" means the
  GPU will be used.
- Messages like `Plugin not loaded ... HIP ... libhiprtc.so.6` are about AMD GPUs and can be ignored.

---

## 3. MDWizard GUI on Windows

1. Download the installer from **[SourceForge](https://sourceforge.net/projects/mdwizard/)**.
2. Run it and follow the steps. No extra setup is needed.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not load the Qt platform plugin "xcb"` | `sudo apt install libxcb-cursor0` and the packages in step 2 of the Linux GUI |
| `BadWindow (invalid Window parameter)` | Use `LIBGL_ALWAYS_SOFTWARE=1 python launcher.py`, or log in to an Xorg session |
| `Permission denied` | `chmod -R 755 .` in the program folder |
| CUDA "not detected" | Check `nvidia-smi` works, then press **Check again** in MD Settings |
| `ModuleNotFoundError` | `pip install <module name>` inside the activated venv |

---

## Contact

Questions, bug reports, or a copy of the one-click package: muzammil.kabier2@mail.dcu.ie

## Authors

- Muzammil Kabier: muzammil.kabier2@mail.dcu.ie
- Anthony Chubb: anthony.chubb@dcu.ie
- Darren Fayne: darren.p.fayne@dcu.ie


