# BitterVision

A camera-based defense system for people who have had enough of witnessing other people's happiness. It detects affection-like gestures and attempts to remove the participants from the video, because apparently, minding our own business wasn't enough.

## Development environment (Windows)

The tested setup uses 64-bit Python 3.12.10 and a CUDA-enabled PyTorch wheel for Windows x64. The working laptop has an NVIDIA RTX 4050 and driver 610.62. The CUDA runtime comes from the PyTorch wheel; a separate CUDA Toolkit installation is not part of these steps. Install packages into the project virtual environment, never the global Python.

From the repository root, create and install the environment with PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu132 -r requirements-torch.txt
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The PyTorch packages are pinned separately because they must come from the official CUDA 13.2 wheel index. The remaining pinned packages come from PyPI. `.venv` is project-local and ignored by Git.

Download the official MediaPipe Pose Landmarker Lite asset to the ignored `.models` directory:

```powershell
New-Item -ItemType Directory -Force .models | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -OutFile '.models\pose_landmarker_lite.task'
Get-FileHash '.models\pose_landmarker_lite.task' -Algorithm SHA256
```

Expected SHA-256: `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A`.

You can activate the environment, or avoid PowerShell activation policy by calling its interpreter directly:

```powershell
& .\.venv\Scripts\Activate.ps1
python scripts\check_environment.py opencv
python scripts\check_environment.py numpy
python scripts\check_environment.py pose
python scripts\check_environment.py gpu
```

Direct interpreter form:

```powershell
& .\.venv\Scripts\python.exe scripts\check_environment.py opencv
& .\.venv\Scripts\python.exe scripts\check_environment.py numpy
& .\.venv\Scripts\python.exe scripts\check_environment.py pose
& .\.venv\Scripts\python.exe scripts\check_environment.py gpu
```

The GPU check must report `cuda:0`, print an NVIDIA device name, synchronize, and assert the result `36`; a CPU fallback is a failure. Run the checks separately to identify which component failed. Verify package consistency with:

```powershell
& .\.venv\Scripts\python.exe -m pip check
```

To reproduce the environment without replacing `.venv`, create a second environment and run the same pinned installs and checks:

```powershell
py -3.12 -m venv .venv-repro
& .\.venv-repro\Scripts\python.exe -m pip install --upgrade pip
& .\.venv-repro\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu132 -r requirements-torch.txt
& .\.venv-repro\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv-repro\Scripts\python.exe -m pip check
& .\.venv-repro\Scripts\python.exe scripts\check_environment.py opencv
& .\.venv-repro\Scripts\python.exe scripts\check_environment.py numpy
& .\.venv-repro\Scripts\python.exe scripts\check_environment.py pose
& .\.venv-repro\Scripts\python.exe scripts\check_environment.py gpu
```

The same ignored model asset can be used by both environments.

### Camera check

The environment check reads frames without displaying or saving them, then releases the camera. Try each OpenCV index for the camera you intend to use:

```powershell
& .\.venv\Scripts\python.exe scripts\check_environment.py camera --index 0
& .\.venv\Scripts\python.exe scripts\check_environment.py camera --index 1
```

It tests requested sizes 640×480, 1280×720, and 1920×1080 and prints the actual frame dimensions returned. These are tested modes, not a full list of every mode advertised by the camera. No camera-preview application entry point exists yet; its launch instructions belong to Task 1.3.

### LaMa integration status

Task 1.2 checks only whether the chosen inference integration can be initialized/imported. The upstream import check currently **fails** with `ModuleNotFoundError: No module named 'albumentations'`. The upstream requirements also install `opencv-python`, which provides the same `cv2` module as MediaPipe's `opencv-contrib-python`; do not install both into this environment. No checkpoint inference, timing, or image-quality evaluation has been run. These experiments belong to Task 1.5. To repeat the import probe from a checkout with network access:

```powershell
git clone --depth 1 https://github.com/advimman/lama.git .models/lama-source
& .\.venv\Scripts\python.exe scripts\check_environment.py lama
```

See the Task 1.2 evidence in [the phase checklist](docs/PHASETASK.md) for the tested integration status and next action.

### Setup sources

- [Python downloads](https://www.python.org/downloads/windows/)
- [MediaPipe Python setup](https://developers.google.com/edge/mediapipe/solutions/setup_python)
- [PyTorch Windows and CUDA installation](https://docs.pytorch.org/get-started/locally/)
- [Official PyTorch CUDA 13.2 wheel index](https://download.pytorch.org/whl/cu132/)
- [NVIDIA CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/)
- [Pose Landmarker Lite model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task)
- [LaMa inference instructions](https://github.com/advimman/lama#inference) and [legacy requirements](https://github.com/advimman/lama/blob/main/requirements.txt)

## Documentation

- [Product requirements document](docs/PRD.md)
- [Phase task breakdown and execution checklist](docs/PHASETASK.md)
- [AI assistance disclosure and usage log](docs/AI_DISCLOSURE.md)
