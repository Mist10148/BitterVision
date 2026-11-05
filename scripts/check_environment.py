"""Small, independent checks for the local BitterVision development environment."""

import argparse
import importlib
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".models" / "pose_landmarker_lite.task"
LAMA = ROOT / ".models" / "lama-source"


def check_opencv():
    import cv2
    import numpy as np

    image = np.zeros((3, 4, 3), dtype=np.uint8)
    image[1, 2] = (10, 20, 30)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    assert gray.shape == (3, 4) and gray[1, 2] > 0
    print(f"PASSED OpenCV {cv2.__version__}: synthetic grayscale image {gray.shape}")


def check_numpy():
    import numpy as np

    result = np.array([2, 3, 5], dtype=np.int64) @ np.array([7, 11, 13])
    assert result == 112
    print(f"PASSED NumPy {np.__version__}: dot product={result}")


def check_camera(index):
    import cv2

    # shortcut: tests three common sizes only; add camera-specific sizes for full mode enumeration.
    requested_sizes = ((640, 480), (1280, 720), (1920, 1080))
    opened = False
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        camera = cv2.VideoCapture(index, backend)
        if not camera.isOpened():
            camera.release()
            continue
        opened = True
        read_count = 0
        print(f"Camera index {index}, backend={camera.getBackendName()}")
        try:
            for width, height in requested_sizes:
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                ok, frame = camera.read()
                if ok and frame is not None:
                    read_count += 1
                    actual = (frame.shape[1], frame.shape[0])
                    status = "PASSED mode" if actual == (width, height) else "READ OK; requested mode not honored"
                    print(f"{status}: requested={width}x{height}, actual={actual[0]}x{actual[1]}")
                    del frame
                else:
                    print(f"FAILED read: requested={width}x{height}")
        finally:
            camera.release()
        if not read_count:
            raise RuntimeError(f"camera index {index} opened but no frame could be read")
        break
    if not opened:
        raise RuntimeError(f"camera index {index} could not be opened with DirectShow or Media Foundation")


def check_pose():
    import mediapipe as mp

    if not MODEL.is_file():
        raise FileNotFoundError(f"Pose model missing: {MODEL}; follow README model download step")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
    )
    landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
    try:
        print(f"PASSED MediaPipe {mp.__version__}: PoseLandmarker created from {MODEL.name}")
    finally:
        landmarker.close()


def check_gpu():
    import torch

    print(f"PyTorch {torch.__version__}; CUDA runtime={torch.version.cuda}; available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU fallback does not pass this check")
    device = torch.device("cuda:0")
    values = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    result = (values * 2 + 1).sum()
    torch.cuda.synchronize(device)
    assert result.item() == 36
    print(f"PASSED CUDA device={torch.cuda.get_device_name(device)} tensor={values.device} result={result.item():g}")


def check_lama():
    if not (LAMA / "bin" / "predict.py").is_file():
        raise FileNotFoundError(f"LaMa source missing: {LAMA}; follow README source checkout step")
    sys.path.insert(0, str(LAMA))
    # shortcut: checks imports only; load the checkpoint and run inference in Task 1.5.
    try:
        importlib.import_module("bin.predict")
    except Exception as exc:
        print(f"FAILED LaMa imports: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc
    print("PASSED LaMa: upstream bin.predict imports with the environment dependencies")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("opencv", "numpy", "camera", "pose", "gpu", "lama"))
    parser.add_argument("--index", type=int, default=0, help="OpenCV camera index for the camera check")
    args = parser.parse_args()
    print(f"Python {platform.python_version()} ({platform.architecture()[0]}): {sys.executable}")
    {
        "opencv": check_opencv,
        "numpy": check_numpy,
        "camera": lambda: check_camera(args.index),
        "pose": check_pose,
        "gpu": check_gpu,
        "lama": check_lama,
    }[args.check]()


if __name__ == "__main__":
    main()
