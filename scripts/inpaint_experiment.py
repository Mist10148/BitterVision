"""Run a bounded, local Big-LaMa still-image experiment on CUDA."""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
LAMA_SOURCE = ROOT / ".models" / "lama-source"
EXPECTED_LAMA_COMMIT = "786f5936b27fb3dacd2b1ad799e4de968ea697e7"
DEFAULT_MODEL_DIR = ROOT / ".models" / "big-lama"
MODEL_ARCHIVE = ROOT / ".models" / "big-lama.zip"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "task15"
PAD_MODULO = 8
CASE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class ExperimentError(RuntimeError):
    """A user-actionable experiment failure."""


@dataclass
class LoadedModel:
    generator: object
    torch: object
    device: object


@dataclass
class PreparedArrays:
    image: object
    mask: object
    width: int
    height: int
    padded_width: int
    padded_height: int


@dataclass
class CaseInput:
    name: str
    image_path: Path
    mask_path: Path
    image_rgb: object
    mask_gray: object


class RunLog:
    def __init__(self, path):
        self.path = path
        self._file = path.open("w", encoding="utf-8", newline="\n")

    def write(self, message=""):
        print(message, flush=True)
        self._file.write(f"{message}\n")
        self._file.flush()

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback_value):
        self.close()


class GpuSampler:
    """Sample device-wide memory without changing other GPU processes."""

    def __init__(self, interval_seconds=0.25, max_samples=None):
        from collections import deque
        self.interval_seconds = interval_seconds
        self.samples = deque(maxlen=max_samples) if max_samples is not None else []
        self.sample_count = 0
        self.peak_used = self.minimum_free = None
        self.error = None
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def snapshot():
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        first = result.stdout.strip().splitlines()[0]
        total, used, free = (int(value.strip()) for value in first.split(","))
        return {"total_mib": total, "used_mib": used, "free_mib": free}

    @staticmethod
    def process_snapshot():
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        return result.stdout.strip() or "No compute processes reported by nvidia-smi"

    def _sample(self):
        try:
            value = self.snapshot()
            self.samples.append((time.perf_counter(), value))
            self.sample_count += 1
            self.peak_used = max(self.peak_used or 0, value['used_mib'])
            self.minimum_free = value['free_mib'] if self.minimum_free is None else min(self.minimum_free, value['free_mib'])
        except Exception as exc:  # Device-wide sampling is optional on WDDM/driver variants.
            self.error = f"{type(exc).__name__}: {exc}"
            self._stop.set()

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_seconds)

    def start(self):
        self._sample()
        if self.error is None:
            self._thread = threading.Thread(target=self._run, name="gpu-memory-sampler", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=4)
            self._thread = None

    def summary(self):
        if not self.samples:
            return f"unavailable ({self.error or 'no samples'})"
        values = [sample for _, sample in self.samples]
        return (
            f"samples={self.sample_count} interval={self.interval_seconds * 1000:.0f}ms "
            f"total_mib={values[0]['total_mib']} "
            f"observed_used_mib_max={self.peak_used} "
            f"observed_free_mib_min={self.minimum_free}"
        )


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_defaultdict_as_plain_dict(default_factory=None):
    """Drop defaultdict behavior from unused Lightning metadata during safe loading."""
    if default_factory not in (None, dict):
        raise ValueError("checkpoint metadata uses an unexpected defaultdict factory")
    return {}


def load_case(name, image_path, mask_path):
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    if not CASE_NAME.fullmatch(name):
        raise ValueError(f"invalid case name {name!r}; use letters, numbers, dot, underscore, or hyphen")
    image_path = Path(image_path).resolve()
    mask_path = Path(mask_path).resolve()
    try:
        with Image.open(image_path) as image_file:
            image_file.load()
            image_rgb = np.asarray(image_file.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as mask_file:
            mask_file.load()
            mask_gray = np.asarray(mask_file.convert("L"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"could not read image/mask for case {name!r}: {exc}") from exc

    validate_arrays(image_rgb, mask_gray)
    return CaseInput(name, image_path, mask_path, image_rgb, mask_gray)


def validate_arrays(image_rgb, mask_gray):
    import numpy as np

    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image must be a three-channel RGB array")
    if image_rgb.dtype != np.uint8:
        raise ValueError("image must use 8-bit RGB values")
    if image_rgb.shape[0] < 8 or image_rgb.shape[1] < 8:
        raise ValueError("image dimensions must each be at least 8 pixels")
    if not isinstance(mask_gray, np.ndarray) or mask_gray.ndim != 2:
        raise ValueError("mask must be a single-channel grayscale array")
    if mask_gray.dtype != np.uint8:
        raise ValueError("mask must use 8-bit values")
    if mask_gray.shape != image_rgb.shape[:2]:
        raise ValueError(
            f"mask dimensions {mask_gray.shape[1]}x{mask_gray.shape[0]} do not match "
            f"image dimensions {image_rgb.shape[1]}x{image_rgb.shape[0]}"
        )
    values = np.unique(mask_gray)
    if not np.isin(values, (0, 255)).all():
        raise ValueError(f"mask must be binary with values 0 or 255; found {values[:8].tolist()}")
    if not np.any(mask_gray == 255):
        raise ValueError("mask is empty; at least one white pixel must be marked for replacement")


def resize_and_pad(image_rgb, mask_gray, long_side, cv2, np):
    validate_arrays(image_rgb, mask_gray)
    if not isinstance(long_side, int) or long_side < 8:
        raise ValueError("processing long-side size must be an integer of at least 8")

    height, width = image_rgb.shape[:2]
    scale = min(1.0, long_side / max(width, height))
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    if (resized_width, resized_height) == (width, height):
        resized_image = image_rgb.copy()
        resized_mask = mask_gray.copy()
    else:
        size = (resized_width, resized_height)
        resized_image = cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(mask_gray, size, interpolation=cv2.INTER_NEAREST)

    pad_height = (-resized_height) % PAD_MODULO
    pad_width = (-resized_width) % PAD_MODULO
    padded_image = np.pad(
        resized_image,
        ((0, pad_height), (0, pad_width), (0, 0)),
        mode="symmetric",
    )
    padded_mask = np.pad(resized_mask, ((0, pad_height), (0, pad_width)), mode="symmetric")
    return PreparedArrays(
        padded_image,
        padded_mask,
        resized_width,
        resized_height,
        resized_width + pad_width,
        resized_height + pad_height,
    )


def prepare_tensors(prepared, torch, device):
    import numpy as np

    image = np.ascontiguousarray(prepared.image.transpose(2, 0, 1), dtype=np.float32) / 255.0
    mask = np.ascontiguousarray((prepared.mask > 0)[None, ...], dtype=np.float32)
    image_tensor = torch.from_numpy(image).unsqueeze(0).to(device)
    mask_tensor = torch.from_numpy(mask).unsqueeze(0).to(device)
    return image_tensor, mask_tensor


def composite_prediction(image_tensor, mask_tensor, prediction):
    return mask_tensor * prediction + (1 - mask_tensor) * image_tensor


def model_paths(model_dir):
    model_dir = Path(model_dir).resolve()
    config_path = model_dir / "config.yaml"
    checkpoint_path = model_dir / "models" / "best.ckpt"
    missing = [str(path) for path in (config_path, checkpoint_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Big-LaMa files missing: " + ", ".join(missing) + ". "
            "Download big-lama.zip from the pinned Hugging Face revision and extract it under .models/big-lama."
        )
    return model_dir, config_path, checkpoint_path


def load_model(model_dir=DEFAULT_MODEL_DIR):
    import torch

    model_dir, config_path, checkpoint_path = model_paths(model_dir)
    if not torch.cuda.is_available():
        raise ExperimentError("CUDA is unavailable; this experiment requires cuda:0 and will not fall back to CPU")
    device = torch.device("cuda:0")

    if not (LAMA_SOURCE / "saicinpainting" / "training" / "modules" / "__init__.py").is_file():
        raise FileNotFoundError(
            f"pinned LaMa source missing at {LAMA_SOURCE}; clone advimman/lama and checkout {EXPECTED_LAMA_COMMIT}"
        )
    try:
        revision = subprocess.run(
            ["git", "-C", str(LAMA_SOURCE), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ExperimentError(f"could not verify LaMa source revision at {LAMA_SOURCE}: {exc}") from exc
    if revision != EXPECTED_LAMA_COMMIT:
        raise ExperimentError(
            f"LaMa source revision is {revision}, expected {EXPECTED_LAMA_COMMIT}; "
            "checkout the recorded revision before running this experiment"
        )

    source_path = str(LAMA_SOURCE)
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
    try:
        from omegaconf import OmegaConf
        from saicinpainting.training.modules import make_generator
    except Exception as exc:
        raise ExperimentError(
            f"could not import the pinned LaMa generator with the current environment: {type(exc).__name__}: {exc}"
        ) from exc

    try:
        config = OmegaConf.load(config_path)
        generator_config = OmegaConf.to_container(config.generator, resolve=True)
        kind = generator_config.pop("kind")
        generator = make_generator(config, kind=kind, **generator_config)
    except Exception as exc:
        raise ExperimentError(
            f"could not construct the generator from {config_path}: {type(exc).__name__}: {exc}"
        ) from exc

    try:
        from typing import Any

        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.dictconfig import DictConfig
        from omegaconf.listconfig import ListConfig
        from omegaconf.nodes import AnyNode
        from pytorch_lightning.callbacks import ModelCheckpoint

        # The pinned checkpoint contains Lightning/OmegaConf metadata. Its
        # unused defaultdict metadata is mapped to a plain dict; tensor loading
        # remains weights-only and only the generator state is retained.
        safe_metadata_types = [
            Any,
            ContainerMetadata,
            Metadata,
            DictConfig,
            ListConfig,
            AnyNode,
            ModelCheckpoint,
            int,
            list,
            dict,
            (_checkpoint_defaultdict_as_plain_dict, "collections.defaultdict"),
        ]
        with torch.serialization.safe_globals(safe_metadata_types):
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ExperimentError(
            f"could not safely load {checkpoint_path} with weights_only=True: "
            f"{type(exc).__name__}: {exc}. Check the checkpoint hash and source; unsafe pickle loading is disabled."
        ) from exc
    state_dict = state.get("state_dict") if isinstance(state, dict) else None
    if not isinstance(state_dict, dict):
        raise ExperimentError(f"checkpoint {checkpoint_path} has no state_dict mapping")
    generator_weights = {
        key.removeprefix("generator."): value
        for key, value in state_dict.items()
        if isinstance(key, str) and key.startswith("generator.")
    }
    if not generator_weights:
        raise ExperimentError(f"checkpoint {checkpoint_path} contains no generator.* weights")
    try:
        generator.load_state_dict(generator_weights, strict=True)
        generator.eval()
        generator.to(device)
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError as exc:
        raise ExperimentError(
            "CUDA out of memory while placing the generator on cuda:0; preserve this failure and "
            "do not fall back to CPU"
        ) from exc
    except Exception as exc:
        raise ExperimentError(
            f"checkpoint generator weights are incompatible with the pinned architecture: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    devices = {parameter.device for parameter in generator.parameters()}
    if devices != {device}:
        raise ExperimentError(f"generator parameters are on {sorted(map(str, devices))}, expected {device}")
    return LoadedModel(generator, torch, device)


def _to_uint8(array, np):
    return np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)


def run_request(case, long_side, loaded, cv2, np):
    torch = loaded.torch
    device = loaded.device
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    prepared = resize_and_pad(case.image_rgb, case.mask_gray, long_side, cv2, np)
    if not np.any(prepared.mask):
        raise ExperimentError("target mask is empty at the selected processing resolution")
    image_tensor, mask_tensor = prepare_tensors(prepared, torch, device)
    with torch.inference_mode():
        masked_image = image_tensor * (1 - mask_tensor)
        prediction = loaded.generator(torch.cat((masked_image, mask_tensor), dim=1))
        if tuple(prediction.shape) != tuple(image_tensor.shape):
            raise ExperimentError("generator prediction shape does not match its input image")
        if not torch.isfinite(prediction).all().item():
            raise ExperimentError("generator prediction contains non-finite values")
        composite = composite_prediction(image_tensor, mask_tensor, prediction)
        raw_cpu = prediction[0, :, : prepared.height, : prepared.width].detach().clamp(0, 1)
        composite_cpu = composite[0, :, : prepared.height, : prepared.width].detach().clamp(0, 1)
        raw_rgb = _to_uint8(raw_cpu.permute(1, 2, 0).cpu().numpy(), np)
        composite_rgb = _to_uint8(composite_cpu.permute(1, 2, 0).cpu().numpy(), np)
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return elapsed_ms, prepared, raw_rgb, composite_rgb


def _write_rgb(path, rgb, cv2):
    path = Path(path)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write image to {path}")


def _write_mask(path, mask, cv2):
    path = Path(path)
    if not cv2.imwrite(str(path), mask):
        raise OSError(f"could not write mask to {path}")


def _save_case_inputs(case, case_dir, cv2):
    import numpy as np

    case_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(case.image_path, case_dir / f"source_original{case.image_path.suffix.lower()}")
    shutil.copy2(case.mask_path, case_dir / f"mask_original{case.mask_path.suffix.lower()}")
    _write_rgb(case_dir / "source_original_rgb.png", case.image_rgb, cv2)
    _write_mask(case_dir / "mask_original_gray.png", case.mask_gray, cv2)
    return case_dir


def _save_size_outputs(case, size_dir, prepared, prediction, composite, cv2, np):
    _write_rgb(size_dir / "source.png", prepared.image[: prepared.height, : prepared.width], cv2)
    _write_mask(size_dir / "mask.png", prepared.mask[: prepared.height, : prepared.width], cv2)
    _write_rgb(size_dir / "raw_prediction.png", prediction, cv2)
    _write_rgb(size_dir / "composited_inpainting.png", composite, cv2)
    mask_rgb = cv2.cvtColor(prepared.mask[: prepared.height, : prepared.width], cv2.COLOR_GRAY2RGB)
    comparison = np.hstack((prepared.image[: prepared.height, : prepared.width], mask_rgb, composite))
    _write_rgb(size_dir / "comparison_source_mask_result.png", comparison, cv2)


def _memory_line(torch, device):
    return (
        f"allocated_mib={torch.cuda.memory_allocated(device) / 1048576:.1f} "
        f"reserved_mib={torch.cuda.memory_reserved(device) / 1048576:.1f}"
    )


def _timing_stats(samples):
    import statistics

    ordered = sorted(samples)
    return (
        f"samples_ms={[round(value, 3) for value in samples]} "
        f"median_ms={statistics.median(ordered):.3f} "
        f"range_ms={ordered[0]:.3f}..{ordered[-1]:.3f}"
    )


def _runtime_info(torch, device):
    driver = "unavailable"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        driver = result.stdout.strip().splitlines()[0]
    except Exception as exc:
        driver = f"unavailable ({type(exc).__name__}: {exc})"
    return (
        f"PyTorch={torch.__version__} CUDA_runtime={torch.version.cuda} "
        f"device={torch.cuda.get_device_name(device)} driver={driver} precision=float32"
    )


def _new_run_dir(output_root):
    timestamp = datetime.now(ZoneInfo("Asia/Manila")).strftime("%Y%m%d-%H%M%S")
    path = Path(output_root).resolve() / f"run-{timestamp}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def smoke_check(model_dir=DEFAULT_MODEL_DIR):
    import cv2
    import numpy as np

    loaded = load_model(model_dir)
    image = np.zeros((64, 80, 3), dtype=np.uint8)
    image[20:48, 30:52] = (160, 80, 40)
    mask = np.zeros((64, 80), dtype=np.uint8)
    mask[18:50, 28:54] = 255
    case = CaseInput("synthetic_smoke", Path("synthetic-source.png"), Path("synthetic-mask.png"), image, mask)
    elapsed_ms, prepared, raw, composite = run_request(case, 80, loaded, cv2, np)
    if (prepared.padded_width, prepared.padded_height) != (80, 64):
        raise ExperimentError("synthetic smoke check produced unexpected padded dimensions")
    if raw.shape != image.shape or composite.shape != image.shape:
        raise ExperimentError("synthetic smoke check produced an unexpected output size")
    if next(loaded.generator.parameters()).device != loaded.device:
        raise ExperimentError("synthetic smoke check found model parameters off cuda:0")
    print(
        f"PASSED Big-LaMa synthetic CUDA check: output={composite.shape[1]}x{composite.shape[0]} "
        f"device={loaded.device} precision=float32 elapsed_ms={elapsed_ms:.3f}"
    )


def _parse_cases(raw_cases):
    if not raw_cases or len(raw_cases) != 2:
        raise ValueError("provide exactly two --case NAME IMAGE MASK groups")
    names = [raw[0] for raw in raw_cases]
    if len(set(names)) != len(names):
        raise ValueError("case names must be unique")
    return [load_case(*raw) for raw in raw_cases]


def run_experiment(args):
    import cv2
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise ExperimentError("CUDA is unavailable; this experiment requires cuda:0 and will not fall back to CPU")
    if not args.sizes or any(size < 8 for size in args.sizes) or len(set(args.sizes)) != len(args.sizes):
        raise ValueError("--sizes must contain unique integers of at least 8")
    if args.repetitions < 1 or args.warmups < 0:
        raise ValueError("repetitions must be positive and warmups cannot be negative")
    cases = _parse_cases(args.case)
    run_dir = _new_run_dir(args.output_root)

    with RunLog(run_dir / "run.log") as log:
        log.write(f"Started PHT={datetime.now(ZoneInfo('Asia/Manila')).isoformat(timespec='seconds')}")
        sampler = GpuSampler()
        sampler.start()
        try:
            log.write(f"Checkpoint directory={Path(args.model_dir).resolve()}")
            archive_hash = sha256_file(MODEL_ARCHIVE) if MODEL_ARCHIVE.is_file() else None
            if archive_hash:
                log.write(f"Checkpoint archive={MODEL_ARCHIVE} sha256={archive_hash}")
            start_load = time.perf_counter()
            loaded = load_model(args.model_dir)
            torch.cuda.synchronize(loaded.device)
            load_ms = (time.perf_counter() - start_load) * 1000.0
            _, _, checkpoint_path = model_paths(args.model_dir)
            log.write(f"Checkpoint={checkpoint_path} sha256={sha256_file(checkpoint_path)}")
            log.write(f"LaMa source commit={EXPECTED_LAMA_COMMIT}")
            log.write(_runtime_info(torch, loaded.device))
            log.write(f"Model load/build/placement ms={load_ms:.3f}")
            log.write(f"Run directory={run_dir}")
            try:
                log.write("Active compute processes before inference:")
                log.write(GpuSampler.process_snapshot())
            except Exception as exc:
                log.write(f"Process-level GPU readings unavailable: {type(exc).__name__}: {exc}")

            saved_dirs = {}
            for case in cases:
                saved_dirs[case.name] = _save_case_inputs(case, run_dir / case.name, cv2)
                log.write(
                    f"Case={case.name} source={case.image_path} mask={case.mask_path} "
                    f"source_dimensions={case.image_rgb.shape[1]}x{case.image_rgb.shape[0]} "
                    f"mask_coverage={np.count_nonzero(case.mask_gray == 255) / case.mask_gray.size:.6f}"
                )

            for size in args.sizes:
                for case in cases:
                    size_dir = saved_dirs[case.name] / f"long-side-{size}"
                    size_dir.mkdir(parents=True, exist_ok=False)
                    log.write(f"\nCase={case.name} long_side_cap={size} precision=float32")
                    for index in range(args.warmups):
                        try:
                            elapsed_ms, prepared, _, _ = run_request(case, size, loaded, cv2, np)
                        except torch.cuda.OutOfMemoryError as exc:
                            log.write(
                                f"FAILED CUDA OOM during warm-up {index + 1}/{args.warmups} "
                                f"for {case.name} at long-side {size}: {exc}"
                            )
                            raise ExperimentError(
                                f"CUDA out of memory during warm-up for {case.name} at long-side {size}; "
                                "preserve this run and retry once at a smaller documented size"
                            ) from exc
                        log.write(
                            f"Warm-up {index + 1}/{args.warmups}: {elapsed_ms:.3f} ms; "
                            f"resized={prepared.width}x{prepared.height} "
                            f"padded={prepared.padded_width}x{prepared.padded_height}"
                        )

                    torch.cuda.synchronize(loaded.device)
                    baseline_allocated = torch.cuda.memory_allocated(loaded.device)
                    baseline_reserved = torch.cuda.memory_reserved(loaded.device)
                    torch.cuda.reset_peak_memory_stats(loaded.device)
                    log.write(
                        f"Measurement boundary: after warm-up, before {args.repetitions} measured requests; "
                        f"baseline_allocated_mib={baseline_allocated / 1048576:.1f} "
                        f"baseline_reserved_mib={baseline_reserved / 1048576:.1f}"
                    )
                    timings = []
                    last_result = None
                    for index in range(args.repetitions):
                        try:
                            elapsed_ms, prepared, raw, composite = run_request(case, size, loaded, cv2, np)
                        except torch.cuda.OutOfMemoryError as exc:
                            torch.cuda.empty_cache()
                            log.write(
                                f"FAILED CUDA OOM during measured request {index + 1}/{args.repetitions} "
                                f"for {case.name} at long-side {size}: {exc}"
                            )
                            raise ExperimentError(
                                "CUDA out of memory; this run is preserved. The only permitted recovery is one "
                                "documented smaller-size retry, for example --sizes 384."
                            ) from exc
                        timings.append(elapsed_ms)
                        last_result = (prepared, raw, composite)
                        log.write(f"Measured {index + 1}/{args.repetitions}: {elapsed_ms:.3f} ms")

                    peak_allocated = torch.cuda.max_memory_allocated(loaded.device)
                    peak_reserved = torch.cuda.max_memory_reserved(loaded.device)
                    prepared, raw, composite = last_result
                    _save_size_outputs(case, size_dir, prepared, raw, composite, cv2, np)
                    log.write(
                        f"Summary {case.name} size_cap={size} resized={prepared.width}x{prepared.height} "
                        f"padded={prepared.padded_width}x{prepared.padded_height} "
                        f"mask_coverage={np.count_nonzero(prepared.mask[:prepared.height, :prepared.width] == 255) / (prepared.width * prepared.height):.6f} "
                        f"{_timing_stats(timings)}"
                    )
                    log.write(
                        f"Framework memory baseline_allocated_mib={baseline_allocated / 1048576:.1f} "
                        f"baseline_reserved_mib={baseline_reserved / 1048576:.1f} "
                        f"peak_allocated_mib={peak_allocated / 1048576:.1f} "
                        f"peak_reserved_mib={peak_reserved / 1048576:.1f}"
                    )
                    log.write(f"Current framework memory: {_memory_line(torch, loaded.device)}")
                    log.write(f"Saved aligned source/mask/raw/composite/comparison under {size_dir}")

            sampler.stop()
            log.write("GPU process-level usage is reported only when nvidia-smi exposes it; no applications were closed")
            log.write("Completed all requested cases and sizes")
        finally:
            sampler.stop()
            log.write(
                "Device-wide memory sampling: " + sampler.summary() +
                "; nvidia-smi sampled every 250 ms, so short peaks may be missed"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="extracted Big-LaMa directory")
    parser.add_argument(
        "--case",
        action="append",
        nargs=3,
        metavar=("NAME", "IMAGE", "MASK"),
        help="repeat exactly twice; white binary mask pixels are replaced",
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[320, 512], help="long-side caps in pixels")
    parser.add_argument("--repetitions", type=int, default=5, help="measured requests per case and size")
    parser.add_argument("--warmups", type=int, default=2, help="warm-up requests per case and size")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="ignored private output root")
    parser.add_argument("--smoke-check", action="store_true", help="run one synthetic CUDA check without saving media")
    args = parser.parse_args(argv)
    try:
        if args.smoke_check:
            smoke_check(args.model_dir)
        else:
            run_experiment(args)
        return 0
    except (ExperimentError, OSError, ValueError, RuntimeError) as exc:
        print(f"FAILED inpainting experiment: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("FAILED inpainting experiment: interrupted", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
