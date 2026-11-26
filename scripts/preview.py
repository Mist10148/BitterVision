"""Show an unmirrored, in-memory preview from one OpenCV camera index."""

import argparse
import sys
import time


def _camera_index(value):
    try:
        index = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("camera index must be an integer") from exc
    if index < 0:
        raise argparse.ArgumentTypeError("camera index must be zero or greater")
    return index


def _error(index, operation, recovery):
    print(f"ERROR camera index {index}: {operation}. {recovery}", file=sys.stderr)


def _open_camera(cv2, index):
    # Media Foundation first: on the November 26 test camera DirectShow delivered 10 fps (YUY2,
    # ignoring MJPG/30 requests) while Media Foundation delivered 30 fps at the same 640x480.
    backends = ((cv2.CAP_MSMF, "Media Foundation"), (cv2.CAP_DSHOW, "DirectShow"))
    for backend, name in backends:
        capture = None
        try:
            capture = cv2.VideoCapture(index, backend)
            if capture.isOpened():
                opened_backend = capture.getBackendName()
                print(f"Opened camera index {index}, backend={opened_backend or name}")
                return capture
        except Exception as exc:
            print(f"Camera index {index}, backend={name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        if capture is not None:
            try:
                capture.release()
            except Exception as exc:
                print(f"Warning: could not release failed {name} handle: {exc}", file=sys.stderr)

    _error(
        index,
        "OpenCV could not open the camera with DirectShow or Media Foundation",
        "The backend may not distinguish an unavailable index, another app holding the camera, or Windows camera permission. Check the index with scripts/check_environment.py camera --index N, close other camera apps, allow desktop-app camera access in Windows Settings, then retry.",
    )
    return None


def _draw_diagnostics(cv2, frame, sequence, width, height, read_ns, start_ns):
    display = frame.copy()
    elapsed = (read_ns - start_ns) / 1_000_000_000
    lines = (
        f"Frame {sequence} | {width} x {height}",
        f"APP READ +{elapsed:.3f}s since preview start | q = quit",
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thickness = 2
    padding = 10
    metrics = [cv2.getTextSize(line, font, scale, thickness) for line in lines]
    box_width = max(size[0][0] for size in metrics) + padding * 2
    box_height = sum(size[0][1] + size[1] + 8 for size in metrics) + padding * 2
    cv2.rectangle(display, (0, 0), (box_width, box_height), (0, 0, 0), -1)
    y = padding
    for line, (size, baseline) in zip(lines, metrics):
        y += size[1]
        cv2.putText(display, line, (padding, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += baseline + 8
    return display


def _print_summary(sequence, start_ns, last_read_ns, frame_size):
    if not sequence or last_read_ns is None:
        return
    elapsed = (last_read_ns - start_ns) / 1_000_000_000
    fps = sequence / elapsed if elapsed > 0 else 0.0
    print(
        f"Preview summary: successful_reads={sequence}, "
        f"last_frame_size={frame_size[0]}x{frame_size[1]}, "
        f"elapsed={elapsed:.3f}s (preview start to last successful read), "
        f"observed_preview_loop_fps={fps:.2f}"
    )


def run_preview(index, cv2):
    capture = _open_camera(cv2, index)
    if capture is None:
        return 1

    window = f"BitterVision raw preview - camera {index}"
    window_created = False
    sequence = 0
    start_ns = time.perf_counter_ns()
    last_read_ns = None
    last_frame_size = None
    status = 0

    try:
        window_created = True
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        while True:
            try:
                ok, frame = capture.read()
                read_ns = time.perf_counter_ns()
            except Exception as exc:
                _error(index, f"camera frame read raised {type(exc).__name__}: {exc}", "Check that the camera remains connected and is not held by another app, then rerun the preview.")
                status = 1
                break

            if not ok or frame is None or frame.size == 0:
                _error(index, "camera frame read failed or returned an empty frame", "Check the camera connection and permissions, close other camera apps, then rerun the preview.")
                status = 1
                break

            sequence += 1
            last_read_ns = read_ns
            height, width = frame.shape[:2]
            last_frame_size = (width, height)
            display = _draw_diagnostics(cv2, frame, sequence, width, height, read_ns, start_ns)
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                window_created = False
                break
    except KeyboardInterrupt:
        print("Preview interrupted; releasing camera.")
    except Exception as exc:
        _error(index, f"preview display failed: {type(exc).__name__}: {exc}", "Run from an interactive Windows desktop, close other preview windows, then retry.")
        status = 1
    finally:
        try:
            capture.release()
        except Exception as exc:
            print(f"Warning: could not release camera index {index}: {exc}", file=sys.stderr)
            status = 1
        if window_created:
            try:
                cv2.destroyWindow(window)
            except Exception as exc:
                print(f"Warning: could not close preview window: {exc}", file=sys.stderr)
                status = 1
        _print_summary(sequence, start_ns, last_read_ns, last_frame_size)

    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=_camera_index, default=0, help="OpenCV camera index (default: 0)")
    args = parser.parse_args(argv)
    try:
        import cv2
    except ImportError as exc:
        _error(args.index, f"OpenCV import failed: {exc}", "Use the project .venv interpreter and install the documented requirements.")
        return 1
    return run_preview(args.index, cv2)


if __name__ == "__main__":
    raise SystemExit(main())
