"""BlueCore Health AI — unified CLI launcher.

Runs one or all of the three detectors (fall, eyes, stroke) against a
single camera feed. In ``--mode all``, each detector runs in its own
worker thread reading from a dedicated single-slot queue, so a slow
detector drops frames instead of stalling the pipeline.
"""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
import time

import cv2
import yaml

from src.eye_monitor import EyeMonitor
from src.fall_detector import FallDetector
from src.stroke_detector import StrokeDetector
from src.utils.drawing import put_debug_text

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(description="BlueCore Health AI launcher")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["fall", "eyes", "stroke", "all"],
        help="Which detector(s) to run.",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or video file path (default: 0).",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml).",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda:0", "cuda:1"],
        help="Overrides config['device'].",
    )
    parser.add_argument(
        "--resolution",
        nargs=2,
        type=int,
        metavar=("WIDTH", "HEIGHT"),
        help="Overrides config['camera']['width'/'height'].",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Suppress cv2.imshow (headless/server mode).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING"],
        help="Logging verbosity (default: INFO).",
    )
    return parser.parse_args()


def load_config(path: str, args: argparse.Namespace) -> dict:
    """Load config.yaml and apply CLI overrides.

    Args:
        path: Path to the YAML config file.
        args: Parsed CLI arguments.

    Returns:
        The merged config dict.
    """
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.device:
        config["device"] = args.device
    if args.resolution:
        config["camera"]["width"], config["camera"]["height"] = args.resolution

    return config


def check_cuda_fallback(config: dict) -> None:
    """Fall back to CPU if CUDA was requested but is unavailable.

    Args:
        config: Config dict; ``config["device"]`` is mutated in place
            if a fallback is required.
    """
    if not str(config.get("device", "cpu")).startswith("cuda"):
        return
    try:
        import torch

        if not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable. Falling back to CPU.")
            config["device"] = "cpu"
    except ImportError:
        logger.warning("PyTorch not importable; falling back to CPU.")
        config["device"] = "cpu"


def open_camera(source: str):
    """Parse and open a camera/video source.

    Args:
        source: CLI --source string; an int webcam index or file path.

    Returns:
        A tuple of (cv2.VideoCapture, parsed_source).
    """
    try:
        parsed_source = int(source)
    except ValueError:
        parsed_source = source

    cap = cv2.VideoCapture(parsed_source)
    if not cap.isOpened():
        logger.error("Cannot open camera source: %s. Check --source argument.", source)
        sys.exit(1)
    return cap, parsed_source


def build_detectors(mode: str, config: dict) -> dict:
    """Instantiate the detector(s) required for the given mode.

    Args:
        mode: One of "fall", "eyes", "stroke", "all".
        config: Full merged config dict.

    Returns:
        Dict mapping short detector keys ("fall", "eyes", "stroke") to
        instantiated detector objects.
    """
    detectors = {}
    try:
        if mode in ("fall", "all"):
            detectors["fall"] = FallDetector(config)
        if mode in ("eyes", "all"):
            detectors["eyes"] = EyeMonitor(config)
        if mode in ("stroke", "all"):
            detectors["stroke"] = StrokeDetector(config)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        sys.exit(1)
    return detectors


def _default_result() -> dict:
    """Return a placeholder result before a detector has produced output."""
    return {"alert": False, "level": "stable", "label": "Initializing...", "debug": {}}


def _worker_loop(
    name: str, detector, q: "queue.Queue", results: dict, lock: threading.Lock
) -> None:
    """Background worker: pull frames from a queue and run a detector.

    Args:
        name: Result-dict key for this detector ("fall", "eyes", "stroke").
        detector: The detector instance (must implement .process()).
        q: Single-slot queue this worker consumes from.
        results: Shared results dict, written under `lock`.
        lock: Lock protecting `results`.
    """
    while True:
        frame = q.get()
        result = detector.process(frame)
        with lock:
            results[name] = result


def run_single_mode(mode: str, detector, cap, args: argparse.Namespace) -> None:
    """Run the simple single-detector loop (mode != "all").

    Args:
        mode: "fall", "eyes", or "stroke".
        detector: The single instantiated detector.
        cap: Opened cv2.VideoCapture.
        args: Parsed CLI arguments.
    """
    prev_time = 0.0
    needs_rgb = mode in ("eyes", "stroke")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        process_input = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if needs_rgb else frame
        result = detector.process(process_input)

        display_frame = result.get("annotated_frame", frame)
        detector.draw_overlay(display_frame, result)

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time
        put_debug_text(display_frame, [f"FPS: {int(fps)}"], (display_frame.shape[1] - 150, 30))

        if not args.no_show:
            cv2.imshow("BlueCore Health AI", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


def run_all_mode(detectors: dict, cap, args: argparse.Namespace) -> None:
    """Run the multithreaded combined loop for --mode all.

    Args:
        detectors: Dict of instantiated detectors keyed by short name.
        cap: Opened cv2.VideoCapture.
        args: Parsed CLI arguments.
    """
    queues = {name: queue.Queue(maxsize=1) for name in detectors}
    results = {name: _default_result() for name in detectors}
    lock = threading.Lock()

    regions = {"fall": "bottom", "eyes": "top", "stroke": "middle"}

    for name, detector in detectors.items():
        t = threading.Thread(
            target=_worker_loop,
            args=(name, detector, queues[name], results, lock),
            daemon=True,
        )
        t.start()

    prev_time = 0.0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = None
        if "eyes" in queues or "stroke" in queues:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        for name, q in queues.items():
            payload = frame if name == "fall" else rgb_frame
            try:
                q.put_nowait(payload.copy())
            except queue.Full:
                pass

        with lock:
            snapshot = results.copy()

        if "fall" in snapshot and "annotated_frame" in snapshot["fall"]:
            base = snapshot["fall"]["annotated_frame"]
        else:
            base = frame.copy()

        for name, detector in detectors.items():
            detector.draw_overlay(base, snapshot[name], region=regions.get(name, "top"))

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time
        put_debug_text(base, [f"FPS: {int(fps)}"], (base.shape[1] - 150, 30))

        if not args.no_show:
            cv2.imshow("BlueCore Health AI", base)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


def main() -> None:
    """Entry point: parse args, wire up detectors, and run the main loop."""
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config, args)
    check_cuda_fallback(config)

    if args.resolution:
        width, height = args.resolution
    else:
        width, height = config["camera"]["width"], config["camera"]["height"]

    source = args.source if args.source != "0" else config["camera"]["source"]
    cap, _ = open_camera(str(source))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    detectors = build_detectors(args.mode, config)

    try:
        if args.mode == "all":
            run_all_mode(detectors, cap, args)
        else:
            run_single_mode(args.mode, detectors[args.mode], cap, args)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
