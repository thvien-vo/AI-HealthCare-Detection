# Changelog

All notable changes to this project are documented in this file. The
format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.0.0] — 2026-07-23

### Added
- Fall detection via YOLOv8n-pose: lateral shoulder tilt and head collapse
- Eye closure monitoring via MediaPipe EAR with dominant-eye selection
- Stroke detection via facial axis asymmetry (cranial nerve VII proxy)
- Unified CLI launcher (`main.py`) with `--mode`, `--device`, `--source` flags
- Centralised `config.yaml` for all detection thresholds
- Thread-safe `--mode all` combining all three detectors on a single camera feed
- GitHub Actions CI with CPU-only test environment

### Fixed
- BGR color comment bug in FallDetector (`(0,255,0)` is green, not blue)
- `NameError` for `dominant` variable in EyeMonitor when no face detected
