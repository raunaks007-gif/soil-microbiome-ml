"""Shared configuration, logging, and resource-inspection utilities."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logger(name: str, log_file: Path | str | None = None) -> logging.Logger:
    """Create a configured logger writing to console and optionally a log file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def get_system_resources(path: Path | str = PROJECT_ROOT) -> dict[str, Any]:
    """Detect CPU cores, RAM (GB), and free disk space (GB)."""
    cores = os.cpu_count() or 1
    ram_gb = None
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            ram_gb = round(int(out) / (1024**3), 2)
        except Exception:
            ram_gb = None
    elif os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = round(kb / (1024**2), 2)
                    break
    disk = shutil.disk_usage(path)
    free_gb = round(disk.free / (1024**3), 2)
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_cores": cores,
        "ram_gb": ram_gb,
        "free_disk_gb": free_gb,
    }
