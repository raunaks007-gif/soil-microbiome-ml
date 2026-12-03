"""Smoke tests for environment, configuration, and resource checks."""

from __future__ import annotations

import importlib
import pytest

from src.utils import get_system_resources, load_config


def test_required_packages_importable() -> None:
    """Verify all core Python packages from environment.yml can be imported."""
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "xgboost",
        "shap",
        "matplotlib",
        "seaborn",
        "Bio",
        "skbio",
        "statsmodels",
        "yaml",
        "tqdm",
    ]
    for pkg in packages:
        importlib.import_module(pkg)


def test_config_loads() -> None:
    """Verify config.yaml loads and has seed=42."""
    cfg = load_config()
    assert cfg["seed"] == 42
    assert cfg["target"]["preferred_variable"] == "SOC"


def test_system_resources_detected() -> None:
    """Verify resource detection returns valid positive numbers."""
    res = get_system_resources()
    assert res["cpu_cores"] >= 1
    assert res["free_disk_gb"] > 0
