"""Shared access gates and train/validation-only artifact helpers."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from src.computer_vision.constants import CARD_DAMAGE_CLASSES


def load_vehicle_damage_config(config_path: str | Path) -> dict[str, Any]:
    """Load the research configuration and reject malformed top-level data."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Vehicle-damage configuration must be a YAML mapping.")
    return config


def verify_class_vocabulary(config: dict[str, Any]) -> None:
    """Prevent configuration drift from the documented CarDD class ordering."""
    configured = tuple(config.get("dataset", {}).get("class_names", ()))
    if configured != CARD_DAMAGE_CLASSES:
        raise ValueError("Configured damage classes must match the approved class order.")


def resolve_project_path(value: str | Path) -> Path:
    """Resolve repository-relative paths from the current project directory."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def verify_dataset_permission(manifest_path: str | Path) -> dict[str, Any]:
    """Require a human-recorded author permission decision before training."""
    path = Path(manifest_path)
    if not path.is_file():
        raise PermissionError(
            "Dataset permission manifest is missing; obtain author permission before training."
        )
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PermissionError("Dataset permission manifest is unreadable.") from error
    if (
        manifest.get("consent_status") != "approved"
        or manifest.get("permission_confirmed") is not True
        or manifest.get("research_use_only") is not True
    ):
        raise PermissionError(
            "The permission manifest must confirm approved research use before training."
        )
    return {
        "permission_confirmed": True,
        "research_use_only": True,
        "source": str(manifest.get("dataset_source", "unspecified")),
    }


def write_train_val_data_yaml(
    dataset_root: str | Path,
    output_path: str | Path,
) -> Path:
    """Write a YOLO data spec that contains train/val only and no test path."""
    root = Path(dataset_root).resolve()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for index, name in enumerate(CARD_DAMAGE_CLASSES)},
    }
    with destination.open("x", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)
    return destination


def fingerprint_train_val_splits(dataset_root: str | Path) -> str:
    """Hash only train/validation files; never traverse the final-test split."""
    root = Path(dataset_root).resolve()
    digest = hashlib.sha256()
    for split in ("train", "val"):
        for subdirectory in ("images", "labels"):
            directory = root / subdirectory / split
            if not directory.is_dir():
                raise FileNotFoundError(f"Required {subdirectory}/{split} directory is missing.")
            for path in sorted(item for item in directory.rglob("*") if item.is_file()):
                relative = path.relative_to(root).as_posix().encode("utf-8")
                digest.update(len(relative).to_bytes(4, "big"))
                digest.update(relative)
                with path.open("rb") as file:
                    for chunk in iter(lambda: file.read(1024 * 1024), b""):
                        digest.update(chunk)
    return digest.hexdigest()


def collect_library_versions() -> dict[str, str | None]:
    """Record installed versions without installing or upgrading any package."""
    package_names = (
        "ultralytics",
        "torch",
        "torchvision",
        "numpy",
        "opencv-python-headless",
        "Pillow",
        "PyYAML",
    )
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
    }
    for package in package_names:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions
