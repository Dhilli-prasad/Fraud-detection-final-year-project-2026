"""Train YOLO11n on authorized CarDD train/validation data only."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.computer_vision.constants import CARD_DAMAGE_CLASSES
from src.computer_vision.dataset_validator import audit_vehicle_damage_dataset
from src.computer_vision.experiment_utils import (
    collect_library_versions,
    fingerprint_train_val_splits,
    load_vehicle_damage_config,
    resolve_project_path,
    verify_dataset_permission,
    verify_class_vocabulary,
    write_train_val_data_yaml,
)


def _training_options(config: dict[str, Any], smoke_test: bool) -> dict[str, Any]:
    training = config["training"]
    augmentation = config["augmentation"]
    if smoke_test:
        smoke = config["smoke_test"]
        return {
            "epochs": int(smoke["epochs"]),
            "batch": int(smoke["batch"]),
            "fraction": float(smoke["fraction"]),
            "imgsz": int(training["image_size"]),
            "workers": int(smoke["workers"]),
            "patience": 1,
        }
    return {
        "epochs": int(training["epochs"]),
        "batch": training["batch"],
        "imgsz": int(training["image_size"]),
        "workers": int(training["workers"]),
        "patience": int(training["patience"]),
        "fliplr": float(augmentation["horizontal_flip_probability"]),
        "flipud": 0.0,
        "degrees": float(augmentation["degrees"]),
        "translate": float(augmentation["translate"]),
        "scale": float(augmentation["scale"]),
        "mosaic": float(augmentation["mosaic_probability"]),
        "close_mosaic": int(augmentation["close_mosaic_epochs"]),
        "hsv_h": float(augmentation["hue"]),
        "hsv_s": float(augmentation["saturation"]),
        "hsv_v": float(augmentation["value"]),
        "mixup": 0.0,
        "perspective": 0.0,
        "shear": 0.0,
    }


def _require_valid_training_data(
    dataset_root: Path,
    group_manifest: Path | None,
) -> dict[str, Any]:
    report = audit_vehicle_damage_dataset(
        dataset_root,
        group_manifest=group_manifest,
        include_test=False,
    )
    if report["image_count"] == 0:
        raise FileNotFoundError("No authorized train/validation images are available.")
    if report["dataset_status"] not in {
        "audit_passed",
        "audit_passed_with_limitations",
    }:
        raise ValueError("Train/validation dataset audit failed; training was not started.")
    for split in ("train", "val"):
        if report["split_results"].get(split, {}).get("image_count", 0) == 0:
            raise ValueError(f"The {split} split is empty.")
    return report


def train_damage_model(
    config_path: str | Path = "configs/vehicle_damage.yaml",
    *,
    smoke_test: bool = False,
    allow_cpu: bool = False,
    overwrite_artifact: bool = False,
) -> dict[str, Any]:
    """Train or smoke-test with train/validation data; test data is never opened."""
    config = load_vehicle_damage_config(config_path)
    verify_class_vocabulary(config)
    dataset_config = config["dataset"]
    model_config = config["model"]
    dataset_root = resolve_project_path(dataset_config["processed_root"])
    permission_path = resolve_project_path(dataset_config["permission_manifest"])
    permission = verify_dataset_permission(permission_path)
    group_manifest_value = dataset_config.get("group_manifest")
    group_manifest = (
        resolve_project_path(group_manifest_value) if group_manifest_value else None
    )
    audit = _require_valid_training_data(dataset_root, group_manifest)

    target_weights = (
        resolve_project_path(config["paths"]["smoke_weights"])
        if smoke_test
        else resolve_project_path(config["paths"]["best_weights"])
    )
    metadata_path = resolve_project_path(
        config["paths"]["smoke_metadata"]
        if smoke_test
        else config["paths"]["best_metadata"]
    )
    if not overwrite_artifact and (
        target_weights.exists() or metadata_path.exists()
    ):
        raise FileExistsError(
            "Refusing to overwrite an existing model checkpoint or metadata file."
        )
    try:
        import torch
    except ImportError:
        use_cuda = False
    else:
        use_cuda = torch.cuda.is_available()
    if not use_cuda and not allow_cpu:
        raise RuntimeError(
            "No CUDA GPU is available. Use the documented Colab GPU workflow, "
            "or explicitly pass allow_cpu=True for a slow research run."
        )
    device = "0" if use_cuda else "cpu"
    if smoke_test:
        run_name = str(config["smoke_test"]["run_name"])
        project = resolve_project_path(config["paths"]["smoke_runs"])
    else:
        run_name = str(config["paths"]["full_run_name"])
        project = resolve_project_path(config["paths"]["training_runs"])
    run_directory = project / run_name
    if run_directory.exists():
        raise FileExistsError(
            f"Training output already exists: {run_directory}. Use a new run name."
        )
    project.mkdir(parents=True, exist_ok=True)
    data_yaml_path = write_train_val_data_yaml(
        dataset_root,
        project / f"{run_name}_train_val_data.yaml",
    )

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is not installed. Use the pinned Colab setup in the training notebook."
        ) from error

    model = YOLO(str(model_config["pretrained_model"]))
    options = _training_options(config, smoke_test)
    started = time.perf_counter()
    results = model.train(
        data=str(data_yaml_path),
        project=str(project),
        name=run_name,
        exist_ok=False,
        device=device,
        seed=int(config["training"]["seed"]),
        deterministic=True,
        cache=False,
        plots=True,
        val=True,
        **options,
    )
    duration_seconds = time.perf_counter() - started
    best_weights = run_directory / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError("Training completed without producing a best.pt checkpoint.")

    target_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, target_weights)

    metrics: dict[str, Any] = {}
    results_dict = getattr(results, "results_dict", None)
    if isinstance(results_dict, dict):
        metrics = {
            str(key): float(value)
            for key, value in results_dict.items()
            if isinstance(value, (int, float))
        }
    split_counts = {
        split: audit["split_results"][split]["image_count"]
        for split in ("train", "val")
    }
    metadata = {
        "artifact_status": (
            "experimental_smoke_test" if smoke_test else "experimental_damage_baseline"
        ),
        "algorithm": "Ultralytics YOLO11n object detection",
        "model_version": f"yolo11n-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "class_names": list(CARD_DAMAGE_CLASSES),
        "pretrained_model": str(model_config["pretrained_model"]),
        "dataset_permission": permission,
        "dataset_fingerprint_train_val_only": fingerprint_train_val_splits(dataset_root),
        "training_split_counts": split_counts,
        "test_split_accessed": False,
        "seed": int(config["training"]["seed"]),
        "device": device,
        "hyperparameters": options,
        "training_duration_seconds": duration_seconds,
        "validation_metrics": metrics,
        "library_versions": collect_library_versions(),
        "weights_path": str(target_weights),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (run_directory / "train_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/vehicle_damage.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--overwrite-artifact", action="store_true")
    args = parser.parse_args(argv)
    metadata = train_damage_model(
        args.config,
        smoke_test=args.smoke_test,
        allow_cpu=args.allow_cpu,
        overwrite_artifact=args.overwrite_artifact,
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
