"""Evaluate a trained damage detector on validation data only."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.computer_vision.dataset_validator import audit_vehicle_damage_dataset
from src.computer_vision.experiment_utils import (
    fingerprint_train_val_splits,
    load_vehicle_damage_config,
    resolve_project_path,
    verify_dataset_permission,
    verify_class_vocabulary,
    write_train_val_data_yaml,
)


def evaluate_damage_model(
    weights_path: str | Path,
    config_path: str | Path = "configs/vehicle_damage.yaml",
    *,
    output_path: str | Path = "reports/computer_vision/evaluation/validation_metrics.json",
    allow_cpu: bool = False,
) -> dict[str, Any]:
    """Run Ultralytics validation with a train/val-only data spec."""
    config = load_vehicle_damage_config(config_path)
    verify_class_vocabulary(config)
    dataset_config = config["dataset"]
    dataset_root = resolve_project_path(dataset_config["processed_root"])
    verify_dataset_permission(resolve_project_path(dataset_config["permission_manifest"]))
    audit = audit_vehicle_damage_dataset(
        dataset_root,
        group_manifest=(
            resolve_project_path(dataset_config["group_manifest"])
            if dataset_config.get("group_manifest")
            else None
        ),
        include_test=False,
    )
    if audit["dataset_status"] not in {"audit_passed", "audit_passed_with_limitations"}:
        raise ValueError("Train/validation dataset audit failed; evaluation was not started.")
    if not Path(weights_path).is_file():
        raise FileNotFoundError("Damage-model weights are missing.")
    destination = Path(output_path)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing validation report: {destination}"
        )
    try:
        import torch
    except ImportError:
        use_cuda = False
    else:
        use_cuda = torch.cuda.is_available()
    if not use_cuda and not allow_cpu:
        raise RuntimeError("No CUDA GPU is available; use Colab or explicitly allow CPU.")
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("Ultralytics is not installed.") from error

    work_root = resolve_project_path(config["paths"]["evaluation_runs"])
    work_root.mkdir(parents=True, exist_ok=True)
    run_name = f"validation_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    data_yaml_path = write_train_val_data_yaml(
        dataset_root,
        work_root / f"{run_name}_train_val_data.yaml",
    )
    model = YOLO(str(Path(weights_path).resolve()))
    started = time.perf_counter()
    result = model.val(
        data=str(data_yaml_path),
        split="val",
        device="0" if use_cuda else "cpu",
        imgsz=int(config["training"]["image_size"]),
        batch=config["training"]["batch"],
        plots=True,
        save_json=False,
        project=str(work_root),
        name=run_name,
        exist_ok=False,
        verbose=True,
    )
    duration_seconds = time.perf_counter() - started
    raw_metrics = getattr(result, "results_dict", {})
    if not isinstance(raw_metrics, dict):
        raise RuntimeError("Ultralytics validation did not return a metrics mapping.")
    metrics = {
        str(key): float(value)
        for key, value in raw_metrics.items()
        if isinstance(value, (int, float))
    }
    report = {
        "status": "validation_evaluated",
        "dataset_fingerprint_train_val_only": fingerprint_train_val_splits(dataset_root),
        "validation_split_count": audit["split_results"]["val"]["image_count"],
        "validation_metrics": metrics,
        "validation_duration_seconds": duration_seconds,
        "validation_plot_directory": str(getattr(result, "save_dir", "")),
        "test_split_accessed": False,
        "production_model_selected": False,
        "limitations": [
            "These are validation results, not final-test performance.",
            "A damage detection is not proof of fraud, claim causation, or damage timing.",
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", default="configs/vehicle_damage.yaml")
    parser.add_argument(
        "--output",
        default="reports/computer_vision/evaluation/validation_metrics.json",
    )
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args(argv)
    report = evaluate_damage_model(
        args.weights,
        args.config,
        output_path=args.output,
        allow_cpu=args.allow_cpu,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
