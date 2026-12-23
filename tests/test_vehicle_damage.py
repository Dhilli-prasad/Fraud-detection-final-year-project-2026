"""Focused tests for Step 10 image safety and data-leakage safeguards."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.computer_vision.constants import CARD_DAMAGE_CLASSES
from src.computer_vision.damage_comparator import VehicleDamageComparator
from src.computer_vision.damage_detector import VehicleDamageDetector
from src.computer_vision.dataset_converter import convert_coco_to_yolo
from src.computer_vision.dataset_validator import audit_vehicle_damage_dataset
from src.computer_vision.dataset_validator import render_dataset_annotation_samples
from src.computer_vision.experiment_utils import (
    fingerprint_train_val_splits,
    verify_class_vocabulary,
    write_train_val_data_yaml,
)
from src.computer_vision.image_alignment import estimate_alignment
from src.computer_vision.image_preprocessing import bounding_box_area_fraction
from src.computer_vision.image_validator import (
    EvidenceStore,
    ImageValidationError,
    safe_filename,
    validate_image,
)
from src.computer_vision.severity_assessment import assess_visible_damage_extent
from src.computer_vision.train_damage_model import train_damage_model
from src.computer_vision.visual_claim_service import VisualClaimAssessmentService


def _encoded_image(
    *,
    size: tuple[int, int] = (640, 480),
    color: tuple[int, int, int] = (30, 80, 140),
    format_name: str = "PNG",
) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=format_name)
    return buffer.getvalue()


def _textured_image() -> bytes:
    pixels = np.indices((480, 640)).sum(axis=0) % 2 * 255
    rgb = np.repeat(pixels[:, :, None], 3, axis=2).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def _coco_payload(
    file_name: str,
    *,
    include_annotation: bool = True,
) -> dict[str, object]:
    categories = [
        {"id": index + 1, "name": class_name}
        for index, class_name in enumerate(CARD_DAMAGE_CLASSES)
    ]
    annotations = (
        [
            {
                "id": 101,
                "image_id": 1,
                "category_id": 1,
                "bbox": [5, 5, 10, 10],
                "area": 100,
                "iscrowd": 0,
                "segmentation": [[5, 5, 15, 5, 15, 15, 5, 15]],
            }
        ]
        if include_annotation
        else []
    )
    return {
        "images": [{"id": 1, "file_name": file_name, "width": 40, "height": 40}],
        "annotations": annotations,
        "categories": categories,
    }


def _write_split_image(
    root: Path,
    split: str,
    name: str,
    content: bytes,
    label: str = "0 0.5 0.5 0.25 0.25\n",
) -> Path:
    image_path = root / "images" / split / name
    label_path = root / "labels" / split / f"{Path(name).stem}.txt"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(content)
    label_path.write_text(label, encoding="utf-8")
    return image_path


def test_image_validation_reports_integrity_and_quality(tmp_path: Path) -> None:
    image_bytes = _encoded_image()

    image = validate_image(image_bytes, filename="claim-photo.png")

    assert image.width == 640
    assert image.height == 480
    assert image.image_format == "PNG"
    assert image.sha256 == hashlib.sha256(image_bytes).hexdigest()
    assert image.rgb.shape == (480, 640, 3)
    assert "Vehicle presence is not verified by the current damage model." in image.quality_warnings


@pytest.mark.parametrize(
    ("filename", "data", "expected_status"),
    [
        ("bad.gif", _encoded_image(), "unsupported_format"),
        ("photo.jpg", _encoded_image(), "unsupported_format"),
        ("broken.png", b"not an image", "corrupted_image"),
    ],
)
def test_image_validation_rejects_bad_formats_and_corruption(
    filename: str,
    data: bytes,
    expected_status: str,
) -> None:
    with pytest.raises(ImageValidationError) as error:
        validate_image(data, filename=filename)

    assert error.value.status == expected_status


def test_image_validation_enforces_size_and_dimension_limits() -> None:
    with pytest.raises(ImageValidationError) as file_error:
        validate_image(
            _encoded_image(),
            filename="oversized.png",
            max_file_size_bytes=10,
        )
    assert file_error.value.status == "image_too_large"

    with pytest.raises(ImageValidationError) as dimension_error:
        validate_image(
            _encoded_image(size=(100, 100)),
            filename="large-dimensions.png",
            max_width=50,
        )
    assert dimension_error.value.status == "image_dimensions_exceeded"


@pytest.mark.parametrize("filename", ["../photo.png", "..\\photo.png", "C:\\photo.png"])
def test_safe_filename_rejects_path_traversal(filename: str) -> None:
    with pytest.raises(ImageValidationError):
        safe_filename(filename)


def test_evidence_storage_hashes_claim_id_and_lists_expiry_without_deleting(
    tmp_path: Path,
) -> None:
    image_bytes = _encoded_image()
    image = validate_image(image_bytes, filename="private-claim-name.png")
    store = EvidenceStore(tmp_path / "evidence", retention_days=1)

    stored_path = store.store("claim-private-123", image_bytes, image, "before")
    metadata = json.loads(stored_path.with_suffix(".json").read_text(encoding="utf-8"))
    expired = store.records_due_for_retention(
        datetime.now(timezone.utc) + timedelta(days=2)
    )

    assert stored_path.is_file()
    assert "claim-private-123" not in str(stored_path)
    assert "claim-private-123" not in json.dumps(metadata)
    assert stored_path in expired
    assert stored_path.is_file()


def test_coco_converter_preserves_source_and_uses_semantic_class_order(
    tmp_path: Path,
) -> None:
    images = tmp_path / "source-images"
    images.mkdir()
    source_image = images / "car.png"
    Image.new("RGB", (40, 40), color="gray").save(source_image)
    annotation_file = tmp_path / "instances_train.json"
    original_payload = _coco_payload("car.png")
    annotation_file.write_text(json.dumps(original_payload), encoding="utf-8")
    source_hash = hashlib.sha256(annotation_file.read_bytes()).hexdigest()

    report = convert_coco_to_yolo(
        annotation_file,
        images,
        tmp_path / "converted",
        "train",
    )

    label_path = tmp_path / "converted" / "labels" / "train" / "car.txt"
    assert label_path.read_text(encoding="utf-8") == "0 0.250000 0.250000 0.250000 0.250000\n"
    assert report["images_converted"] == 1
    assert report["objects_converted"] == 1
    assert report["source_annotations_modified"] is False
    assert report["segmentation_polygons_preserved_only_in_source"] is True
    assert hashlib.sha256(annotation_file.read_bytes()).hexdigest() == source_hash


def test_coco_converter_protects_test_split_and_rejects_unverified_empty_labels(
    tmp_path: Path,
) -> None:
    images = tmp_path / "source-images"
    images.mkdir()
    Image.new("RGB", (40, 40)).save(images / "car.png")
    annotation_file = tmp_path / "instances.json"
    annotation_file.write_text(
        json.dumps(_coco_payload("car.png", include_annotation=False)),
        encoding="utf-8",
    )

    with pytest.raises(PermissionError):
        convert_coco_to_yolo(annotation_file, images, tmp_path / "out", "test")
    with pytest.raises(ValueError, match="no annotations"):
        convert_coco_to_yolo(annotation_file, images, tmp_path / "out", "train")
    with pytest.raises(ValueError, match="independently verified"):
        convert_coco_to_yolo(
            annotation_file,
            images,
            tmp_path / "out",
            "train",
            allow_unannotated_as_negative=True,
        )


def test_coco_converter_rejects_annotation_path_traversal(tmp_path: Path) -> None:
    images = tmp_path / "source-images"
    images.mkdir()
    annotation_file = tmp_path / "instances.json"
    annotation_file.write_text(
        json.dumps(_coco_payload("../outside.png")),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsafe COCO image path"):
        convert_coco_to_yolo(annotation_file, images, tmp_path / "out", "train")


def test_coco_converter_rejects_malformed_segmentation(tmp_path: Path) -> None:
    images = tmp_path / "source-images"
    images.mkdir()
    Image.new("RGB", (40, 40)).save(images / "car.png")
    payload = _coco_payload("car.png")
    payload["annotations"][0]["segmentation"] = [[5, 5, 15, 15]]
    annotation_file = tmp_path / "instances.json"
    annotation_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="three x/y pairs"):
        convert_coco_to_yolo(annotation_file, images, tmp_path / "out", "train")


def test_dataset_audit_checks_train_validation_but_defers_test(
    tmp_path: Path,
) -> None:
    processed = tmp_path / "processed"
    image_bytes = _encoded_image()
    _write_split_image(processed, "train", "train.png", image_bytes)
    _write_split_image(processed, "val", "val.png", image_bytes)
    test_image = processed / "images" / "test" / "corrupt.png"
    test_image.parent.mkdir(parents=True)
    test_image.write_bytes(b"must not be read during development")

    report = audit_vehicle_damage_dataset(processed)

    assert report["test_split_audited"] is False
    assert report["test_split_deferred"] is True
    assert report["image_count"] == 2
    assert report["cross_split_exact_duplicate_groups"] == 1
    assert report["dataset_status"] == "audit_failed"


def test_annotation_visualizations_use_existing_labels_only(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    _write_split_image(processed, "train", "actual.png", _encoded_image())
    _write_split_image(processed, "val", "actual.png", _encoded_image(color=(20, 90, 150)))

    generated = render_dataset_annotation_samples(
        processed,
        tmp_path / "plots",
        splits=("train", "val"),
        samples_per_split=1,
    )

    assert generated == ["train_annotation_01.png", "val_annotation_01.png"]
    assert all((tmp_path / "plots" / name).is_file() for name in generated)


def test_dataset_audit_does_not_infer_negatives_from_empty_labels(
    tmp_path: Path,
) -> None:
    processed = tmp_path / "processed"
    image_path = processed / "images" / "train" / "unlabeled.png"
    label_path = processed / "labels" / "train" / "unlabeled.txt"
    image_path.parent.mkdir(parents=True)
    label_path.parent.mkdir(parents=True)
    Image.new("RGB", (40, 40)).save(image_path)
    label_path.write_text("", encoding="utf-8")
    _write_split_image(processed, "val", "val.png", _textured_image())

    report = audit_vehicle_damage_dataset(processed)

    assert report["split_results"]["train"]["explicit_empty_label_files"] == 1
    assert report["class_instance_counts"] == {
        **{name: 0 for name in CARD_DAMAGE_CLASSES},
        "dent": 1,
    }
    assert "not interpreted as verified negatives" in report["empty_annotation_policy"]
    assert report["dataset_status"] == "audit_passed_with_limitations"


def test_dataset_audit_hashes_group_ids_and_reports_cross_split_leakage(
    tmp_path: Path,
) -> None:
    processed = tmp_path / "processed"
    _write_split_image(processed, "train", "train.png", _encoded_image())
    _write_split_image(processed, "val", "val.png", _encoded_image(color=(20, 90, 150)))
    manifest = tmp_path / "groups.csv"
    manifest.write_text(
        "image_path,group_id\ntrain/train.png,vehicle-private\nval/val.png,vehicle-private\n",
        encoding="utf-8",
    )

    report = audit_vehicle_damage_dataset(processed, group_manifest=manifest)

    assert report["cross_split_group_leak_count"] == 1
    assert "vehicle-private" not in json.dumps(report)
    assert report["dataset_status"] == "audit_failed"


def test_train_validation_yaml_and_fingerprint_never_include_test(
    tmp_path: Path,
) -> None:
    root = tmp_path / "processed"
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    (root / "images" / "train" / "train.bin").write_bytes(b"train")
    (root / "labels" / "train" / "train.txt").write_text("", encoding="utf-8")
    (root / "images" / "val" / "val.bin").write_bytes(b"val")
    (root / "labels" / "val" / "val.txt").write_text("", encoding="utf-8")
    (root / "images" / "test" / "test.bin").write_bytes(b"original-test")
    config_path = write_train_val_data_yaml(root, tmp_path / "train_val.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    first_fingerprint = fingerprint_train_val_splits(root)
    (root / "images" / "test" / "test.bin").write_bytes(b"changed-test")
    second_fingerprint = fingerprint_train_val_splits(root)

    assert "test" not in config
    assert config["train"] == "images/train"
    assert config["val"] == "images/val"
    assert first_fingerprint == second_fingerprint


def test_configuration_rejects_class_vocabulary_drift() -> None:
    verify_class_vocabulary({"dataset": {"class_names": list(CARD_DAMAGE_CLASSES)}})
    with pytest.raises(ValueError, match="approved class order"):
        verify_class_vocabulary({"dataset": {"class_names": ["scratch", "dent"]}})


def test_training_requires_author_permission_before_any_model_access(
    tmp_path: Path,
) -> None:
    config_path = Path("configs/vehicle_damage.yaml")

    with pytest.raises(PermissionError, match="permission manifest is missing"):
        train_damage_model(config_path)

    assert not (tmp_path / "best.pt").exists()


def test_missing_damage_weights_return_model_unavailable_not_no_damage(
    tmp_path: Path,
) -> None:
    detector = VehicleDamageDetector(tmp_path / "missing-best.pt")

    result = detector.detect(_encoded_image(), filename="vehicle.png")

    assert result["status"] == "model_unavailable"
    assert result["model_available"] is False
    assert result["damage_detected"] is None
    assert result["detection_count"] == 0
    assert result["severity"]["status"] == "severity_unavailable"


def test_before_after_comparison_is_inconclusive_without_damage_model(
    tmp_path: Path,
) -> None:
    detector = VehicleDamageDetector(tmp_path / "missing-best.pt")
    comparator = VehicleDamageComparator(detector)

    result = comparator.compare(
        _encoded_image(),
        _encoded_image(color=(50, 100, 120)),
        before_filename="before.png",
        after_filename="after.png",
    )

    assert result["status"] == "comparison_inconclusive"
    assert result["findings"] == []
    assert result["same_vehicle_identity_verified"] is False
    assert result["damage_timing_established"] is False


def test_visual_claim_service_keeps_fraud_probability_separate_and_storage_opt_in(
    tmp_path: Path,
) -> None:
    detector = VehicleDamageDetector(tmp_path / "missing-best.pt")
    service = VisualClaimAssessmentService(VehicleDamageComparator(detector))

    result = service.assess(
        "claim-001",
        _encoded_image(),
        _encoded_image(color=(30, 90, 120)),
        before_filename="before.png",
        after_filename="after.png",
    )

    assert result["status"] == "comparison_inconclusive"
    assert result["fraud_probability"] is None
    assert result["fraud_risk_category"] is None
    assert result["requires_human_review"] is True
    assert result["evidence_references"] == []


def test_visual_claim_service_can_store_claim_scoped_images_safely(
    tmp_path: Path,
) -> None:
    detector = VehicleDamageDetector(tmp_path / "missing-best.pt")
    store = EvidenceStore(tmp_path / "private-evidence", retention_days=30)
    service = VisualClaimAssessmentService(
        VehicleDamageComparator(detector),
        evidence_store=store,
        store_source_evidence=True,
    )

    result = service.assess(
        "sensitive-claim-number",
        _encoded_image(),
        _encoded_image(color=(30, 90, 120)),
        before_filename="before.png",
        after_filename="after.png",
    )

    assert len(result["evidence_references"]) == 2
    assert all("sensitive-claim-number" not in reference for reference in result["evidence_references"])
    assert all(Path(reference).is_file() for reference in result["evidence_references"])


def test_unavailable_alignment_and_severity_are_explicit() -> None:
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    alignment = estimate_alignment(blank, blank)
    severity = assess_visible_damage_extent(
        [{"class_name": "dent", "confidence": 0.9, "bbox_xyxy": [0, 0, 10, 10]}],
        100,
        100,
    )

    assert alignment.reliable is False
    assert alignment.reason
    assert severity["severity"] is None
    assert severity["status"] == "severity_unavailable"
    assert severity["visible_damage_extent_observations"][0]["visible_box_area_fraction"] == 0.01
    assert bounding_box_area_fraction((0, 0, 10, 10), 100, 100) == 0.01

