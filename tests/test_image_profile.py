"""Tests for image integrity, duplicates, and annotation validation."""

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.data_exploration.annotation_validator import (
    validate_coco_annotations,
    validate_yolo_annotations,
)
from src.data_exploration.image_profile import inspect_image_dataset


class ImageProfileTests(unittest.TestCase):
    def test_image_loading_corrupt_detection_and_duplicate_detection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train = root / "train"
            validation = root / "val"
            train.mkdir()
            validation.mkdir()
            valid_image = train / "vehicle.png"
            Image.new("RGB", (16, 12), color="blue").save(valid_image)
            (validation / "copy.png").write_bytes(valid_image.read_bytes())
            (validation / "broken.png").write_bytes(b"not an image")

            report = inspect_image_dataset(root)

        self.assertEqual(report["image_count"], 3)
        self.assertEqual(report["resolutions"], {"16x12": 2})
        self.assertEqual(len(report["corrupted_images"]), 1)
        self.assertEqual(len(report["sha256_duplicate_groups"]), 1)
        self.assertEqual(len(report["cross_split_duplicate_groups"]), 1)
        self.assertEqual(report["splits_found"], ["train", "val"])
        self.assertFalse(report["source_images_modified"])

    def test_yolo_validation_reports_missing_and_out_of_bounds_boxes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "images"
            labels = root / "labels"
            images.mkdir()
            labels.mkdir()
            Image.new("RGB", (20, 20)).save(images / "invalid.png")
            Image.new("RGB", (20, 20)).save(images / "missing.png")
            (labels / "invalid.txt").write_text("0 0.1 0.5 0.3 0.3\n", encoding="utf-8")

            report = validate_yolo_annotations(images, labels, class_count=1)

        self.assertEqual(report["images_checked"], 2)
        self.assertEqual(report["missing_annotation_files"], ["missing.png"])
        self.assertEqual(len(report["invalid_annotations"]), 1)
        self.assertEqual(report["bounding_boxes_valid"], 0)

    def test_coco_validation_flags_invalid_bounding_box(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            annotation_path = root / "annotations.json"
            annotation_path.write_text(
                json.dumps(
                    {
                        "images": [{"id": 1, "file_name": "car.jpg", "width": 10, "height": 10}],
                        "categories": [{"id": 1, "name": "dent"}],
                        "annotations": [
                            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [8, 8, 4, 4]}
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = validate_coco_annotations(annotation_path)

        self.assertEqual(len(report["invalid_annotations"]), 1)
        self.assertIn("contained", report["invalid_annotations"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
