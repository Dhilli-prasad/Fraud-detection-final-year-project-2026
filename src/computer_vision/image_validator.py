"""Validate, fingerprint, and safely associate claim images."""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.computer_vision.constants import SUPPORTED_IMAGE_FORMATS


@dataclass(frozen=True)
class ValidatedImage:
    """Decoded image plus non-identifying integrity and quality information."""

    rgb: np.ndarray
    width: int
    height: int
    image_format: str
    sha256: str
    size_bytes: int
    blur_score: float
    mean_brightness: float
    quality_warnings: tuple[str, ...]


class ImageValidationError(ValueError):
    """Input image could not safely pass validation."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


def safe_filename(filename: str) -> str:
    """Validate a basename and reject separators and traversal components."""
    if not isinstance(filename, str) or not filename:
        raise ImageValidationError("invalid_image", "A non-empty filename is required.")
    if (
        filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
        or any(character in filename for character in '<>:"|?*')
    ):
        raise ImageValidationError("invalid_image", "Path separators are not allowed.")
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_IMAGE_FORMATS:
        raise ImageValidationError(
            "unsupported_format",
            "Only JPEG, PNG, and WebP image files are supported.",
        )
    stem = Path(filename).stem
    if not stem or stem.strip(". ") != stem or re.search(r"[\x00-\x1f]", stem):
        raise ImageValidationError("invalid_image", "The filename is not safe.")
    return filename


def _read_image_bytes(
    source: str | Path | bytes | bytearray | memoryview,
    max_file_size_bytes: int,
) -> tuple[bytes, str]:
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        return raw, "upload.jpg"
    path = Path(source).expanduser()
    if not path.is_file():
        raise ImageValidationError("invalid_image", "The image file does not exist.")
    try:
        size = path.stat().st_size
    except OSError as error:
        raise ImageValidationError("invalid_image", "The image file is unreadable.") from error
    if size > max_file_size_bytes:
        raise ImageValidationError("image_too_large", "The image exceeds the file-size limit.")
    try:
        return path.read_bytes(), path.name
    except OSError as error:
        raise ImageValidationError("invalid_image", "The image file is unreadable.") from error


def validate_image(
    source: str | Path | bytes | bytearray | memoryview,
    filename: str | None = None,
    *,
    max_file_size_bytes: int = 20 * 1024 * 1024,
    max_width: int = 12_000,
    max_height: int = 12_000,
    max_pixels: int = 50_000_000,
    minimum_width: int = 320,
    minimum_height: int = 240,
    blur_warning_threshold: float = 35.0,
    dark_warning_threshold: float = 18.0,
    bright_warning_threshold: float = 238.0,
) -> ValidatedImage:
    """Decode only supported raster images and compute transparent quality warnings."""
    if max_file_size_bytes <= 0 or max_pixels <= 0:
        raise ValueError("Image size limits must be positive.")
    raw, detected_filename = _read_image_bytes(source, max_file_size_bytes)
    if len(raw) > max_file_size_bytes:
        raise ImageValidationError("image_too_large", "The image exceeds the file-size limit.")
    requested_filename = safe_filename(filename or detected_filename)
    extension = Path(requested_filename).suffix.lower()

    try:
        with Image.open(io.BytesIO(raw)) as image:
            actual_format = str(image.format or "").upper()
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ImageValidationError("invalid_image", "Image dimensions must be positive.")
            if width > max_width or height > max_height or width * height > max_pixels:
                raise ImageValidationError(
                    "image_dimensions_exceeded",
                    "The image exceeds the configured dimension limit.",
                )
            expected_format = SUPPORTED_IMAGE_FORMATS[extension]
            if actual_format != expected_format:
                raise ImageValidationError(
                    "unsupported_format",
                    "The filename extension does not match the decoded image format.",
                )
            rgb_image = ImageOps.exif_transpose(image).convert("RGB")
            width, height = rgb_image.size
            rgb = np.asarray(rgb_image, dtype=np.uint8)
    except ImageValidationError:
        raise
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as error:
        raise ImageValidationError(
            "corrupted_image", "The image cannot be safely decoded."
        ) from error

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    warnings: list[str] = []
    if width < minimum_width or height < minimum_height:
        warnings.append("Low image resolution may hide small damage details.")
    if blur_score < blur_warning_threshold:
        warnings.append("The image may be blurred; small damage may be difficult to inspect.")
    if mean_brightness < dark_warning_threshold:
        warnings.append("The image is very dark.")
    elif mean_brightness > bright_warning_threshold:
        warnings.append("The image may be overexposed.")
    warnings.append("Vehicle presence is not verified by the current damage model.")

    return ValidatedImage(
        rgb=np.ascontiguousarray(rgb),
        width=int(width),
        height=int(height),
        image_format=actual_format,
        sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
        blur_score=blur_score,
        mean_brightness=mean_brightness,
        quality_warnings=tuple(warnings),
    )


class EvidenceStore:
    """Store claim-linked evidence under hashed claim folders without raw IDs."""

    def __init__(
        self,
        root: str | Path,
        retention_days: int | None = None,
    ) -> None:
        if retention_days is not None and retention_days <= 0:
            raise ValueError("retention_days must be positive or None for manual retention.")
        self.root = Path(root).expanduser().resolve()
        self.retention_days = retention_days

    def store(
        self,
        claim_id: str,
        image_bytes: bytes,
        image: ValidatedImage,
        evidence_type: str,
    ) -> Path:
        """Store validated source bytes using content-derived filenames."""
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ValueError("A claim identifier is required for evidence association.")
        if evidence_type not in {"before", "after", "single", "annotated"}:
            raise ValueError("Unsupported evidence type.")
        expected_hash = hashlib.sha256(image_bytes).hexdigest()
        if expected_hash != image.sha256:
            raise ValueError("Image bytes do not match the validated image fingerprint.")
        extension = {
            "JPEG": ".jpg",
            "PNG": ".png",
            "WEBP": ".webp",
        }[image.image_format]
        claim_hash = hashlib.sha256(claim_id.encode("utf-8")).hexdigest()
        claim_directory = self.root / claim_hash[:2] / claim_hash
        claim_directory.mkdir(parents=True, exist_ok=True)
        if not claim_directory.resolve().is_relative_to(self.root):
            raise ValueError("Evidence destination escaped the configured storage root.")
        image_path = claim_directory / f"{evidence_type}_{image.sha256[:24]}{extension}"
        if not image_path.exists():
            with image_path.open("xb") as file:
                file.write(image_bytes)
        elif hashlib.sha256(image_path.read_bytes()).hexdigest() != image.sha256:
            raise OSError("Existing evidence does not match its content-addressed filename.")
        metadata_path = image_path.with_suffix(".json")
        if not metadata_path.exists():
            now = datetime.now(timezone.utc)
            metadata: dict[str, Any] = {
                "claim_id_sha256": claim_hash,
                "evidence_type": evidence_type,
                "image_sha256": image.sha256,
                "created_at_utc": now.isoformat(),
                "retention_days": self.retention_days,
                "expires_at_utc": (
                    (now + timedelta(days=self.retention_days)).isoformat()
                    if self.retention_days is not None
                    else None
                ),
            }
            with metadata_path.open("x", encoding="utf-8") as file:
                file.write(json.dumps(metadata, indent=2, allow_nan=False))
        return image_path

    def store_source(
        self,
        claim_id: str,
        source: str | Path | bytes | bytearray | memoryview,
        evidence_type: str,
        *,
        filename: str | None = None,
    ) -> Path:
        """Validate and store a source image without retaining its supplied filename."""
        raw, detected_filename = _read_image_bytes(source, 20 * 1024 * 1024)
        validated = validate_image(raw, filename=filename or detected_filename)
        return self.store(claim_id, raw, validated, evidence_type)

    def records_due_for_retention(
        self,
        now: datetime | None = None,
    ) -> list[Path]:
        """List expired evidence files for an operator; this method deletes nothing."""
        current = now or datetime.now(timezone.utc)
        expired: list[Path] = []
        if not self.root.is_dir():
            return expired
        for metadata_path in self.root.glob("*/*/*.json"):
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                expiry = metadata.get("expires_at_utc")
                if expiry and datetime.fromisoformat(expiry) <= current:
                    expired.append(
                        metadata_path.with_name(
                            metadata_path.name.removesuffix(".json")
                            + _image_suffix_for_path(metadata_path)
                        )
                    )
            except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
                continue
        return expired


def _image_suffix_for_path(metadata_path: Path) -> str:
    """Find the paired image extension without traversing outside its claim directory."""
    for extension in (".jpg", ".png", ".webp"):
        candidate = metadata_path.with_suffix(extension)
        if candidate.is_file():
            return extension
    return ".jpg"
