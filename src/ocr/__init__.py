"""Local-only vehicle registration plate detection and OCR services."""

from src.ocr.plate_detector import PlateDetector
from src.ocr.registration_reader import RegistrationReader
from src.ocr.registration_validator import validate_indian_registration

__all__ = ["PlateDetector", "RegistrationReader", "validate_indian_registration"]
