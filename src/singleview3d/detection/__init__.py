"""Human detection package."""

from singleview3d.detection.detection_result import BoundingBox, HumanDetectionResult
from singleview3d.detection.detector import HumanDetector

__all__ = [
    "BoundingBox",
    "HumanDetectionResult",
    "HumanDetector",
]
