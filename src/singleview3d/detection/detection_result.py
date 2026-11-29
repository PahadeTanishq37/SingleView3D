"""Typed detection result structures for primary human subject detection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned 2D bounding box in pixel coordinates."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        return max(0, self.x_max - self.x_min)

    @property
    def height(self) -> int:
        return max(0, self.y_max - self.y_min)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.x_min + self.x_max) / 2.0,
            (self.y_min + self.y_max) / 2.0,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "x_min": int(self.x_min),
            "y_min": int(self.y_min),
            "x_max": int(self.x_max),
            "y_max": int(self.y_max),
            "width": int(self.width),
            "height": int(self.height),
        }


@dataclass(frozen=True)
class HumanDetectionResult:
    """Detection summary for the selected primary human subject."""

    detected: bool
    bbox: BoundingBox | None
    confidence: float | None
    center: tuple[float, float] | None
    pixel_area: int
    num_candidates: int

    def to_dict(self) -> dict[str, object]:
        return {
            "detected": self.detected,
            "bbox": self.bbox.to_dict() if self.bbox is not None else None,
            "confidence": round(self.confidence, 6)
            if self.confidence is not None
            else None,
            "center": [round(self.center[0], 2), round(self.center[1], 2)]
            if self.center is not None
            else None,
            "pixel_area": int(self.pixel_area),
            "num_candidates": int(self.num_candidates),
        }
