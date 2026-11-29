"""Primary human subject detection from segmentation masks."""

from __future__ import annotations

import cv2
import numpy as np

from singleview3d.detection.detection_result import BoundingBox, HumanDetectionResult


class HumanDetector:
    """Extracts and selects the primary human subject from foreground masks."""

    def detect_from_mask(
        self,
        probability_mask: np.ndarray,
        binary_mask: np.ndarray,
        min_area_px: int = 5000,
        person_index: int = 0,
    ) -> tuple[HumanDetectionResult, np.ndarray]:
        """Identify connected human regions and isolate the selected subject.

        Args:
            probability_mask: Float32 mask in [0, 1] of shape (H, W).
            binary_mask: Boolean foreground mask of shape (H, W).
            min_area_px: Minimum connected-component area to treat as a valid person.
            person_index: Zero-based index into candidates sorted by area descending.

        Returns:
            Tuple of (HumanDetectionResult, isolated_primary_binary_mask).
        """
        if probability_mask.shape != binary_mask.shape:
            raise ValueError(
                f"probability_mask shape {probability_mask.shape} != binary_mask shape {binary_mask.shape}"
            )
        if person_index < 0:
            raise ValueError(f"person_index must be >= 0, got {person_index}")

        mask_u8 = binary_mask.astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask_u8, connectivity=8
        )

        # Label 0 is background. Collect foreground components.
        all_components: list[tuple[int, int]] = []
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area > 0:
                all_components.append((label_id, area))

        if not all_components:
            empty_mask = np.zeros(binary_mask.shape, dtype=bool)
            return (
                HumanDetectionResult(
                    detected=False,
                    bbox=None,
                    confidence=None,
                    center=None,
                    pixel_area=0,
                    num_candidates=0,
                ),
                empty_mask,
            )

        valid_components = [
            (lid, area) for lid, area in all_components if area >= min_area_px
        ]
        candidates = valid_components if valid_components else all_components
        candidates.sort(key=lambda item: item[1], reverse=True)

        if person_index >= len(candidates):
            raise IndexError(
                f"Requested person_index={person_index}, but only {len(candidates)} candidate(s) found."
            )

        selected_id, selected_area = candidates[person_index]
        primary_mask = labels == selected_id

        x = int(stats[selected_id, cv2.CC_STAT_LEFT])
        y = int(stats[selected_id, cv2.CC_STAT_TOP])
        w = int(stats[selected_id, cv2.CC_STAT_WIDTH])
        h = int(stats[selected_id, cv2.CC_STAT_HEIGHT])
        bbox = BoundingBox(x_min=x, y_min=y, x_max=x + w, y_max=y + h)

        cx, cy = float(centroids[selected_id][0]), float(centroids[selected_id][1])
        confidence = float(np.mean(probability_mask[primary_mask]))

        result = HumanDetectionResult(
            detected=True,
            bbox=bbox,
            confidence=confidence,
            center=(cx, cy),
            pixel_area=selected_area,
            num_candidates=len(candidates),
        )
        return result, primary_mask
