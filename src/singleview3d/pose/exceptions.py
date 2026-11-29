"""Custom exceptions for pose estimation and 3D landmark extraction."""


class PoseError(RuntimeError):
    """Base exception for pose estimation errors."""


class PoseModelNotFoundError(PoseError, FileNotFoundError):
    """Raised when the MediaPipe Pose Landmarker model file is missing."""


class PoseEstimationError(PoseError):
    """Raised when pose inference or landmark extraction fails."""
