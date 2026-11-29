"""Custom exceptions for RealSense camera acquisition."""


class CameraError(RuntimeError):
    """Base exception for camera acquisition errors."""


class CameraNotFoundError(CameraError):
    """Raised when no compatible Intel RealSense D455f device is detected."""


class UnsupportedStreamProfileError(CameraError):
    """Raised when the requested RGB/Depth stream profile is not supported."""


class FrameAcquisitionError(CameraError):
    """Raised when frame capture fails, times out, or returns incomplete frames."""
