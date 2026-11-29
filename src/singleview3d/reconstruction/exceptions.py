"""Custom exceptions for SMPL-X model loading and 3D reconstruction."""


class ReconstructionError(RuntimeError):
    """Base exception for 3D body reconstruction errors."""


class SMPLXModelNotFoundError(ReconstructionError, FileNotFoundError):
    """Raised when required official SMPL-X model files are missing."""


class InvalidMeshError(ReconstructionError, ValueError):
    """Raised when generated mesh geometry fails topology or finiteness checks."""
