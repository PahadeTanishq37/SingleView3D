"""Official SMPL-X model file discovery and licensing guidance."""

from __future__ import annotations

from pathlib import Path

from singleview3d.reconstruction.exceptions import SMPLXModelNotFoundError

SMPLX_OFFICIAL_URL = "https://smpl-x.is.tue.mpg.de/"

EXPECTED_SMPLX_FILENAMES: dict[str, tuple[str, ...]] = {
    "neutral": ("SMPLX_NEUTRAL.npz", "SMPLX_NEUTRAL.pkl"),
    "male": ("SMPLX_MALE.npz", "SMPLX_MALE.pkl"),
    "female": ("SMPLX_FEMALE.npz", "SMPLX_FEMALE.pkl"),
}


def check_smplx_availability(model_dir: Path) -> dict[str, bool]:
    """Check which official SMPL-X gender model files exist in `model_dir`."""
    availability: dict[str, bool] = {}
    for gender, candidates in EXPECTED_SMPLX_FILENAMES.items():
        availability[gender] = any((model_dir / fname).is_file() for fname in candidates)
    return availability


def resolve_smplx_model_file(
    model_dir: Path,
    gender: str = "neutral",
    ext: str = "npz",
) -> Path:
    """Verify the requested official SMPL-X model file exists on disk."""
    gender_key = gender.lower()
    if gender_key not in EXPECTED_SMPLX_FILENAMES:
        raise ValueError(
            f"Unsupported SMPL-X gender {gender!r}; expected one of {sorted(EXPECTED_SMPLX_FILENAMES)}"
        )

    preferred = model_dir / f"SMPLX_{gender_key.upper()}.{ext.lower()}"
    if preferred.is_file():
        return preferred

    for candidate_name in EXPECTED_SMPLX_FILENAMES[gender_key]:
        candidate = model_dir / candidate_name
        if candidate.is_file():
            return candidate

    raise SMPLXModelNotFoundError(
        f"Official SMPL-X model file not found in '{model_dir}' for gender='{gender_key}'.\n"
        f"Expected one of: {', '.join(EXPECTED_SMPLX_FILENAMES[gender_key])}\n"
        f"SMPL-X models require registration and non-commercial scientific research license acceptance.\n"
        f"Manual download steps:\n"
        f"  1. Register and accept the license at: {SMPLX_OFFICIAL_URL}\n"
        f"  2. Download the official SMPL-X model archive.\n"
        f"  3. Place SMPLX_NEUTRAL.npz, SMPLX_MALE.npz, and SMPLX_FEMALE.npz into:\n"
        f"     {model_dir}"
    )
