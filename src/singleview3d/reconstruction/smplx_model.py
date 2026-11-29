"""CPU-only SMPL-X parametric human body model wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import smplx
import torch
from smplx.joint_names import JOINT_NAMES as SMPLX_JOINT_NAMES

from singleview3d.reconstruction.body_parameters import (
    SMPLXBodyParameters,
    create_neutral_parameters,
    validate_body_parameters,
)
from singleview3d.reconstruction.exceptions import ReconstructionError
from singleview3d.reconstruction.mesh_data import (
    MeshData,
    export_mesh_obj,
    export_mesh_ply,
    validate_mesh_data,
)
from singleview3d.reconstruction.model_loader import resolve_smplx_model_file
from singleview3d.utils.config import SMPLXConfig, get_project_root
from singleview3d.utils.logger import get_logger

logger = get_logger("reconstruction.smplx_model")


class SMPLXModel:
    """Wrapper around the official `smplx` package enforcing CPU execution."""

    def __init__(
        self,
        config: SMPLXConfig,
        project_root: Path | None = None,
        device: str = "cpu",
    ) -> None:
        if device.lower() != "cpu":
            raise ValueError(f"SMPLXModel requires CPU execution, got device={device!r}")
        self._config = config
        self._project_root = project_root or get_project_root()
        self._device = torch.device("cpu")
        self._model: Any = None
        self._model_file: Path | None = None

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def model_dir(self) -> Path:
        path = Path(self._config.model_dir)
        return path if path.is_absolute() else (self._project_root / path)

    @property
    def raw_model(self) -> Any:
        if self._model is None:
            raise ReconstructionError("SMPL-X model has not been loaded.")
        return self._model

    def load_model(
        self,
        model_dir: str | Path | None = None,
        gender: str | None = None,
    ) -> None:
        """Load the official SMPL-X model on CPU."""
        target_dir = (
            Path(model_dir)
            if model_dir is not None
            else self.model_dir
        )
        if not target_dir.is_absolute():
            target_dir = self._project_root / target_dir

        target_gender = (gender or self._config.gender).lower()
        model_file = resolve_smplx_model_file(
            model_dir=target_dir,
            gender=target_gender,
            ext=self._config.ext,
        )
        ext = model_file.suffix.lstrip(".").lower()

        model = smplx.SMPLX(
            model_path=str(target_dir),
            gender=target_gender,
            ext=ext,
            num_betas=self._config.num_betas,
            num_expression_coeffs=self._config.num_expression_coeffs,
            use_pca=False,
            flat_hand_mean=True,
            batch_size=1,
            dtype=torch.float32,
        )
        self._model = model.to(self._device)
        self._model.eval()
        self._model_file = model_file
        logger.info(
            "Loaded SMPL-X model (%s) from %s on device=%s",
            target_gender,
            model_file,
            self._device,
        )

    def _to_cpu_tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(arr, dtype=torch.float32, device=self._device)

    def generate_mesh(self, params: SMPLXBodyParameters | None = None) -> MeshData:
        """Generate a validated triangular SMPL-X mesh and joints on CPU."""
        if self._model is None:
            self.load_model()

        body_params = params or create_neutral_parameters(
            gender=self._config.gender,
            num_betas=self._config.num_betas,
            num_expression_coeffs=self._config.num_expression_coeffs,
        )
        validate_body_parameters(body_params)

        with torch.no_grad():
            output = self._model(
                betas=self._to_cpu_tensor(body_params.betas),
                global_orient=self._to_cpu_tensor(body_params.global_orient),
                body_pose=self._to_cpu_tensor(body_params.body_pose),
                transl=self._to_cpu_tensor(body_params.transl),
                expression=self._to_cpu_tensor(body_params.expression),
                jaw_pose=self._to_cpu_tensor(body_params.jaw_pose),
                left_hand_pose=self._to_cpu_tensor(body_params.left_hand_pose),
                right_hand_pose=self._to_cpu_tensor(body_params.right_hand_pose),
                return_verts=True,
            )

        vertices = output.vertices[0].detach().cpu().numpy().astype(np.float32)
        joints = output.joints[0].detach().cpu().numpy().astype(np.float32)
        faces = np.asarray(self._model.faces, dtype=np.int64)
        joint_names = tuple(SMPLX_JOINT_NAMES[: joints.shape[0]])

        mesh = MeshData(
            vertices=vertices,
            faces=faces,
            joints=joints,
            joint_names=joint_names,
        )
        validate_mesh_data(mesh)
        return mesh

    def get_joints(self, params: SMPLXBodyParameters | None = None) -> np.ndarray:
        """Return (J, 3) SMPL-X joint coordinates in meters."""
        return self.generate_mesh(params).joints

    def get_vertices(self, params: SMPLXBodyParameters | None = None) -> np.ndarray:
        """Return (V, 3) SMPL-X mesh vertex coordinates in meters."""
        return self.generate_mesh(params).vertices

    def export_mesh(
        self,
        mesh: MeshData,
        output_dir: Path,
        stem: str = "smplx_neutral",
    ) -> tuple[Path, Path]:
        """Export mesh to both OBJ and PLY formats."""
        obj_path = export_mesh_obj(mesh, output_dir / f"{stem}.obj")
        ply_path = export_mesh_ply(mesh, output_dir / f"{stem}.ply")
        return obj_path, ply_path
