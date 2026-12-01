"""CPU-only offscreen mesh renderer and 2D reprojection overlay.

Coordinate convention note:
- Neutral SMPL-X meshes use +Y up (y_down=False).
- Fitted meshes are in RealSense camera coordinates (+X right, +Y down, +Z forward),
  so rendering uses y_down=True (displaying -Y_cam as vertical up) without altering
  the underlying 3D mesh geometry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

from singleview3d.reconstruction.mesh_data import MeshData, validate_mesh_data


def _display_vertices(vertices: np.ndarray, y_down: bool) -> np.ndarray:
    """Convert vertices to Matplotlib display coordinates (X, Z_depth, Y_up)."""
    y_up = -vertices[:, 1] if y_down else vertices[:, 1]
    return np.stack((vertices[:, 0], vertices[:, 2], y_up), axis=-1)


def _set_equal_3d_limits(ax, disp_verts: np.ndarray) -> None:
    mins = np.min(disp_verts, axis=0)
    maxs = np.max(disp_verts, axis=0)
    center = 0.5 * (mins + maxs)
    half_range = max(float(np.max(maxs - mins)) * 0.55, 0.25)
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)


def _plot_mesh_panel(
    ax,
    vertices: np.ndarray,
    faces: np.ndarray,
    wireframe: bool,
    elev: float,
    azim: float,
    title: str,
    y_down: bool = False,
) -> None:
    disp = _display_vertices(vertices, y_down=y_down)
    xs, ys, zs = disp[:, 0], disp[:, 1], disp[:, 2]

    if wireframe:
        ax.plot_trisurf(
            xs,
            ys,
            zs,
            triangles=faces,
            color=(0.0, 0.0, 0.0, 0.0),
            edgecolor="#1f77b4",
            linewidth=0.25,
            shade=False,
        )
    else:
        ax.plot_trisurf(
            xs,
            ys,
            zs,
            triangles=faces,
            color="#a6c8e0",
            edgecolor="none",
            linewidth=0.0,
            shade=True,
        )

    _set_equal_3d_limits(ax, disp)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_zlabel("-Y_cam (m)" if y_down else "Y (m)")


def render_mesh_views(
    mesh: MeshData,
    output_path: Path,
    title: str = "SMPL-X Body Mesh",
    y_down: bool = False,
) -> Path:
    """Render front/side solid and wireframe views to a PNG file on CPU."""
    validate_mesh_data(mesh)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12, 10), dpi=140)
    fig.suptitle(title, fontsize=13)

    panels = [
        (1, False, 10.0, -90.0, "Front View (Solid)"),
        (2, True, 10.0, -90.0, "Front View (Wireframe)"),
        (3, False, 10.0, 0.0, "Side View (Solid)"),
        (4, True, 10.0, 0.0, "Side View (Wireframe)"),
    ]
    for subplot_idx, is_wire, elev, azim, panel_title in panels:
        ax = fig.add_subplot(2, 2, subplot_idx, projection="3d")
        _plot_mesh_panel(
            ax=ax,
            vertices=mesh.vertices,
            faces=mesh.faces,
            wireframe=is_wire,
            elev=elev,
            azim=azim,
            title=panel_title,
            y_down=y_down,
        )

    fig.tight_layout()
    fig.savefig(str(output_path), dpi=140)
    plt.close(fig)
    return output_path


def render_fitted_landmark_overlay(
    rgb: np.ndarray,
    reprojection_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Overlay MediaPipe landmarks (green) and projected SMPL-X joints (red) on RGB."""
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    for item in reprojection_summary.get("per_joint", []):
        tu, tv = item["target_uv"]
        t_pt = (int(round(tu)), int(round(tv)))
        cv2.circle(canvas, t_pt, 5, (0, 220, 0), -1, cv2.LINE_AA)

        if item.get("valid_projection") and item.get("projected_uv") is not None:
            pu, pv = item["projected_uv"]
            p_pt = (int(round(pu)), int(round(pv)))
            cv2.line(canvas, t_pt, p_pt, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, p_pt, 4, (0, 0, 255), -1, cv2.LINE_AA)
            err = item.get("error_px")
            if err is not None:
                cv2.putText(
                    canvas,
                    f"{err:.1f}px",
                    (p_pt[0] + 6, p_pt[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    mean_err = reprojection_summary.get("mean_error_px")
    med_err = reprojection_summary.get("median_error_px")
    max_err = reprojection_summary.get("max_error_px")
    pos_z = reprojection_summary.get("num_positive_depth_joints", 0)
    total = reprojection_summary.get("num_valid_mapped_joints", 0)
    header = (
        f"Green=MediaPipe | Red=SMPL-X | Valid Z>0: {pos_z}/{total} | "
        f"Mean={mean_err}px Med={med_err}px Max={max_err}px"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        header,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path
