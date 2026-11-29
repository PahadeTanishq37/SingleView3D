"""CPU-only offscreen mesh renderer for solid and wireframe SMPL-X views."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from singleview3d.reconstruction.mesh_data import MeshData, validate_mesh_data


def _set_equal_3d_limits(ax, vertices: np.ndarray) -> None:
    mins = np.min(vertices, axis=0)
    maxs = np.max(vertices, axis=0)
    center = 0.5 * (mins + maxs)
    half_range = max(float(np.max(maxs - mins)) * 0.55, 0.25)
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[2] - half_range, center[2] + half_range)
    ax.set_zlim(center[1] - half_range, center[1] + half_range)


def _plot_mesh_panel(
    ax,
    vertices: np.ndarray,
    faces: np.ndarray,
    wireframe: bool,
    elev: float,
    azim: float,
    title: str,
) -> None:
    # Map (X, Y, Z) -> (X, Z, Y) so +Y is vertical axis in Matplotlib 3D.
    xs = vertices[:, 0]
    ys = vertices[:, 2]
    zs = vertices[:, 1]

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

    _set_equal_3d_limits(ax, vertices)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_zlabel("Y (m)")


def render_mesh_views(
    mesh: MeshData,
    output_path: Path,
    title: str = "SMPL-X Body Mesh",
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
        )

    fig.tight_layout()
    fig.savefig(str(output_path), dpi=140)
    plt.close(fig)
    return output_path
