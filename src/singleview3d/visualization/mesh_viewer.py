"""Interactive CPU-only rotatable 3D mesh viewer."""

from __future__ import annotations

from singleview3d.reconstruction.mesh_data import MeshData, validate_mesh_data
from singleview3d.visualization.mesh_renderer import _plot_mesh_panel


def view_mesh_interactive(
    mesh: MeshData,
    wireframe: bool = False,
    y_down: bool = False,
    title: str = "SingleView3D - SMPL-X Viewer (Drag to Rotate, 'W' Toggle Wireframe)",
) -> None:
    """Open a rotatable 3D Matplotlib window for solid or wireframe inspection."""
    validate_mesh_data(mesh)
    import matplotlib.pyplot as plt

    state = {"wireframe": wireframe}
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    def _redraw() -> None:
        ax.clear()
        mode = "Wireframe" if state["wireframe"] else "Solid"
        _plot_mesh_panel(
            ax=ax,
            vertices=mesh.vertices,
            faces=mesh.faces,
            wireframe=state["wireframe"],
            elev=10.0,
            azim=-90.0,
            title=f"{title} [{mode}]",
            y_down=y_down,
        )
        fig.canvas.draw_idle()

    def _on_key(event) -> None:
        if event.key and event.key.lower() == "w":
            state["wireframe"] = not state["wireframe"]
            _redraw()

    fig.canvas.mpl_connect("key_press_event", _on_key)
    _redraw()
    plt.show()
