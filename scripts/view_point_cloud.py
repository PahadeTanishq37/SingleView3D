"""Interactive Open3D launcher for Phase 8.2 full-body point cloud & mesh inspection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import singleview3d.pose  # noqa: E402, F401
from singleview3d.utils import load_config  # noqa: E402
from singleview3d.visualization import (  # noqa: E402
    BACKGROUND_ORDER,
    DISPLAY_MODES,
    launch_point_cloud_viewer,
    load_ply_points_and_colors,
    load_session_viewer_layers,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch Phase 8.2 interactive Open3D full-body point cloud viewer."
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Session ID under data/outputs/ (e.g., session_20261130_103027_156).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to raw capture directory (e.g., data/raw/session_TIMESTAMP).",
    )
    parser.add_argument(
        "--ply",
        type=Path,
        default=None,
        help="Optional direct path to a single .ply point cloud file.",
    )
    parser.add_argument(
        "--density",
        type=int,
        default=100_000,
        help="Initial display point density (default: 100000).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=tuple(DISPLAY_MODES.keys()),
        help="Initial display mode (default: full).",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=None,
        help="Optional initial Open3D point size (defaults to camera-aware adaptive sizing).",
    )
    parser.add_argument(
        "--background",
        type=str,
        default="dark",
        choices=BACKGROUND_ORDER,
        help="Initial background theme (default: dark).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.ply is None and args.session_id is None and args.input is None:
        print("Provide --session-id <SESSION_ID>, --input <DIR>, or --ply <FILE>.")
        return 1

    if args.ply is not None:
        ply_path = args.ply if args.ply.is_absolute() else (PROJECT_ROOT / args.ply)
        pts, cols = load_ply_points_and_colors(ply_path)
        launch_point_cloud_viewer(
            reconstructed_pts=pts,
            reconstructed_cols_01=cols,
            mode="reconstructed",
            density=args.density,
            point_size=args.point_size,
            background=args.background,
            window_title=f"SingleView3D - {ply_path.name}",
        )
        return 0

    session_name = args.session_id or (args.input.name if args.input is not None else "")
    config = load_config()
    outputs_root = Path(config.outputs.outputs_dir)
    if not outputs_root.is_absolute():
        outputs_root = PROJECT_ROOT / outputs_root

    session_dir = outputs_root / session_name
    if not session_dir.is_dir():
        print(f"Session output directory not found: {session_dir}")
        return 1

    layers, mesh, warnings = load_session_viewer_layers(session_dir)
    for w in warnings:
        print(f"[Warning] {w}")

    if not layers and mesh is None:
        print(f"No point-cloud or mesh layers found in {session_dir}")
        return 1

    empty_pts = np.empty((0, 3), dtype=np.float32)
    empty_cols = np.empty((0, 3), dtype=np.float32)
    rec_pts, rec_cols = layers.get("reconstructed", (empty_pts, empty_cols))
    obs_pts, obs_cols = layers.get("observed", (empty_pts, empty_cols))
    sup_pts, sup_cols = layers.get("observed_supported", (empty_pts, empty_cols))
    inf_pts, inf_cols = layers.get("inferred", (empty_pts, empty_cols))

    launch_point_cloud_viewer(
        reconstructed_pts=rec_pts,
        reconstructed_cols_01=rec_cols,
        observed_pts=obs_pts,
        observed_cols_01=obs_cols,
        observed_supported_pts=sup_pts,
        observed_supported_cols_01=sup_cols,
        inferred_pts=inf_pts,
        inferred_cols_01=inf_cols,
        mesh=mesh,
        mode=args.mode,
        density=args.density,
        point_size=args.point_size,
        background=args.background,
        window_title=f"SingleView3D - {session_name} (Phase 8.2 Full-Body Viewer)",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
