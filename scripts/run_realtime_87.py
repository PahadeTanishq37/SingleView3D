"""CLI launcher and benchmark/scenario evaluator for Phase 8.7 real-time tracking."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from optimize_depth import _load_smplx_parameters  # noqa: E402
from refine_region_aware import _load_obj_vertices  # noqa: E402
from singleview3d.pose.hand_estimator import HandEstimator  # noqa: E402
from singleview3d.pose.pose_estimator import PoseEstimator  # noqa: E402
from singleview3d.realtime.acquisition import RealSenseAcquisitionThread, ReplayFrameSource  # noqa: E402
from singleview3d.realtime.live_viewer import LiveOpen3DViewer  # noqa: E402
from singleview3d.realtime.mesh_tracker import AsyncMeshTracker  # noqa: E402
from singleview3d.realtime.observation_processor import RealtimeObservationProcessor  # noqa: E402
from singleview3d.realtime.perf_monitor import PerformanceMonitor  # noqa: E402
from singleview3d.realtime.pose_hand_tracker import RealtimePoseAndHandTracker  # noqa: E402
from singleview3d.realtime.temporal_filter import compute_landmark_jitter_mm  # noqa: E402
from singleview3d.reconstruction import SMPLXModel  # noqa: E402
from singleview3d.utils import get_logger, load_config, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 8.7 Real-Time RGB-D Human Reconstruction.")
    parser.add_argument("--replay-session", type=str, default=None, help="Replay an 848x480 session instead of live D455f.")
    parser.add_argument("--baseline-session", type=str, default="session_20261130_103027_156", help="Session providing Phase 8.6 mesh baseline.")
    parser.add_argument("--headless", action="store_true", help="Run without Open3D GUI window (for benchmarks).")
    parser.add_argument("--duration-sec", type=float, default=6.0, help="Run duration in seconds for headless/benchmark.")
    parser.add_argument("--seg-interval", type=int, default=2, help="Run segmentation every N frames (default: 2).")
    parser.add_argument("--hand-interval", type=int, default=2, help="Run hand landmarker every N frames (default: 2).")
    return parser.parse_args()


def run_scenario_evaluations(
    replay_dir: Path,
    obs_proc: RealtimeObservationProcessor,
    pose_tracker: RealtimePoseAndHandTracker,
    mesh_tracker: AsyncMeshTracker,
) -> dict[str, Any]:
    """Evaluate stability, jitter, and failure recovery across Part I test conditions."""
    src = ReplayFrameSource(replay_dir, target_fps=30.0)
    scenarios: dict[str, Any] = {}

    # 1. Standing still (10 frames) + jitter measurement
    body_traj = []
    hand_traj = []
    mesh_deltas = []
    prev_v = mesh_tracker.get_latest_mesh().vertices.copy()
    for _ in range(10):
        f = src.read_next_frame()
        obs = obs_proc.process(f)
        tr = pose_tracker.track(obs)
        body_traj.append(tr.body_xyz_filtered.copy())
        if tr.hand_detection.right and tr.hand_detection.right.landmarks:
            pts = np.array([lm.xyz_cam if lm.xyz_cam else (0, 0, 0) for lm in tr.hand_detection.right.landmarks], dtype=np.float32)
            hand_traj.append(pts)
        snap = mesh_tracker.step_once(obs, tr)
        mesh_deltas.append(float(np.mean(np.linalg.norm(snap.vertices - prev_v, axis=1)) * 1000.0))
        prev_v = snap.vertices.copy()

    scenarios["standing_still"] = {
        "body_jitter_mm": compute_landmark_jitter_mm(np.stack(body_traj)),
        "right_hand_jitter_mm": compute_landmark_jitter_mm(np.stack(hand_traj)) if len(hand_traj) >= 3 else 0.0,
        "mean_mesh_frame_delta_mm": round(float(np.mean(mesh_deltas)), 3),
    }

    # 2. Lateral motion simulation (shift +12 px then back)
    f_lat = src.read_next_frame(simulate_motion_dx_px=12)
    obs_lat = obs_proc.process(f_lat)
    tr_lat = pose_tracker.track(obs_lat)
    snap_lat = mesh_tracker.step_once(obs_lat, tr_lat)
    scenarios["lateral_motion"] = {
        "mesh_tracked_delta_mm": round(float(np.mean(np.linalg.norm(snap_lat.vertices - prev_v, axis=1)) * 1000.0), 3),
        "finite": bool(np.all(np.isfinite(snap_lat.vertices))),
    }

    # 3. Temporary hand landmark loss + recovery
    f_hl = src.read_next_frame()
    obs_hl = obs_proc.process(f_hl)
    tr_hl = pose_tracker.track(obs_hl, drop_hands=True)
    snap_hl = mesh_tracker.step_once(obs_hl, tr_hl)
    tr_rec = pose_tracker.track(obs_hl, drop_hands=False)
    scenarios["temporary_hand_loss"] = {
        "mesh_stable_during_loss": bool(np.all(np.isfinite(snap_hl.vertices))),
        "recovered_hands": bool(tr_rec.hand_detection.right and tr_rec.hand_detection.right.detected),
    }

    # 4. Brief segmentation failure + recovery
    f_sf = src.read_next_frame()
    obs_sf = obs_proc.process(f_sf, force_seg_failure=True)
    obs_sr = obs_proc.process(f_sf, force_seg_failure=False)
    scenarios["brief_segmentation_failure"] = {
        "fallback_points_count": int(obs_sf.points_cam.shape[0]),
        "recovered_points_count": int(obs_sr.points_cam.shape[0]),
    }

    # 5. Temporary depth loss (zeroed depth frame)
    f_dl = src.read_next_frame()
    f_dl_zero = type(f_dl)(
        color=f_dl.color, depth_raw=np.zeros_like(f_dl.depth_raw),
        depth_meters=np.zeros_like(f_dl.depth_meters), depth_scale=f_dl.depth_scale,
        intrinsics=f_dl.intrinsics, timestamp=f_dl.timestamp, frame_number=f_dl.frame_number,
        camera_serial=f_dl.camera_serial,
    )
    obs_dl = obs_proc.process(f_dl_zero)
    tr_dl = pose_tracker.track(obs_dl)
    snap_dl = mesh_tracker.step_once(obs_dl, tr_dl)
    scenarios["temporary_depth_loss"] = {
        "held_pose_valid_landmarks": int(np.count_nonzero(tr_dl.body_valid)),
        "mesh_finite": bool(np.all(np.isfinite(snap_dl.vertices))),
    }
    return scenarios


def main() -> int:
    args = parse_args()
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("scripts.run_realtime_87")

    out_dir = PROJECT_ROOT / "data" / "outputs" / "realtime_87"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_out = PROJECT_ROOT / "data" / "outputs" / args.baseline_session
    obj_86_path = base_out / "geometry_validation_86" / "refined_mesh_86.obj"
    init_p_path = base_out / "full_body_63g" / "initial_fit_63g" / "initial_fit_parameters.json"

    init_params = _load_smplx_parameters(init_p_path)
    model = SMPLXModel(config.smplx, project_root=PROJECT_ROOT, device="cpu")
    model.load_model(gender=init_params.gender)
    ref_86_verts = _load_obj_vertices(obj_86_path)
    base_m = model.generate_mesh(init_params)

    perf = PerformanceMonitor()
    obs_proc = RealtimeObservationProcessor(
        config.preprocessing, config.segmentation, project_root=PROJECT_ROOT,
        seg_interval=args.seg_interval, max_points=25_000, perf=perf,
    )
    pose_tracker = RealtimePoseAndHandTracker(
        PoseEstimator(config.pose, project_root=PROJECT_ROOT),
        HandEstimator(project_root=PROJECT_ROOT),
        project_root=PROJECT_ROOT, perf=perf, hand_interval=args.hand_interval,
    )
    mesh_tracker = AsyncMeshTracker(
        model, init_params, ref_86_verts, base_m.faces, perf=perf, steps_per_update=6
    )

    if args.replay_session:
        acq: Any = ReplayFrameSource(PROJECT_ROOT / "data" / "raw" / args.replay_session, target_fps=30.0)
    else:
        acq = RealSenseAcquisitionThread(config.camera, perf=perf)

    viewer = None if args.headless else LiveOpen3DViewer(perf=perf)
    acq.start()
    mesh_tracker.start()
    if viewer is not None:
        viewer.open(mesh_tracker.get_latest_mesh())

    t_start = time.perf_counter()
    last_seq = -1
    try:
        while True:
            if args.headless and (time.perf_counter() - t_start) >= args.duration_sec:
                break
            frame, seq = acq.buffer.get_latest()
            if frame is None or seq == last_seq:
                time.sleep(0.005)
                continue
            last_seq = seq
            t_e2e0 = time.perf_counter()
            obs = obs_proc.process(frame)
            tr = pose_tracker.track(obs)
            mesh_tracker.submit_latest(obs, tr)
            snap = mesh_tracker.get_latest_mesh()
            if viewer is not None:
                if not viewer.update_and_render(obs, snap):
                    break
            perf.record_latency("end_to_end", (time.perf_counter() - t_e2e0) * 1000.0)
            perf.increment("frames_processed")
    finally:
        if viewer is not None:
            viewer.close()
        mesh_tracker.stop()
        acq.stop()

    summary = perf.summary()
    summary["dropped_frames"] = acq.buffer.dropped_count
    summary["pushed_frames"] = acq.buffer.pushed_count
    summary["mode"] = f"replay:{args.replay_session}" if args.replay_session else "live_d455f"

    if args.replay_session:
        summary["scenarios"] = run_scenario_evaluations(
            PROJECT_ROOT / "data" / "raw" / args.replay_session, obs_proc, pose_tracker, mesh_tracker
        )

    (out_dir / "realtime_metrics_87.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    st = summary["stages"]
    lines = [
        "# Phase 8.7 Real-Time Performance & Stability Report",
        "",
        f"- Mode: `{summary['mode']}` | CPU: `{summary['cpu_percent']}%` | Memory RSS: `{summary['memory_rss_mb']} MB`",
        f"- Pushed Frames: `{summary['pushed_frames']}` | Dropped Frames (Latest-Frame Buffer): `{summary['dropped_frames']}`",
        "",
        "## Stage Latencies & Throughput",
    ]
    for s_name, vals in st.items():
        lines.append(
            f"- `{s_name}`: mean=`{vals['mean_ms']} ms`, median=`{vals['median_ms']} ms`, p95=`{vals['p95_ms']} ms`, rate=`{vals['hz']} Hz`"
        )
    if "scenarios" in summary:
        lines.extend(["", "## Scenario Evaluations", f"```json\n{json.dumps(summary['scenarios'], indent=2)}\n```"])
    (out_dir / "realtime_report_87.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved Phase 8.7 report to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
