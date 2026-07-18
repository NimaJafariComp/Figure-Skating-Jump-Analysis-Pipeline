#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

try:
    from detect_toe_pick_from_c3d import (
        ANKLE_ALIASES,
        HEAD_ALIASES,
        HEEL_ALIASES,
        HIP_ALIASES,
        REPO_ROOT,
        SHOULDER_L_ALIASES,
        SHOULDER_R_ALIASES,
        TOE_ALIASES,
        _clip01,
        _get_marker,
        _infer_ground_frame,
        _iter_input_files,
        _load_markers,
        _phase_from_geometry,
        _project_to_plane,
        _stable_name,
    )
except ModuleNotFoundError:
    from processing.detect_toe_pick_from_c3d import (
        ANKLE_ALIASES,
        HEAD_ALIASES,
        HEEL_ALIASES,
        HIP_ALIASES,
        REPO_ROOT,
        SHOULDER_L_ALIASES,
        SHOULDER_R_ALIASES,
        TOE_ALIASES,
        _clip01,
        _get_marker,
        _infer_ground_frame,
        _iter_input_files,
        _load_markers,
        _phase_from_geometry,
        _project_to_plane,
        _stable_name,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Detect whether a jump takeoff is forward or backward from 3D mocap "
            "in C3D or QTM-exported JSON. The detector uses the takeoff foot's "
            "blade-vs-travel relationship as the primary cue, with torso and "
            "shoulder facing as supporting cues when those markers are present."
        )
    )
    ap.add_argument("inputs", nargs="+", help="One or more .c3d files, JSON exports, or directories.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "processing" / "forward_backward_outputs",
        help="Directory for JSON reports.",
    )
    ap.add_argument(
        "--window-pre",
        type=int,
        default=4,
        help="Frames before takeoff to search for the clearest takeoff-direction cue.",
    )
    ap.add_argument(
        "--global-window-pre",
        type=int,
        default=12,
        help="Frames before takeoff used to estimate the global entry direction of travel.",
    )
    ap.add_argument(
        "--signal-smooth-frames",
        type=int,
        default=5,
        help="Centered smoothing window for projected marker trajectories.",
    )
    ap.add_argument(
        "--prob-smooth-frames",
        type=int,
        default=5,
        help="Centered smoothing window for per-frame forward probabilities.",
    )
    ap.add_argument(
        "--yes-threshold",
        type=float,
        default=0.60,
        help="Minimum forward probability for a forward decision.",
    )
    ap.add_argument(
        "--no-threshold",
        type=float,
        default=0.40,
        help="Maximum forward probability for a backward decision.",
    )
    return ap.parse_args()


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return fallback.astype(np.float64)
    return (v / norm).astype(np.float64)


def _trim_series(*arrays: np.ndarray) -> List[np.ndarray]:
    frames = min(len(arr) for arr in arrays)
    return [arr[:frames] for arr in arrays]


def _moving_average_1d(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if window <= 1 or len(values) <= 2:
        return values.astype(np.float64)
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(values.astype(np.float64), (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def _moving_average_points(points: np.ndarray, window: int) -> np.ndarray:
    return np.stack([_moving_average_1d(points[:, idx], window) for idx in range(points.shape[1])], axis=1)


def _signed_angle_degrees(a: np.ndarray, b: np.ndarray, around: np.ndarray) -> float:
    a = _normalize(a, np.asarray([1.0, 0.0, 0.0], dtype=np.float64))
    b = _normalize(b, np.asarray([1.0, 0.0, 0.0], dtype=np.float64))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    angle = float(np.degrees(np.arccos(dot)))
    sign = 1.0 if float(np.dot(np.cross(a, b), around)) >= 0.0 else -1.0
    return angle * sign


def _resolve_takeoff_foot(phase: Dict[str, Any]) -> tuple[str, float, str]:
    takeoff_foot = phase["takeoff_foot"]
    takeoff_conf = float(phase["takeoff_foot_confidence"])
    if takeoff_foot in {"L", "R"}:
        return str(takeoff_foot), takeoff_conf, "phase_support"

    takeoff = max(1, int(phase["takeoff_frame"]) - 1)
    lo = max(0, takeoff - 2)
    hi = min(len(phase["support_l"]), takeoff + 3)
    l = float(np.mean(phase["support_l"][lo:hi]))
    r = float(np.mean(phase["support_r"][lo:hi]))
    margin = abs(l - r)
    inferred = "L" if l <= r else "R"
    inferred_conf = _clip01(margin / 20.0) * 0.5
    return inferred, inferred_conf, "fallback_support"


def _shoulder_forward(
    shoulder_l_xy: np.ndarray | None,
    shoulder_r_xy: np.ndarray | None,
    normal: np.ndarray,
    frame: int,
    reference: np.ndarray,
) -> tuple[np.ndarray | None, float]:
    if shoulder_l_xy is None or shoulder_r_xy is None:
        return None, 0.0
    shoulder_right = shoulder_r_xy[frame] - shoulder_l_xy[frame]
    width = float(np.linalg.norm(shoulder_right))
    if width < 1e-6:
        return None, 0.0
    cand_a = _normalize(np.cross(normal, shoulder_right), np.asarray([1.0, 0.0, 0.0], dtype=np.float64))
    cand_b = -cand_a
    chosen = cand_a if float(np.dot(cand_a, reference)) >= float(np.dot(cand_b, reference)) else cand_b
    return chosen, width


def _direction_candidates(markers: Dict[str, np.ndarray], phase: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:
    takeoff_foot, takeoff_confidence, takeoff_source = _resolve_takeoff_foot(phase)
    normal = phase["normal"].astype(np.float64)

    toe_xyz = _get_marker(markers, TOE_ALIASES[takeoff_foot])
    heel_xyz = _get_marker(markers, HEEL_ALIASES[takeoff_foot])
    ankle_xyz = _get_marker(markers, ANKLE_ALIASES[takeoff_foot])
    free_foot = "R" if takeoff_foot == "L" else "L"
    free_toe_xyz = _get_marker(markers, TOE_ALIASES[free_foot])
    free_heel_xyz = _get_marker(markers, HEEL_ALIASES[free_foot])
    hip_xyz = phase["hip_xyz"]
    head_xyz = _get_marker(markers, HEAD_ALIASES)
    shoulder_l_xyz = _get_marker(markers, SHOULDER_L_ALIASES)
    shoulder_r_xyz = _get_marker(markers, SHOULDER_R_ALIASES)
    if any(arr is None for arr in (toe_xyz, heel_xyz, ankle_xyz, hip_xyz)):
        raise KeyError(f"Missing markers needed to score the {takeoff_foot} takeoff direction.")

    trimmed = _trim_series(
        _project_to_plane(toe_xyz, normal),
        _project_to_plane(heel_xyz, normal),
        _project_to_plane(ankle_xyz, normal),
        _project_to_plane(hip_xyz, normal),
    )
    toe_xy, heel_xy, ankle_xy, hip_xy = trimmed
    frames = len(hip_xy)

    head_xy = None
    if head_xyz is not None and len(head_xyz) >= frames:
        head_xy = _project_to_plane(head_xyz[:frames], normal)
    shoulder_l_xy = None
    if shoulder_l_xyz is not None and len(shoulder_l_xyz) >= frames:
        shoulder_l_xy = _project_to_plane(shoulder_l_xyz[:frames], normal)
    shoulder_r_xy = None
    if shoulder_r_xyz is not None and len(shoulder_r_xyz) >= frames:
        shoulder_r_xy = _project_to_plane(shoulder_r_xyz[:frames], normal)
    free_mid_xy = None
    if free_toe_xyz is not None and free_heel_xyz is not None and len(free_toe_xyz) >= frames and len(free_heel_xyz) >= frames:
        free_toe_xy = _project_to_plane(free_toe_xyz[:frames], normal)
        free_heel_xy = _project_to_plane(free_heel_xyz[:frames], normal)
        free_mid_xy = 0.5 * (free_toe_xy + free_heel_xy)

    smooth_frames = max(1, int(args.signal_smooth_frames))
    toe_xy = _moving_average_points(toe_xy, smooth_frames)
    heel_xy = _moving_average_points(heel_xy, smooth_frames)
    ankle_xy = _moving_average_points(ankle_xy, smooth_frames)
    hip_xy = _moving_average_points(hip_xy, smooth_frames)
    if head_xy is not None:
        head_xy = _moving_average_points(head_xy, smooth_frames)
    if shoulder_l_xy is not None:
        shoulder_l_xy = _moving_average_points(shoulder_l_xy, smooth_frames)
    if shoulder_r_xy is not None:
        shoulder_r_xy = _moving_average_points(shoulder_r_xy, smooth_frames)
    if free_mid_xy is not None:
        free_mid_xy = _moving_average_points(free_mid_xy, smooth_frames)

    max_frame = min(int(phase["takeoff_frame"]), len(hip_xy) - 2, len(toe_xy) - 2, len(heel_xy) - 2)
    if max_frame < 1:
        raise ValueError("Not enough projected frames around takeoff to estimate direction.")
    lo = max(1, max_frame - int(args.window_pre))
    hi = max_frame
    fallback_forward = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    global_anchor = max(0, max_frame - int(args.global_window_pre))
    global_travel = _normalize(hip_xy[max_frame] - hip_xy[global_anchor], fallback_forward)
    rows: List[Dict[str, Any]] = []
    for frame in range(lo, hi + 1):
        blade_forward = _normalize(toe_xy[frame] - heel_xy[frame], fallback_forward)
        travel = _normalize(hip_xy[frame + 1] - hip_xy[frame - 1], blade_forward)
        blade_travel_dot = float(np.dot(blade_forward, travel))

        foot_mid = 0.5 * (toe_xy[frame] + heel_xy[frame])
        ankle_forward_offset = float(np.dot(ankle_xy[frame] - foot_mid, travel))
        hip_global_accel = float(np.dot(hip_xy[frame + 1] - 2.0 * hip_xy[frame] + hip_xy[frame - 1], global_travel))
        free_foot_global_velocity = 0.0
        if free_mid_xy is not None:
            free_foot_global_velocity = float(np.dot(free_mid_xy[frame + 1] - free_mid_xy[frame - 1], global_travel) / 2.0)

        torso_direction = None
        torso_prev = None
        torso_next = None
        torso_horizontal_mag = 0.0
        torso_travel_dot = 0.0
        torso_blade_dot = 0.0
        torso_global_dot = 0.0
        torso_yaw_rate_deg_per_frame = 0.0
        if head_xy is not None:
            torso_vec = head_xy[frame] - hip_xy[frame]
            torso_horizontal_mag = float(np.linalg.norm(torso_vec))
            if torso_horizontal_mag > 1e-6:
                torso_direction = torso_vec / torso_horizontal_mag
                torso_travel_dot = float(np.dot(torso_direction, travel))
                torso_blade_dot = float(np.dot(torso_direction, blade_forward))
                torso_global_dot = float(np.dot(torso_direction, global_travel))
                torso_prev = head_xy[frame - 1] - hip_xy[frame - 1]
                torso_next = head_xy[frame + 1] - hip_xy[frame + 1]
                torso_yaw_rate_deg_per_frame = _signed_angle_degrees(torso_prev, torso_next, normal) / 2.0

        shoulder_travel_dot = 0.0
        shoulder_blade_dot = 0.0
        shoulder_global_dot = 0.0
        shoulder_yaw_rate_deg_per_frame = 0.0
        shoulder_width = 0.0
        shoulder_direction, shoulder_width = _shoulder_forward(
            shoulder_l_xy,
            shoulder_r_xy,
            normal,
            frame,
            torso_direction if torso_direction is not None else blade_forward,
        )
        if shoulder_direction is not None:
            shoulder_travel_dot = float(np.dot(shoulder_direction, travel))
            shoulder_blade_dot = float(np.dot(shoulder_direction, blade_forward))
            shoulder_global_dot = float(np.dot(shoulder_direction, global_travel))
            shoulder_prev, _ = _shoulder_forward(
                shoulder_l_xy,
                shoulder_r_xy,
                normal,
                frame - 1,
                torso_prev if torso_prev is not None else blade_forward,
            )
            shoulder_next, _ = _shoulder_forward(
                shoulder_l_xy,
                shoulder_r_xy,
                normal,
                frame + 1,
                torso_next if torso_next is not None else blade_forward,
            )
            if shoulder_prev is not None and shoulder_next is not None:
                shoulder_yaw_rate_deg_per_frame = _signed_angle_degrees(shoulder_prev, shoulder_next, normal) / 2.0

        # Forward takeoff is characterized by traveling opposite the blade's toe direction.
        blade_forward_cue = _clip01((-blade_travel_dot - 0.10) / 0.55)
        torso_support = _clip01((torso_horizontal_mag - 20.0) / 120.0)
        torso_forward_cue = torso_support * _clip01((torso_travel_dot + 0.10) / 0.55)
        torso_blade_forward_cue = torso_support * _clip01((torso_blade_dot + 0.10) / 0.55)
        torso_global_forward_cue = torso_support * _clip01((torso_global_dot + 0.05) / 0.55)
        torso_global_backward_cue = torso_support * _clip01((-torso_global_dot - 0.05) / 0.55)
        shoulder_support = _clip01((shoulder_width - 80.0) / 120.0)
        shoulder_forward_cue = shoulder_support * _clip01((shoulder_travel_dot + 0.10) / 0.55)
        shoulder_blade_forward_cue = shoulder_support * _clip01((shoulder_blade_dot + 0.10) / 0.55)
        shoulder_global_forward_cue = shoulder_support * _clip01((shoulder_global_dot + 0.05) / 0.55)
        shoulder_global_backward_cue = shoulder_support * _clip01((-shoulder_global_dot - 0.05) / 0.55)
        heel_lead_cue = _clip01((-ankle_forward_offset - 5.0) / 45.0)

        forward_probability = float(
            np.clip(
                0.62 * blade_forward_cue
                + 0.14 * torso_forward_cue
                + 0.10 * torso_blade_forward_cue
                + 0.08 * shoulder_forward_cue
                + 0.03 * shoulder_blade_forward_cue
                + 0.03 * heel_lead_cue,
                0.0,
                1.0,
            )
        )
        confidence = abs(forward_probability - 0.5) * 2.0
        timing_to_takeoff = abs(max_frame - frame)
        timing_score = 1.0 - min(timing_to_takeoff, max(1, int(args.window_pre))) / max(1.0, float(args.window_pre))
        selection_confidence = 0.65 * confidence + 0.35 * timing_score
        rows.append(
            {
                "frame": int(frame),
                "forward_probability": float(forward_probability),
                "backward_probability": float(1.0 - forward_probability),
                "confidence": float(confidence),
                "selection_confidence": float(max(0.0, selection_confidence)),
                "blade_travel_dot": float(blade_travel_dot),
                "ankle_forward_offset_mm": float(ankle_forward_offset),
                "hip_global_accel_mm_per_frame2": float(hip_global_accel),
                "free_foot_global_velocity_mm_per_frame": float(free_foot_global_velocity),
                "torso_travel_dot": float(torso_travel_dot),
                "torso_blade_dot": float(torso_blade_dot),
                "torso_global_dot": float(torso_global_dot),
                "torso_yaw_rate_deg_per_frame": float(torso_yaw_rate_deg_per_frame),
                "torso_horizontal_mag_mm": float(torso_horizontal_mag),
                "shoulder_travel_dot": float(shoulder_travel_dot),
                "shoulder_blade_dot": float(shoulder_blade_dot),
                "shoulder_global_dot": float(shoulder_global_dot),
                "shoulder_yaw_rate_deg_per_frame": float(shoulder_yaw_rate_deg_per_frame),
                "shoulder_width_mm": float(shoulder_width),
                "blade_forward_cue": float(blade_forward_cue),
                "torso_forward_cue": float(torso_forward_cue),
                "torso_blade_forward_cue": float(torso_blade_forward_cue),
                "torso_global_forward_cue": float(torso_global_forward_cue),
                "torso_global_backward_cue": float(torso_global_backward_cue),
                "shoulder_forward_cue": float(shoulder_forward_cue),
                "shoulder_blade_forward_cue": float(shoulder_blade_forward_cue),
                "shoulder_global_forward_cue": float(shoulder_global_forward_cue),
                "shoulder_global_backward_cue": float(shoulder_global_backward_cue),
                "heel_lead_cue": float(heel_lead_cue),
                "timing_to_takeoff": int(max_frame - frame),
                "timing_score": float(timing_score),
                "global_anchor_frame": int(global_anchor),
                "global_window_frames": int(max_frame - global_anchor),
                "takeoff_foot": str(takeoff_foot),
                "takeoff_foot_source": str(takeoff_source),
                "takeoff_foot_confidence_used": float(takeoff_confidence),
            }
        )

    smooth_prob = _moving_average_1d(
        np.asarray([row["forward_probability"] for row in rows], dtype=np.float64),
        int(args.prob_smooth_frames),
    )
    for row, prob in zip(rows, smooth_prob.tolist()):
        row["forward_probability_raw"] = float(row["forward_probability"])
        row["forward_probability"] = float(prob)
        row["backward_probability"] = float(1.0 - prob)
        row["confidence"] = float(abs(prob - 0.5) * 2.0)
        timing_to_takeoff = abs(int(row["timing_to_takeoff"]))
        timing_score = 1.0 - min(timing_to_takeoff, max(1, int(args.window_pre))) / max(1.0, float(args.window_pre))
        row["timing_score"] = float(timing_score)
        row["selection_confidence"] = float(max(0.0, 0.65 * row["confidence"] + 0.35 * timing_score))

    rows.sort(key=lambda row: row["selection_confidence"], reverse=True)
    return rows


def _classify(best: Dict[str, Any], phase: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    forward_probability = float(best["forward_probability"])
    if forward_probability >= float(args.yes_threshold):
        value: Optional[str] = "forward"
    elif forward_probability <= float(args.no_threshold):
        value = "backward"
    else:
        value = None

    return {
        "value": value,
        "confidence": float(best["confidence"]),
        "forward_probability": float(best["forward_probability"]),
        "backward_probability": float(best["backward_probability"]),
        "takeoff_foot": str(best["takeoff_foot"]),
        "takeoff_foot_confidence": float(best["takeoff_foot_confidence_used"]),
        "direction_frame": int(best["frame"]),
        "takeoff_frame": int(phase["takeoff_frame"]),
        "landing_frame": int(phase["landing_frame"]),
        "best_features": {
            "blade_travel_dot": float(best["blade_travel_dot"]),
            "ankle_forward_offset_mm": float(best["ankle_forward_offset_mm"]),
            "hip_global_accel_mm_per_frame2": float(best["hip_global_accel_mm_per_frame2"]),
            "free_foot_global_velocity_mm_per_frame": float(best["free_foot_global_velocity_mm_per_frame"]),
            "torso_travel_dot": float(best["torso_travel_dot"]),
            "torso_blade_dot": float(best["torso_blade_dot"]),
            "torso_global_dot": float(best["torso_global_dot"]),
            "torso_yaw_rate_deg_per_frame": float(best["torso_yaw_rate_deg_per_frame"]),
            "torso_horizontal_mag_mm": float(best["torso_horizontal_mag_mm"]),
            "shoulder_travel_dot": float(best["shoulder_travel_dot"]),
            "shoulder_blade_dot": float(best["shoulder_blade_dot"]),
            "shoulder_global_dot": float(best["shoulder_global_dot"]),
            "shoulder_yaw_rate_deg_per_frame": float(best["shoulder_yaw_rate_deg_per_frame"]),
            "shoulder_width_mm": float(best["shoulder_width_mm"]),
            "blade_forward_cue": float(best["blade_forward_cue"]),
            "torso_forward_cue": float(best["torso_forward_cue"]),
            "torso_blade_forward_cue": float(best["torso_blade_forward_cue"]),
            "torso_global_forward_cue": float(best["torso_global_forward_cue"]),
            "torso_global_backward_cue": float(best["torso_global_backward_cue"]),
            "shoulder_forward_cue": float(best["shoulder_forward_cue"]),
            "shoulder_blade_forward_cue": float(best["shoulder_blade_forward_cue"]),
            "shoulder_global_forward_cue": float(best["shoulder_global_forward_cue"]),
            "shoulder_global_backward_cue": float(best["shoulder_global_backward_cue"]),
            "heel_lead_cue": float(best["heel_lead_cue"]),
            "forward_probability_raw": float(best["forward_probability_raw"]),
            "timing_to_takeoff": int(best["timing_to_takeoff"]),
            "timing_score": float(best["timing_score"]),
            "global_anchor_frame": int(best["global_anchor_frame"]),
            "global_window_frames": int(best["global_window_frames"]),
            "takeoff_foot_source": str(best["takeoff_foot_source"]),
            "takeoff_foot_confidence_used": float(best["takeoff_foot_confidence_used"]),
        },
    }


def _run_one(path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    loaded = _load_markers(path, qtm_parts_mode=getattr(args, "qtm_parts_mode", "merge"))
    markers = loaded["markers"]
    plane = _infer_ground_frame(markers)
    phase = _phase_from_geometry(markers, plane)
    candidates = _direction_candidates(markers, phase, args)
    best = candidates[0]
    result = _classify(best, phase, args)
    return {
        "input_path": str(path.resolve()),
        "source_type": loaded["source_type"],
        "fps": float(loaded["fps"]),
        "ground_plane": {
            "source": plane["source"],
            "origin": [float(x) for x in plane["origin"]],
            "normal": [float(x) for x in plane["normal"]],
            "z0_assumption": bool(plane["z0_assumption"]),
        },
        "decision": result,
        "top_candidates": candidates[:5],
        "phase_summary": {
            "takeoff_frame": int(phase["takeoff_frame"]),
            "landing_frame": int(phase["landing_frame"]),
            "peak_frame": int(phase["peak_frame"]),
            "takeoff_foot": phase["takeoff_foot"],
            "takeoff_foot_confidence": float(phase["takeoff_foot_confidence"]),
            "base_l_mm": float(phase["base_l"]),
            "base_r_mm": float(phase["base_r"]),
        },
        "notes": [
            "Forward vs backward is scored at takeoff from 3D marker geometry rather than a single camera angle.",
            "The strongest cue is whether the takeoff foot's heel-to-toe axis aligns with travel or opposes it.",
            "A secondary cue compares torso and shoulder facing to the global entry direction leading into takeoff.",
            "COM-style hip acceleration, free-foot global motion, and body yaw rates are saved as diagnostics for future training.",
            "Torso and shoulder facing are used as secondary support when upper-body markers are present.",
            "A short pre-takeoff smoothing window reduces marker jitter from the skate boots and suit.",
            "This is a takeoff-direction detector, so it is not trying to classify jump name or edge type.",
        ],
    }


def main() -> None:
    args = parse_args()
    files = list(_iter_input_files(args.inputs))
    if not files:
        raise SystemExit("No .c3d or .json inputs found.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: List[Dict[str, Any]] = []
    for path in files:
        try:
            payload = _run_one(path, args)
        except Exception as exc:
            summary.append(
                {
                    "input": str(path),
                    "direction": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"{path.name}: ERROR {type(exc).__name__}: {exc}")
            continue

        out_json = args.out_dir / f"{_stable_name(path)}_forward_backward.json"
        out_json.write_text(json.dumps(payload, indent=2))
        summary.append(
            {
                "input": str(path),
                "direction": payload["decision"]["value"],
                "confidence": payload["decision"]["confidence"],
                "forward_probability": payload["decision"]["forward_probability"],
                "takeoff_foot": payload["decision"]["takeoff_foot"],
                "frame": payload["decision"]["direction_frame"],
                "takeoff_frame": payload["decision"]["takeoff_frame"],
            }
        )
        print(
            f"{path.name}: direction={payload['decision']['value']} "
            f"conf={payload['decision']['confidence']:.3f} "
            f"forward_prob={payload['decision']['forward_probability']:.3f} "
            f"takeoff_foot={payload['decision']['takeoff_foot']} "
            f"frame={payload['decision']['direction_frame']}"
        )

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
