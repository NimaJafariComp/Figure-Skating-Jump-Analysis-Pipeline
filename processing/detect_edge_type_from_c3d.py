#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

try:
    from detect_toe_pick_from_c3d import (
        ANKLE_ALIASES,
        HEEL_ALIASES,
        REPO_ROOT,
        TOE_ALIASES,
        _clip01,
        _get_marker,
        _infer_ground_frame,
        _iter_input_files,
        _load_markers,
        _phase_from_geometry,
        _project_to_plane,
        _stable_name,
        _toe_pick_candidates,
    )
except ModuleNotFoundError:
    from processing.detect_toe_pick_from_c3d import (
        ANKLE_ALIASES,
        HEEL_ALIASES,
        REPO_ROOT,
        TOE_ALIASES,
        _clip01,
        _get_marker,
        _infer_ground_frame,
        _iter_input_files,
        _load_markers,
        _phase_from_geometry,
        _project_to_plane,
        _stable_name,
        _toe_pick_candidates,
    )

KNEE_ALIASES = {
    "L": ["LKNE", "LKNL", "LKNM", "L_Lateral Tibial Condyle", "L_Medial Tibial Condyle"],
    "R": ["RKNE", "RKNL", "RKNM", "R_Lateral Tibial Condyle", "R_Medial Tibial Condyle"],
}


# First-pass inside/outside-edge model derived from FS-Jump3D takeoff geometry.
# Positive logit => inside edge, negative logit => outside edge.
FEATURE_NAMES = [
    "ankle_blade_lat_mm",
    "hip_blade_lat_mm",
    "hip_minus_ankle_lat_mm",
    "hip_travel_lat_mm",
]
FEATURE_MEANS = np.asarray(
    [
        3.45636540753647,
        -75.47571093841684,
        -78.93207579313942,
        -26.522065136054042,
    ],
    dtype=np.float64,
)
FEATURE_SCALES = np.asarray(
    [
        8.972099948017364,
        102.40659406818081,
        96.2022840918037,
        119.11186262021003,
    ],
    dtype=np.float64,
)
FEATURE_COEFS = np.asarray(
    [
        0.14008205655764844,
        0.36205942351264786,
        0.37234494204498747,
        -0.6948924050095951,
    ],
    dtype=np.float64,
)
FEATURE_INTERCEPT = -0.20975152354137752
TOE_PICK_ANCHOR_ARGS = argparse.Namespace(
    window_pre=8,
    window_post=2,
    contact_mm=20.0,
    contact_mm_soft=30.0,
    max_candidate_toe_gap_mm=45.0,
    heel_lift_mm=35.0,
    heel_lift_mm_soft=25.0,
    other_unload_mm=25.0,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Detect inside vs outside takeoff edge from 3D mocap jumps in C3D or "
            "QTM-exported JSON. This is a geometry-first detector that evaluates "
            "blade-relative lean cues on the takeoff foot just before takeoff."
        )
    )
    ap.add_argument("inputs", nargs="+", help="One or more .c3d files, JSON exports, or directories.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "processing" / "edge_type_outputs",
        help="Directory for JSON reports.",
    )
    ap.add_argument(
        "--window-pre",
        type=int,
        default=4,
        help="Frames before takeoff to search for the clearest edge-lean cue.",
    )
    ap.add_argument(
        "--signal-smooth-frames",
        type=int,
        default=5,
        help="Centered smoothing window for projected marker trajectories before feature computation.",
    )
    ap.add_argument(
        "--prob-smooth-frames",
        type=int,
        default=5,
        help="Centered smoothing window for per-frame inside-edge probabilities before selection.",
    )
    ap.add_argument(
        "--yes-threshold",
        type=float,
        default=0.60,
        help="Minimum inside-edge probability for an inside-edge decision.",
    )
    ap.add_argument(
        "--no-threshold",
        type=float,
        default=0.40,
        help="Maximum inside-edge probability for an outside-edge decision.",
    )
    return ap.parse_args()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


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
    a = _normalize(a, np.asarray([0.0, 1.0, 0.0], dtype=np.float64))
    b = _normalize(b, np.asarray([0.0, 1.0, 0.0], dtype=np.float64))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    angle = math.degrees(math.acos(dot))
    cross = np.cross(a, b)
    sign = 1.0 if np.dot(cross, around) >= 0.0 else -1.0
    return float(angle * sign)


def _anchor_frame_and_source(phase: Dict[str, Any]) -> tuple[int, str, Optional[Dict[str, Any]]]:
    try:
        toe_candidates = _toe_pick_candidates(phase, TOE_PICK_ANCHOR_ARGS)
    except Exception:
        toe_candidates = []
    takeoff_frame = int(phase["takeoff_frame"])
    if toe_candidates:
        best = toe_candidates[0]
        if (
            float(best["score"]) >= 0.62
            and phase["takeoff_foot"] in {"L", "R"}
            and best["side"] != phase["takeoff_foot"]
        ):
            return int(best["frame"]), "toe_pick_anchor", best
    return max(1, takeoff_frame - 1), "takeoff_anchor", (toe_candidates[0] if toe_candidates else None)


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


def _edge_candidates(markers: Dict[str, np.ndarray], phase: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:
    takeoff_foot, takeoff_confidence, takeoff_source = _resolve_takeoff_foot(phase)

    other = "R" if takeoff_foot == "L" else "L"
    normal = phase["normal"].astype(np.float64)

    hip_xyz = phase["hip_xyz"]
    toe_xyz = _get_marker(markers, TOE_ALIASES[takeoff_foot])
    heel_xyz = _get_marker(markers, HEEL_ALIASES[takeoff_foot])
    ankle_xyz = _get_marker(markers, ANKLE_ALIASES[takeoff_foot])
    knee_xyz = _get_marker(markers, KNEE_ALIASES[takeoff_foot])
    other_toe_xyz = _get_marker(markers, TOE_ALIASES[other])
    other_heel_xyz = _get_marker(markers, HEEL_ALIASES[other])
    if any(arr is None for arr in (toe_xyz, heel_xyz, ankle_xyz, knee_xyz, other_toe_xyz, other_heel_xyz)):
        raise KeyError(f"Missing markers needed to score the {takeoff_foot} takeoff edge.")

    hip_xy, toe_xy, heel_xy, ankle_xy, knee_xy, other_toe_xy, other_heel_xy = _trim_series(
        _project_to_plane(hip_xyz, normal),
        _project_to_plane(toe_xyz, normal),
        _project_to_plane(heel_xyz, normal),
        _project_to_plane(ankle_xyz, normal),
        _project_to_plane(knee_xyz, normal),
        _project_to_plane(other_toe_xyz, normal),
        _project_to_plane(other_heel_xyz, normal),
    )
    smooth_frames = max(1, int(args.signal_smooth_frames))
    hip_xy = _moving_average_points(hip_xy, smooth_frames)
    toe_xy = _moving_average_points(toe_xy, smooth_frames)
    heel_xy = _moving_average_points(heel_xy, smooth_frames)
    ankle_xy = _moving_average_points(ankle_xy, smooth_frames)
    knee_xy = _moving_average_points(knee_xy, smooth_frames)
    other_toe_xy = _moving_average_points(other_toe_xy, smooth_frames)
    other_heel_xy = _moving_average_points(other_heel_xy, smooth_frames)

    foot_sign = 1.0 if takeoff_foot == "L" else -1.0
    max_frame = min(
        int(phase["takeoff_frame"]),
        len(hip_xy) - 2,
        len(toe_xy) - 2,
        len(heel_xy) - 2,
        len(ankle_xy) - 2,
        len(knee_xy) - 2,
    )
    anchor_frame, anchor_source, toe_anchor = _anchor_frame_and_source(phase)
    anchor_frame = min(max(1, anchor_frame), max_frame)
    lo = max(1, anchor_frame - int(args.window_pre))
    hi = min(max_frame, anchor_frame + 1)

    rows: List[Dict[str, Any]] = []
    fallback_forward = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    fallback_left = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    for frame in range(lo, hi + 1):
        blade_forward = _normalize(toe_xy[frame] - heel_xy[frame], fallback_forward)
        blade_left = _normalize(np.cross(normal, blade_forward), fallback_left)
        foot_mid = 0.5 * (toe_xy[frame] + heel_xy[frame])
        other_mid = 0.5 * (other_toe_xy[frame] + other_heel_xy[frame])
        travel_forward = _normalize(hip_xy[frame + 1] - hip_xy[frame - 1], blade_forward)
        travel_left = _normalize(np.cross(normal, travel_forward), blade_left)
        vertical = normal

        # Behind-view / frontal-plane projections:
        # keep only vertical and left-right components, remove forward-travel depth.
        shank_frontal = knee_xy[frame] - ankle_xy[frame]
        shank_frontal = shank_frontal - float(np.dot(shank_frontal, travel_forward)) * travel_forward
        foot_roll_vec = foot_mid - ankle_xy[frame]
        foot_roll_vec = foot_roll_vec - float(np.dot(foot_roll_vec, travel_forward)) * travel_forward

        ankle_blade_lat = float(np.dot(ankle_xy[frame] - foot_mid, blade_left) * foot_sign)
        knee_blade_lat = float(np.dot(knee_xy[frame] - foot_mid, blade_left) * foot_sign)
        knee_minus_ankle_lat = float(np.dot(knee_xy[frame] - ankle_xy[frame], blade_left) * foot_sign)
        hip_blade_lat = float(np.dot(hip_xy[frame] - foot_mid, blade_left) * foot_sign)
        hip_minus_ankle_lat = float(np.dot(hip_xy[frame] - ankle_xy[frame], blade_left) * foot_sign)
        hip_travel_lat = float(np.dot(hip_xy[frame] - foot_mid, travel_left) * foot_sign)
        free_blade_lat = float(np.dot(other_mid - foot_mid, blade_left) * foot_sign)
        free_travel_lat = float(np.dot(other_mid - foot_mid, travel_left) * foot_sign)
        foot_roll_deg = _signed_angle_degrees(vertical, foot_roll_vec, travel_forward) * foot_sign
        ankle_inversion_deg = _signed_angle_degrees(shank_frontal, foot_roll_vec, travel_forward) * foot_sign
        curve_in = hip_xy[frame] - hip_xy[max(0, frame - 2)]
        curve_out = hip_xy[min(len(hip_xy) - 1, frame + 2)] - hip_xy[frame]
        curve_sign = float(np.sign(np.dot(np.cross(curve_in, curve_out), normal)) * foot_sign)
        free_leg_side_sign = float(np.sign(np.dot(other_mid - foot_mid, travel_left)))
        curve_free_leg_alignment = curve_sign * free_leg_side_sign

        raw_features = np.asarray(
            [
                ankle_blade_lat,
                hip_blade_lat,
                hip_minus_ankle_lat,
                hip_travel_lat,
            ],
            dtype=np.float64,
        )
        z = (raw_features - FEATURE_MEANS) / np.maximum(FEATURE_SCALES, 1e-6)
        logit = float(FEATURE_INTERCEPT + np.dot(FEATURE_COEFS, z))
        inside_probability = _sigmoid(logit)
        confidence = abs(inside_probability - 0.5) * 2.0

        # Human-readable cue scores tied to edge mechanics.
        ankle_inside_cue = _clip01((ankle_blade_lat - 1.0) / 10.0)
        ankle_angle_inside_cue = _clip01((ankle_inversion_deg - 2.0) / 10.0)
        foot_roll_inside_cue = _clip01((foot_roll_deg - 2.0) / 10.0)
        knee_inside_cue = max(
            _clip01((knee_blade_lat - 8.0) / 55.0),
            _clip01((knee_minus_ankle_lat - 4.0) / 45.0),
        )
        knee_outside_cue = max(
            _clip01((-knee_blade_lat - 6.0) / 35.0),
            _clip01((-knee_minus_ankle_lat - 6.0) / 35.0),
        )
        hip_inside_cue = _clip01((hip_blade_lat + 110.0) / 180.0)
        stacked_inside_cue = _clip01((hip_minus_ankle_lat + 80.0) / 120.0)
        travel_inside_cue = _clip01((-hip_travel_lat - 5.0) / 90.0)
        curve_to_free_leg_inside_cue = 1.0 if curve_free_leg_alignment > 0 else 0.0
        curve_to_free_leg_outside_cue = 1.0 if curve_free_leg_alignment < 0 else 0.0

        # Reweight the raw model toward the more causal cues:
        # ankle roll, knee-over-blade behavior, and whether the curve runs toward or away from the free leg.
        inside_probability = float(
            np.clip(
                0.42 * inside_probability
                + 0.12 * ankle_inside_cue
                + 0.12 * ankle_angle_inside_cue
                + 0.08 * foot_roll_inside_cue
                + 0.16 * travel_inside_cue
                + 0.15 * curve_to_free_leg_inside_cue
                + 0.15 * knee_inside_cue
                - 0.10 * knee_outside_cue,
                0.0,
                1.0,
            )
        )
        confidence = abs(inside_probability - 0.5) * 2.0

        timing_to_anchor = abs(anchor_frame - frame)
        selection_confidence = confidence * (1.0 - 0.12 * min(timing_to_anchor, 4))
        rows.append(
            {
                "frame": frame,
                "inside_probability": float(inside_probability),
                "confidence": float(confidence),
                "selection_confidence": float(max(0.0, selection_confidence)),
                "edge_score_logit": float(logit),
                "ankle_blade_lat_mm": ankle_blade_lat,
                "knee_blade_lat_mm": knee_blade_lat,
                "knee_minus_ankle_lat_mm": knee_minus_ankle_lat,
                "hip_blade_lat_mm": hip_blade_lat,
                "hip_minus_ankle_lat_mm": hip_minus_ankle_lat,
                "hip_travel_lat_mm": hip_travel_lat,
                "free_blade_lat_mm": free_blade_lat,
                "free_travel_lat_mm": free_travel_lat,
                "foot_roll_deg": float(foot_roll_deg),
                "ankle_inversion_deg": float(ankle_inversion_deg),
                "ankle_inside_cue": float(ankle_inside_cue),
                "ankle_angle_inside_cue": float(ankle_angle_inside_cue),
                "foot_roll_inside_cue": float(foot_roll_inside_cue),
                "knee_inside_cue": float(knee_inside_cue),
                "knee_outside_cue": float(knee_outside_cue),
                "hip_inside_cue": float(hip_inside_cue),
                "stacked_inside_cue": float(stacked_inside_cue),
                "travel_inside_cue": float(travel_inside_cue),
                "curve_sign": float(curve_sign),
                "free_leg_side_sign": float(free_leg_side_sign),
                "curve_free_leg_alignment": float(curve_free_leg_alignment),
                "curve_to_free_leg_inside_cue": float(curve_to_free_leg_inside_cue),
                "curve_to_free_leg_outside_cue": float(curve_to_free_leg_outside_cue),
                "timing_to_takeoff": int(max_frame - frame),
                "timing_to_anchor": int(anchor_frame - frame),
                "anchor_frame": int(anchor_frame),
                "anchor_source": anchor_source,
                "takeoff_foot": takeoff_foot,
                "takeoff_foot_source": takeoff_source,
                "takeoff_foot_confidence_used": float(takeoff_confidence),
                "toe_pick_anchor_frame": None if toe_anchor is None else int(toe_anchor["frame"]),
                "toe_pick_anchor_score": None if toe_anchor is None else float(toe_anchor["score"]),
            }
        )

    smooth_prob = _moving_average_1d(
        np.asarray([row["inside_probability"] for row in rows], dtype=np.float64),
        int(args.prob_smooth_frames),
    )
    for row, prob in zip(rows, smooth_prob.tolist()):
        row["inside_probability_raw"] = float(row["inside_probability"])
        row["inside_probability"] = float(prob)
        row["outside_probability"] = float(1.0 - prob)
        row["confidence"] = float(abs(prob - 0.5) * 2.0)
        timing_to_anchor = abs(int(row["anchor_frame"]) - int(row["frame"]))
        row["selection_confidence"] = float(max(0.0, row["confidence"] * (1.0 - 0.12 * min(timing_to_anchor, 4))))

    rows.sort(key=lambda row: row["selection_confidence"], reverse=True)
    return rows


def _classify(best: Dict[str, Any], phase: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    inside_probability = float(best["inside_probability"])
    if inside_probability >= float(args.yes_threshold):
        edge_type: Optional[str] = "inside"
    elif inside_probability <= float(args.no_threshold):
        edge_type = "outside"
    else:
        edge_type = None

    return {
        "value": edge_type,
        "confidence": float(best["confidence"]),
        "inside_probability": inside_probability,
        "outside_probability": 1.0 - inside_probability,
        "takeoff_foot": str(best["takeoff_foot"]),
        "takeoff_foot_confidence": float(best["takeoff_foot_confidence_used"]),
        "edge_frame": int(best["frame"]),
        "takeoff_frame": int(phase["takeoff_frame"]),
        "landing_frame": int(phase["landing_frame"]),
        "best_features": {
            "ankle_blade_lat_mm": float(best["ankle_blade_lat_mm"]),
            "knee_blade_lat_mm": float(best["knee_blade_lat_mm"]),
            "knee_minus_ankle_lat_mm": float(best["knee_minus_ankle_lat_mm"]),
            "hip_blade_lat_mm": float(best["hip_blade_lat_mm"]),
            "hip_minus_ankle_lat_mm": float(best["hip_minus_ankle_lat_mm"]),
            "hip_travel_lat_mm": float(best["hip_travel_lat_mm"]),
            "free_blade_lat_mm": float(best["free_blade_lat_mm"]),
            "free_travel_lat_mm": float(best["free_travel_lat_mm"]),
            "foot_roll_deg": float(best["foot_roll_deg"]),
            "ankle_inversion_deg": float(best["ankle_inversion_deg"]),
            "ankle_inside_cue": float(best["ankle_inside_cue"]),
            "ankle_angle_inside_cue": float(best["ankle_angle_inside_cue"]),
            "foot_roll_inside_cue": float(best["foot_roll_inside_cue"]),
            "knee_inside_cue": float(best["knee_inside_cue"]),
            "knee_outside_cue": float(best["knee_outside_cue"]),
            "hip_inside_cue": float(best["hip_inside_cue"]),
            "stacked_inside_cue": float(best["stacked_inside_cue"]),
            "travel_inside_cue": float(best["travel_inside_cue"]),
            "curve_sign": float(best["curve_sign"]),
            "free_leg_side_sign": float(best["free_leg_side_sign"]),
            "curve_free_leg_alignment": float(best["curve_free_leg_alignment"]),
            "curve_to_free_leg_inside_cue": float(best["curve_to_free_leg_inside_cue"]),
            "curve_to_free_leg_outside_cue": float(best["curve_to_free_leg_outside_cue"]),
            "inside_probability_raw": float(best["inside_probability_raw"]),
            "timing_to_takeoff": int(best["timing_to_takeoff"]),
            "timing_to_anchor": int(best["timing_to_anchor"]),
            "anchor_frame": int(best["anchor_frame"]),
            "anchor_source": str(best["anchor_source"]),
            "takeoff_foot_source": str(best["takeoff_foot_source"]),
            "takeoff_foot_confidence_used": float(best["takeoff_foot_confidence_used"]),
            "toe_pick_anchor_frame": (
                None if best["toe_pick_anchor_frame"] is None else int(best["toe_pick_anchor_frame"])
            ),
            "toe_pick_anchor_score": (
                None if best["toe_pick_anchor_score"] is None else float(best["toe_pick_anchor_score"])
            ),
            "edge_score_logit": float(best["edge_score_logit"]),
        },
    }


def _run_one(path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    loaded = _load_markers(path, qtm_parts_mode=getattr(args, "qtm_parts_mode", "merge"))
    markers = loaded["markers"]
    plane = _infer_ground_frame(markers)
    phase = _phase_from_geometry(markers, plane)
    candidates = _edge_candidates(markers, phase, args)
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
            "Edge type is scored on the takeoff blade, not the toe-pick assist foot.",
            "The strongest cue family is blade-relative lean around takeoff, especially ankle roll and knee-over-blade behavior.",
            "Behind-view frontal-plane proxies are computed from standard lower-body markers instead of direct blade markers.",
            "A short smoothing window is applied to marker trajectories and per-frame edge probabilities to reduce skate-boot marker jitter.",
            "A secondary cue checks whether the entry curve runs toward the free leg or away from it.",
            "This is a first-pass geometry detector, so uncertain outputs should be expected on ambiguous clips.",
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
        payload = _run_one(path, args)
        out_json = args.out_dir / f"{_stable_name(path)}_edge_type.json"
        out_json.write_text(json.dumps(payload, indent=2))
        summary.append(
            {
                "input": str(path),
                "edge_type": payload["decision"]["value"],
                "confidence": payload["decision"]["confidence"],
                "inside_probability": payload["decision"]["inside_probability"],
                "takeoff_foot": payload["decision"]["takeoff_foot"],
                "frame": payload["decision"]["edge_frame"],
                "takeoff_frame": payload["decision"]["takeoff_frame"],
            }
        )
        print(
            f"{path.name}: edge_type={payload['decision']['value']} "
            f"conf={payload['decision']['confidence']:.3f} "
            f"inside_prob={payload['decision']['inside_probability']:.3f} "
            f"takeoff_foot={payload['decision']['takeoff_foot']} "
            f"frame={payload['decision']['edge_frame']}"
        )

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
