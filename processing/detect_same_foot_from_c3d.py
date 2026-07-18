#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

try:
    from detect_toe_pick_from_c3d import (
        ANKLE_ALIASES,
        HEEL_ALIASES,
        REPO_ROOT,
        TOE_ALIASES,
        _toe_pick_candidates,
        _clip01,
        _get_marker,
        _infer_ground_frame,
        _iter_input_files,
        _load_markers,
        _phase_from_geometry,
        _project_to_plane,
        _stable_name,
        _support_foot,
    )
except ModuleNotFoundError:
    from processing.detect_toe_pick_from_c3d import (
        ANKLE_ALIASES,
        HEEL_ALIASES,
        REPO_ROOT,
        TOE_ALIASES,
        _toe_pick_candidates,
        _clip01,
        _get_marker,
        _infer_ground_frame,
        _iter_input_files,
        _load_markers,
        _phase_from_geometry,
        _project_to_plane,
        _stable_name,
        _support_foot,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Detect whether a jump is same-foot or different-foot by comparing the "
            "takeoff support foot to the landing support foot in 3D mocap."
        )
    )
    ap.add_argument("inputs", nargs="+", help="One or more .c3d files, JSON exports, or directories.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "processing" / "same_foot_outputs",
        help="Directory for JSON reports.",
    )
    ap.add_argument(
        "--window-post",
        type=int,
        default=10,
        help="Frames after landing to search for the clearest landing-foot cue.",
    )
    ap.add_argument(
        "--signal-smooth-frames",
        type=int,
        default=5,
        help="Centered smoothing window for foot-support trajectories.",
    )
    ap.add_argument(
        "--yes-threshold",
        type=float,
        default=0.60,
        help="Minimum same-foot probability for a same-foot decision.",
    )
    ap.add_argument(
        "--no-threshold",
        type=float,
        default=0.40,
        help="Maximum same-foot probability for a different-foot decision.",
    )
    return ap.parse_args()


TOE_PICK_AUX_ARGS = SimpleNamespace(
    window_pre=8,
    window_post=2,
    contact_mm=20.0,
    contact_mm_soft=30.0,
    max_candidate_toe_gap_mm=45.0,
    heel_lift_mm=35.0,
    heel_lift_mm_soft=25.0,
    other_unload_mm=25.0,
    yes_threshold=0.62,
    no_threshold=0.42,
)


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


def _window_mean(values: np.ndarray, start: int, stop: int) -> float:
    if len(values) == 0:
        return 0.0
    start = max(0, min(int(start), len(values) - 1))
    stop = max(start, min(int(stop), len(values) - 1))
    return float(np.mean(values[start : stop + 1]))


def _window_extreme(values: np.ndarray, start: int, stop: int, mode: str) -> float:
    if len(values) == 0:
        return 0.0
    start = max(0, min(int(start), len(values) - 1))
    stop = max(start, min(int(stop), len(values) - 1))
    window = values[start : stop + 1]
    if len(window) == 0:
        return 0.0
    if mode == "min":
        return float(np.min(window))
    return float(np.max(window))


def _contact_gap_series(phase: Dict[str, Any], side: str) -> np.ndarray:
    toe = np.asarray(phase[f"toe_{side.lower()}"], dtype=np.float64)
    heel = np.asarray(phase[f"heel_{side.lower()}"], dtype=np.float64)
    base = float(phase[f"base_{side.lower()}"])
    return np.minimum(toe, heel) - base


def _contact_ratio(contact_gap: np.ndarray, start: int, stop: int, threshold_mm: float) -> float:
    if len(contact_gap) == 0:
        return 0.0
    start = max(0, min(int(start), len(contact_gap) - 1))
    stop = max(start, min(int(stop), len(contact_gap) - 1))
    window = contact_gap[start : stop + 1]
    if len(window) == 0:
        return 0.0
    return float(np.mean(window <= float(threshold_mm)))


def _first_strong_support_frame(
    support_l: np.ndarray,
    support_r: np.ndarray,
    contact_l: np.ndarray,
    contact_r: np.ndarray,
    side: str,
    start: int,
    stop: int,
    margin_threshold_mm: float = 8.0,
    contact_threshold_mm: float = 28.0,
) -> int | None:
    if len(support_l) == 0:
        return None
    start = max(0, min(int(start), len(support_l) - 1))
    stop = max(start, min(int(stop), len(support_l) - 1))
    for frame in range(start, stop + 1):
        frames = range(frame, min(stop, frame + 1) + 1)
        good = 0
        for idx in frames:
            l = float(support_l[idx])
            r = float(support_r[idx])
            margin = abs(r - l)
            dominant = "L" if l <= r else "R"
            contact_gap = float(contact_l[idx] if side == "L" else contact_r[idx])
            if dominant == side and margin >= margin_threshold_mm and contact_gap <= contact_threshold_mm:
                good += 1
        if good >= len(list(frames)):
            return int(frame)
    return None


def _foot_event_features(
    phase: Dict[str, Any],
    best: Dict[str, Any],
    jump_takeoff_foot: str,
    takeoff_resolution: Dict[str, Any] | None,
    args: argparse.Namespace,
) -> Dict[str, float]:
    smooth = max(1, int(args.signal_smooth_frames))
    support_l = _moving_average_1d(np.asarray(phase["support_l"], dtype=np.float64), smooth)
    support_r = _moving_average_1d(np.asarray(phase["support_r"], dtype=np.float64), smooth)
    contact_l = _moving_average_1d(_contact_gap_series(phase, "L"), smooth)
    contact_r = _moving_average_1d(_contact_gap_series(phase, "R"), smooth)
    vel_l = np.gradient(contact_l)
    vel_r = np.gradient(contact_r)
    acc_l = np.gradient(vel_l)
    acc_r = np.gradient(vel_r)

    frames = len(contact_l)
    takeoff = max(0, min(int(phase["takeoff_frame"]), frames - 1))
    landing = max(0, min(int(phase["landing_frame"]), frames - 1))
    pre_start = max(0, takeoff - 4)
    pre_stop = max(pre_start, takeoff - 1)
    post_start = min(frames - 1, landing + 1)
    post_stop = min(frames - 1, landing + max(3, int(args.window_post)))
    stable_stop = min(frames - 1, landing + 5)

    stable_l = _first_strong_support_frame(support_l, support_r, contact_l, contact_r, "L", post_start, stable_stop)
    stable_r = _first_strong_support_frame(support_l, support_r, contact_l, contact_r, "R", post_start, stable_stop)
    if stable_l is None and stable_r is None:
        stable_side = ""
        stable_delay = float(args.window_post) + 1.0
    elif stable_r is None or (stable_l is not None and stable_l <= stable_r):
        stable_side = "L"
        stable_delay = float(stable_l - post_start) if stable_l is not None else float(args.window_post) + 1.0
    else:
        stable_side = "R"
        stable_delay = float(stable_r - post_start)

    toe_pick_foot = (takeoff_resolution or {}).get("toe_pick_foot")
    landing_foot = str(best["landing_foot"])
    other_foot = _opposite_foot(jump_takeoff_foot) if jump_takeoff_foot in {"L", "R"} else ""
    jump_contact = contact_l if jump_takeoff_foot == "L" else contact_r
    other_contact = contact_r if jump_takeoff_foot == "L" else contact_l
    jump_vel = vel_l if jump_takeoff_foot == "L" else vel_r
    other_vel = vel_r if jump_takeoff_foot == "L" else vel_l
    jump_acc = acc_l if jump_takeoff_foot == "L" else acc_r
    other_acc = acc_r if jump_takeoff_foot == "L" else acc_l

    left_delay = float(stable_l - post_start) if stable_l is not None else float(args.window_post) + 1.0
    right_delay = float(stable_r - post_start) if stable_r is not None else float(args.window_post) + 1.0
    event_features = {
        "takeoff_left_contact_ratio": _contact_ratio(contact_l, pre_start, pre_stop, 30.0),
        "takeoff_right_contact_ratio": _contact_ratio(contact_r, pre_start, pre_stop, 30.0),
        "takeoff_left_contact_gap_mm": _window_mean(contact_l, pre_start, pre_stop),
        "takeoff_right_contact_gap_mm": _window_mean(contact_r, pre_start, pre_stop),
        "takeoff_left_down_vel_peak": max(0.0, -_window_extreme(vel_l, pre_start, takeoff, "min")),
        "takeoff_right_down_vel_peak": max(0.0, -_window_extreme(vel_r, pre_start, takeoff, "min")),
        "takeoff_left_down_acc_peak": max(0.0, -_window_extreme(acc_l, pre_start, takeoff, "min")),
        "takeoff_right_down_acc_peak": max(0.0, -_window_extreme(acc_r, pre_start, takeoff, "min")),
        "landing_left_contact_ratio": _contact_ratio(contact_l, post_start, post_stop, 30.0),
        "landing_right_contact_ratio": _contact_ratio(contact_r, post_start, post_stop, 30.0),
        "landing_left_contact_gap_mm": _window_mean(contact_l, post_start, post_stop),
        "landing_right_contact_gap_mm": _window_mean(contact_r, post_start, post_stop),
        "landing_left_up_vel_peak": max(0.0, _window_extreme(vel_l, landing, post_stop, "max")),
        "landing_right_up_vel_peak": max(0.0, _window_extreme(vel_r, landing, post_stop, "max")),
        "landing_left_up_acc_peak": max(0.0, _window_extreme(acc_l, landing, post_stop, "max")),
        "landing_right_up_acc_peak": max(0.0, _window_extreme(acc_r, landing, post_stop, "max")),
        "stable_landing_left_delay_frames": left_delay,
        "stable_landing_right_delay_frames": right_delay,
        "stable_landing_same_takeoff": 1.0 if stable_side in {"L", "R"} and stable_side == jump_takeoff_foot else 0.0,
        "stable_landing_diff_takeoff": 1.0 if stable_side in {"L", "R"} and jump_takeoff_foot in {"L", "R"} and stable_side != jump_takeoff_foot else 0.0,
        "stable_landing_same_best": 1.0 if stable_side in {"L", "R"} and stable_side == landing_foot else 0.0,
        "stable_landing_same_toepick": 1.0 if stable_side in {"L", "R"} and stable_side == toe_pick_foot else 0.0,
    }

    if jump_takeoff_foot in {"L", "R"}:
        event_features.update(
            {
                "takeoff_jump_contact_ratio": _contact_ratio(jump_contact, pre_start, pre_stop, 30.0),
                "takeoff_other_contact_ratio": _contact_ratio(other_contact, pre_start, pre_stop, 30.0),
                "takeoff_jump_contact_gap_mm": _window_mean(jump_contact, pre_start, pre_stop),
                "takeoff_other_contact_gap_mm": _window_mean(other_contact, pre_start, pre_stop),
                "takeoff_jump_down_vel_peak": max(0.0, -_window_extreme(jump_vel, pre_start, takeoff, "min")),
                "takeoff_other_down_vel_peak": max(0.0, -_window_extreme(other_vel, pre_start, takeoff, "min")),
                "takeoff_jump_down_acc_peak": max(0.0, -_window_extreme(jump_acc, pre_start, takeoff, "min")),
                "takeoff_other_down_acc_peak": max(0.0, -_window_extreme(other_acc, pre_start, takeoff, "min")),
                "landing_jump_contact_ratio": _contact_ratio(jump_contact, post_start, post_stop, 30.0),
                "landing_other_contact_ratio": _contact_ratio(other_contact, post_start, post_stop, 30.0),
                "landing_jump_contact_gap_mm": _window_mean(jump_contact, post_start, post_stop),
                "landing_other_contact_gap_mm": _window_mean(other_contact, post_start, post_stop),
                "takeoff_contact_ratio_margin": _contact_ratio(jump_contact, pre_start, pre_stop, 30.0)
                - _contact_ratio(other_contact, pre_start, pre_stop, 30.0),
                "landing_contact_ratio_margin": _contact_ratio(jump_contact, post_start, post_stop, 30.0)
                - _contact_ratio(other_contact, post_start, post_stop, 30.0),
                "takeoff_contact_gap_margin_mm": _window_mean(other_contact, pre_start, pre_stop)
                - _window_mean(jump_contact, pre_start, pre_stop),
                "landing_contact_gap_margin_mm": _window_mean(other_contact, post_start, post_stop)
                - _window_mean(jump_contact, post_start, post_stop),
                "takeoff_down_vel_margin": max(0.0, -_window_extreme(jump_vel, pre_start, takeoff, "min"))
                - max(0.0, -_window_extreme(other_vel, pre_start, takeoff, "min")),
                "takeoff_down_acc_margin": max(0.0, -_window_extreme(jump_acc, pre_start, takeoff, "min"))
                - max(0.0, -_window_extreme(other_acc, pre_start, takeoff, "min")),
                "landing_same_takeoff_window_ratio": _contact_ratio(jump_contact, post_start, post_stop, 30.0),
                "landing_other_window_ratio": _contact_ratio(other_contact, post_start, post_stop, 30.0),
                "stable_landing_side_known": 1.0 if stable_side in {"L", "R"} else 0.0,
                "stable_landing_delay_frames": stable_delay,
                "landing_vote_same_takeoff": 1.0 if landing_foot == jump_takeoff_foot else 0.0,
                "landing_vote_diff_takeoff": 1.0 if landing_foot in {"L", "R"} and landing_foot != jump_takeoff_foot else 0.0,
            }
        )
    else:
        for key in [
            "takeoff_jump_contact_ratio",
            "takeoff_other_contact_ratio",
            "takeoff_jump_contact_gap_mm",
            "takeoff_other_contact_gap_mm",
            "takeoff_jump_down_vel_peak",
            "takeoff_other_down_vel_peak",
            "takeoff_jump_down_acc_peak",
            "takeoff_other_down_acc_peak",
            "landing_jump_contact_ratio",
            "landing_other_contact_ratio",
            "landing_jump_contact_gap_mm",
            "landing_other_contact_gap_mm",
            "takeoff_contact_ratio_margin",
            "landing_contact_ratio_margin",
            "takeoff_contact_gap_margin_mm",
            "landing_contact_gap_margin_mm",
            "takeoff_down_vel_margin",
            "takeoff_down_acc_margin",
            "landing_same_takeoff_window_ratio",
            "landing_other_window_ratio",
            "stable_landing_side_known",
            "stable_landing_delay_frames",
            "landing_vote_same_takeoff",
            "landing_vote_diff_takeoff",
        ]:
            event_features[key] = 0.0

    if toe_pick_foot in {"L", "R"} and other_foot in {"L", "R"}:
        event_features["toe_pick_jump_side_matches_other"] = 1.0 if toe_pick_foot == other_foot else 0.0
    else:
        event_features["toe_pick_jump_side_matches_other"] = 0.0
    return event_features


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


def _opposite_foot(side: str) -> str:
    return "R" if side == "L" else "L"


def _resolve_jump_takeoff_foot(phase: Dict[str, Any]) -> tuple[str, float, str, Dict[str, Any] | None]:
    phase_takeoff_foot, phase_takeoff_confidence, phase_takeoff_source = _resolve_takeoff_foot(phase)
    toe_candidates = _toe_pick_candidates(phase, TOE_PICK_AUX_ARGS)
    if not toe_candidates:
        return phase_takeoff_foot, phase_takeoff_confidence, phase_takeoff_source, None

    best_toe_candidate = toe_candidates[0]
    toe_pick_score = float(best_toe_candidate["score"])
    toe_pick_foot = str(best_toe_candidate["side"])
    resolution = {
        "toe_pick_detected": bool(toe_pick_score >= float(TOE_PICK_AUX_ARGS.yes_threshold)),
        "toe_pick_score": toe_pick_score,
        "toe_pick_foot": toe_pick_foot,
        "phase_takeoff_foot": phase_takeoff_foot,
    }
    if toe_pick_score >= float(TOE_PICK_AUX_ARGS.yes_threshold):
        jump_takeoff_foot = _opposite_foot(toe_pick_foot)
        jump_takeoff_confidence = float(np.clip(0.6 * toe_pick_score + 0.4 * phase_takeoff_confidence, 0.0, 1.0))
        return jump_takeoff_foot, jump_takeoff_confidence, "toe_pick_opposite_support", resolution

    return phase_takeoff_foot, phase_takeoff_confidence, phase_takeoff_source, resolution


def _landing_persistence(
    support_l: np.ndarray,
    support_r: np.ndarray,
    landing_foot: str,
    start_frame: int,
    stop_frame: int,
) -> int:
    count = 0
    for frame in range(start_frame, stop_frame + 1):
        support_side, _ = _support_foot(support_l, support_r, frame)
        if support_side == landing_foot:
            count += 1
            continue
        l = float(support_l[frame])
        r = float(support_r[frame])
        dominant = "L" if l <= r else "R"
        if dominant == landing_foot and abs(l - r) >= 6.0:
            count += 1
            continue
        break
    return count


def _landing_candidates(phase: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:
    support_l = _moving_average_1d(np.asarray(phase["support_l"], dtype=np.float64), int(args.signal_smooth_frames))
    support_r = _moving_average_1d(np.asarray(phase["support_r"], dtype=np.float64), int(args.signal_smooth_frames))
    toe_l = _moving_average_1d(np.asarray(phase["toe_l"], dtype=np.float64), int(args.signal_smooth_frames))
    toe_r = _moving_average_1d(np.asarray(phase["toe_r"], dtype=np.float64), int(args.signal_smooth_frames))
    ankle_l = _moving_average_1d(np.asarray(phase["ankle_l"], dtype=np.float64), int(args.signal_smooth_frames))
    ankle_r = _moving_average_1d(np.asarray(phase["ankle_r"], dtype=np.float64), int(args.signal_smooth_frames))

    landing_start = min(int(phase["frames"]) - 2, int(phase["landing_frame"]) + 1)
    landing_end = min(int(phase["frames"]) - 2, landing_start + int(args.window_post))
    rows: List[Dict[str, Any]] = []
    if landing_end < landing_start:
        return rows

    for frame in range(landing_start, landing_end + 1):
        landing_foot, landing_support_conf = _support_foot(support_l, support_r, frame)
        if landing_foot not in {"L", "R"}:
            l = float(support_l[frame])
            r = float(support_r[frame])
            landing_foot = "L" if l <= r else "R"
            landing_support_conf = _clip01(abs(l - r) / 16.0) * 0.5
            landing_source = "fallback_support"
        else:
            landing_source = "phase_support"

        other = "R" if landing_foot == "L" else "L"
        landing_support = float(support_l[frame] if landing_foot == "L" else support_r[frame])
        other_support = float(support_r[frame] if landing_foot == "L" else support_l[frame])
        landing_base = float(phase[f"base_{landing_foot.lower()}"])
        landing_contact_gap = landing_support - landing_base
        support_margin = other_support - landing_support
        other_ankle_lift = float(ankle_r[frame] - ankle_l[frame]) if landing_foot == "L" else float(ankle_l[frame] - ankle_r[frame])
        other_toe_lift = float(toe_r[frame] - toe_l[frame]) if landing_foot == "L" else float(toe_l[frame] - toe_r[frame])
        persistence = _landing_persistence(support_l, support_r, landing_foot, frame, landing_end)
        margin_score = _clip01((support_margin - 8.0) / 50.0)
        contact_score = _clip01((30.0 - landing_contact_gap) / 30.0)
        free_support_score = _clip01((other_support - landing_support - 25.0) / 80.0)
        ankle_lift_score = _clip01((other_ankle_lift - 20.0) / 120.0)
        toe_lift_score = _clip01((other_toe_lift - 20.0) / 120.0)
        persistence_score = _clip01((persistence - 1.0) / 4.0)
        timing_score = 1.0 - min(frame - landing_start, max(1, int(args.window_post))) / max(1.0, float(args.window_post))

        score = (
            0.32 * margin_score
            + 0.22 * contact_score
            + 0.20 * persistence_score
            + 0.14 * free_support_score
            + 0.07 * ankle_lift_score
            + 0.03 * toe_lift_score
            + 0.02 * timing_score
        )
        if landing_contact_gap > 45.0:
            score -= 0.20 * _clip01((landing_contact_gap - 45.0) / 45.0)

        rows.append(
            {
                "frame": int(frame),
                "landing_foot": landing_foot,
                "landing_foot_source": landing_source,
                "landing_foot_confidence_used": float(landing_support_conf),
                "score": float(_clip01(score)),
                "support_margin_mm": float(support_margin),
                "landing_contact_gap_mm": float(landing_contact_gap),
                "other_support_gap_mm": float(other_support - landing_support),
                "other_ankle_lift_mm": float(other_ankle_lift),
                "other_toe_lift_mm": float(other_toe_lift),
                "persistence_frames": int(persistence),
                "timing_from_landing": int(frame - landing_start),
                "timing_score": float(timing_score),
            }
        )

    rows.sort(key=lambda row: (row["score"], row["landing_foot_confidence_used"]), reverse=True)
    return rows


def _entry_geometry(phase: Dict[str, Any]) -> Dict[str, float]:
    takeoff = max(2, int(phase["takeoff_frame"]) - 2)
    normal = phase["normal"]
    hip_xy = _project_to_plane(phase["hip_xyz"], normal)
    left_mid_xy = 0.5 * (_project_to_plane(phase["toe_l_xyz"], normal) + _project_to_plane(phase["heel_l_xyz"], normal))
    right_mid_xy = 0.5 * (_project_to_plane(phase["toe_r_xyz"], normal) + _project_to_plane(phase["heel_r_xyz"], normal))

    vel = hip_xy[takeoff] - hip_xy[max(0, takeoff - 4)]
    vel_norm = float(np.linalg.norm(vel))
    if vel_norm < 1e-6:
        travel = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        travel = vel / vel_norm
    lateral = np.cross(normal.astype(np.float64), travel.astype(np.float64))
    lateral_norm = float(np.linalg.norm(lateral))
    if lateral_norm > 1e-6:
        lateral = lateral / lateral_norm

    feet_vec = right_mid_xy[takeoff] - left_mid_xy[takeoff]
    foot_sep = float(np.linalg.norm(feet_vec))
    fore_aft = abs(float(np.dot(feet_vec, travel)))
    lateral_open = abs(float(np.dot(feet_vec, lateral)))
    close_score = _clip01((220.0 - foot_sep) / 140.0)
    cross_score = close_score * _clip01((fore_aft - lateral_open + 20.0) / 120.0)
    open_score = _clip01((lateral_open - fore_aft + 10.0) / 120.0) * _clip01((foot_sep - 120.0) / 180.0)
    return {
        "entry_foot_separation_mm": foot_sep,
        "entry_fore_aft_overlap_mm": fore_aft,
        "entry_lateral_open_mm": lateral_open,
        "entry_cross_score": cross_score,
        "entry_open_score": open_score,
    }


def _classify(
    best: Dict[str, Any],
    phase: Dict[str, Any],
    jump_takeoff_foot: str,
    jump_takeoff_confidence: float,
    jump_takeoff_source: str,
    takeoff_resolution: Dict[str, Any] | None,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    landing_foot = str(best["landing_foot"])
    landing_confidence = float(best["landing_foot_confidence_used"])
    entry = _entry_geometry(phase)
    event_features = _foot_event_features(phase, best, jump_takeoff_foot, takeoff_resolution, args)
    toe_pick_detected = bool((takeoff_resolution or {}).get("toe_pick_detected", False))
    toe_pick_score = float((takeoff_resolution or {}).get("toe_pick_score", 0.0))
    toe_pick_foot = (takeoff_resolution or {}).get("toe_pick_foot")
    toe_pick_usable = toe_pick_detected and toe_pick_foot in {"L", "R"}

    same_evidence = 0.0
    diff_evidence = 0.0
    evidence_source = "edge_support_relation"

    if toe_pick_usable:
        evidence_source = "toe_pick_vs_landing"
        if toe_pick_foot == landing_foot:
            diff_evidence += 0.62
        else:
            same_evidence += 0.62
        same_evidence += 0.20 * float(entry["entry_cross_score"])
        diff_evidence += 0.20 * float(entry["entry_open_score"])
    else:
        if landing_foot == jump_takeoff_foot:
            same_evidence += 0.72
        else:
            diff_evidence += 0.72
        same_evidence += 0.10 * float(entry["entry_cross_score"])
        diff_evidence += 0.10 * float(entry["entry_open_score"])

    same_evidence += 0.10 * float(event_features["stable_landing_same_takeoff"])
    diff_evidence += 0.10 * float(event_features["stable_landing_diff_takeoff"])
    same_evidence += 0.08 * max(0.0, float(event_features["landing_contact_ratio_margin"]))
    diff_evidence += 0.08 * max(0.0, -float(event_features["landing_contact_ratio_margin"]))
    same_evidence += 0.05 * max(0.0, float(event_features["takeoff_contact_ratio_margin"]))
    diff_evidence += 0.05 * max(0.0, -float(event_features["takeoff_contact_ratio_margin"]))

    same_evidence += 0.10 * float(best["score"])
    diff_evidence += 0.10 * (1.0 - float(best["score"]))
    pair_confidence = float(np.clip(0.45 * best["score"] + 0.25 * landing_confidence + 0.15 * jump_takeoff_confidence + 0.15 * max(entry["entry_cross_score"], entry["entry_open_score"]), 0.0, 1.0))
    evidence_gap = float(np.clip(same_evidence - diff_evidence, -1.0, 1.0))
    same_foot_probability = float(np.clip(0.5 + 0.5 * evidence_gap * pair_confidence, 0.0, 1.0))
    confidence = abs(same_foot_probability - 0.5) * 2.0

    if same_foot_probability >= float(args.yes_threshold):
        value: Optional[str] = "same_foot"
    elif same_foot_probability <= float(args.no_threshold):
        value = "different_foot"
    else:
        value = None

    return {
        "value": value,
        "confidence": float(confidence),
        "same_foot_probability": float(same_foot_probability),
        "different_foot_probability": float(1.0 - same_foot_probability),
        "jump_takeoff_foot": jump_takeoff_foot,
        "jump_takeoff_foot_confidence": float(jump_takeoff_confidence),
        "jump_takeoff_foot_source": jump_takeoff_source,
        "landing_foot": landing_foot,
        "landing_foot_confidence": landing_confidence,
        "landing_foot_source": str(best["landing_foot_source"]),
        "landing_frame": int(best["frame"]),
        "airborne_end_frame": int(phase["landing_frame"]),
        "takeoff_frame": int(phase["takeoff_frame"]),
        "takeoff_resolution": takeoff_resolution,
        "evidence_source": evidence_source,
        "best_features": {
            "support_margin_mm": float(best["support_margin_mm"]),
            "landing_contact_gap_mm": float(best["landing_contact_gap_mm"]),
            "other_support_gap_mm": float(best["other_support_gap_mm"]),
            "other_ankle_lift_mm": float(best["other_ankle_lift_mm"]),
            "other_toe_lift_mm": float(best["other_toe_lift_mm"]),
            "persistence_frames": int(best["persistence_frames"]),
            "timing_from_landing": int(best["timing_from_landing"]),
            "timing_score": float(best["timing_score"]),
            "landing_score": float(best["score"]),
            "entry_foot_separation_mm": float(entry["entry_foot_separation_mm"]),
            "entry_fore_aft_overlap_mm": float(entry["entry_fore_aft_overlap_mm"]),
            "entry_lateral_open_mm": float(entry["entry_lateral_open_mm"]),
            "entry_cross_score": float(entry["entry_cross_score"]),
            "entry_open_score": float(entry["entry_open_score"]),
            "toe_pick_usable": bool(toe_pick_usable),
            "same_evidence": float(same_evidence),
            "different_evidence": float(diff_evidence),
            **{key: float(value) for key, value in event_features.items()},
        },
    }


def _run_one(path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    loaded = _load_markers(path, qtm_parts_mode=getattr(args, "qtm_parts_mode", "merge"))
    markers = loaded["markers"]
    plane = _infer_ground_frame(markers)
    phase = _phase_from_geometry(markers, plane)
    jump_takeoff_foot, jump_takeoff_confidence, jump_takeoff_source, takeoff_resolution = _resolve_jump_takeoff_foot(phase)
    candidates = _landing_candidates(phase, args)
    if not candidates:
        raise ValueError("No landing-foot candidates could be scored after landing.")
    best = candidates[0]
    result = _classify(
        best,
        phase,
        jump_takeoff_foot,
        jump_takeoff_confidence,
        jump_takeoff_source,
        takeoff_resolution,
        args,
    )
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
            "Same-foot vs different-foot is determined from jump takeoff foot and landing support foot, not jump name.",
            "For toe jumps, the detector uses the opposite of the toe-pick foot as the true jump takeoff foot.",
            "For edge jumps, the detector reuses the shared jump-phase support logic used in the other detectors.",
            "The landing foot is scored just after airborne ends using support asymmetry, contact persistence, and free-foot lift.",
            "3D mocap coordinates are already view-invariant, so no single camera angle is required for the decision itself.",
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
                    "same_foot_type": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"{path.name}: ERROR {type(exc).__name__}: {exc}")
            continue

        out_json = args.out_dir / f"{_stable_name(path)}_same_foot.json"
        out_json.write_text(json.dumps(payload, indent=2))
        summary.append(
            {
                "input": str(path),
                "same_foot_type": payload["decision"]["value"],
                "confidence": payload["decision"]["confidence"],
                "same_foot_probability": payload["decision"]["same_foot_probability"],
                "jump_takeoff_foot": payload["decision"]["jump_takeoff_foot"],
                "landing_foot": payload["decision"]["landing_foot"],
                "landing_frame": payload["decision"]["landing_frame"],
                "takeoff_frame": payload["decision"]["takeoff_frame"],
            }
        )
        print(
            f"{path.name}: type={payload['decision']['value']} "
            f"conf={payload['decision']['confidence']:.3f} "
            f"same_prob={payload['decision']['same_foot_probability']:.3f} "
            f"takeoff={payload['decision']['jump_takeoff_foot']} "
            f"landing={payload['decision']['landing_foot']} "
            f"landing_frame={payload['decision']['landing_frame']}"
        )

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
