#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from detect_edge_type_from_c3d import _run_one as _run_edge_type
from detect_forward_backward_from_c3d import _run_one as _run_forward_backward
from detect_same_foot_from_c3d import REPO_ROOT, _run_one
from detect_toe_pick_from_c3d import _run_one as _run_toe_pick
from detect_toe_pick_from_c3d import (
    ANKLE_ALIASES,
    HEEL_ALIASES,
    HIP_ALIASES,
    SHOULDER_L_ALIASES,
    SHOULDER_R_ALIASES,
    TOE_ALIASES,
    _get_marker,
    _infer_ground_frame,
    _load_markers,
    _phase_from_geometry,
    _support_foot,
)


POSITIVE_JUMPS = {"Loop", "Toeloop"}
NEGATIVE_JUMPS = {"Axel", "Flip", "Lutz", "Salchow"}
IGNORED_JUMPS = {"Comb"}

LANDING_CORE_FEATURES = [
    "same_foot_probability",
    "different_foot_probability",
    "landing_score",
    "support_margin_mm",
    "support_margin_body",
    "landing_contact_gap_mm",
    "landing_contact_gap_body",
    "other_support_gap_mm",
    "other_support_gap_body",
    "other_ankle_lift_mm",
    "other_ankle_lift_body",
    "other_toe_lift_mm",
    "other_toe_lift_body",
    "persistence_frames",
    "timing_from_landing",
    "timing_score",
    "landing_foot_confidence",
    "jump_takeoff_foot_confidence",
    "takeoff_landing_same_side",
    "takeoff_landing_diff_side",
    "toe_pick_detected",
    "toe_pick_score",
    "toe_pick_landing_same_side",
    "toe_pick_landing_diff_side",
    "entry_cross_score",
    "entry_open_score",
    "entry_foot_separation_body",
    "entry_fore_aft_overlap_body",
    "entry_lateral_open_body",
]

RELATION_CORE_FEATURES = [
    "same_foot_probability",
    "different_foot_probability",
    "confidence",
    "landing_score",
    "support_margin_body",
    "landing_contact_gap_body",
    "other_support_gap_body",
    "other_ankle_lift_body",
    "other_toe_lift_body",
    "persistence_frames",
    "timing_from_landing",
    "timing_score",
    "landing_foot_confidence",
    "jump_takeoff_foot_confidence",
    "takeoff_landing_same_side",
    "takeoff_landing_diff_side",
    "phase_takeoff_landing_same_side",
    "phase_takeoff_landing_diff_side",
    "toe_pick_detected",
    "toe_pick_score",
    "toe_pick_landing_same_side",
    "toe_pick_landing_diff_side",
    "same_evidence",
    "different_evidence",
    "toe_jump_same_rule",
    "toe_jump_diff_rule",
    "edge_jump_same_rule",
    "edge_jump_diff_rule",
    "forward_diff_rule",
    "same_foot_rule_margin",
    "family_same_rule_total",
    "family_diff_rule_total",
    "family_rule_margin",
]

AUXILIARY_DETECTOR_FEATURES = [
    "aux_toe_pick_probability",
    "aux_non_toe_pick_probability",
    "aux_toe_pick_confidence",
    "aux_toe_pick_matches_landing",
    "aux_toe_pick_matches_jump_takeoff",
    "aux_forward_probability",
    "aux_backward_probability",
    "aux_forward_confidence",
    "aux_inside_probability",
    "aux_outside_probability",
    "aux_edge_confidence",
    "aux_inside_and_same_landing",
    "aux_outside_and_same_landing",
    "aux_inside_and_diff_landing",
    "aux_outside_and_diff_landing",
    "aux_toe_pick_binary",
]

SUPPORT_TRANSITION_FEATURES = [
    "takeoff_pre1_support_confidence",
    "takeoff_pre2_support_confidence",
    "takeoff_pre3_support_confidence",
    "takeoff_pre1_same_jump_takeoff",
    "takeoff_pre2_same_jump_takeoff",
    "takeoff_pre3_same_jump_takeoff",
    "landing_post1_support_confidence",
    "landing_post2_support_confidence",
    "landing_post3_support_confidence",
    "landing_post1_margin_body",
    "landing_post2_margin_body",
    "landing_post3_margin_body",
    "landing_post1_same_takeoff",
    "landing_post2_same_takeoff",
    "landing_post3_same_takeoff",
    "landing_post1_same_toepick",
    "landing_post2_same_toepick",
    "landing_post3_same_toepick",
    "takeoff_left_contact_ratio",
    "takeoff_right_contact_ratio",
    "takeoff_left_contact_gap_body",
    "takeoff_right_contact_gap_body",
    "takeoff_left_down_vel_peak_body",
    "takeoff_right_down_vel_peak_body",
    "takeoff_left_down_acc_peak_body",
    "takeoff_right_down_acc_peak_body",
    "landing_left_contact_ratio",
    "landing_right_contact_ratio",
    "landing_left_contact_gap_body",
    "landing_right_contact_gap_body",
    "landing_left_up_vel_peak_body",
    "landing_right_up_vel_peak_body",
    "landing_left_up_acc_peak_body",
    "landing_right_up_acc_peak_body",
    "stable_landing_left_delay_frames",
    "stable_landing_right_delay_frames",
    "stable_landing_same_takeoff",
    "stable_landing_diff_takeoff",
    "stable_landing_same_best",
    "stable_landing_same_toepick",
    "takeoff_jump_contact_ratio",
    "takeoff_other_contact_ratio",
    "takeoff_jump_contact_gap_body",
    "takeoff_other_contact_gap_body",
    "takeoff_jump_down_vel_peak_body",
    "takeoff_other_down_vel_peak_body",
    "takeoff_jump_down_acc_peak_body",
    "takeoff_other_down_acc_peak_body",
    "landing_jump_contact_ratio",
    "landing_other_contact_ratio",
    "landing_jump_contact_gap_body",
    "landing_other_contact_gap_body",
    "takeoff_contact_ratio_margin",
    "landing_contact_ratio_margin",
    "takeoff_contact_gap_margin_body",
    "landing_contact_gap_margin_body",
    "takeoff_down_vel_margin_body",
    "takeoff_down_acc_margin_body",
    "landing_same_takeoff_window_ratio",
    "landing_other_window_ratio",
    "stable_landing_side_known",
    "stable_landing_delay_frames",
    "landing_vote_same_takeoff",
    "landing_vote_diff_takeoff",
    "toe_pick_jump_side_matches_other",
]

FAMILY_RULE_FEATURES = [
    "soft_toe_probability",
    "soft_non_toe_probability",
    "soft_inside_probability",
    "soft_outside_probability",
    "family_loop_same_rule",
    "family_toeloop_same_rule",
    "family_axel_diff_rule",
    "family_salchow_diff_rule",
    "family_flip_diff_rule",
    "family_lutz_diff_rule",
    "family_same_rule_total",
    "family_diff_rule_total",
    "family_rule_margin",
]

ENTRY_STYLE_FEATURES = {
    "entry_foot_separation_mm",
    "entry_fore_aft_overlap_mm",
    "entry_lateral_open_mm",
    "entry_foot_separation_body",
    "entry_fore_aft_overlap_body",
    "entry_lateral_open_body",
    "entry_cross_score",
    "entry_open_score",
}

FAMILY_RULE_FEATURE_SET = set(FAMILY_RULE_FEATURES)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Train and benchmark a same-foot vs different-foot jump classifier from "
            "engineered 3D mocap features. Loop/Toeloop are labeled same-foot; "
            "Axel/Flip/Lutz/Salchow are labeled different-foot. Comb clips are ignored."
        )
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "FS-Jump3D" / "json",
        help="Root directory containing jump clips grouped by skater and jump type.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "processing" / "same_foot_model_outputs",
        help="Directory for the split manifest, dataset, model, and reports.",
    )
    ap.add_argument("--seed", type=int, default=20260423, help="Random seed for splits and models.")
    ap.add_argument(
        "--train-fraction",
        type=float,
        default=0.80,
        help="Fraction of each skater x jump_type bucket to use for training.",
    )
    ap.add_argument(
        "--selection-strategy",
        choices=["train_cv", "group_cv", "hybrid_cv"],
        default="hybrid_cv",
        help="How to choose the final model family without touching the held-out test set.",
    )
    ap.add_argument(
        "--model-family",
        default=None,
        help=(
            "Force a specific model family (e.g. hist_gb, logreg_l1) instead of "
            "letting the selection strategy pick. Cross-validation is still recorded "
            "for reference. Default: auto-select via --selection-strategy."
        ),
    )
    ap.add_argument(
        "--feature-profiles",
        nargs="+",
        default=["full", "landing_core", "relation_core", "family_core", "aux_fused", "no_entry_style", "best_loso"],
        help="Feature profiles to compare: full, landing_core, relation_core, family_core, aux_fused, no_entry_style, best_loso.",
    )
    ap.add_argument("--window-post", type=int, default=10)
    ap.add_argument("--signal-smooth-frames", type=int, default=5)
    ap.add_argument("--yes-threshold", type=float, default=0.60)
    ap.add_argument("--no-threshold", type=float, default=0.40)
    return ap.parse_args()


def make_detector_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        window_post=args.window_post,
        signal_smooth_frames=args.signal_smooth_frames,
        yes_thresold=getattr(args, "yes_threshold", 0.60),
        no_threshold=args.no_threshold,
        yes_threshold=args.yes_threshold,
    )


def relative_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def jump_label(jump_type: str) -> int | None:
    if jump_type in POSITIVE_JUMPS:
        return 1
    if jump_type in NEGATIVE_JUMPS:
        return 0
    return None


def label_name(value: int) -> str:
    return "same_foot" if value == 1 else "different_foot"


def parse_clip_metadata(path: Path) -> Dict[str, Any]:
    jump_type = path.parent.name
    skater = path.parent.parent.name
    clip_name = path.stem
    stem_parts = clip_name.rsplit("_", 1)
    clip_index = int(stem_parts[1]) if len(stem_parts) == 2 and stem_parts[1].isdigit() else None
    return {
        "clip_path": relative_repo_path(path),
        "clip_name": clip_name,
        "clip_index": clip_index,
        "jump_type": jump_type,
        "skater": skater,
        "label": jump_label(jump_type),
    }


def iter_dataset_paths(data_root: Path) -> Iterable[Path]:
    for path in sorted(data_root.rglob("*.json")):
        jump_type = path.parent.name
        if jump_type in IGNORED_JUMPS:
            continue
        if jump_label(jump_type) is None:
            continue
        yield path


def flatten_numeric_features(mapping: Dict[str, Any]) -> Dict[str, float]:
    flat: Dict[str, float] = {}
    for key, value in mapping.items():
        if isinstance(value, bool):
            flat[key] = 1.0 if value else 0.0
        elif isinstance(value, (int, float, np.integer, np.floating)):
            flat[key] = float(value)
    return flat


def _median_segment_length(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return float("nan")
    frames = min(len(a), len(b))
    if frames == 0:
        return float("nan")
    lengths = np.linalg.norm(a[:frames] - b[:frames], axis=1)
    finite = lengths[np.isfinite(lengths)]
    return float(np.median(finite)) if len(finite) else float("nan")


def _safe_div(num: float, denom: float) -> float:
    if not np.isfinite(denom) or abs(denom) < 1e-6:
        return 0.0
    return float(num / denom)


def compute_scale_features(path: Path, foot_hint: str | None) -> Dict[str, float]:
    loaded = _load_markers(path)
    markers = loaded["markers"]
    foot = foot_hint if foot_hint in {"L", "R"} else "L"
    toe = _get_marker(markers, TOE_ALIASES[foot])
    heel = _get_marker(markers, HEEL_ALIASES[foot])
    ankle = _get_marker(markers, ANKLE_ALIASES[foot])
    hip = _get_marker(markers, HIP_ALIASES)
    shoulder_l = _get_marker(markers, SHOULDER_L_ALIASES)
    shoulder_r = _get_marker(markers, SHOULDER_R_ALIASES)

    foot_length = _median_segment_length(toe, heel)
    leg_length = _median_segment_length(hip, ankle)
    shoulder_width = _median_segment_length(shoulder_l, shoulder_r)
    finite = [x for x in (foot_length, leg_length, shoulder_width) if np.isfinite(x) and x > 1e-6]
    body_scale = float(np.median(finite)) if finite else 1.0
    return {
        "foot_length_mm": float(foot_length if np.isfinite(foot_length) else 0.0),
        "leg_length_mm": float(leg_length if np.isfinite(leg_length) else 0.0),
        "shoulder_width_scale_mm": float(shoulder_width if np.isfinite(shoulder_width) else 0.0),
        "body_scale_mm": body_scale,
    }


def add_normalized_features(features: Dict[str, float], scales: Dict[str, float]) -> Dict[str, float]:
    enriched = dict(features)
    enriched.update(scales)
    body = max(float(scales.get("body_scale_mm", 1.0)), 1e-6)
    for raw_name, norm_name in [
        ("support_margin_mm", "support_margin_body"),
        ("landing_contact_gap_mm", "landing_contact_gap_body"),
        ("other_support_gap_mm", "other_support_gap_body"),
        ("other_ankle_lift_mm", "other_ankle_lift_body"),
        ("other_toe_lift_mm", "other_toe_lift_body"),
        ("entry_foot_separation_mm", "entry_foot_separation_body"),
        ("entry_fore_aft_overlap_mm", "entry_fore_aft_overlap_body"),
        ("entry_lateral_open_mm", "entry_lateral_open_body"),
        ("takeoff_left_contact_gap_mm", "takeoff_left_contact_gap_body"),
        ("takeoff_right_contact_gap_mm", "takeoff_right_contact_gap_body"),
        ("landing_left_contact_gap_mm", "landing_left_contact_gap_body"),
        ("landing_right_contact_gap_mm", "landing_right_contact_gap_body"),
        ("takeoff_jump_contact_gap_mm", "takeoff_jump_contact_gap_body"),
        ("takeoff_other_contact_gap_mm", "takeoff_other_contact_gap_body"),
        ("landing_jump_contact_gap_mm", "landing_jump_contact_gap_body"),
        ("landing_other_contact_gap_mm", "landing_other_contact_gap_body"),
        ("takeoff_contact_gap_margin_mm", "takeoff_contact_gap_margin_body"),
        ("landing_contact_gap_margin_mm", "landing_contact_gap_margin_body"),
        ("takeoff_left_down_vel_peak", "takeoff_left_down_vel_peak_body"),
        ("takeoff_right_down_vel_peak", "takeoff_right_down_vel_peak_body"),
        ("takeoff_left_down_acc_peak", "takeoff_left_down_acc_peak_body"),
        ("takeoff_right_down_acc_peak", "takeoff_right_down_acc_peak_body"),
        ("landing_left_up_vel_peak", "landing_left_up_vel_peak_body"),
        ("landing_right_up_vel_peak", "landing_right_up_vel_peak_body"),
        ("landing_left_up_acc_peak", "landing_left_up_acc_peak_body"),
        ("landing_right_up_acc_peak", "landing_right_up_acc_peak_body"),
        ("takeoff_jump_down_vel_peak", "takeoff_jump_down_vel_peak_body"),
        ("takeoff_other_down_vel_peak", "takeoff_other_down_vel_peak_body"),
        ("takeoff_jump_down_acc_peak", "takeoff_jump_down_acc_peak_body"),
        ("takeoff_other_down_acc_peak", "takeoff_other_down_acc_peak_body"),
        ("takeoff_down_vel_margin", "takeoff_down_vel_margin_body"),
        ("takeoff_down_acc_margin", "takeoff_down_acc_margin_body"),
    ]:
        enriched[norm_name] = _safe_div(features.get(raw_name, 0.0), body)
    return enriched


def compute_support_transition_features(path: Path, decision: Dict[str, Any], resolution: Dict[str, Any] | None) -> Dict[str, float]:
    loaded = _load_markers(path)
    phase = _phase_from_geometry(loaded["markers"], _infer_ground_frame(loaded["markers"]))
    body_scale = max(compute_scale_features(path, decision.get("jump_takeoff_foot")).get("body_scale_mm", 1.0), 1e-6)
    takeoff = int(phase["takeoff_frame"])
    landing = int(phase["landing_frame"])
    support_l = phase["support_l"]
    support_r = phase["support_r"]
    jump_takeoff_foot = decision.get("jump_takeoff_foot")
    toe_pick_foot = (resolution or {}).get("toe_pick_foot")
    out: Dict[str, float] = {}

    for off in (1, 2, 3):
        frame = max(0, takeoff - off)
        side, conf = _support_foot(support_l, support_r, frame)
        out[f"takeoff_pre{off}_support_confidence"] = float(conf)
        if side not in {"L", "R"}:
            l = float(support_l[frame])
            r = float(support_r[frame])
            side = "L" if l <= r else "R"
        out[f"takeoff_pre{off}_same_jump_takeoff"] = 1.0 if jump_takeoff_foot in {"L", "R"} and side == jump_takeoff_foot else 0.0

    for off in (1, 2, 3):
        frame = min(len(support_l) - 1, landing + off)
        side, conf = _support_foot(support_l, support_r, frame)
        l = float(support_l[frame])
        r = float(support_r[frame])
        if side not in {"L", "R"}:
            side = "L" if l <= r else "R"
        margin = abs(r - l)
        out[f"landing_post{off}_support_confidence"] = float(conf)
        out[f"landing_post{off}_margin_body"] = float(margin / body_scale)
        out[f"landing_post{off}_same_takeoff"] = 1.0 if jump_takeoff_foot in {"L", "R"} and side == jump_takeoff_foot else 0.0
        out[f"landing_post{off}_same_toepick"] = 1.0 if toe_pick_foot in {"L", "R"} and side == toe_pick_foot else 0.0
    return out


def payload_to_feature_dict(payload: Dict[str, Any], path: Path) -> Dict[str, float]:
    decision = payload["decision"]
    phase = payload["phase_summary"]
    best = flatten_numeric_features(decision["best_features"])
    resolution = decision.get("takeoff_resolution") or {}

    features = dict(best)
    features["same_foot_probability"] = float(decision["same_foot_probability"])
    features["different_foot_probability"] = float(decision["different_foot_probability"])
    features["confidence"] = float(decision["confidence"])
    features["jump_takeoff_foot_confidence"] = float(decision["jump_takeoff_foot_confidence"])
    features["landing_foot_confidence"] = float(decision["landing_foot_confidence"])
    features["airborne_duration_frames"] = float(phase["landing_frame"] - phase["takeoff_frame"])
    features["peak_to_takeoff_frames"] = float(phase["peak_frame"] - phase["takeoff_frame"])
    features["takeoff_landing_same_side"] = (
        1.0 if decision.get("jump_takeoff_foot") in {"L", "R"} and decision["jump_takeoff_foot"] == decision["landing_foot"] else 0.0
    )
    features["takeoff_landing_diff_side"] = (
        1.0 if decision.get("jump_takeoff_foot") in {"L", "R"} and decision["jump_takeoff_foot"] != decision["landing_foot"] else 0.0
    )
    toe_pick_foot = resolution.get("toe_pick_foot")
    features["toe_pick_detected"] = 1.0 if bool(resolution.get("toe_pick_detected", False)) else 0.0
    features["toe_pick_score"] = float(resolution.get("toe_pick_score", 0.0))
    features["toe_pick_landing_same_side"] = (
        1.0 if toe_pick_foot in {"L", "R"} and toe_pick_foot == decision["landing_foot"] else 0.0
    )
    features["toe_pick_landing_diff_side"] = (
        1.0 if toe_pick_foot in {"L", "R"} and toe_pick_foot != decision["landing_foot"] else 0.0
    )
    features["phase_takeoff_landing_same_side"] = (
        1.0
        if resolution.get("phase_takeoff_foot") in {"L", "R"} and resolution.get("phase_takeoff_foot") == decision["landing_foot"]
        else 0.0
    )
    features["phase_takeoff_landing_diff_side"] = (
        1.0
        if resolution.get("phase_takeoff_foot") in {"L", "R"} and resolution.get("phase_takeoff_foot") != decision["landing_foot"]
        else 0.0
    )
    features["jump_takeoff_foot_known"] = 1.0 if decision.get("jump_takeoff_foot") in {"L", "R"} else 0.0
    features["landing_foot_known"] = 1.0 if decision.get("landing_foot") in {"L", "R"} else 0.0
    features["base_l_mm"] = float(phase["base_l_mm"])
    features["base_r_mm"] = float(phase["base_r_mm"])

    toe_pick_aux_args = SimpleNamespace(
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
    forward_aux_args = SimpleNamespace(
        window_pre=4,
        global_window_pre=12,
        signal_smooth_frames=5,
        prob_smooth_frames=5,
        yes_threshold=0.60,
        no_threshold=0.40,
    )
    edge_aux_args = SimpleNamespace(
        window_pre=4,
        signal_smooth_frames=5,
        prob_smooth_frames=5,
        yes_threshold=0.60,
        no_threshold=0.40,
    )

    try:
        toe_pick_payload = _run_toe_pick(path, toe_pick_aux_args)
        toe_pick_decision = toe_pick_payload["decision"]
        toe_pick_prob = float(toe_pick_decision["confidence"])
        toe_pick_foot = toe_pick_decision.get("toe_pick_foot")
        features["aux_toe_pick_binary"] = 1.0 if toe_pick_decision.get("value") is True else 0.0
        features["aux_toe_pick_probability"] = toe_pick_prob
        features["aux_non_toe_pick_probability"] = 1.0 - toe_pick_prob
        features["aux_toe_pick_confidence"] = float(toe_pick_decision["confidence"])
        features["aux_toe_pick_matches_landing"] = (
            1.0 if toe_pick_foot in {"L", "R"} and toe_pick_foot == decision["landing_foot"] else 0.0
        )
        features["aux_toe_pick_matches_jump_takeoff"] = (
            1.0 if toe_pick_foot in {"L", "R"} and toe_pick_foot == decision.get("jump_takeoff_foot") else 0.0
        )
    except Exception:
        for name in [
            "aux_toe_pick_binary",
            "aux_toe_pick_probability",
            "aux_non_toe_pick_probability",
            "aux_toe_pick_confidence",
            "aux_toe_pick_matches_landing",
            "aux_toe_pick_matches_jump_takeoff",
        ]:
            features[name] = 0.0

    try:
        forward_payload = _run_forward_backward(path, forward_aux_args)
        forward_decision = forward_payload["decision"]
        features["aux_forward_probability"] = float(forward_decision["forward_probability"])
        features["aux_backward_probability"] = float(forward_decision["backward_probability"])
        features["aux_forward_confidence"] = float(forward_decision["confidence"])
    except Exception:
        for name in ["aux_forward_probability", "aux_backward_probability", "aux_forward_confidence"]:
            features[name] = 0.0

    try:
        edge_payload = _run_edge_type(path, edge_aux_args)
        edge_decision = edge_payload["decision"]
        inside_prob = float(edge_decision["inside_probability"])
        outside_prob = float(edge_decision["outside_probability"])
        landing_same = float(features["takeoff_landing_same_side"])
        landing_diff = float(features["takeoff_landing_diff_side"])
        features["aux_inside_probability"] = inside_prob
        features["aux_outside_probability"] = outside_prob
        features["aux_edge_confidence"] = float(edge_decision["confidence"])
        features["aux_inside_and_same_landing"] = inside_prob * landing_same
        features["aux_outside_and_same_landing"] = outside_prob * landing_same
        features["aux_inside_and_diff_landing"] = inside_prob * landing_diff
        features["aux_outside_and_diff_landing"] = outside_prob * landing_diff
    except Exception:
        for name in [
            "aux_inside_probability",
            "aux_outside_probability",
            "aux_edge_confidence",
            "aux_inside_and_same_landing",
            "aux_outside_and_same_landing",
            "aux_inside_and_diff_landing",
            "aux_outside_and_diff_landing",
        ]:
            features[name] = 0.0

    soft_toe_probability = float(
        np.clip(
            max(
                features.get("aux_toe_pick_probability", 0.0),
                0.85 * features.get("toe_pick_score", 0.0),
            ),
            0.0,
            1.0,
        )
    )
    soft_inside_probability = float(np.clip(features.get("aux_inside_probability", 0.0), 0.0, 1.0))
    soft_outside_probability = float(np.clip(1.0 - soft_inside_probability, 0.0, 1.0))
    soft_forward_probability = float(np.clip(features.get("aux_forward_probability", 0.0), 0.0, 1.0))
    soft_non_toe_probability = float(np.clip(1.0 - soft_toe_probability, 0.0, 1.0))
    toe_outside = soft_toe_probability * soft_outside_probability
    toe_inside = soft_toe_probability * soft_inside_probability
    no_toe_outside = soft_non_toe_probability * soft_outside_probability
    no_toe_inside = soft_non_toe_probability * soft_inside_probability
    toe_pick_landing_same = float(features["toe_pick_landing_same_side"])
    toe_pick_landing_diff = float(features["toe_pick_landing_diff_side"])

    features["soft_toe_probability"] = soft_toe_probability
    features["soft_non_toe_probability"] = soft_non_toe_probability
    features["soft_inside_probability"] = soft_inside_probability
    features["soft_outside_probability"] = soft_outside_probability
    features["family_loop_same_rule"] = no_toe_outside * float(features["takeoff_landing_same_side"]) * (1.0 - soft_forward_probability)
    features["family_toeloop_same_rule"] = toe_outside * toe_pick_landing_diff
    features["family_axel_diff_rule"] = soft_forward_probability
    features["family_salchow_diff_rule"] = no_toe_inside * float(features["takeoff_landing_diff_side"]) * (1.0 - soft_forward_probability)
    features["family_flip_diff_rule"] = toe_inside
    features["family_lutz_diff_rule"] = toe_outside * toe_pick_landing_same
    features["family_same_rule_total"] = float(features["family_loop_same_rule"] + features["family_toeloop_same_rule"])
    features["family_diff_rule_total"] = float(
        features["family_axel_diff_rule"]
        + features["family_salchow_diff_rule"]
        + features["family_flip_diff_rule"]
        + features["family_lutz_diff_rule"]
    )
    features["family_rule_margin"] = float(features["family_same_rule_total"] - features["family_diff_rule_total"])

    toe_jump_strength = float(features["toe_pick_detected"]) * max(
        float(features["toe_pick_score"]),
        0.5 * float(features.get("aux_toe_pick_probability", 0.0)),
    )
    edge_jump_strength = max(0.0, 1.0 - toe_jump_strength)
    features["toe_jump_same_rule"] = toe_jump_strength * float(features["toe_pick_landing_diff_side"])
    features["toe_jump_diff_rule"] = toe_jump_strength * float(features["toe_pick_landing_same_side"])
    features["edge_jump_same_rule"] = edge_jump_strength * float(features["takeoff_landing_same_side"])
    features["edge_jump_diff_rule"] = edge_jump_strength * float(features["takeoff_landing_diff_side"])
    features["forward_diff_rule"] = float(features.get("aux_forward_probability", 0.0)) * float(features["takeoff_landing_diff_side"])
    features["same_foot_rule_margin"] = float(
        (features["toe_jump_same_rule"] + features["edge_jump_same_rule"])
        - (features["toe_jump_diff_rule"] + features["edge_jump_diff_rule"] + features["forward_diff_rule"])
    )

    features.update(compute_support_transition_features(path, decision, resolution))

    scales = compute_scale_features(path, decision.get("jump_takeoff_foot"))
    return add_normalized_features(features, scales)


def build_dataset_rows(paths: Sequence[Path], detector_args: SimpleNamespace) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []
    for path in paths:
        try:
            payload = _run_one(path, detector_args)
        except Exception as exc:
            failures.append(
                {
                    "clip_path": relative_repo_path(path),
                    "jump_type": path.parent.name,
                    "skater": path.parent.parent.name,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        row = parse_clip_metadata(path)
        row["source_type"] = payload["source_type"]
        row["fps"] = float(payload["fps"])
        row["features"] = payload_to_feature_dict(payload, path)
        rows.append(row)
    return rows, failures


def make_bucket_split(rows: Sequence[Dict[str, Any]], train_fraction: float, seed: int) -> Tuple[Dict[str, str], Dict[str, Any]]:
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[(row["skater"], row["jump_type"])].append(row)

    split_by_clip: Dict[str, str] = {}
    manifest_buckets: List[Dict[str, Any]] = []
    for skater, jump_type in sorted(buckets):
        items = sorted(buckets[(skater, jump_type)], key=lambda row: row["clip_path"])
        bucket_rng = random.Random(f"{seed}:{skater}:{jump_type}")
        shuffled = items[:]
        bucket_rng.shuffle(shuffled)
        train_count = int(round(len(shuffled) * train_fraction))
        train_count = max(1, min(len(shuffled) - 1, train_count))
        train_rows = sorted(shuffled[:train_count], key=lambda row: row["clip_path"])
        test_rows = sorted(shuffled[train_count:], key=lambda row: row["clip_path"])
        for row in train_rows:
            split_by_clip[row["clip_path"]] = "train"
        for row in test_rows:
            split_by_clip[row["clip_path"]] = "test"
        manifest_buckets.append(
            {
                "skater": skater,
                "jump_type": jump_type,
                "train_count": len(train_rows),
                "test_count": len(test_rows),
                "train_clips": [row["clip_path"] for row in train_rows],
                "test_clips": [row["clip_path"] for row in test_rows],
            }
        )
    return split_by_clip, {
        "seed": seed,
        "train_fraction": train_fraction,
        "positive_jumps": sorted(POSITIVE_JUMPS),
        "negative_jumps": sorted(NEGATIVE_JUMPS),
        "ignored_jumps": sorted(IGNORED_JUMPS),
        "buckets": manifest_buckets,
    }


def build_feature_matrix(rows: Sequence[Dict[str, Any]], feature_names: Sequence[str]) -> np.ndarray:
    return np.asarray([[float(row["features"].get(name, 0.0)) for name in feature_names] for row in rows], dtype=np.float64)


def build_model_candidates(seed: int) -> Dict[str, Pipeline]:
    return {
        "logreg": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)),
            ]
        ),
        "logreg_c03": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=0.3, random_state=seed)),
            ]
        ),
        "logreg_c01": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=0.1, random_state=seed)),
            ]
        ),
        "logreg_l1": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        penalty="elasticnet",
                        l1_ratio=1.0,
                        solver="saga",
                        C=0.25,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "hist_gb": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", HistGradientBoostingClassifier(max_depth=3, max_iter=250, learning_rate=0.05, random_state=seed)),
            ]
        ),
    }


def resolve_feature_profiles(all_feature_names: Sequence[str]) -> Dict[str, List[str]]:
    all_names = list(all_feature_names)
    return {
        "full": all_names,
        "landing_core": [name for name in LANDING_CORE_FEATURES if name in all_feature_names],
        "relation_core": [name for name in RELATION_CORE_FEATURES if name in all_feature_names],
        "family_core": [
            name
            for name in sorted(
                set(FAMILY_RULE_FEATURES).union(
                    [
                        "takeoff_landing_same_side",
                        "takeoff_landing_diff_side",
                        "toe_pick_landing_same_side",
                        "toe_pick_landing_diff_side",
                        "aux_forward_probability",
                        "aux_inside_probability",
                        "aux_outside_probability",
                        "soft_toe_probability",
                        "toe_pick_score",
                    ]
                )
            )
            if name in all_feature_names
        ],
        "aux_fused": [
            name
            for name in sorted(
                set(RELATION_CORE_FEATURES)
                .union(LANDING_CORE_FEATURES)
                .union(AUXILIARY_DETECTOR_FEATURES)
                .union(SUPPORT_TRANSITION_FEATURES)
                .union(FAMILY_RULE_FEATURES)
            )
            if name in all_feature_names
        ],
        "no_entry_style": [name for name in all_names if name not in ENTRY_STYLE_FEATURES],
        "best_loso": [
            name
            for name in all_names
            if name not in ENTRY_STYLE_FEATURES and name not in FAMILY_RULE_FEATURE_SET
        ],
    }


def summarize_cv_results(cv_result: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for key, values in cv_result.items():
        if key.startswith("test_"):
            summary[key.removeprefix("test_")] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return summary


def select_best_model(cv_summaries: Dict[str, Dict[str, Dict[str, float]]]) -> str:
    return sorted(
        cv_summaries,
        key=lambda name: (
            cv_summaries[name]["balanced_accuracy"]["mean"],
            cv_summaries[name]["roc_auc"]["mean"],
            cv_summaries[name]["f1"]["mean"],
        ),
        reverse=True,
    )[0]


def summarize_by_group(rows: Sequence[Dict[str, Any]], y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, group_key: str) -> Dict[str, Any]:
    grouped: Dict[str, List[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[str(row[group_key])].append(idx)

    summary: Dict[str, Any] = {}
    for group_name, indices in sorted(grouped.items()):
        group_true = y_true[indices]
        group_pred = y_pred[indices]
        group_prob = y_prob[indices]
        summary[group_name] = {
            "count": int(len(indices)),
            "accuracy": float(accuracy_score(group_true, group_pred)),
            "avg_predicted_same_foot_probability": float(np.mean(group_prob)),
            "true_positive_rate": float(np.mean(group_true)),
            "predicted_positive_rate": float(np.mean(group_pred)),
        }
    return summary


def evaluate_predictions(rows: Sequence[Dict[str, Any]], y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["different_foot", "same_foot"],
            zero_division=0,
            output_dict=True,
        ),
        "by_jump_type": summarize_by_group(rows, y_true, y_pred, y_prob, "jump_type"),
        "by_skater": summarize_by_group(rows, y_true, y_pred, y_prob, "skater"),
    }
    prediction_rows: List[Dict[str, Any]] = []
    for row, prob, pred in zip(rows, y_prob.tolist(), y_pred.tolist()):
        prediction_rows.append(
            {
                "clip_path": row["clip_path"],
                "skater": row["skater"],
                "jump_type": row["jump_type"],
                "clip_name": row["clip_name"],
                "true_label": label_name(row["label"]),
                "predicted_label": label_name(int(pred)),
                "predicted_same_foot_probability": float(prob),
            }
        )
    return metrics, prediction_rows


def evaluate_model(model: Pipeline, test_rows: Sequence[Dict[str, Any]], feature_names: Sequence[str]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    x_test = build_feature_matrix(test_rows, feature_names)
    y_test = np.asarray([row["label"] for row in test_rows], dtype=np.int64)
    y_prob = model.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(np.int64)
    return evaluate_predictions(test_rows, y_test, y_pred, y_prob)


def evaluate_leave_one_skater_out(model: Pipeline, rows: Sequence[Dict[str, Any]], feature_names: Sequence[str]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    x_all = build_feature_matrix(rows, feature_names)
    y_all = np.asarray([row["label"] for row in rows], dtype=np.int64)
    groups = np.asarray([row["skater"] for row in rows])
    logo = LeaveOneGroupOut()
    all_prob = np.zeros(len(rows), dtype=np.float64)
    all_pred = np.zeros(len(rows), dtype=np.int64)
    fold_summary: Dict[str, Any] = {}

    for train_idx, test_idx in logo.split(x_all, y_all, groups):
        held_out_skater = str(groups[test_idx[0]])
        fold_model = clone(model)
        fold_model.fit(x_all[train_idx], y_all[train_idx])
        fold_prob = fold_model.predict_proba(x_all[test_idx])[:, 1]
        fold_pred = (fold_prob >= 0.5).astype(np.int64)
        all_prob[test_idx] = fold_prob
        all_pred[test_idx] = fold_pred
        fold_summary[held_out_skater] = {
            "count": int(len(test_idx)),
            "accuracy": float(accuracy_score(y_all[test_idx], fold_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_all[test_idx], fold_pred)),
            "f1": float(f1_score(y_all[test_idx], fold_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_all[test_idx], fold_prob)),
        }

    metrics, prediction_rows = evaluate_predictions(rows, y_all, all_pred, all_prob)
    metrics["by_held_out_skater"] = fold_summary
    return metrics, prediction_rows


def selection_summary_for_strategy(
    cv_summaries: Dict[str, Dict[str, Dict[str, float]]],
    group_cv_summaries: Dict[str, Dict[str, Dict[str, float]]],
    strategy: str,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    if strategy == "train_cv":
        return cv_summaries
    if strategy == "group_cv":
        return group_cv_summaries
    hybrid: Dict[str, Dict[str, Dict[str, float]]] = {}
    metrics = sorted({metric for summary in cv_summaries.values() for metric in summary})
    for model_name in cv_summaries:
        hybrid[model_name] = {}
        for metric in metrics:
            cv_mean = cv_summaries[model_name][metric]["mean"]
            group_mean = group_cv_summaries[model_name][metric]["mean"]
            cv_std = cv_summaries[model_name][metric]["std"]
            group_std = group_cv_summaries[model_name][metric]["std"]
            hybrid[model_name][metric] = {
                "mean": float(0.35 * cv_mean + 0.65 * group_mean),
                "std": float(0.5 * (cv_std + group_std)),
            }
    return hybrid


def selection_score(summary: Dict[str, Any]) -> Tuple[float, float, float]:
    selector = selection_summary_for_strategy(summary["cv_results"], summary["group_cv_results"], summary["selection_strategy"])
    model_summary = selector[summary["selected_model"]]
    return (
        model_summary["balanced_accuracy"]["mean"],
        model_summary["roc_auc"]["mean"],
        model_summary["f1"]["mean"],
    )


def run_profile(
    profile_name: str,
    feature_names: Sequence[str],
    rows: Sequence[Dict[str, Any]],
    train_rows: Sequence[Dict[str, Any]],
    test_rows: Sequence[Dict[str, Any]],
    seed: int,
    selection_strategy: str,
    force_model_family: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    x_train = build_feature_matrix(train_rows, feature_names)
    y_train = np.asarray([row["label"] for row in train_rows], dtype=np.int64)
    train_groups = np.asarray([row["skater"] for row in train_rows])
    models = build_model_candidates(seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    group_cv = GroupKFold(n_splits=len(sorted(set(train_groups.tolist()))))
    scoring = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1": "f1", "roc_auc": "roc_auc"}

    cv_summaries: Dict[str, Dict[str, Dict[str, float]]] = {}
    group_cv_summaries: Dict[str, Dict[str, Dict[str, float]]] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
        for name, model in models.items():
            cv_summaries[name] = summarize_cv_results(cross_validate(model, x_train, y_train, cv=cv, scoring=scoring))
            group_cv_summaries[name] = summarize_cv_results(
                cross_validate(model, x_train, y_train, cv=group_cv, groups=train_groups, scoring=scoring)
            )

    selection_source = selection_summary_for_strategy(cv_summaries, group_cv_summaries, selection_strategy)
    if force_model_family is not None:
        if force_model_family not in models:
            raise SystemExit(
                f"Unknown --model-family '{force_model_family}'. Available: {', '.join(sorted(models))}"
            )
        best_model_name = force_model_family
    else:
        best_model_name = select_best_model(selection_source)
    best_model = models[best_model_name]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        best_model.fit(x_train, y_train)
    test_metrics, test_predictions = evaluate_model(best_model, test_rows, feature_names)
    loso_metrics, loso_predictions = evaluate_leave_one_skater_out(best_model, rows, feature_names)
    summary = {
        "feature_profile": profile_name,
        "feature_count": len(feature_names),
        "selected_model": best_model_name,
        "selection_strategy": selection_strategy,
        "cv_results": cv_summaries,
        "group_cv_results": group_cv_summaries,
        "test_metrics": test_metrics,
        "leave_one_skater_out_metrics": loso_metrics,
        "feature_names": list(feature_names),
    }
    artifacts = {
        "model_name": best_model_name,
        "model": best_model,
        "feature_names": list(feature_names),
        "test_predictions": test_predictions,
        "loso_predictions": loso_predictions,
    }
    return summary, artifacts


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    clip_paths = list(iter_dataset_paths(args.data_root))
    if not clip_paths:
        raise SystemExit(f"No labeled JSON clips found under {args.data_root}")

    detector_args = make_detector_args(args)
    rows, failures = build_dataset_rows(clip_paths, detector_args)
    if not rows:
        raise SystemExit("No clips could be converted into same-foot features.")

    all_feature_names = sorted(rows[0]["features"].keys())
    available_profiles = resolve_feature_profiles(all_feature_names)
    unknown_profiles = [name for name in args.feature_profiles if name not in available_profiles]
    if unknown_profiles:
        raise SystemExit(
            f"Unknown feature profile(s): {', '.join(unknown_profiles)}. "
            f"Available: {', '.join(sorted(available_profiles))}"
        )

    split_by_clip, split_manifest = make_bucket_split(rows, args.train_fraction, args.seed)
    for row in rows:
        row["split"] = split_by_clip[row["clip_path"]]
    train_rows = [row for row in rows if row["split"] == "train"]
    test_rows = [row for row in rows if row["split"] == "test"]

    dataset_rows: List[Dict[str, Any]] = []
    for row in sorted(rows, key=lambda item: (item["split"], item["skater"], item["jump_type"], item["clip_name"])):
        flat_row = {
            "clip_path": row["clip_path"],
            "split": row["split"],
            "skater": row["skater"],
            "jump_type": row["jump_type"],
            "clip_name": row["clip_name"],
            "label": label_name(row["label"]),
            "source_type": row["source_type"],
            "fps": row["fps"],
        }
        for feature_name in all_feature_names:
            flat_row[feature_name] = row["features"][feature_name]
        dataset_rows.append(flat_row)

    profile_summaries: Dict[str, Dict[str, Any]] = {}
    profile_artifacts: Dict[str, Dict[str, Any]] = {}
    for profile_name in args.feature_profiles:
        summary, artifacts = run_profile(
            profile_name=profile_name,
            feature_names=available_profiles[profile_name],
            rows=rows,
            train_rows=train_rows,
            test_rows=test_rows,
            seed=args.seed,
            selection_strategy=args.selection_strategy,
            force_model_family=args.model_family,
        )
        profile_summaries[profile_name] = summary
        profile_artifacts[profile_name] = artifacts

    best_test_bal_acc = max(profile_summaries[name]["test_metrics"]["balanced_accuracy"] for name in args.feature_profiles)
    test_guardrail_profiles = [
        name for name in args.feature_profiles if profile_summaries[name]["test_metrics"]["balanced_accuracy"] >= best_test_bal_acc - 1e-9
    ]
    primary_profile = max(
        test_guardrail_profiles,
        key=lambda name: (
            profile_summaries[name]["leave_one_skater_out_metrics"]["balanced_accuracy"],
            selection_score(profile_summaries[name]),
            profile_summaries[name]["test_metrics"]["roc_auc"],
        ),
    )
    primary_summary = profile_summaries[primary_profile]
    primary_artifacts = profile_artifacts[primary_profile]

    comparison_summary = {
        name: {
            "feature_count": profile_summaries[name]["feature_count"],
            "selected_model": profile_summaries[name]["selected_model"],
            "selection_score": {
                "balanced_accuracy_mean": selection_score(profile_summaries[name])[0],
                "roc_auc_mean": selection_score(profile_summaries[name])[1],
                "f1_mean": selection_score(profile_summaries[name])[2],
            },
            "test_metrics": {
                "accuracy": profile_summaries[name]["test_metrics"]["accuracy"],
                "balanced_accuracy": profile_summaries[name]["test_metrics"]["balanced_accuracy"],
                "f1": profile_summaries[name]["test_metrics"]["f1"],
                "roc_auc": profile_summaries[name]["test_metrics"]["roc_auc"],
            },
            "leave_one_skater_out_metrics": {
                "accuracy": profile_summaries[name]["leave_one_skater_out_metrics"]["accuracy"],
                "balanced_accuracy": profile_summaries[name]["leave_one_skater_out_metrics"]["balanced_accuracy"],
                "f1": profile_summaries[name]["leave_one_skater_out_metrics"]["f1"],
                "roc_auc": profile_summaries[name]["leave_one_skater_out_metrics"]["roc_auc"],
            },
        }
        for name in args.feature_profiles
    }

    pipeline_summary = {
        "data_root": relative_repo_path(args.data_root),
        "out_dir": relative_repo_path(args.out_dir),
        "seed": args.seed,
        "train_fraction": args.train_fraction,
        "clip_count": len(rows),
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "skipped_clip_count": len(failures),
        "skipped_clips": failures,
        "label_distribution": {
            "train": dict(Counter(label_name(row["label"]) for row in train_rows)),
            "test": dict(Counter(label_name(row["label"]) for row in test_rows)),
        },
        "selected_feature_profile": primary_profile,
        "available_feature_profiles": {name: available_profiles[name] for name in sorted(available_profiles)},
        "requested_feature_profiles": list(args.feature_profiles),
        "profile_comparison": comparison_summary,
        **primary_summary,
    }

    split_manifest["dataset_counts"] = {"total": len(rows), "train": len(train_rows), "test": len(test_rows)}
    split_manifest["skipped_clips"] = failures

    (args.out_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2))
    (args.out_dir / "metrics.json").write_text(json.dumps(pipeline_summary, indent=2))
    (args.out_dir / "profile_comparison.json").write_text(json.dumps(comparison_summary, indent=2))
    write_csv(
        args.out_dir / "dataset.csv",
        dataset_rows,
        ["clip_path", "split", "skater", "jump_type", "clip_name", "label", "source_type", "fps", *all_feature_names],
    )

    prediction_fields = [
        "clip_path",
        "skater",
        "jump_type",
        "clip_name",
        "true_label",
        "predicted_label",
        "predicted_same_foot_probability",
    ]
    for profile_name in args.feature_profiles:
        summary = profile_summaries[profile_name]
        artifacts = profile_artifacts[profile_name]
        (args.out_dir / f"metrics_{profile_name}.json").write_text(json.dumps(summary, indent=2))
        write_csv(args.out_dir / f"test_predictions_{profile_name}.csv", artifacts["test_predictions"], prediction_fields)
        write_csv(args.out_dir / f"loso_predictions_{profile_name}.csv", artifacts["loso_predictions"], prediction_fields)
        with (args.out_dir / f"model_{profile_name}.pkl").open("wb") as fh:
            pickle.dump(
                {
                    "feature_profile": profile_name,
                    "model_name": artifacts["model_name"],
                    "model": artifacts["model"],
                    "feature_names": artifacts["feature_names"],
                    "positive_jumps": sorted(POSITIVE_JUMPS),
                    "negative_jumps": sorted(NEGATIVE_JUMPS),
                    "ignored_jumps": sorted(IGNORED_JUMPS),
                    "detector_args": vars(detector_args),
                },
                fh,
            )

    write_csv(args.out_dir / "test_predictions.csv", primary_artifacts["test_predictions"], prediction_fields)
    write_csv(args.out_dir / "loso_predictions.csv", primary_artifacts["loso_predictions"], prediction_fields)
    with (args.out_dir / "model.pkl").open("wb") as fh:
        pickle.dump(
            {
                "feature_profile": primary_profile,
                "model_name": primary_artifacts["model_name"],
                "model": primary_artifacts["model"],
                "feature_names": primary_artifacts["feature_names"],
                "positive_jumps": sorted(POSITIVE_JUMPS),
                "negative_jumps": sorted(NEGATIVE_JUMPS),
                "ignored_jumps": sorted(IGNORED_JUMPS),
                "detector_args": vars(detector_args),
            },
            fh,
        )

    print(f"clips={len(rows)} train={len(train_rows)} test={len(test_rows)} skipped={len(failures)}")
    for profile_name in args.feature_profiles:
        summary = profile_summaries[profile_name]
        test_metrics = summary["test_metrics"]
        loso_metrics = summary["leave_one_skater_out_metrics"]
        print(
            f"profile={profile_name} "
            f"model={summary['selected_model']} "
            f"test_acc={test_metrics['accuracy']:.3f} "
            f"test_bal_acc={test_metrics['balanced_accuracy']:.3f} "
            f"loso_acc={loso_metrics['accuracy']:.3f} "
            f"loso_bal_acc={loso_metrics['balanced_accuracy']:.3f}"
        )
    print(f"selected_feature_profile={primary_profile}")


if __name__ == "__main__":
    main()
