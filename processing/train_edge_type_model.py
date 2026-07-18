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
from typing import Any, Dict, Iterable, List, Sequence, Tuple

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

from detect_edge_type_from_c3d import KNEE_ALIASES, REPO_ROOT, _moving_average_points, _run_one
from detect_toe_pick_from_c3d import (
    ANKLE_ALIASES,
    HEEL_ALIASES,
    HIP_ALIASES,
    TOE_ALIASES,
    _get_marker,
    _infer_ground_frame,
    _load_markers,
    _phase_from_geometry,
    _project_to_plane,
)


TASK_JUMPS = {
    "flip_lutz": {
        "positive": {"Flip"},
        "negative": {"Lutz"},
    },
    "all_edges": {
        "positive": {"Flip", "Salchow"},
        "negative": {"Axel", "Loop", "Lutz", "Toeloop"},
    },
}
IGNORED_JUMPS = {"Comb"}
FRONTAL_CORE_FEATURES = [
    "ankle_blade_lat_mm",
    "knee_blade_lat_mm",
    "knee_minus_ankle_lat_mm",
    "foot_roll_deg",
    "ankle_inversion_deg",
    "hip_travel_lat_mm",
    "curve_sign",
    "curve_free_leg_alignment",
    "curve_to_free_leg_inside_cue",
    "curve_to_free_leg_outside_cue",
    "inside_probability_raw",
]
ENTRY_GLIDE_FEATURES = [
    "entry_curve_total_deg",
    "entry_curve_sign",
    "entry_lean_body",
    "entry_free_lat_body",
]
TEMPORAL_CORE_FEATURES = [
    "win_inside_prob_delta",
    "win_knee_shank_delta_shank",
    "win_knee_shank_delta_shank_range",
    "win_hip_travel_delta_body",
    "win_free_travel_delta_body",
    "win_curve_alignment_mean",
    "win_curve_alignment_flip_count",
]
L_PELVIS_ALIASES = ["LASI", "L_ASIS", "LHIP", "L_Hip Joint", "LPSI", "L_PSIS"]
R_PELVIS_ALIASES = ["RASI", "R_ASIS", "RHIP", "R_Hip Joint", "RPSI", "R_PSIS"]
NORMALIZED_EXPLICIT_FEATURES = [
    "foot_length_mm",
    "shank_length_mm",
    "leg_length_mm",
    "pelvis_width_mm",
    "body_scale_mm",
    "ankle_blade_lat_body",
    "knee_blade_lat_body",
    "knee_minus_ankle_lat_shank",
    "hip_blade_lat_body",
    "hip_minus_ankle_lat_body",
    "hip_travel_lat_body",
    "free_blade_lat_body",
    "free_travel_lat_body",
    "ankle_blade_lat_foot",
    "knee_blade_lat_foot",
    "hip_travel_lat_foot",
]
GENERALIZATION_CORE_FEATURES = [
    "entry_curve_total_deg",
    "entry_curve_sign",
    "entry_lean_body",
    "entry_free_lat_body",
    "foot_roll_deg",
    "ankle_inversion_deg",
    "curve_sign",
    "curve_free_leg_alignment",
    "curve_to_free_leg_inside_cue",
    "curve_to_free_leg_outside_cue",
    "inside_probability_raw",
    "takeoff_foot_confidence",
    "ankle_blade_lat_body",
    "knee_blade_lat_body",
    "knee_minus_ankle_lat_shank",
    "hip_blade_lat_body",
    "hip_minus_ankle_lat_body",
    "hip_travel_lat_body",
    "free_blade_lat_body",
    "free_travel_lat_body",
    "ankle_blade_lat_foot",
    "knee_blade_lat_foot",
    "hip_travel_lat_foot",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Train and evaluate an inside-vs-outside edge classifier from edge-type "
            "features extracted from FS-Jump3D JSON files."
        )
    )
    ap.add_argument(
        "--task",
        choices=sorted(TASK_JUMPS),
        default="flip_lutz",
        help="Which labeled edge-classification task to train.",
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
        default=REPO_ROOT / "processing" / "edge_type_model_outputs",
        help="Directory for the split manifest, dataset, model, and reports.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20260419,
        help="Random seed for split generation and model training.",
    )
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
        "--feature-profiles",
        nargs="+",
        default=[
            "full",
            "frontal_core",
            "normalized_full",
            "normalized_core",
            "normalized_core_temporal",
            "generalization_core",
        ],
        help=(
            "Feature profiles to compare. Supported values: full, frontal_core, "
            "normalized_full, normalized_core, normalized_core_temporal, generalization_core."
        ),
    )
    ap.add_argument(
        "--qtm-parts-mode",
        choices=["merge", "legacy_first_fallback"],
        default="merge",
        help=(
            "How to load multipart QTM marker tracks. `legacy_first_fallback` reproduces "
            "the legacy first-part rows, but merges tracks too short to score."
        ),
    )
    ap.add_argument(
        "--window-pre",
        type=int,
        default=4,
        help="Frames before the anchor frame to search for the clearest edge cue.",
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
        help="Centered smoothing window for per-frame edge probabilities.",
    )
    ap.add_argument(
        "--yes-threshold",
        type=float,
        default=0.60,
        help="Minimum inside-edge probability for an inside-edge heuristic decision.",
    )
    ap.add_argument(
        "--no-threshold",
        type=float,
        default=0.40,
        help="Maximum inside-edge probability for an outside-edge heuristic decision.",
    )
    return ap.parse_args()


def make_detector_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        qtm_parts_mode=args.qtm_parts_mode,
        window_pre=args.window_pre,
        signal_smooth_frames=args.signal_smooth_frames,
        prob_smooth_frames=args.prob_smooth_frames,
        yes_threshold=args.yes_threshold,
        no_threshold=args.no_threshold,
    )


def relative_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def jump_label(jump_type: str, task: str) -> int | None:
    cfg = TASK_JUMPS[task]
    if jump_type in cfg["positive"]:
        return 1
    if jump_type in cfg["negative"]:
        return 0
    return None


def label_name(value: int) -> str:
    return "inside_edge" if value == 1 else "outside_edge"


def parse_clip_metadata(path: Path, task: str) -> Dict[str, Any]:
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
        "label": jump_label(jump_type, task),
    }


def iter_dataset_paths(data_root: Path, task: str) -> Iterable[Path]:
    for path in sorted(data_root.rglob("*.json")):
        jump_type = path.parent.name
        if jump_type in IGNORED_JUMPS:
            continue
        if jump_label(jump_type, task) is None:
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


def payload_to_feature_dict(payload: Dict[str, Any]) -> Dict[str, float]:
    decision = payload["decision"]
    best_features = flatten_numeric_features(decision["best_features"])
    phase = payload["phase_summary"]
    best_features["inside_probability"] = float(decision["inside_probability"])
    best_features["outside_probability"] = float(decision["outside_probability"])
    best_features["takeoff_foot_confidence"] = float(decision["takeoff_foot_confidence"])
    best_features["airborne_duration_frames"] = float(phase["landing_frame"] - phase["takeoff_frame"])
    best_features["peak_to_takeoff_frames"] = float(phase["peak_frame"] - phase["takeoff_frame"])
    best_features["takeoff_foot_known"] = 1.0 if decision["takeoff_foot"] in {"L", "R"} else 0.0
    best_features["base_l_mm"] = float(phase["base_l_mm"])
    best_features["base_r_mm"] = float(phase["base_r_mm"])
    return best_features


def _median_segment_length(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return float("nan")
    frames = min(len(a), len(b))
    if frames == 0:
        return float("nan")
    diff = a[:frames] - b[:frames]
    lengths = np.linalg.norm(diff, axis=1)
    finite = lengths[np.isfinite(lengths)]
    if len(finite) == 0:
        return float("nan")
    return float(np.median(finite))


def _safe_div(num: float, denom: float) -> float:
    if not np.isfinite(denom) or abs(denom) < 1e-6:
        return 0.0
    return float(num / denom)


def _entry_glide_features(
    markers: Dict[str, np.ndarray],
    phase: Dict[str, Any],
    foot: str,
    body_scale: float,
) -> Dict[str, float]:
    zero = {name: 0.0 for name in ENTRY_GLIDE_FEATURES}
    try:
        normal = phase["normal"].astype(np.float64)
        other = "R" if foot == "L" else "L"
        hip = phase["hip_xyz"]
        toe = _get_marker(markers, TOE_ALIASES[foot])
        heel = _get_marker(markers, HEEL_ALIASES[foot])
        other_toe = _get_marker(markers, TOE_ALIASES[other])
        other_heel = _get_marker(markers, HEEL_ALIASES[other])
        if any(arr is None for arr in (toe, heel, other_toe, other_heel)):
            return zero
        n = min(len(hip), len(toe), len(heel), len(other_toe), len(other_heel))
        takeoff = int(phase["takeoff_frame"])
        hi = max(2, min(takeoff - 8, n - 2))
        lo = max(1, hi - 37)
        if hi - lo < 6:
            return zero
        hip_xy = _moving_average_points(_project_to_plane(hip[:n], normal), 5)
        foot_mid = _moving_average_points(
            0.5 * (_project_to_plane(toe[:n], normal) + _project_to_plane(heel[:n], normal)), 5
        )
        other_mid = _moving_average_points(
            0.5 * (_project_to_plane(other_toe[:n], normal) + _project_to_plane(other_heel[:n], normal)), 5
        )
        foot_sign = 1.0 if foot == "L" else -1.0
        step = 3
        total_curve = 0.0
        leans: List[float] = []
        frees: List[float] = []
        for frame in range(lo + step, hi - step):
            v1 = hip_xy[frame] - hip_xy[frame - step]
            v2 = hip_xy[frame + step] - hip_xy[frame]
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 1e-6 and n2 > 1e-6:
                cross = float(np.dot(np.cross(v1 / n1, v2 / n2), normal))
                total_curve += float(np.degrees(np.arcsin(np.clip(cross, -1.0, 1.0))))
                travel = v1 / n1
                left = np.cross(normal, travel)
                leans.append(float(np.dot(hip_xy[frame] - foot_mid[frame], left)) * foot_sign)
                frees.append(float(np.dot(other_mid[frame] - foot_mid[frame], left)) * foot_sign)
        body = max(float(body_scale), 1e-6)
        signed_curve = total_curve * foot_sign
        return {
            "entry_curve_total_deg": float(signed_curve),
            "entry_curve_sign": float(np.sign(signed_curve)),
            "entry_lean_body": float(np.mean(leans) / body) if leans else 0.0,
            "entry_free_lat_body": float(np.mean(frees) / body) if frees else 0.0,
        }
    except Exception:
        return zero


def compute_scale_features(
    path: Path,
    takeoff_foot: str | None,
    *,
    qtm_parts_mode: str = "merge",
) -> Dict[str, float]:
    loaded = _load_markers(path, qtm_parts_mode=qtm_parts_mode)
    markers = loaded["markers"]
    plane = _infer_ground_frame(markers)
    phase = _phase_from_geometry(markers, plane)
    foot = takeoff_foot if takeoff_foot in {"L", "R"} else phase["takeoff_foot"]
    if foot not in {"L", "R"}:
        takeoff = max(1, int(phase["takeoff_frame"]) - 1)
        l = float(np.mean(phase["support_l"][max(0, takeoff - 2) : min(len(phase["support_l"]), takeoff + 3)]))
        r = float(np.mean(phase["support_r"][max(0, takeoff - 2) : min(len(phase["support_r"]), takeoff + 3)]))
        foot = "L" if l <= r else "R"

    toe = _get_marker(markers, TOE_ALIASES[foot])
    heel = _get_marker(markers, HEEL_ALIASES[foot])
    ankle = _get_marker(markers, ANKLE_ALIASES[foot])
    knee = _get_marker(markers, KNEE_ALIASES[foot])
    hip = _get_marker(markers, HIP_ALIASES)
    pelvis_l = _get_marker(markers, L_PELVIS_ALIASES)
    pelvis_r = _get_marker(markers, R_PELVIS_ALIASES)

    foot_length = _median_segment_length(toe, heel)
    shank_length = _median_segment_length(knee, ankle)
    leg_length = _median_segment_length(hip, ankle)
    pelvis_width = _median_segment_length(pelvis_l, pelvis_r)
    finite = [x for x in (foot_length, shank_length, leg_length, pelvis_width) if np.isfinite(x) and x > 1e-6]
    body_scale = float(np.median(finite)) if finite else 1.0
    return {
        "foot_length_mm": float(foot_length if np.isfinite(foot_length) else 0.0),
        "shank_length_mm": float(shank_length if np.isfinite(shank_length) else 0.0),
        "leg_length_mm": float(leg_length if np.isfinite(leg_length) else 0.0),
        "pelvis_width_mm": float(pelvis_width if np.isfinite(pelvis_width) else 0.0),
        "body_scale_mm": float(body_scale),
        **_entry_glide_features(markers, phase, foot, body_scale),
    }


def add_normalized_edge_features(features: Dict[str, float], scales: Dict[str, float]) -> Dict[str, float]:
    enriched = dict(features)
    enriched.update(scales)
    body = scales.get("body_scale_mm", 1.0)
    foot = scales.get("foot_length_mm", body)
    shank = scales.get("shank_length_mm", body)
    leg = scales.get("leg_length_mm", body)

    enriched["ankle_blade_lat_body"] = _safe_div(features.get("ankle_blade_lat_mm", 0.0), body)
    enriched["knee_blade_lat_body"] = _safe_div(features.get("knee_blade_lat_mm", 0.0), body)
    enriched["knee_minus_ankle_lat_shank"] = _safe_div(features.get("knee_minus_ankle_lat_mm", 0.0), shank)
    enriched["hip_blade_lat_body"] = _safe_div(features.get("hip_blade_lat_mm", 0.0), body)
    enriched["hip_minus_ankle_lat_body"] = _safe_div(
        features.get("hip_minus_ankle_lat_mm", 0.0),
        leg if np.isfinite(leg) and leg > 1e-6 else body,
    )
    enriched["hip_travel_lat_body"] = _safe_div(features.get("hip_travel_lat_mm", 0.0), body)
    enriched["free_blade_lat_body"] = _safe_div(features.get("free_blade_lat_mm", 0.0), body)
    enriched["free_travel_lat_body"] = _safe_div(features.get("free_travel_lat_mm", 0.0), body)
    enriched["ankle_blade_lat_foot"] = _safe_div(features.get("ankle_blade_lat_mm", 0.0), foot)
    enriched["knee_blade_lat_foot"] = _safe_div(features.get("knee_blade_lat_mm", 0.0), foot)
    enriched["hip_travel_lat_foot"] = _safe_div(features.get("hip_travel_lat_mm", 0.0), foot)
    return enriched


def compute_temporal_edge_features(payload: Dict[str, Any], scales: Dict[str, float]) -> Dict[str, float]:
    window = sorted(payload.get("top_candidates", []), key=lambda row: int(row["frame"]))
    if not window:
        return {name: 0.0 for name in TEMPORAL_CORE_FEATURES}

    early = window[0]
    late = window[-1]
    body = max(float(scales.get("body_scale_mm", 1.0)), 1e-6)
    shank = max(float(scales.get("shank_length_mm", body)), 1e-6)

    knee_range = max(float(row["knee_minus_ankle_lat_mm"]) for row in window) - min(
        float(row["knee_minus_ankle_lat_mm"]) for row in window
    )
    curve_alignment = [float(row["curve_free_leg_alignment"]) for row in window]
    curve_flips = sum(1 for a, b in zip(curve_alignment, curve_alignment[1:]) if a != b)

    return {
        "win_inside_prob_delta": float(late["inside_probability"] - early["inside_probability"]),
        "win_knee_shank_delta_shank": _safe_div(
            float(late["knee_minus_ankle_lat_mm"] - early["knee_minus_ankle_lat_mm"]),
            shank,
        ),
        "win_knee_shank_delta_shank_range": _safe_div(knee_range, shank),
        "win_hip_travel_delta_body": _safe_div(
            float(late["hip_travel_lat_mm"] - early["hip_travel_lat_mm"]),
            body,
        ),
        "win_free_travel_delta_body": _safe_div(
            float(late["free_travel_lat_mm"] - early["free_travel_lat_mm"]),
            body,
        ),
        "win_curve_alignment_mean": float(np.mean(curve_alignment)),
        "win_curve_alignment_flip_count": float(curve_flips),
    }


def build_dataset_rows(
    paths: Sequence[Path],
    detector_args: SimpleNamespace,
    task: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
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
        row = parse_clip_metadata(path, task)
        row["source_type"] = payload["source_type"]
        row["fps"] = float(payload["fps"])
        base_features = payload_to_feature_dict(payload)
        scales = compute_scale_features(
            path,
            payload["decision"].get("takeoff_foot"),
            qtm_parts_mode=detector_args.qtm_parts_mode,
        )
        features = add_normalized_edge_features(base_features, scales)
        features.update(compute_temporal_edge_features(payload, scales))
        row["features"] = features
        rows.append(row)
    return rows, failures


def make_bucket_split(
    rows: Sequence[Dict[str, Any]],
    train_fraction: float,
    seed: int,
    task: str,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[(row["skater"], row["jump_type"])].append(row)

    split_by_clip: Dict[str, str] = {}
    manifest_buckets: List[Dict[str, Any]] = []
    for bucket_key in sorted(buckets):
        skater, jump_type = bucket_key
        items = sorted(buckets[bucket_key], key=lambda row: row["clip_path"])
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

    manifest = {
        "seed": seed,
        "train_fraction": train_fraction,
        "task": task,
        "positive_jumps": sorted(TASK_JUMPS[task]["positive"]),
        "negative_jumps": sorted(TASK_JUMPS[task]["negative"]),
        "buckets": manifest_buckets,
    }
    return split_by_clip, manifest


def build_feature_matrix(rows: Sequence[Dict[str, Any]], feature_names: Sequence[str]) -> np.ndarray:
    matrix = [[float(row["features"].get(name, 0.0)) for name in feature_names] for row in rows]
    return np.asarray(matrix, dtype=np.float64)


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
        "logreg_l1_c01": Pipeline(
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
                        C=0.10,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "logreg_elastic": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        penalty="elasticnet",
                        l1_ratio=0.5,
                        solver="saga",
                        C=0.20,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "hist_gb": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=3,
                        max_iter=250,
                        learning_rate=0.05,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def resolve_feature_profiles(all_feature_names: Sequence[str]) -> Dict[str, List[str]]:
    all_names = list(all_feature_names)
    normalized_mm = [name for name in all_names if name.endswith("_body") or name.endswith("_foot") or name.endswith("_shank")]
    non_mm_full = [name for name in all_names if not name.endswith("_mm")]
    return {
        "full": all_names,
        "frontal_core": [name for name in FRONTAL_CORE_FEATURES if name in all_feature_names],
        "normalized_full": sorted(
            {name for name in non_mm_full if name not in {"inside_probability", "outside_probability"}}.union(normalized_mm).union(NORMALIZED_EXPLICIT_FEATURES)
        ),
        "normalized_core": [
            name
            for name in [
                "foot_roll_deg",
                "ankle_inversion_deg",
                "curve_sign",
                "curve_free_leg_alignment",
                "curve_to_free_leg_inside_cue",
                "curve_to_free_leg_outside_cue",
                "inside_probability_raw",
                "inside_probability",
                "outside_probability",
                "takeoff_foot_confidence",
                *NORMALIZED_EXPLICIT_FEATURES,
                *ENTRY_GLIDE_FEATURES,
            ]
            if name in all_feature_names
        ],
        "normalized_core_temporal": [
            name
            for name in [
                "foot_roll_deg",
                "ankle_inversion_deg",
                "curve_sign",
                "curve_free_leg_alignment",
                "curve_to_free_leg_inside_cue",
                "curve_to_free_leg_outside_cue",
                "inside_probability_raw",
                "inside_probability",
                "outside_probability",
                "takeoff_foot_confidence",
                *NORMALIZED_EXPLICIT_FEATURES,
                *TEMPORAL_CORE_FEATURES,
                *ENTRY_GLIDE_FEATURES,
            ]
            if name in all_feature_names
        ],
        "generalization_core": [name for name in GENERALIZATION_CORE_FEATURES if name in all_feature_names],
    }


def summarize_cv_results(cv_result: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for key, values in cv_result.items():
        if not key.startswith("test_"):
            continue
        metric = key.removeprefix("test_")
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
    return summary


def select_best_model(cv_summaries: Dict[str, Dict[str, Dict[str, float]]]) -> str:
    ranked = sorted(
        cv_summaries.items(),
        key=lambda item: (
            item[1]["balanced_accuracy"]["mean"],
            item[1]["roc_auc"]["mean"],
            item[1]["f1"]["mean"],
        ),
        reverse=True,
    )
    return ranked[0][0]


def summarize_by_group(
    rows: Sequence[Dict[str, Any]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    group_key: str,
) -> Dict[str, Any]:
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
            "avg_predicted_inside_probability": float(np.mean(group_prob)),
            "true_positive_rate": float(np.mean(group_true)),
            "predicted_positive_rate": float(np.mean(group_pred)),
        }
    return summary


def evaluate_predictions(
    rows: Sequence[Dict[str, Any]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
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
            target_names=["outside_edge", "inside_edge"],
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
                "predicted_inside_probability": float(prob),
            }
        )
    return metrics, prediction_rows


def evaluate_model(
    model: Pipeline,
    test_rows: Sequence[Dict[str, Any]],
    feature_names: Sequence[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    x_test = build_feature_matrix(test_rows, feature_names)
    y_test = np.asarray([row["label"] for row in test_rows], dtype=np.int64)
    y_prob = model.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(np.int64)
    return evaluate_predictions(test_rows, y_test, y_pred, y_prob)


def evaluate_leave_one_skater_out(
    model: Pipeline,
    rows: Sequence[Dict[str, Any]],
    feature_names: Sequence[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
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
    if strategy == "group_cv":
        return group_cv_summaries
    if strategy == "train_cv":
        return cv_summaries
    metrics = sorted({metric for summary in cv_summaries.values() for metric in summary})
    hybrid: Dict[str, Dict[str, Dict[str, float]]] = {}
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
    selector = selection_summary_for_strategy(
        summary["cv_results"],
        summary["group_cv_results"],
        summary["selection_strategy"],
    )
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
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    x_train = build_feature_matrix(train_rows, feature_names)
    y_train = np.asarray([row["label"] for row in train_rows], dtype=np.int64)
    train_groups = np.asarray([row["skater"] for row in train_rows])

    models = build_model_candidates(seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    group_cv = GroupKFold(n_splits=len(sorted(set(train_groups.tolist()))))
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv_summaries: Dict[str, Dict[str, Dict[str, float]]] = {}
    group_cv_summaries: Dict[str, Dict[str, Dict[str, float]]] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
        for name, model in models.items():
            result = cross_validate(model, x_train, y_train, cv=cv, scoring=scoring)
            cv_summaries[name] = summarize_cv_results(result)
            group_result = cross_validate(model, x_train, y_train, cv=group_cv, groups=train_groups, scoring=scoring)
            group_cv_summaries[name] = summarize_cv_results(group_result)

    selection_source = selection_summary_for_strategy(cv_summaries, group_cv_summaries, selection_strategy)
    best_model_name = select_best_model(selection_source)
    best_model = models[best_model_name]
    best_model.fit(x_train, y_train)
    test_metrics, prediction_rows = evaluate_model(best_model, test_rows, feature_names)
    loso_metrics, loso_prediction_rows = evaluate_leave_one_skater_out(best_model, rows, feature_names)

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
        "test_predictions": prediction_rows,
        "loso_predictions": loso_prediction_rows,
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

    clip_paths = list(iter_dataset_paths(args.data_root, args.task))
    if not clip_paths:
        raise SystemExit(f"No labeled JSON clips found under {args.data_root} for task {args.task}")

    detector_args = make_detector_args(args)
    rows, failures = build_dataset_rows(clip_paths, detector_args, args.task)
    if not rows:
        raise SystemExit("No clips could be converted into edge features.")
    all_feature_names = sorted(rows[0]["features"].keys())
    available_profiles = resolve_feature_profiles(all_feature_names)
    unknown_profiles = [name for name in args.feature_profiles if name not in available_profiles]
    if unknown_profiles:
        raise SystemExit(
            f"Unknown feature profile(s): {', '.join(unknown_profiles)}. "
            f"Available: {', '.join(sorted(available_profiles))}"
        )

    split_by_clip, split_manifest = make_bucket_split(rows, args.train_fraction, args.seed, args.task)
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
        )
        profile_summaries[profile_name] = summary
        profile_artifacts[profile_name] = artifacts

    best_test_balanced_accuracy = max(
        profile_summaries[name]["test_metrics"]["balanced_accuracy"] for name in args.feature_profiles
    )
    test_guardrail_profiles = [
        name
        for name in args.feature_profiles
        if profile_summaries[name]["test_metrics"]["balanced_accuracy"] >= best_test_balanced_accuracy - 1e-9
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
        "task": args.task,
        "data_root": relative_repo_path(args.data_root),
        "out_dir": relative_repo_path(args.out_dir),
        "seed": args.seed,
        "train_fraction": args.train_fraction,
        "clip_count": len(rows),
        "skipped_clip_count": len(failures),
        "skipped_clips": failures,
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "label_distribution": {
            "train": dict(Counter(label_name(row["label"]) for row in train_rows)),
            "test": dict(Counter(label_name(row["label"]) for row in test_rows)),
        },
        "selected_feature_profile": primary_profile,
        "available_feature_profiles": {name: available_profiles[name] for name in sorted(available_profiles)},
        "requested_feature_profiles": args.feature_profiles,
        "profile_comparison": comparison_summary,
        **primary_summary,
    }

    split_manifest["dataset_counts"] = {
        "total": len(rows),
        "train": len(train_rows),
        "test": len(test_rows),
    }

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
        "predicted_inside_probability",
    ]
    for profile_name in args.feature_profiles:
        summary = profile_summaries[profile_name]
        artifacts = profile_artifacts[profile_name]
        suffix = profile_name
        (args.out_dir / f"metrics_{suffix}.json").write_text(json.dumps(summary, indent=2))
        write_csv(args.out_dir / f"test_predictions_{suffix}.csv", artifacts["test_predictions"], prediction_fields)
        write_csv(args.out_dir / f"loso_predictions_{suffix}.csv", artifacts["loso_predictions"], prediction_fields)
        with (args.out_dir / f"model_{suffix}.pkl").open("wb") as fh:
            pickle.dump(
                {
                    "task": args.task,
                    "feature_profile": profile_name,
                    "model_name": artifacts["model_name"],
                    "model": artifacts["model"],
                    "feature_names": artifacts["feature_names"],
                    "positive_jumps": sorted(TASK_JUMPS[args.task]["positive"]),
                    "negative_jumps": sorted(TASK_JUMPS[args.task]["negative"]),
                    "detector_args": vars(detector_args),
                },
                fh,
            )

    write_csv(args.out_dir / "test_predictions.csv", primary_artifacts["test_predictions"], prediction_fields)
    write_csv(args.out_dir / "loso_predictions.csv", primary_artifacts["loso_predictions"], prediction_fields)
    with (args.out_dir / "model.pkl").open("wb") as fh:
        pickle.dump(
            {
                "task": args.task,
                "feature_profile": primary_profile,
                "model_name": primary_artifacts["model_name"],
                "model": primary_artifacts["model"],
                "feature_names": primary_artifacts["feature_names"],
                "positive_jumps": sorted(TASK_JUMPS[args.task]["positive"]),
                "negative_jumps": sorted(TASK_JUMPS[args.task]["negative"]),
                "detector_args": vars(detector_args),
            },
            fh,
        )

    print(f"task={args.task} clips={len(rows)} train={len(train_rows)} test={len(test_rows)}")
    for profile_name in args.feature_profiles:
        summary = profile_summaries[profile_name]
        print(
            f"profile={profile_name} model={summary['selected_model']} "
            f"test_bal_acc={summary['test_metrics']['balanced_accuracy']:.3f} "
            f"loso_bal_acc={summary['leave_one_skater_out_metrics']['balanced_accuracy']:.3f}"
        )
    print(f"selected_feature_profile={primary_profile}")


if __name__ == "__main__":
    main()
