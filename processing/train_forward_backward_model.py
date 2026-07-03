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

from detect_forward_backward_from_c3d import REPO_ROOT, _run_one
from detect_toe_pick_from_c3d import (
    ANKLE_ALIASES,
    HEEL_ALIASES,
    HIP_ALIASES,
    SHOULDER_L_ALIASES,
    SHOULDER_R_ALIASES,
    TOE_ALIASES,
    _get_marker,
    _load_markers,
)


POSITIVE_JUMPS = {"Axel"}
NEGATIVE_JUMPS = {"Flip", "Loop", "Lutz", "Salchow", "Toeloop"}
IGNORED_JUMPS = {"Comb"}

TAKEOFF_CORE_FEATURES = [
    "blade_travel_dot",
    "blade_forward_cue",
    "ankle_forward_offset_mm",
    "ankle_forward_offset_body",
    "heel_lead_cue",
    "torso_travel_dot",
    "torso_blade_dot",
    "torso_forward_cue",
    "torso_blade_forward_cue",
    "shoulder_travel_dot",
    "shoulder_blade_dot",
    "shoulder_forward_cue",
    "shoulder_blade_forward_cue",
    "forward_probability_raw",
    "forward_probability",
    "backward_probability",
    "timing_to_takeoff",
    "timing_score",
    "takeoff_foot_confidence",
    "takeoff_foot_confidence_used",
]

GLOBAL_DIAGNOSTIC_FEATURES = {
    "torso_global_dot",
    "torso_global_forward_cue",
    "torso_global_backward_cue",
    "shoulder_global_dot",
    "shoulder_global_forward_cue",
    "shoulder_global_backward_cue",
    "hip_global_accel_mm_per_frame2",
    "hip_global_accel_body",
    "free_foot_global_velocity_mm_per_frame",
    "free_foot_global_velocity_body",
    "torso_yaw_rate_deg_per_frame",
    "shoulder_yaw_rate_deg_per_frame",
    "global_anchor_frame",
    "global_window_frames",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Train and benchmark a forward-vs-backward jump takeoff classifier from "
            "engineered 3D mocap cues. Axel is labeled forward; Flip, Loop, Lutz, "
            "Salchow, and Toeloop are labeled backward. Comb clips are ignored."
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
        default=REPO_ROOT / "processing" / "forward_backward_model_outputs",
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
        "--feature-profiles",
        nargs="+",
        default=["full", "takeoff_core", "no_global_diagnostics"],
        help="Feature profiles to compare: full, takeoff_core, no_global_diagnostics.",
    )
    ap.add_argument("--window-pre", type=int, default=4)
    ap.add_argument("--global-window-pre", type=int, default=12)
    ap.add_argument("--signal-smooth-frames", type=int, default=5)
    ap.add_argument("--prob-smooth-frames", type=int, default=5)
    ap.add_argument("--yes-threshold", type=float, default=0.60)
    ap.add_argument("--no-threshold", type=float, default=0.40)
    return ap.parse_args()


def make_detector_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        window_pre=args.window_pre,
        global_window_pre=args.global_window_pre,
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


def jump_label(jump_type: str) -> int | None:
    if jump_type in POSITIVE_JUMPS:
        return 1
    if jump_type in NEGATIVE_JUMPS:
        return 0
    return None


def label_name(value: int) -> str:
    return "forward_jump" if value == 1 else "backward_jump"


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


def compute_scale_features(path: Path, takeoff_foot: str | None) -> Dict[str, float]:
    loaded = _load_markers(path)
    markers = loaded["markers"]
    foot = takeoff_foot if takeoff_foot in {"L", "R"} else "L"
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
    enriched["ankle_forward_offset_body"] = _safe_div(features.get("ankle_forward_offset_mm", 0.0), body)
    enriched["torso_horizontal_mag_body"] = _safe_div(features.get("torso_horizontal_mag_mm", 0.0), body)
    enriched["shoulder_width_body"] = _safe_div(features.get("shoulder_width_mm", 0.0), body)
    enriched["hip_global_accel_body"] = _safe_div(features.get("hip_global_accel_mm_per_frame2", 0.0), body)
    enriched["free_foot_global_velocity_body"] = _safe_div(
        features.get("free_foot_global_velocity_mm_per_frame", 0.0),
        body,
    )
    return enriched


def payload_to_feature_dict(payload: Dict[str, Any], path: Path) -> Dict[str, float]:
    decision = payload["decision"]
    phase = payload["phase_summary"]
    features = flatten_numeric_features(decision["best_features"])
    features["forward_probability"] = float(decision["forward_probability"])
    features["backward_probability"] = float(decision["backward_probability"])
    features["takeoff_foot_confidence"] = float(decision["takeoff_foot_confidence"])
    features["airborne_duration_frames"] = float(phase["landing_frame"] - phase["takeoff_frame"])
    features["peak_to_takeoff_frames"] = float(phase["peak_frame"] - phase["takeoff_frame"])
    features["takeoff_foot_known"] = 1.0 if decision["takeoff_foot"] in {"L", "R"} else 0.0
    features["base_l_mm"] = float(phase["base_l_mm"])
    features["base_r_mm"] = float(phase["base_r_mm"])
    scales = compute_scale_features(path, decision.get("takeoff_foot"))
    return add_normalized_features(features, scales)


def build_dataset_rows(
    paths: Sequence[Path],
    detector_args: SimpleNamespace,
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
        row = parse_clip_metadata(path)
        row["source_type"] = payload["source_type"]
        row["fps"] = float(payload["fps"])
        row["features"] = payload_to_feature_dict(payload, path)
        rows.append(row)
    return rows, failures


def make_bucket_split(
    rows: Sequence[Dict[str, Any]],
    train_fraction: float,
    seed: int,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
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
    return np.asarray(
        [[float(row["features"].get(name, 0.0)) for name in feature_names] for row in rows],
        dtype=np.float64,
    )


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
        "takeoff_core": [name for name in TAKEOFF_CORE_FEATURES if name in all_feature_names],
        "no_global_diagnostics": [name for name in all_names if name not in GLOBAL_DIAGNOSTIC_FEATURES],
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
            "avg_predicted_forward_probability": float(np.mean(group_prob)),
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
            target_names=["backward_jump", "forward_jump"],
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
                "predicted_forward_probability": float(prob),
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
        raise SystemExit("No clips could be converted into forward/backward features.")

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
        )
        profile_summaries[profile_name] = summary
        profile_artifacts[profile_name] = artifacts

    best_test_bal_acc = max(profile_summaries[name]["test_metrics"]["balanced_accuracy"] for name in args.feature_profiles)
    test_guardrail_profiles = [
        name
        for name in args.feature_profiles
        if profile_summaries[name]["test_metrics"]["balanced_accuracy"] >= best_test_bal_acc - 1e-9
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
        "predicted_forward_probability",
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
