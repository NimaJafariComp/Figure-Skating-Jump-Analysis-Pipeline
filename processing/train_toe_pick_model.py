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

from detect_toe_pick_from_c3d import REPO_ROOT, _run_one


POSITIVE_JUMPS = {"Flip", "Lutz", "Toeloop"}
NEGATIVE_JUMPS = {"Axel", "Loop", "Salchow"}
IGNORED_JUMPS = {"Comb"}
CAUSAL_TAKEOFF_FEATURES = [
    "toe_gap_mm",
    "release_score",
    "toe_lag_score",
    "contact_duration_frames",
    "post_contact_frames",
    "co_motion_penalty",
    "same_foot_push_penalty",
    "free_leg_overswing_penalty",
    "lingering_contact_penalty",
    "no_release_penalty",
]
STYLE_SENSITIVE_FEATURES = {
    "airborne_duration_frames",
    "candidate_forward_offset_mm",
    "torso_ahead_of_pick_mm",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Train and evaluate a toe-jump classifier from engineered motion cues. "
            "By default this uses FS-Jump3D JSON files, ignores Comb jumps, "
            "and creates a 70/30 split inside every skater x jump_type bucket."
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
        default=REPO_ROOT / "processing" / "toe_pick_model_outputs",
        help="Directory for the split manifest, features, trained model, and reports.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20260416,
        help="Random seed for split generation and model training.",
    )
    ap.add_argument(
        "--train-fraction",
        type=float,
        default=0.70,
        help="Fraction of each skater x jump_type bucket to use for training.",
    )
    ap.add_argument(
        "--selection-strategy",
        choices=["train_cv", "group_cv"],
        default="group_cv",
        help="How to choose the final model family without touching the held-out test set.",
    )
    ap.add_argument(
        "--feature-profiles",
        nargs="+",
        default=["full"],
        help=(
            "Feature profiles to train and compare. "
            "Supported values: full, causal_takeoff, no_style_ablation."
        ),
    )
    ap.add_argument(
        "--include-comb",
        action="store_true",
        help="Include Comb clips instead of skipping them.",
    )
    ap.add_argument(
        "--window-pre",
        type=int,
        default=8,
        help="Frames before takeoff to search for toe-pick loading.",
    )
    ap.add_argument(
        "--window-post",
        type=int,
        default=2,
        help="Frames after the candidate frame to evaluate opposite-foot unloading.",
    )
    ap.add_argument(
        "--contact-mm",
        type=float,
        default=20.0,
        help="Strong toe-contact band above the foot baseline in millimeters.",
    )
    ap.add_argument(
        "--contact-mm-soft",
        type=float,
        default=30.0,
        help="Soft toe-contact band above the foot baseline in millimeters.",
    )
    ap.add_argument(
        "--max-candidate-toe-gap-mm",
        type=float,
        default=45.0,
        help="Reject toe-pick candidates whose toe is too far above the foot baseline.",
    )
    ap.add_argument(
        "--heel-lift-mm",
        type=float,
        default=35.0,
        help="Strong heel-lift threshold in millimeters.",
    )
    ap.add_argument(
        "--heel-lift-mm-soft",
        type=float,
        default=25.0,
        help="Soft heel-lift threshold in millimeters.",
    )
    ap.add_argument(
        "--other-unload-mm",
        type=float,
        default=25.0,
        help="Minimum rise of the opposite foot support to count as unloading.",
    )
    ap.add_argument(
        "--yes-threshold",
        type=float,
        default=0.62,
        help="Minimum heuristic confidence for a yes decision.",
    )
    ap.add_argument(
        "--no-threshold",
        type=float,
        default=0.42,
        help="Maximum heuristic confidence for a no decision.",
    )
    return ap.parse_args()


def make_detector_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        window_pre=args.window_pre,
        window_post=args.window_post,
        contact_mm=args.contact_mm,
        contact_mm_soft=args.contact_mm_soft,
        max_candidate_toe_gap_mm=args.max_candidate_toe_gap_mm,
        heel_lift_mm=args.heel_lift_mm,
        heel_lift_mm_soft=args.heel_lift_mm_soft,
        other_unload_mm=args.other_unload_mm,
        yes_threshold=args.yes_threshold,
        no_threshold=args.no_threshold,
    )


def jump_label(jump_type: str) -> int | None:
    if jump_type in POSITIVE_JUMPS:
        return 1
    if jump_type in NEGATIVE_JUMPS:
        return 0
    return None


def relative_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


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


def iter_dataset_paths(data_root: Path, include_comb: bool) -> Iterable[Path]:
    for path in sorted(data_root.rglob("*.json")):
        jump_type = path.parent.name
        if not include_comb and jump_type in IGNORED_JUMPS:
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


def payload_to_feature_dict(payload: Dict[str, Any]) -> Dict[str, float]:
    decision = payload["decision"]
    best_features = flatten_numeric_features(decision["best_features"])
    phase = payload["phase_summary"]
    takeoff_foot = decision.get("takeoff_foot")
    toe_pick_foot = decision.get("toe_pick_foot")

    best_features["takeoff_foot_confidence"] = float(decision["takeoff_foot_confidence"])
    best_features["airborne_duration_frames"] = float(phase["landing_frame"] - phase["takeoff_frame"])
    best_features["peak_to_takeoff_frames"] = float(phase["peak_frame"] - phase["takeoff_frame"])
    best_features["candidate_matches_takeoff_foot"] = (
        1.0 if takeoff_foot in {"L", "R"} and toe_pick_foot == takeoff_foot else 0.0
    )
    best_features["takeoff_foot_known"] = 1.0 if takeoff_foot in {"L", "R"} else 0.0
    best_features["base_l_mm"] = float(phase["base_l_mm"])
    best_features["base_r_mm"] = float(phase["base_r_mm"])
    return best_features


def build_dataset_rows(paths: Sequence[Path], detector_args: SimpleNamespace) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        payload = _run_one(path, detector_args)
        row = parse_clip_metadata(path)
        row["source_type"] = payload["source_type"]
        row["fps"] = float(payload["fps"])
        row["features"] = payload_to_feature_dict(payload)
        rows.append(row)
    return rows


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
        "positive_jumps": sorted(POSITIVE_JUMPS),
        "negative_jumps": sorted(NEGATIVE_JUMPS),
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
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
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
    profiles = {
        "full": all_names,
        "causal_takeoff": [name for name in CAUSAL_TAKEOFF_FEATURES if name in all_feature_names],
        "no_style_ablation": [name for name in all_names if name not in STYLE_SENSITIVE_FEATURES],
    }
    return profiles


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


def label_name(value: int) -> str:
    return "toe_jump" if value == 1 else "edge_jump"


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
            "avg_predicted_toe_probability": float(np.mean(group_prob)),
            "true_positive_rate": float(np.mean(group_true)),
            "predicted_positive_rate": float(np.mean(group_pred)),
        }
    return summary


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
            target_names=["edge_jump", "toe_jump"],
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
                "predicted_toe_probability": float(prob),
            }
        )
    return metrics, prediction_rows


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


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def selection_summary_for_strategy(
    cv_summaries: Dict[str, Dict[str, Dict[str, float]]],
    group_cv_summaries: Dict[str, Dict[str, Dict[str, float]]],
    strategy: str,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    return group_cv_summaries if strategy == "group_cv" else cv_summaries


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
            group_result = cross_validate(
                model,
                x_train,
                y_train,
                cv=group_cv,
                groups=train_groups,
                scoring=scoring,
            )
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


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    clip_paths = list(iter_dataset_paths(args.data_root, args.include_comb))
    if not clip_paths:
        raise SystemExit(f"No labeled JSON clips found under {args.data_root}")

    detector_args = make_detector_args(args)
    rows = build_dataset_rows(clip_paths, detector_args)
    all_feature_names = sorted(rows[0]["features"].keys())
    available_profiles = resolve_feature_profiles(all_feature_names)
    unknown_profiles = [name for name in args.feature_profiles if name not in available_profiles]
    if unknown_profiles:
        raise SystemExit(
            f"Unknown feature profile(s): {', '.join(unknown_profiles)}. "
            f"Available: {', '.join(sorted(available_profiles))}"
        )
    requested_profiles = args.feature_profiles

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
    for profile_name in requested_profiles:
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

    primary_profile = max(
        requested_profiles,
        key=lambda name: (
            selection_score(profile_summaries[name]),
            profile_summaries[name]["leave_one_skater_out_metrics"]["balanced_accuracy"],
            profile_summaries[name]["test_metrics"]["balanced_accuracy"],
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
        for name in requested_profiles
    }

    pipeline_summary = {
        "data_root": relative_repo_path(args.data_root),
        "out_dir": relative_repo_path(args.out_dir),
        "seed": args.seed,
        "train_fraction": args.train_fraction,
        "clip_count": len(rows),
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "label_distribution": {
            "train": dict(Counter(label_name(row["label"]) for row in train_rows)),
            "test": dict(Counter(label_name(row["label"]) for row in test_rows)),
        },
        "selected_feature_profile": primary_profile,
        "available_feature_profiles": {name: available_profiles[name] for name in sorted(available_profiles)},
        "requested_feature_profiles": requested_profiles,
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
        "predicted_toe_probability",
    ]
    for profile_name in requested_profiles:
        summary = profile_summaries[profile_name]
        artifacts = profile_artifacts[profile_name]
        suffix = profile_name
        (args.out_dir / f"metrics_{suffix}.json").write_text(json.dumps(summary, indent=2))
        write_csv(args.out_dir / f"test_predictions_{suffix}.csv", artifacts["test_predictions"], prediction_fields)
        write_csv(args.out_dir / f"loso_predictions_{suffix}.csv", artifacts["loso_predictions"], prediction_fields)
        with (args.out_dir / f"model_{suffix}.pkl").open("wb") as fh:
            pickle.dump(
                {
                    "feature_profile": profile_name,
                    "model_name": artifacts["model_name"],
                    "model": artifacts["model"],
                    "feature_names": artifacts["feature_names"],
                    "positive_jumps": sorted(POSITIVE_JUMPS),
                    "negative_jumps": sorted(NEGATIVE_JUMPS),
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
                "detector_args": vars(detector_args),
            },
            fh,
        )

    print(f"clips={len(rows)} train={len(train_rows)} test={len(test_rows)}")
    for profile_name in requested_profiles:
        summary = profile_summaries[profile_name]
        test_metrics = summary["test_metrics"]
        loso_metrics = summary["leave_one_skater_out_metrics"]
        print(
            f"profile={profile_name} "
            f"model={summary['selected_model']} "
            f"test_bal_acc={test_metrics['balanced_accuracy']:.3f} "
            f"loso_bal_acc={loso_metrics['balanced_accuracy']:.3f}"
        )
    print(f"selected_feature_profile={primary_profile}")


if __name__ == "__main__":
    main()
