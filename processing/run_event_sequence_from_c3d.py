#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

try:
    from detect_toe_pick_from_c3d import REPO_ROOT, _iter_input_files, _stable_name
    from detect_toe_pick_from_c3d import _run_one as _run_toe_pick
    from detect_edge_type_from_c3d import _run_one as _run_edge_type
    from detect_forward_backward_from_c3d import _run_one as _run_forward_backward
    from detect_same_foot_from_c3d import _run_one as _run_same_foot
    from train_toe_pick_model import payload_to_feature_dict as toe_payload_to_feature_dict
    from train_edge_type_model import (
        add_normalized_edge_features,
        compute_scale_features as edge_compute_scale_features,
        compute_temporal_edge_features,
        payload_to_feature_dict as edge_payload_to_feature_dict,
    )
    from train_forward_backward_model import payload_to_feature_dict as forward_payload_to_feature_dict
    from train_same_foot_model import payload_to_feature_dict as same_payload_to_feature_dict
except ModuleNotFoundError:
    from processing.detect_toe_pick_from_c3d import REPO_ROOT, _iter_input_files, _stable_name
    from processing.detect_toe_pick_from_c3d import _run_one as _run_toe_pick
    from processing.detect_edge_type_from_c3d import _run_one as _run_edge_type
    from processing.detect_forward_backward_from_c3d import _run_one as _run_forward_backward
    from processing.detect_same_foot_from_c3d import _run_one as _run_same_foot
    from processing.train_toe_pick_model import payload_to_feature_dict as toe_payload_to_feature_dict
    from processing.train_edge_type_model import (
        add_normalized_edge_features,
        compute_scale_features as edge_compute_scale_features,
        compute_temporal_edge_features,
        payload_to_feature_dict as edge_payload_to_feature_dict,
    )
    from processing.train_forward_backward_model import payload_to_feature_dict as forward_payload_to_feature_dict
    from processing.train_same_foot_model import payload_to_feature_dict as same_payload_to_feature_dict


EVENT_ID_MAP = {
    "toe_pick yes": "e5",
    "toe_pick no": "e6",
    "forward jump": "e1",
    "backward jump": "e2",
    "takeoff edge out": "e3",
    "edge inside": "e4",
    "land same": "e7",
    "land diff": "e8",
}

MODEL_PATHS = {
    "toe_pick": REPO_ROOT / "processing" / "toe_pick_model_outputs_80_20_traincv" / "model.pkl",
    "edge_type": REPO_ROOT / "processing" / "edge_type_model_outputs_flip_lutz_loso_tuned" / "model.pkl",
    "forward_backward": REPO_ROOT / "processing" / "forward_backward_model_outputs_80_20" / "model.pkl",
    "same_foot": REPO_ROOT / "processing" / "same_foot_model_outputs_best_loso" / "model.pkl",
}

TIEBREAK_PRIORITY = {}
CSV_EVENT_TOKEN_MAP = {
    "toe_pick yes": "TOE_PICK",
    "toe_pick no": "NO_TOE_PICK",
    "forward jump": "FORWARD_TAKEOFF",
    "backward jump": "BACKWARD_TAKEOFF",
    "takeoff edge out": "OUTSIDE_EDGE",
    "edge inside": "INSIDE_EDGE",
    "land same": "LAND_SAME",
    "land diff": "LAND_DIFF",
}


def _output_stem(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(REPO_ROOT.resolve())
        parts = rel.with_suffix("").parts
    except ValueError:
        parts = path.with_suffix("").parts
    return "__".join(part.replace(" ", "_") for part in parts)


def _summary_csv_row(record: Dict[str, Any], *, forced: bool = False) -> Dict[str, str]:
    input_path = Path(str(record.get("input") or record.get("input_path") or ""))
    base_name = _output_stem(input_path)
    file_name = f"{base_name}_event_sequence_forced.json" if forced else f"{base_name}_event_sequence.json"
    row_name = file_name.removesuffix("_event_sequence_forced.json").removesuffix("_event_sequence.json")
    labels = [label for label in (record.get("ordered_event_labels") or []) if label]
    event_ids = [event_id for event_id in (record.get("ordered_event_ids") or []) if event_id]
    mapped_tokens = [CSV_EVENT_TOKEN_MAP.get(label, label.upper().replace(" ", "_")) for label in labels]
    return {
        "file": file_name,
        "name": row_name,
        "tokens": " ".join(mapped_tokens),
        "mapped_tokens": json.dumps(labels),
        "events": " ".join(event_ids),
        "sequence": json.dumps(event_ids),
        "unknown_tokens": "",
    }


def _write_summary_csv(summary: List[Dict[str, Any]], out_path: Path, *, forced: bool = False) -> None:
    fieldnames = ["file", "name", "tokens", "mapped_tokens", "events", "sequence", "unknown_tokens"]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in summary:
            writer.writerow(_summary_csv_row(record, forced=forced))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Run one or more mocap clips through the forward/backward, edge type, "
            "toe-pick, and same-foot detectors, then output each clip as an ordered "
            "sequence of e_i events using clip-specific frames and windows."
        )
    )
    ap.add_argument("inputs", nargs="+", help="One or more .c3d files, JSON exports, or directories.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "processing" / "event_sequence_outputs",
        help="Directory for per-clip ordered event sequence JSON reports.",
    )
    ap.add_argument(
        "--qtm-parts-mode",
        choices=["merge", "legacy_first_fallback"],
        default="merge",
        help=(
            "How to load multipart QTM marker tracks. Must match the mode the models "
            "were trained with. `legacy_first_fallback` reproduces the legacy "
            "first-part rows, but merges tracks too short to score."
        ),
    )
    return ap.parse_args()


def _toe_pick_args(qtm_parts_mode: str) -> SimpleNamespace:
    return SimpleNamespace(
        qtm_parts_mode=qtm_parts_mode,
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


def _edge_args(qtm_parts_mode: str) -> SimpleNamespace:
    return SimpleNamespace(
        qtm_parts_mode=qtm_parts_mode,
        window_pre=4,
        signal_smooth_frames=5,
        prob_smooth_frames=5,
        yes_threshold=0.60,
        no_threshold=0.40,
    )


def _forward_args(qtm_parts_mode: str) -> SimpleNamespace:
    return SimpleNamespace(
        qtm_parts_mode=qtm_parts_mode,
        window_pre=4,
        global_window_pre=12,
        signal_smooth_frames=5,
        prob_smooth_frames=5,
        yes_threshold=0.60,
        no_threshold=0.40,
    )


def _same_foot_args(qtm_parts_mode: str) -> SimpleNamespace:
    return SimpleNamespace(
        qtm_parts_mode=qtm_parts_mode,
        window_post=10,
        signal_smooth_frames=5,
        yes_threshold=0.60,
        no_threshold=0.40,
    )


def _load_model_artifact(name: str) -> Dict[str, Any]:
    return pickle.loads(MODEL_PATHS[name].read_bytes())


def _predict_binary(model_artifact: Dict[str, Any], features: Dict[str, float]) -> tuple[int, float, float]:
    feature_names = list(model_artifact["feature_names"])
    x = [[float(features.get(name, 0.0)) for name in feature_names]]
    prob = float(model_artifact["model"].predict_proba(x)[0, 1])
    pred = 1 if prob >= 0.5 else 0
    confidence = abs(prob - 0.5) * 2.0
    return pred, prob, confidence


def _label_and_id_for_forward(value: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if value == "forward":
        return "forward jump", EVENT_ID_MAP["forward jump"]
    if value == "backward":
        return "backward jump", EVENT_ID_MAP["backward jump"]
    return None, None


def _label_and_id_for_edge(value: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if value == "outside":
        return "takeoff edge out", EVENT_ID_MAP["takeoff edge out"]
    if value == "inside":
        return "edge inside", EVENT_ID_MAP["edge inside"]
    return None, None


def _label_and_id_for_toe(value: Optional[bool]) -> tuple[Optional[str], Optional[str]]:
    if value is True:
        return "toe_pick yes", EVENT_ID_MAP["toe_pick yes"]
    if value is False:
        return "toe_pick no", EVENT_ID_MAP["toe_pick no"]
    return None, None


def _label_and_id_for_same_foot(value: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if value == "same_foot":
        return "land same", EVENT_ID_MAP["land same"]
    if value == "different_foot":
        return "land diff", EVENT_ID_MAP["land diff"]
    return None, None


def _build_event(
    *,
    model_name: str,
    label: Optional[str],
    event_id: Optional[str],
    temporal_kind: str,
    anchor_frame: int,
    window_start: int,
    window_end: int,
    confidence: float,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "model": model_name,
        "label": label,
        "event_id": event_id,
        "temporal_kind": temporal_kind,
        "anchor_frame": int(anchor_frame),
        "window_start": int(window_start),
        "window_end": int(window_end),
        "confidence": float(confidence),
        "value_known": bool(label is not None and event_id is not None),
        "raw_decision": payload["decision"],
    }


def _forward_event(payload: Dict[str, Any], model_artifact: Dict[str, Any], path: Path) -> Dict[str, Any]:
    decision = payload["decision"]
    best = decision["best_features"]
    pred, prob, confidence = _predict_binary(model_artifact, forward_payload_to_feature_dict(payload, path))
    predicted_value = "forward" if pred == 1 else "backward"
    label, event_id = _label_and_id_for_forward(predicted_value)
    anchor = int(decision["direction_frame"])
    takeoff = int(decision["takeoff_frame"])
    start = int(best.get("global_anchor_frame", max(0, takeoff - 12)))
    end = int(takeoff)
    model_payload = {
        "decision": {
            **decision,
            "value": predicted_value,
            "forward_probability": prob,
            "backward_probability": 1.0 - prob,
            "confidence": confidence,
            "model_name": model_artifact.get("model_name"),
            "feature_profile": model_artifact.get("feature_profile"),
        }
    }
    return _build_event(
        model_name="forward_backward",
        label=label,
        event_id=event_id,
        temporal_kind="range",
        anchor_frame=anchor,
        window_start=min(start, end),
        window_end=max(start, end),
        confidence=confidence,
        payload=model_payload,
    )


def _edge_event(payload: Dict[str, Any], model_artifact: Dict[str, Any], path: Path) -> Dict[str, Any]:
    decision = payload["decision"]
    best = decision["best_features"]
    base_features = edge_payload_to_feature_dict(payload)
    scales = edge_compute_scale_features(path, payload["decision"].get("takeoff_foot"))
    features = add_normalized_edge_features(base_features, scales)
    features.update(compute_temporal_edge_features(payload, scales))
    pred, prob, confidence = _predict_binary(model_artifact, features)
    predicted_value = "inside" if pred == 1 else "outside"
    label, event_id = _label_and_id_for_edge(predicted_value)
    anchor = int(decision["edge_frame"])
    takeoff = int(decision["takeoff_frame"])
    start = max(0, min(anchor, takeoff) - 1)
    end = max(anchor, takeoff)
    model_payload = {
        "decision": {
            **decision,
            "value": predicted_value,
            "inside_probability": prob,
            "outside_probability": 1.0 - prob,
            "confidence": confidence,
            "model_name": model_artifact.get("model_name"),
            "feature_profile": model_artifact.get("feature_profile"),
        }
    }
    return _build_event(
        model_name="edge_type",
        label=label,
        event_id=event_id,
        temporal_kind="point",
        anchor_frame=anchor,
        window_start=anchor,
        window_end=anchor,
        confidence=confidence,
        payload=model_payload,
    )


def _toe_event(payload: Dict[str, Any], model_artifact: Dict[str, Any]) -> Dict[str, Any]:
    decision = payload["decision"]
    best = decision["best_features"]
    pred, prob, confidence = _predict_binary(model_artifact, toe_payload_to_feature_dict(payload))
    predicted_value = True if pred == 1 else False
    label, event_id = _label_and_id_for_toe(predicted_value)
    anchor = int(decision["toe_pick_frame"])
    model_payload = {
        "decision": {
            **decision,
            "value": predicted_value,
            "confidence": confidence,
            "model_probability": prob,
            "model_name": model_artifact.get("model_name"),
            "feature_profile": model_artifact.get("feature_profile"),
        }
    }
    return _build_event(
        model_name="toe_pick",
        label=label,
        event_id=event_id,
        temporal_kind="point",
        anchor_frame=anchor,
        window_start=anchor,
        window_end=anchor,
        confidence=confidence,
        payload=model_payload,
    )


def _same_foot_event(payload: Dict[str, Any], model_artifact: Dict[str, Any], path: Path) -> Dict[str, Any]:
    decision = payload["decision"]
    pred, prob, confidence = _predict_binary(model_artifact, same_payload_to_feature_dict(payload, path))
    predicted_value = "same_foot" if pred == 1 else "different_foot"
    label, event_id = _label_and_id_for_same_foot(predicted_value)
    anchor = int(decision["landing_frame"])
    start = int(decision["landing_frame"])
    end = int(decision["landing_frame"])
    model_payload = {
        "decision": {
            **decision,
            "value": predicted_value,
            "same_foot_probability": prob,
            "different_foot_probability": 1.0 - prob,
            "confidence": confidence,
            "model_name": model_artifact.get("model_name"),
            "feature_profile": model_artifact.get("feature_profile"),
        }
    }
    return _build_event(
        model_name="same_foot",
        label=label,
        event_id=event_id,
        temporal_kind="outcome_at_landing",
        anchor_frame=anchor,
        window_start=min(start, end),
        window_end=max(start, end),
        confidence=confidence,
        payload=model_payload,
    )


def _sort_key(event: Dict[str, Any]) -> tuple[int, int, int, int]:
    duration = int(event["window_end"]) - int(event["window_start"])
    return (
        int(TIEBREAK_PRIORITY.get(str(event["model"]), 2)),
        int(event["anchor_frame"]),
        int(event["window_start"]),
        duration,
    )


def _compact_event(event: Dict[str, Any]) -> Dict[str, Any]:
    compact = {
        "event_id": event["event_id"],
        "label": event["label"],
        "temporal_kind": event["temporal_kind"],
        "anchor": int(event["anchor_frame"]),
        "start": int(event["window_start"]),
        "end": int(event["window_end"]),
    }
    if event["temporal_kind"] == "point":
        compact["frame"] = int(event["anchor_frame"])
    if event["temporal_kind"] == "outcome_at_landing":
        compact["landing_frame"] = int(event["anchor_frame"])
    return compact


def _run_clip(path: Path, qtm_parts_mode: str = "merge") -> Dict[str, Any]:
    toe_model = _load_model_artifact("toe_pick")
    edge_model = _load_model_artifact("edge_type")
    forward_model = _load_model_artifact("forward_backward")
    same_model = _load_model_artifact("same_foot")

    toe_payload = _run_toe_pick(path, _toe_pick_args(qtm_parts_mode))
    edge_payload = _run_edge_type(path, _edge_args(qtm_parts_mode))
    forward_payload = _run_forward_backward(path, _forward_args(qtm_parts_mode))
    same_payload = _run_same_foot(path, _same_foot_args(qtm_parts_mode))

    events = [
        _forward_event(forward_payload, forward_model, path),
        _edge_event(edge_payload, edge_model, path),
        _toe_event(toe_payload, toe_model),
        _same_foot_event(same_payload, same_model, path),
    ]
    ordered = sorted(events, key=_sort_key)
    ordered_ids = [event["event_id"] for event in ordered]
    ordered_labels = [event["label"] for event in ordered]
    compact_sequence = [_compact_event(event) for event in ordered]

    shared_phase = {
        "takeoff_frame": int(forward_payload["phase_summary"]["takeoff_frame"]),
        "landing_frame": int(forward_payload["phase_summary"]["landing_frame"]),
        "peak_frame": int(forward_payload["phase_summary"]["peak_frame"]),
    }
    return {
        "input_path": str(path.resolve()),
        "source_type": forward_payload["source_type"],
        "fps": float(forward_payload["fps"]),
        "shared_phase": shared_phase,
        "event_dictionary": EVENT_ID_MAP,
        "ordered_event_ids": ordered_ids,
        "ordered_event_labels": ordered_labels,
        "ordered_event_sequence_compact": compact_sequence,
        "ordered_events": ordered,
        "notes": [
            "Each event keeps detector-derived timing windows, but the final label comes from the saved trained model for that task.",
            "Events are sorted by clip-specific anchor moments, not by a manually imposed global order.",
            "Toe-pick is represented as a point event at one frame.",
            "Edge type is represented as a point event near takeoff.",
            "Forward/backward is represented as a range over the approach-to-takeoff window.",
            "The same-foot event is treated as a landing outcome, so its time is the landing frame.",
            "Ordering uses anchor time for all four event types; start/end are kept as supporting model-window metadata.",
            "If two events share the same anchor frame, ties are broken by window start and duration; exact residual ties retain stable input order.",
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
            payload = _run_clip(path, qtm_parts_mode=args.qtm_parts_mode)
        except Exception as exc:
            summary.append(
                {
                    "input": str(path),
                    "ordered_event_ids": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"{path.name}: ERROR {type(exc).__name__}: {exc}")
            continue

        out_json = args.out_dir / f"{_output_stem(path)}_event_sequence.json"
        out_json.write_text(json.dumps(payload, indent=2))
        summary.append(
            {
                "input": str(path),
                "ordered_event_ids": payload["ordered_event_ids"],
                "ordered_event_labels": payload["ordered_event_labels"],
            }
        )
        print(f"{path.name}: sequence={payload['ordered_event_ids']}")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_summary_csv(summary, args.out_dir / "summary.csv")


if __name__ == "__main__":
    main()
