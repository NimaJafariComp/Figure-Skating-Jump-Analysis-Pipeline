#!/usr/bin/env python3
"""Build staged event sequences with timing-aware tie breakers.

Stage precedence remains e1-e4, then e5/e6, then e7/e8. Within a stage,
events are ordered by anchor frame, then window start, then window duration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

try:
    from run_event_sequence_from_c3d import (
        EVENT_ID_MAP,
        REPO_ROOT,
        _compact_event,
        _iter_input_files,
        _output_stem,
        _run_clip,
        _write_summary_csv,
    )
except ModuleNotFoundError:
    from processing.run_event_sequence_from_c3d import (
        EVENT_ID_MAP,
        REPO_ROOT,
        _compact_event,
        _iter_input_files,
        _output_stem,
        _run_clip,
        _write_summary_csv,
    )


EVENT_STAGE = {
    "e1": 1,
    "e2": 1,
    "e3": 1,
    "e4": 1,
    "e5": 2,
    "e6": 2,
    "e7": 3,
    "e8": 3,
    None: 99,
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Run the event-sequence pipeline, then apply staged ordering with "
            "anchor frame, window start, and duration tie breakers."
        )
    )
    ap.add_argument("inputs", nargs="+", help="One or more .c3d files, JSON exports, or directories.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "processing" / "event_sequence_outputs_stagedV2",
        help="Directory for stagedV2 event sequence JSON reports.",
    )
    ap.add_argument(
        "--qtm-parts-mode",
        choices=["merge", "legacy_first_fallback"],
        default="merge",
        help=(
            "How to load multipart QTM marker tracks. Must match the mode the models "
            "were trained with."
        ),
    )
    return ap.parse_args()


def _staged_v2_sort_key(event: Dict[str, Any]) -> tuple[int, int, int, int]:
    window_start = int(event["window_start"])
    window_end = int(event["window_end"])
    duration = window_end - window_start
    return (
        int(EVENT_STAGE.get(event.get("event_id"), 99)),
        int(event["anchor_frame"]),
        window_start,
        duration,
    )


def _reorder_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    reordered_events = sorted(payload["ordered_events"], key=_staged_v2_sort_key)
    payload = dict(payload)
    payload["ordered_events"] = reordered_events
    payload["ordered_event_ids"] = [event["event_id"] for event in reordered_events]
    payload["ordered_event_labels"] = [event["label"] for event in reordered_events]
    payload["ordered_event_sequence_compact"] = [_compact_event(event) for event in reordered_events]
    payload["staged_order"] = {
        "mode": "e1_e4_then_e5_e6_then_e7_e8",
        "version": "V2",
        "event_dictionary": EVENT_ID_MAP,
        "stages": {
            "stage_1": ["e1", "e2", "e3", "e4"],
            "stage_2": ["e5", "e6"],
            "stage_3": ["e7", "e8"],
        },
        "within_stage_sort": ["anchor_frame", "window_start", "duration"],
    }
    payload["notes"] = list(payload.get("notes", [])) + [
        "This variant uses stagedV2 ordering: e1-e4 first, then e5/e6, then e7/e8.",
        "Within each stage, events are ordered by anchor frame.",
        "Ties use window start, then window duration; exact residual ties retain stable input order.",
        "Ties are linearized deterministically; simultaneous events are not represented as a separate state.",
    ]
    return payload


def main() -> None:
    args = parse_args()
    files = list(_iter_input_files(args.inputs))
    if not files:
        raise SystemExit("No .c3d or .json inputs found.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: List[Dict[str, Any]] = []
    for path in files:
        try:
            payload = _reorder_payload(_run_clip(path, qtm_parts_mode=args.qtm_parts_mode))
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

        out_json = args.out_dir / f"{_output_stem(path)}_event_sequence_stagedV2.json"
        out_json.write_text(json.dumps(payload, indent=2))
        summary.append(
            {
                "input": str(path),
                "ordered_event_ids": payload["ordered_event_ids"],
                "ordered_event_labels": payload["ordered_event_labels"],
            }
        )
        print(f"{path.name}: stagedV2_sequence={payload['ordered_event_ids']}")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_summary_csv(summary, args.out_dir / "summary.csv")


if __name__ == "__main__":
    main()
