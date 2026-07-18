#!/usr/bin/env python3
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


FORCED_EVENT_ORDER = {
    "e1": 1,
    "e2": 2,
    "e3": 3,
    "e4": 4,
    "e5": 5,
    "e6": 6,
    "e7": 7,
    "e8": 8,
    None: 99,
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Run one or more mocap clips through the trained event-sequence pipeline, "
            "then reorder the final events by a forced symbolic order e1 -> e8."
        )
    )
    ap.add_argument("inputs", nargs="+", help="One or more .c3d files, JSON exports, or directories.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "processing" / "event_sequence_outputs_forced_order",
        help="Directory for per-clip forced-order event sequence JSON reports.",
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


def _forced_sort_key(event: Dict[str, Any]) -> tuple[int, str]:
    event_id = event.get("event_id")
    return (int(FORCED_EVENT_ORDER.get(event_id, 99)), str(event.get("model", "")))


def _reorder_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    reordered_events = sorted(payload["ordered_events"], key=_forced_sort_key)
    payload = dict(payload)
    payload["ordered_events"] = reordered_events
    payload["ordered_event_ids"] = [event["event_id"] for event in reordered_events]
    payload["ordered_event_labels"] = [event["label"] for event in reordered_events]
    payload["ordered_event_sequence_compact"] = [_compact_event(event) for event in reordered_events]
    payload["forced_order"] = {
        "mode": "symbolic_e1_to_e8",
        "event_dictionary": EVENT_ID_MAP,
    }
    payload["notes"] = list(payload.get("notes", [])) + [
        "This variant does not use per-video temporal ordering for the final sequence.",
        "Final ordering is forced by symbolic event id order: e1, e2, e3, e4, e5, e6, e7, e8.",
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

        out_json = args.out_dir / f"{_output_stem(path)}_event_sequence_forced.json"
        out_json.write_text(json.dumps(payload, indent=2))
        summary.append(
            {
                "input": str(path),
                "ordered_event_ids": payload["ordered_event_ids"],
                "ordered_event_labels": payload["ordered_event_labels"],
            }
        )
        print(f"{path.name}: forced_sequence={payload['ordered_event_ids']}")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_summary_csv(summary, args.out_dir / "summary.csv", forced=True)


if __name__ == "__main__":
    main()
