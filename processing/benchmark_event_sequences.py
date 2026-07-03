#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


EXPECTED_BY_JUMP = {
    "Toeloop": {
        "toe_pick": "e5",
        "direction": "e2",
        "edge": "e3",
        "landing": "e7",
    },
    "Flip": {
        "toe_pick": "e5",
        "direction": "e2",
        "edge": "e4",
        "landing": "e8",
    },
    "Lutz": {
        "toe_pick": "e5",
        "direction": "e2",
        "edge": "e3",
        "landing": "e8",
    },
    "Salchow": {
        "toe_pick": "e6",
        "direction": "e2",
        "edge": "e4",
        "landing": "e8",
    },
    "Loop": {
        "toe_pick": "e6",
        "direction": "e2",
        "edge": "e3",
        "landing": "e7",
    },
    "Axel": {
        "toe_pick": "e6",
        "direction": "e1",
        "edge": "e3",
        "landing": "e8",
    },
}

EVENT_ID_GROUPS = {
    "toe_pick": {"e5", "e6"},
    "direction": {"e1", "e2"},
    "edge": {"e3", "e4"},
    "landing": {"e7", "e8"},
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Benchmark event-sequence summary outputs against expected biomechanical "
            "properties for each jump type."
        )
    )
    ap.add_argument(
        "inputs",
        nargs="+",
        help=(
            "One or more event-sequence summary.json files. You can also pass event-sequence "
            "output directories and the script will look for summary.json inside them."
        ),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save the benchmark report as JSON.",
    )
    ap.add_argument(
        "--edge-only-for-flip-lutz",
        action="store_true",
        help=(
            "Only score edge correctness for Flip and Lutz. "
            "For Axel, Loop, Salchow, and Toeloop, edge is ignored in the exact biomechanical match."
        ),
    )
    return ap.parse_args()


def _iter_summary_files(inputs: Sequence[str]) -> Iterable[Path]:
    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            candidate = path / "summary.json"
            if candidate.is_file() and candidate not in seen:
                seen.add(candidate)
                yield candidate
            continue
        if path.is_file() and path.name == "summary.json" and path not in seen:
            seen.add(path)
            yield path


def _jump_type_from_input_path(raw_input: str) -> Optional[str]:
    path = Path(raw_input)
    if len(path.parts) < 2:
        return None
    return path.parent.name


def _extract_predicted_groups(event_ids: Sequence[Optional[str]]) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {name: None for name in EVENT_ID_GROUPS}
    for event_id in event_ids:
        if not event_id:
            continue
        for group_name, allowed in EVENT_ID_GROUPS.items():
            if event_id in allowed:
                out[group_name] = event_id
                break
    return out


def _score_record(record: Dict[str, Any], *, edge_only_for_flip_lutz: bool = False) -> Optional[Dict[str, Any]]:
    raw_input = str(record.get("input") or record.get("input_path") or "")
    jump_type = _jump_type_from_input_path(raw_input)
    if jump_type not in EXPECTED_BY_JUMP:
        return None

    expected = EXPECTED_BY_JUMP[jump_type]
    ordered_event_ids = record.get("ordered_event_ids") or []
    predicted = _extract_predicted_groups(ordered_event_ids)
    component_matches = {
        group_name: predicted[group_name] == expected[group_name]
        for group_name in EVENT_ID_GROUPS
    }

    relevant_groups = list(EVENT_ID_GROUPS.keys())
    if edge_only_for_flip_lutz and jump_type not in {"Flip", "Lutz"}:
        relevant_groups = [group_name for group_name in relevant_groups if group_name != "edge"]

    expected_id_set = {expected[group_name] for group_name in relevant_groups}
    predicted_id_set = {
        event_id
        for event_id in ordered_event_ids
        if event_id and any(event_id in EVENT_ID_GROUPS[group_name] for group_name in relevant_groups)
    }
    biomechanical_match = predicted_id_set == expected_id_set
    missing_expected_event_ids = sorted(expected_id_set - predicted_id_set)
    unexpected_event_ids = sorted(predicted_id_set - expected_id_set)
    return {
        "input": raw_input,
        "jump_type": jump_type,
        "ordered_event_ids": ordered_event_ids,
        "ordered_event_labels": record.get("ordered_event_labels") or [],
        "expected": expected,
        "predicted": predicted,
        "component_matches": component_matches,
        "relevant_groups": relevant_groups,
        "expected_event_ids": sorted(expected_id_set),
        "predicted_event_ids": sorted(predicted_id_set),
        "missing_expected_event_ids": missing_expected_event_ids,
        "unexpected_event_ids": unexpected_event_ids,
        "biomechanical_match": biomechanical_match,
    }


def _safe_rate(num: int, den: int) -> float:
    return 0.0 if den == 0 else float(num / den)


def _benchmark_rows(rows: Sequence[Dict[str, Any]], *, edge_only_for_flip_lutz: bool = False) -> Dict[str, Any]:
    total = len(rows)
    biomech_correct = sum(1 for row in rows if row["biomechanical_match"])
    incorrect_or_missing = total - biomech_correct

    per_component_counts: Dict[str, Counter] = {
        group_name: Counter()
        for group_name in EVENT_ID_GROUPS
    }
    by_jump: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_jump[row["jump_type"]].append(row)
        for group_name, ok in row["component_matches"].items():
            per_component_counts[group_name]["correct" if ok else "wrong"] += 1

    by_jump_summary: Dict[str, Any] = {}
    for jump_type, jump_rows in sorted(by_jump.items()):
        by_jump_summary[jump_type] = {
            "count": len(jump_rows),
            "biomechanically_correct_count": sum(1 for row in jump_rows if row["biomechanical_match"]),
            "biomechanically_correct_accuracy": _safe_rate(sum(1 for row in jump_rows if row["biomechanical_match"]), len(jump_rows)),
            "component_accuracy": {
                group_name: _safe_rate(
                    sum(1 for row in jump_rows if row["component_matches"][group_name]),
                    len(jump_rows),
                )
                for group_name in EVENT_ID_GROUPS
            },
            "edge_scored": (jump_type in {"Flip", "Lutz"}) if edge_only_for_flip_lutz else True,
        }

    component_accuracy = {
        group_name: _safe_rate(counts["correct"], counts["correct"] + counts["wrong"])
        for group_name, counts in per_component_counts.items()
    }

    failures = [row for row in rows if not row["biomechanical_match"]]
    return {
        "clip_count": total,
        "biomechanically_correct_count": biomech_correct,
        "biomechanically_correct_accuracy": _safe_rate(biomech_correct, total),
        "incorrect_or_missing_count": incorrect_or_missing,
        "component_accuracy": component_accuracy,
        "by_jump_type": by_jump_summary,
        "failures": failures,
    }


def main() -> None:
    args = parse_args()
    summary_files = list(_iter_summary_files(args.inputs))
    if not summary_files:
        raise SystemExit("No summary.json files found in the provided inputs.")

    scored_rows: List[Dict[str, Any]] = []
    for summary_file in summary_files:
        data = json.loads(summary_file.read_text())
        if not isinstance(data, list):
            raise SystemExit(f"{summary_file} does not contain a summary list.")
        for record in data:
            if not isinstance(record, dict):
                continue
            scored = _score_record(record, edge_only_for_flip_lutz=args.edge_only_for_flip_lutz)
            if scored is not None:
                scored_rows.append(scored)

    if not scored_rows:
        raise SystemExit("No benchmarkable jump records were found in the provided summaries.")

    report = {
        "inputs": [str(path) for path in summary_files],
        "expected_by_jump": EXPECTED_BY_JUMP,
        "benchmark_options": {
            "edge_only_for_flip_lutz": args.edge_only_for_flip_lutz,
        },
        "results": _benchmark_rows(scored_rows, edge_only_for_flip_lutz=args.edge_only_for_flip_lutz),
    }

    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2))

    results = report["results"]
    print(
        f"clips={results['clip_count']} "
        f"biomechanically_correct={results['biomechanically_correct_count']} "
        f"incorrect_or_missing={results['incorrect_or_missing_count']} "
        f"biomechanical_accuracy={results['biomechanically_correct_accuracy']:.3f}"
    )
    for group_name, acc in results["component_accuracy"].items():
        print(f"{group_name}_accuracy={acc:.3f}")
    for jump_type, summary in results["by_jump_type"].items():
        print(
            f"{jump_type}: count={summary['count']} "
            f"biomechanically_correct_accuracy={summary['biomechanically_correct_accuracy']:.3f}"
        )


if __name__ == "__main__":
    main()
