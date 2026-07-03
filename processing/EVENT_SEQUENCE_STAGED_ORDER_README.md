# Staged Event Sequence Pipeline (`run_event_sequence_staged_order_from_c3d.py`)

This document explains how the staged event-sequence script works:

- `processing/run_event_sequence_staged_order_from_c3d.py`

It produces one 4-event sequence per clip using the **best saved trained models** for each event type, then applies a **staged ordering rule** to make the sequence consistent for downstream clustering.

Despite the script name, the recommended workflow in this repo is to run it on the QTM-exported `FS-Jump3D/json` clips unless you specifically need raw `c3d` inputs.

## Event Dictionary

The script uses this event dictionary:

```text
forward jump     -> e1
backward jump    -> e2
takeoff edge out -> e3
edge inside      -> e4
toe_pick yes     -> e5
toe_pick no      -> e6
land same        -> e7
land diff        -> e8
```

Each clip yields exactly one event from each group:

- direction: `e1` or `e2`
- edge: `e3` or `e4`
- toe: `e5` or `e6`
- landing: `e7` or `e8`

## Inputs

You can pass:

- a `.c3d` file
- a QTM-exported `.json` file
- a directory (the script will recursively find `.c3d`/`.json`)

Comb videos are typically excluded by the caller (for full-dataset runs we use a `find | rg -v '/Comb/'` pattern).

## What “Best Models” Means Here

This script does **not** rely on raw heuristic decisions as the final output.

Instead, for each event type it:

1. runs the corresponding detector code to extract timing + features
2. loads the saved trained `model.pkl`
3. uses the trained model prediction as the final label / `e_i`

The trained models are loaded through `processing/run_event_sequence_from_c3d.py`, and are currently:

- toe-pick: `processing/toe_pick_model_outputs_80_20_traincv/model.pkl`
- edge type: `processing/edge_type_model_outputs_flip_lutz_loso_tuned/model.pkl`
- forward/backward: `processing/forward_backward_model_outputs_80_20/model.pkl`
- same-foot: `processing/same_foot_model_outputs_best_loso/model.pkl`

## Temporal Fields Produced Per Event

Each clip produces four events, and each event has timing metadata:

- `anchor_frame`: the frame used as the main detection moment for ordering
- `window_start`, `window_end`: the model’s support window (kept for debugging)

Event types are represented as:

- forward/backward (`e1/e2`): `range`
- edge (`e3/e4`): `point`
- toe (`e5/e6`): `point`
- landing (`e7/e8`): `outcome_at_landing`

In the compact output, the script exposes:

- `anchor`, `start`, `end`
- `frame` for point events
- `landing_frame` for landing outcomes

## Staged Ordering Rule (The Key Behavior)

The final per-clip sequence is **not purely time-based**.

It is ordered in three stages:

1. **Stage 1:** `e1–e4` (direction + edge)
2. **Stage 2:** `e5/e6` (toe-pick yes/no)
3. **Stage 3:** `e7/e8` (landing outcome)

This guarantees:

- `e7/e8` is always at the end if present
- `e5/e6` is always immediately before `e7/e8`
- direction/edge decisions always appear at the front

### Ordering inside Stage 1 (e1–e4)

Inside the `e1–e4` block, events are ordered by their `anchor_frame` (earlier anchor first).

If **edge** and **direction** share the same `anchor_frame`, edge is placed first:

- edge (`e3/e4`) before direction (`e1/e2`)

This is meant to avoid unstable ordering when both are “detected at takeoff”.

### Ordering inside Stage 2 and Stage 3

- Stage 2 is just the toe-pick event (`e5` or `e6`)
- Stage 3 is just the landing event (`e7` or `e8`)

So there is no additional ordering ambiguity there.

## Outputs

For each processed clip, the script writes:

- one JSON file:
  - `*_event_sequence_staged.json`

And for the full run directory it writes:

- `summary.json`
  - one row per clip containing `ordered_event_ids` and `ordered_event_labels`
- `summary.csv`
  - a clustering-friendly CSV (columns: `file,name,tokens,mapped_tokens,events,sequence,unknown_tokens`)

The key fields used downstream are:

- `ordered_event_ids` (the `e_i` sequence)
- `ordered_event_sequence_compact` (same sequence + timing metadata)

## How to Run

Single clip:

```bash
python3 processing/run_event_sequence_staged_order_from_c3d.py \
  FS-Jump3D/json/Skater_C/Lutz/Lutz_5.json \
  --out-dir processing/event_sequence_outputs_staged_test_json
```

All non-Comb clips:

```bash
rm -rf processing/event_sequence_outputs_staged_all_json
mkdir -p processing/event_sequence_outputs_staged_all_json
find FS-Jump3D/json -type f -name '*.json' | rg -v '/Comb/' | sort | tr '\n' '\0' | \
  xargs -0 python3 processing/run_event_sequence_staged_order_from_c3d.py \
    --out-dir processing/event_sequence_outputs_staged_all_json
```

## When to Use This Variant

Use the staged-order variant when you need:

- stable “front/middle/end” sequence structure for clustering or graph-based analysis
- landing always last
- toe-pick always immediately before landing

If you want pure time-ordering (no staging), use:

- `processing/run_event_sequence_from_c3d.py`

If you want fully forced symbolic ordering (`e1 -> e8`), use:

- `processing/run_event_sequence_forced_order_from_c3d.py`
