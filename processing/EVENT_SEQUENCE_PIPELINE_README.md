# Event Sequence Pipeline README

## What This Script Does

[run_event_sequence_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/run_event_sequence_from_c3d.py:1) takes one mocap clip and turns it into an ordered sequence of event symbols `e_i`.

Despite the script name, the recommended workflow in this repo is to run it on the QTM-exported `FS-Jump3D/json` clips unless you specifically need raw `c3d` inputs.

The script runs the clip through four trained jump-property models:

- forward vs backward
- edge type
- toe-pick
- same-foot vs different-foot

It then maps those predictions to this event dictionary:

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

The final output for each clip is an ordered per-video event sequence, not just four independent labels.

## Important Design Choice

The script does **not** send raw video or raw C3D directly into the saved models.

Instead it does this:

1. load one clip
2. run the existing detector code to extract the same features and timing windows used during training
3. feed those numeric features into the saved trained `model.pkl` files
4. use the trained model outputs as the final labels
5. keep the detector-derived timing windows for temporal ordering

So:

- scripts are used for feature extraction and timing
- trained models are used for final prediction

That means the event sequence reflects the best kept trained systems, not only the earlier raw detector decisions.

## Which Saved Models Are Used

The script currently loads these kept model artifacts:

- [toe_pick_model_outputs_80_20_traincv/model.pkl](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/toe_pick_model_outputs_80_20_traincv/model.pkl)
- [edge_type_model_outputs_flip_lutz_loso_tuned/model.pkl](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/model.pkl)
- [forward_backward_model_outputs_80_20/model.pkl](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20/model.pkl)
- [same_foot_model_outputs_best_loso/model.pkl](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/same_foot_model_outputs_best_loso/model.pkl)

## Temporal Representation

The four event types are not treated as the same kind of time object.

### 1. Forward/Backward

This is represented as a `range`.

Reason:

- forward/backward is expressed over the approach-to-takeoff window
- it is not one exact frame

Fields:

- `temporal_kind = "range"`
- `start` = beginning of its approach window
- `end` = takeoff frame
- `anchor` = strongest detector evidence frame inside that window

For ordering, this event uses its `anchor`, not its `start`.
That matches the idea of when the takeoff direction becomes visually recognizable, which is usually near takeoff.

### 2. Edge Type

This is represented as a `point`.

Reason:

- edge type is anchored mainly to one best frame near takeoff
- even if a few nearby frames support it, the output is best treated as a point-like event

Fields:

- `temporal_kind = "point"`
- `start = end = anchor = edge_frame`
- `frame` is also included in the compact output

For ordering, this event uses its `anchor`.

### 3. Toe-Pick

This is represented as a `point`.

Reason:

- toe-pick is the most point-like event of the four
- it happens at one specific contact frame

Fields:

- `temporal_kind = "point"`
- `start = end = anchor = toe_pick_frame`
- `frame` is also included in the compact output

For ordering, this event uses its `anchor`.

### 4. Same-Foot / Different-Foot

This is represented as an `outcome_at_landing`.

Reason:

- the takeoff/landing relation becomes reliably known at landing
- so this is best treated as a landing outcome rather than a large span

Fields:

- `temporal_kind = "outcome_at_landing"`
- `start = end = anchor = landing_frame`
- `landing_frame` is also included in the compact output

For ordering, this event uses its landing-frame `anchor`.

## Is There Forced Ordering?

Mostly, no.

The main ordering is based on the clip’s own visual event moment:

- events are sorted by `anchor`

So the script does **not** apply a global fixed order like:

- forward/backward first
- edge second
- toe-pick third
- same-foot last

for every clip.

Instead, each clip gets its own ordering from its own detected anchor frames.

### Tie-Breaking

If two events have the same `anchor` frame, ties are broken using:

- `window_start`
- then duration
- then model name

So the script has:

- no large artificial global order
- only a local timing-based tie-break

## Output Structure

For each clip, the script saves:

- `ordered_event_ids`
- `ordered_event_labels`
- `ordered_event_sequence_compact`
- `ordered_events`

### Compact Output

This is the easiest format for downstream use.

Example shape:

```json
[
  {"event_id":"e2","label":"backward jump","temporal_kind":"range","anchor":158,"start":146,"end":158},
  {"event_id":"e3","label":"takeoff edge out","temporal_kind":"point","anchor":154,"start":154,"end":154,"frame":154},
  {"event_id":"e5","label":"toe_pick yes","temporal_kind":"point","anchor":154,"start":154,"end":154,"frame":154},
  {"event_id":"e8","label":"land diff","temporal_kind":"outcome_at_landing","anchor":190,"start":190,"end":190,"landing_frame":190}
]
```

### Full Output

The full `ordered_events` entries also keep:

- confidence
- raw model decision fields
- detector-derived timing details

This is useful for debugging and analysis.

## High-Level Pipeline

For each clip:

1. load the clip
2. run all four detector/feature-extraction pipelines
3. compute the feature vector each saved trained model expects
4. run the saved trained model for each task
5. build an event object with:
   - label
   - event id
   - temporal kind
   - anchor
   - start
   - end
6. sort the four event objects by per-clip anchor time
7. save the ordered sequence

## Example Command

```bash
python3 processing/run_event_sequence_from_c3d.py \
  FS-Jump3D/json/Skater_C/Lutz/Lutz_5.json \
  --out-dir processing/event_sequence_outputs_test_json
```

## Bottom Line

This script does **not** impose a broad artificial fixed order on all events.

It uses:

- trained model outputs for the four final labels
- detector-derived clip-specific timing windows for metadata
- per-event temporal types so point events and interval-like events are not treated the same
- anchor-based ordering so events are placed where they become visually recognizable

There is no special forced ordering between forward/backward and edge type anymore.

Everything is ordered from the clip’s own anchor frames, with only a small timing-based tie-break when anchors are equal.
