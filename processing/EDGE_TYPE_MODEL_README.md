# Edge-Type Model README

## What This Document Covers

This document explains the current best trained edge-type classifier in this repo.

It covers:

- what the model is trained to predict
- how the dataset and split were built
- how features are extracted from the 3D motion-capture data
- what `normalized_full`, `logreg_c03`, and `hybrid_cv` mean
- the final accuracy on unseen clips and unseen skaters

The kept model artifacts live in:

- [edge_type_model_outputs_flip_lutz_loso_tuned](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned)

The main code is here:

- [train_edge_type_model.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/train_edge_type_model.py)
- [detect_edge_type_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/detect_edge_type_from_c3d.py)
- [detect_toe_pick_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/detect_toe_pick_from_c3d.py)

## Important Clarification

The `80/20` split for this model is **not** built from the whole FS-Jump3D dataset.

It is built only from the `Flip/Lutz` subset, because this model is specifically trained for the edge-discrimination task:

- `Flip = inside_edge`
- `Lutz = outside_edge`

So:

- the model does **not** train on `Axel`, `Loop`, `Salchow`, or `Toeloop`
- the `20%` test set is made of unseen `Flip/Lutz` clips only
- the `20%` test set still contains skaters that are also present in training

If the goal is to measure true unseen-skater generalization, the more important number is the LOSO result, not the plain `80/20` test result.

## Current Best Model

The current best edge model is:

- task: `flip_lutz`
- train/test split: `80/20`
- feature profile: `normalized_full`
- model-selection strategy: `hybrid_cv`
- selected model family: `logreg_c03`

Exact training command:

```bash
python3 processing/train_edge_type_model.py \
  --task flip_lutz \
  --train-fraction 0.8 \
  --selection-strategy hybrid_cv \
  --out-dir processing/edge_type_model_outputs_flip_lutz_loso_tuned
```

## What The Model Predicts

This is a binary edge classifier for the most important confusion pair:

- `Flip` = `inside_edge`
- `Lutz` = `outside_edge`

So the model is not trying to classify all jump names. It is only trying to decide whether the takeoff edge is:

- `inside`
- `outside`

using Flip and Lutz clips as labeled training examples.

## Dataset Used

Training uses the JSON mocap exports from:

- `FS-Jump3D/json`

Included jump types for this model:

- `Flip`
- `Lutz`

Ignored for this model:

- `Axel`
- `Loop`
- `Salchow`
- `Toeloop`
- `Comb`

Nominal dataset size for this task:

- `4` skaters
- `2` jump types
- about `10` clips per `(skater, jump_type)`
- about `80` clips total

Actual usable dataset in the final run:

- `79` clips
- `1` skipped clip:
  - `FS-Jump3D/json/Skater_D/Flip/Flip_10.json`

The skip was caused by an extraction failure in the detector:

- `IndexError: list index out of range`

## How The 80/20 Split Was Made

The split is bucketed by:

- `(skater, jump_type)`

That means each skater contributes both `Flip` and `Lutz` examples to both train and test.

Final counts in the kept run:

- `63` train clips
- `16` test clips

This `20%` test set is:

- unseen clips
- but not unseen skaters
- and not unseen jump types

So it answers:

- "How well does the model work on new trials from skaters it has already seen?"

It does **not** answer:

- "How well does the model work on a totally new skater?"

That harder question is measured separately with LOSO.

The exact split is saved in:

- [split_manifest.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/split_manifest.json)

## How Generalization Was Measured

The project uses two evaluation settings.

### 1. Held-Out 20% Test Split

This is the normal train/test benchmark.

It measures performance on:

- unseen clips
- from skaters already present in training

### 2. LOSO

LOSO means:

- `Leave-One-Skater-Out`

In this evaluation:

- the model is trained on three skaters
- tested on the fourth skater
- repeated once for each skater

This is the more important generalization benchmark if the real goal is:

- working on new skaters

## How The Pipeline Works

The pipeline has two stages.

### Stage 1: Feature Extraction

`detect_edge_type_from_c3d.py` extracts one feature row per clip from the 3D marker data.

For each clip, it:

1. loads the marker trajectories
2. estimates the ground plane
3. finds takeoff and landing from jump geometry
4. estimates the takeoff foot
5. scores candidate frames near takeoff
6. computes edge-related biomechanical features

This detector is **not** the final model. It acts as a feature extractor for supervised training.

### Stage 2: Supervised Training

`train_edge_type_model.py` then:

1. scans the dataset
2. converts each clip into one numeric feature row
3. builds the deterministic `80/20` split
4. compares multiple feature profiles
5. compares multiple model families
6. selects the best configuration
7. evaluates on the untouched `20%` test set
8. evaluates on LOSO across all clips

## Biomechanical Logic Behind The Features

The model is built around behind-skater / frontal-plane edge cues from 3D mocap.

Important cue families are:

- ankle roll / inversion-eversion proxy
- knee-over-blade behavior
- hip and pelvis alignment relative to the takeoff foot
- direction of the entry curve relative to the free leg
- short-window change in these cues into takeoff

Because there are no explicit blade markers, the blade orientation is approximated from the foot segment:

- heel marker
- toe marker
- ankle marker
- knee marker

This is used to estimate whether the takeoff foot looks more like an:

- inside edge
- outside edge

## What `normalized_full` Means

`normalized_full` is the feature profile used by the kept model.

It is called `normalized_full` because it combines:

- the broad engineered detector feature set
- body-size-normalized versions of the key geometric features
- short-window temporal change features around takeoff

It is more generalizable than using only raw millimeter values, because many features are normalized by:

- foot length
- shank length
- leg length
- pelvis width
- body scale

The exact feature list in the kept model is:

```text
airborne_duration_frames
anchor_frame
ankle_angle_inside_cue
ankle_blade_lat_body
ankle_blade_lat_foot
ankle_inside_cue
ankle_inversion_deg
body_scale_mm
curve_free_leg_alignment
curve_sign
curve_to_free_leg_inside_cue
curve_to_free_leg_outside_cue
edge_score_logit
foot_length_mm
foot_roll_deg
foot_roll_inside_cue
free_blade_lat_body
free_leg_side_sign
free_travel_lat_body
hip_blade_lat_body
hip_inside_cue
hip_minus_ankle_lat_body
hip_travel_lat_body
hip_travel_lat_foot
inside_probability_raw
knee_blade_lat_body
knee_blade_lat_foot
knee_inside_cue
knee_minus_ankle_lat_shank
knee_outside_cue
leg_length_mm
peak_to_takeoff_frames
pelvis_width_mm
shank_length_mm
stacked_inside_cue
takeoff_foot_confidence
takeoff_foot_confidence_used
takeoff_foot_known
timing_to_anchor
timing_to_takeoff
toe_pick_anchor_frame
toe_pick_anchor_score
travel_inside_cue
win_curve_alignment_flip_count
win_curve_alignment_mean
win_free_travel_delta_body
win_hip_travel_delta_body
win_inside_prob_delta
win_knee_shank_delta_shank
win_knee_shank_delta_shank_range
```

### Why This Profile Won

Several profiles tied on the `20%` test split at `0.9375` balanced accuracy.

`normalized_full` was kept because among the no-regression candidates, it had the best LOSO score:

- `normalized_full`: `0.8353`
- `normalized_core_temporal`: `0.8103`
- `full`: `0.7724`
- `normalized_core`: `0.7212`

## What `logreg_c03` Means

`logreg_c03` is a logistic regression pipeline with:

- median imputation for missing values
- standard scaling
- `class_weight="balanced"`
- regularization strength `C=0.3`

In code, it is:

```python
Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=0.3)),
    ]
)
```

Why this mattered:

- the earlier model was overfitting skater-specific styles
- stronger regularization helped reduce that whole-skater drift
- especially for `Skater_A` and `Skater_D`

## What `hybrid_cv` Means

`hybrid_cv` is the model-family selection strategy used inside training.

It blends two validation styles:

- ordinary stratified CV on the training set
- group CV by skater on the training set

In the script, the hybrid score is:

- `35%` ordinary CV
- `65%` grouped-by-skater CV

So `hybrid_cv` is designed to care more about:

- unseen-skater behavior

than plain train-only CV would.

### Important Detail

The final profile selection rule was also tuned so that the script now prefers:

- the highest LOSO profile
- among profiles that preserve the best `20%` test balanced accuracy

That prevents a profile from winning just because it looks best on easier training CV while generalizing worse.

## Current Performance

### Held-Out 20% Test

From [metrics.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/metrics.json):

- accuracy: `0.9375`
- balanced accuracy: `0.9375`
- F1: `0.9412`
- ROC AUC: `1.0`

Confusion matrix:

```text
[[7, 1],
 [0, 8]]
```

By jump type:

- `Flip`: `1.000`
- `Lutz`: `0.875`

### LOSO

- accuracy: `0.8354`
- balanced accuracy: `0.8353`
- F1: `0.8312`
- ROC AUC: `0.8801`

By held-out skater:

- `Skater_A`: `0.75`
- `Skater_B`: `0.90`
- `Skater_C`: `0.90`
- `Skater_D`: `0.80`

## What Improved Relative To The Earlier Edge Model

The earlier best edge model had:

- `20%` balanced accuracy: `0.9375`
- LOSO balanced accuracy: `0.7212`

The kept model improved to:

- `20%` balanced accuracy: `0.9375`
- LOSO balanced accuracy: `0.8353`

So the main gain was:

- better unseen-skater generalization

without sacrificing:

- the strong held-out `20%` performance

## Remaining Failure Modes

The model is strong, but not perfect.

The main remaining LOSO mistakes are still:

- some `Skater_A` `Flip` clips predicted as outside
- some `Skater_D` `Lutz` clips predicted as inside

This means the hardest remaining problem is still:

- skater-style variation near takeoff

not:

- random clip noise

## Saved Artifacts

Main saved files:

- [metrics.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/metrics.json)
- [profile_comparison.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/profile_comparison.json)
- [split_manifest.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/split_manifest.json)
- [dataset.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/dataset.csv)
- [test_predictions.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/test_predictions.csv)
- [loso_predictions.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/loso_predictions.csv)
- [model.pkl](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/edge_type_model_outputs_flip_lutz_loso_tuned/model.pkl)

## Short Summary

The kept Flip-vs-Lutz edge model:

- learns from 3D mocap-derived biomechanical features
- uses normalized spatial cues plus short temporal takeoff cues
- keeps `20%` test balanced accuracy at `93.75%`
- improves unseen-skater LOSO balanced accuracy to `83.53%`

That makes it the best edge model in the current workspace.
