# Toe-Pick Model README

## What This Document Covers

This document explains the current best trained toe-pick classifier in this repo:

- how it was trained
- what `full` means
- what `train_cv` means
- how the whole pipeline works end to end

The current best model artifacts live in:

- [toe_pick_model_outputs_80_20_traincv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/toe_pick_model_outputs_80_20_traincv)

The training code is here:

- [train_toe_pick_model.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/train_toe_pick_model.py)
- [detect_toe_pick_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/detect_toe_pick_from_c3d.py)

## Current Best Model

The best model we tested so far is:

- train split: `80%`
- test split: `20%`
- feature profile: `full`
- model-selection strategy: `train_cv`
- selected model family: `hist_gb`

Exact training command:

```bash
python3 processing/train_toe_pick_model.py \
  --train-fraction 0.8 \
  --selection-strategy train_cv \
  --feature-profiles full \
  --out-dir processing/toe_pick_model_outputs_80_20_traincv
```

## Data Loading

All models in this repo are trained with the merged QTM loader. QTM JSON exports split a marker trajectory into multiple "Parts" when the marker is occluded; the loader merges all parts of a marker into one continuous track on a shared timeline. With this loader all `240` clips load successfully; no clips are skipped.

## Dataset Used

Training currently uses the JSON version of `FS-Jump3D`, not raw camera video frames.

Source root:

- `FS-Jump3D/json`

Included jump types:

- toe jumps: `Flip`, `Lutz`, `Toeloop`
- edge jumps: `Axel`, `Loop`, `Salchow`

Ignored jump types:

- `Comb`

This gives:

- `4` skaters
- `6` single-jump types
- `10` clips per `(skater, jump_type)`
- `240` labeled clips total

Labels are assigned from jump type only for training:

- `toe_jump = 1`
- `edge_jump = 0`

Important:

- `jump_type` and `skater` are used to define labels and splits
- `jump_type` and `skater` are **not** used as model input features

## How The 80/20 Split Was Made

The split is bucketed by `(skater, jump_type)`.

That means each skater and each jump type contributes train and test examples. With `10` clips per bucket and `0.8` train fraction, each bucket becomes:

- `8` train clips
- `2` test clips

So the final counts are:

- `192` train clips
- `48` test clips

The split is deterministic. The script uses seed `20260416` and shuffles separately inside each `(skater, jump_type)` bucket before assigning train/test.

The exact saved split is here:

- [split_manifest.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/toe_pick_model_outputs_80_20_traincv/split_manifest.json)

## How The Pipeline Works

The training pipeline is not learning directly from jump names or camera views. It works in two stages:

1. `detect_toe_pick_from_c3d.py` extracts biomechanical features from each clip.
2. `train_toe_pick_model.py` trains a classifier on those features.

### Stage 1: Per-Clip Feature Extraction

For each clip, the detector:

1. loads the marker data
2. estimates the ground frame
3. finds the takeoff and landing phase
4. searches frames near takeoff for the best toe-pick candidate
5. computes numeric cues around that candidate

Examples of cues:

- toe gap above baseline
- heel-above-toe geometry
- opposite-foot unloading
- toe lag relative to pelvis motion
- release after contact
- lingering contact penalties
- same-foot push penalties
- free-leg overswing penalties
- foot-axis motion diagnostics

Each clip is turned into one feature row.

### Stage 2: Supervised Training

Once every clip has a feature row, the training script:

1. builds the train/test split
2. builds feature matrices
3. trains several candidate model families on the train set only
4. picks the best model family using cross-validation on the train set only
5. fits that chosen model on the full training split
6. evaluates it once on the untouched test split
7. also runs leave-one-skater-out evaluation across all clips

## What `full` Means

`full` is the feature profile that uses **all numeric features** extracted for each clip.

In the current best run, `full` used `41` features:

```text
airborne_duration_frames
ankle_minus_toe_mm
assist_pattern_score
base_l_mm
base_r_mm
blade_unit_motion_penalty
candidate_behind_body_penalty
candidate_forward_offset_mm
candidate_matches_takeoff_foot
co_motion_penalty
contact_duration_frames
foot_axis_pivot_score
foot_axis_turn_post_deg
foot_axis_turn_pre_deg
free_leg_overswing_penalty
heel_minus_toe_mm
heel_post_speed_mm_per_frame
heel_pre_speed_mm_per_frame
heel_toe_speed_ratio
hip_pre_speed_mm_per_frame
is_assist_side
jerk_score
lingering_contact_penalty
no_release_penalty
opposite_assist_bonus
other_ankle_lift_mm
other_support_rise_mm
other_toe_lift_mm
peak_to_takeoff_frames
post_contact_frames
release_score
same_foot_push_penalty
takeoff_foot_confidence
takeoff_foot_known
timing_to_takeoff
toe_gap_mm
toe_lag_score
toe_post_speed_mm_per_frame
toe_pre_speed_mm_per_frame
torso_ahead_of_pick_mm
torso_ahead_penalty
```

Why it is called `full`:

- it does **not** drop features for being style-sensitive
- it does **not** restrict itself only to the small causal subset
- it keeps the entire engineered feature set available to the model

Other feature profiles in the script:

- `causal_takeoff`
  uses only a smaller set of takeoff-mechanic features
- `no_style_ablation`
  uses all features except a few style-sensitive ones like `airborne_duration_frames`, `candidate_forward_offset_mm`, and `torso_ahead_of_pick_mm`

In our testing, `full` performed best overall.

## What `train_cv` Means

`train_cv` is the model-selection strategy.

It means:

- candidate model families are compared using ordinary `5`-fold stratified cross-validation
- this comparison is done on the training split only
- the untouched test split is not used to choose the model

In code, the candidate families are:

- `logreg`
- `logreg_l1`
- `hist_gb`

The script ranks them by:

1. mean balanced accuracy
2. mean ROC AUC
3. mean F1

Then it picks the top one and retrains it on the full training split.

For the current best run, `train_cv` selected:

- `hist_gb`

### What `hist_gb` Means

`hist_gb` is short for `HistGradientBoostingClassifier`.

Current settings:

- `max_depth=3`
- `max_iter=250`
- `learning_rate=0.05`
- `random_state=20260416`

This model won over the logistic-regression baselines under `train_cv`.

### `train_cv` vs `group_cv`

The script also supports `group_cv`.

- `train_cv`
  uses ordinary stratified folds on the training set
- `group_cv`
  uses skater-grouped folds on the training set, so validation folds hold out one skater group at a time

Why this matters:

- `train_cv` usually gives the best raw benchmark accuracy
- `group_cv` is more conservative and more explicitly skater-aware

For this project, the best overall numbers came from `train_cv`, not `group_cv`.

## Current Performance

Saved metrics:

- [metrics.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/toe_pick_model_outputs_80_20_traincv/metrics.json)
- [test_predictions.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/toe_pick_model_outputs_80_20_traincv/test_predictions.csv)
- [loso_predictions.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/toe_pick_model_outputs_80_20_traincv/loso_predictions.csv)

### Held-Out 20% Test Split

This is the standard untouched test split from the `80/20` bucketed split.

- accuracy: `0.9583`
- balanced accuracy: `0.9583`
- F1: `0.9565`
- ROC AUC: `1.0000`
- confusion matrix: `[[24, 0], [2, 22]]`

That means:

- `46 / 48` test clips were classified correctly

Per jump type on this test split:

- `Axel`: `1.000`
- `Flip`: `0.875`
- `Loop`: `1.000`
- `Lutz`: `1.000`
- `Salchow`: `1.000`
- `Toeloop`: `0.875`

The two test mistakes were both true toe jumps predicted as edge jumps:

- `Skater_B / Flip_6`
- `Skater_C / Toeloop_10`

### Leave-One-Skater-Out Evaluation

This is the harder generalization check. For each fold, one whole skater is held out and the model is trained on the other skaters.

Overall LOSO results:

- accuracy: `0.8917`
- balanced accuracy: `0.8917`
- F1: `0.8889`
- ROC AUC: `0.9480`

Per held-out skater:

- `Skater_A`: `0.8500`
- `Skater_B`: `0.8167`
- `Skater_C`: `0.9000`
- `Skater_D`: `1.0000`

## How To Use The Saved Model

The saved primary model is:

- [model.pkl](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/toe_pick_model_outputs_80_20_traincv/model.pkl)

That pickle stores:

- selected feature profile
- selected model name
- fitted sklearn model
- feature names in the correct order
- positive and negative jump label sets
- detector arguments used to create features

To score a new clip, the same feature-extraction logic must be run first. In other words:

1. run the detector feature pipeline on the new clip
2. build the feature vector in the saved feature order
3. pass it into the saved sklearn model

## Important Scope Notes

- This model is trained on 3D mocap-derived JSON features, not on RGB video.
- It is not a multi-view image model.
- It does not train directly on front, back, or side camera frames.
- It learns from engineered biomechanical cues around takeoff.

That is why the model is better described as:

- a supervised classifier on engineered takeoff features

not:

- an end-to-end vision model

## Short Summary

The current best classifier was trained by extracting one engineered biomechanical feature vector per clip, splitting the dataset `80/20` inside every `(skater, jump_type)` bucket, comparing candidate model families with `train_cv`, and selecting `hist_gb` on the `full` feature set.

In this context:

- `full` means all `41` numeric engineered features were used
- `train_cv` means the model family was chosen by standard cross-validation on the training split only

This configuration currently gives the best results we have tested:

- `0.9583` accuracy on the untouched `20%` test split
- `0.8917` accuracy in leave-one-skater-out evaluation
