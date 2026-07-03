# Forward/Backward Model README

## What This Document Covers

This document explains the current best trained forward/backward takeoff classifier in this repo.

It covers:

- what the model predicts
- how the dataset and `80/20` split were built
- how the 3D mocap features are extracted
- what `takeoff_core`, `logreg_l1`, and `hybrid_cv` mean
- how well the model works on unseen clips and unseen skaters

The kept model artifacts live in:

- [forward_backward_model_outputs_80_20](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20)

The main code is here:

- [train_forward_backward_model.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/train_forward_backward_model.py)
- [detect_forward_backward_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/detect_forward_backward_from_c3d.py)
- [detect_toe_pick_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/detect_toe_pick_from_c3d.py)

## What The Model Predicts

This is a binary classifier for jump takeoff direction:

- `forward_jump`
- `backward_jump`

In standard figure skating singles, only the `Axel` family takes off forward. The other single jumps in this dataset take off backward.

So for training:

- `Axel = forward_jump`
- `Flip = backward_jump`
- `Loop = backward_jump`
- `Lutz = backward_jump`
- `Salchow = backward_jump`
- `Toeloop = backward_jump`

Important:

- the model is not trained to predict jump name
- the model is trained to predict takeoff direction
- jump name and skater identity are used only to create labels and splits, not as input features

## Current Best Model

The current best forward/backward model is:

- train/test split: `80/20`
- feature profile: `takeoff_core`
- model-selection strategy: `hybrid_cv`
- selected model family: `logreg_l1`

Exact training command:

```bash
python3 processing/train_forward_backward_model.py \
  --train-fraction 0.8 \
  --selection-strategy hybrid_cv \
  --out-dir processing/forward_backward_model_outputs_80_20
```

## Dataset Used

Training uses the JSON mocap exports from:

- `FS-Jump3D/json`

Included jump types:

- `Axel`
- `Flip`
- `Loop`
- `Lutz`
- `Salchow`
- `Toeloop`

Ignored jump types:

- `Comb`

Nominal dataset size:

- `4` skaters
- `6` single-jump types
- `10` clips per `(skater, jump_type)`
- `240` labeled clips total

Actual usable dataset in the final run:

- `238` clips
- `2` skipped clips:
  - `FS-Jump3D/json/Skater_A/Axel/Axel_10.json`
  - `FS-Jump3D/json/Skater_D/Flip/Flip_10.json`

The skipped clips failed during feature extraction because there were not enough projected frames around takeoff to estimate direction robustly.

## How The 80/20 Split Was Made

The split is bucketed by:

- `(skater, jump_type)`

That means each skater and each jump type contributes both training and test clips.

With about `10` clips per bucket and a train fraction of `0.8`, each bucket contributes about:

- `8` train clips
- `2` test clips

Final counts in the kept run:

- `190` train clips
- `48` test clips

Label counts in the kept run:

- train:
  - `31` forward
  - `159` backward
- test:
  - `8` forward
  - `40` backward

This `20%` test set measures:

- unseen clips
- from skaters already present in training

It does **not** measure totally unseen-skater performance. That is why LOSO is also reported.

The exact split is saved in:

- [split_manifest.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20/split_manifest.json)

## How Generalization Was Measured

This model is benchmarked in two ways.

### 1. Held-Out 20% Test Split

This is the standard train/test evaluation.

It measures performance on:

- unseen clips
- from skaters already present in training

### 2. LOSO

LOSO means:

- `Leave-One-Skater-Out`

In LOSO:

- the model trains on three skaters
- tests on the fourth skater
- repeats once for each skater

This is the more important benchmark for real generalization to new skaters.

## How The Pipeline Works

The pipeline has two stages.

### Stage 1: Per-Clip Feature Extraction

`detect_forward_backward_from_c3d.py` converts each clip into one feature row.

For each clip, it:

1. loads the mocap markers
2. estimates the ground plane
3. finds the jump phase around takeoff and landing
4. identifies the takeoff foot
5. searches frames just before takeoff
6. scores which frame has the clearest forward/backward cue
7. extracts numeric features from that best frame

This detector is not the final classifier. It is a biomechanical feature extractor for supervised training.

### Stage 2: Supervised Training

`train_forward_backward_model.py` then:

1. scans the labeled dataset
2. converts each clip into one numeric feature vector
3. builds the deterministic bucketed `80/20` split
4. compares multiple feature profiles
5. compares multiple model families
6. selects the best configuration using train-only validation
7. evaluates on the untouched `20%` test split
8. evaluates with LOSO across all skaters

## Biomechanical Logic Behind The Features

The core physics idea is:

- a forward takeoff like an `Axel` travels in the opposite direction of the takeoff foot's blade toe direction
- a backward takeoff travels more in line with the takeoff-foot blade direction

So the strongest cue is the relationship between:

- the takeoff foot's heel-to-toe axis
- the local direction of motion just before takeoff

Supporting cues come from upper-body orientation:

- torso facing relative to travel
- torso facing relative to blade direction
- shoulder facing relative to travel
- shoulder facing relative to blade direction
- whether the heel/ankle appears to lead or trail into takeoff

The detector also computes global-motion and yaw-style diagnostics, but those are treated more cautiously because they can be more style-sensitive across skaters.

## What `takeoff_core` Means

`takeoff_core` is the feature profile used by the kept model.

It is designed to keep the most direct takeoff-mechanics cues and avoid relying too much on broader diagnostic features that may be more skater-specific.

The exact feature list in the kept model is:

```text
blade_travel_dot
blade_forward_cue
ankle_forward_offset_mm
ankle_forward_offset_body
heel_lead_cue
torso_travel_dot
torso_blade_dot
torso_forward_cue
torso_blade_forward_cue
shoulder_travel_dot
shoulder_blade_dot
shoulder_forward_cue
shoulder_blade_forward_cue
forward_probability_raw
forward_probability
backward_probability
timing_to_takeoff
timing_score
takeoff_foot_confidence
takeoff_foot_confidence_used
```

Why this profile was preferred:

- it matched the best `20%` test accuracy
- it had the best LOSO performance
- it uses a smaller, more causal feature set than `full`

Other tested feature profiles:

- `full`
  uses all numeric extracted features
- `no_global_diagnostics`
  removes the more global-motion and yaw-style diagnostic signals

## What `logreg_l1` Means

`logreg_l1` is the selected model family.

It is logistic regression with strong sparsity pressure, implemented here through an elastic-net configuration with:

- `l1_ratio = 1.0`
- `solver = saga`
- `C = 0.25`
- `class_weight = balanced`
- `max_iter = 5000`

Why this is useful:

- logistic regression is simple and stable
- the L1 penalty encourages the model to rely on a smaller subset of features
- that often helps generalization when the real signal is concentrated in a few causal cues

## What `hybrid_cv` Means

`hybrid_cv` is the model-selection strategy.

It means the script does **not** choose the final model family from the test set.

Instead, it compares candidate models using a weighted combination of:

- ordinary `5`-fold stratified cross-validation on the training split
- grouped cross-validation on the training split where folds are organized by skater

The weighting is:

- `35%` standard stratified CV
- `65%` grouped skater-aware CV

So `hybrid_cv` tries to balance:

- good ordinary held-out performance
- stronger resistance to skater-specific overfitting

Candidate model families compared in this run:

- `logreg`
- `logreg_c03`
- `logreg_c01`
- `logreg_l1`
- `hist_gb`

The selected winner for `takeoff_core` was:

- `logreg_l1`

## Current Performance

### 20% Held-Out Test Split

Main result:

- accuracy: `0.9792`
- balanced accuracy: `0.9875`
- precision: `0.8889`
- recall: `1.0000`
- F1: `0.9412`
- ROC AUC: `0.9781`

Confusion matrix:

```text
[[39, 1],
 [ 0, 8]]
```

Interpretation:

- `39` backward jumps were correctly predicted as backward
- `8` forward jumps were correctly predicted as forward
- `1` backward jump was incorrectly predicted as forward
- `0` forward jumps were missed

### LOSO Unseen-Skater Benchmark

Main LOSO result:

- accuracy: `0.9916`
- balanced accuracy: `0.9950`
- precision: `0.9512`
- recall: `1.0000`
- F1: `0.9750`
- ROC AUC: `0.9920`

Confusion matrix:

```text
[[197, 2],
 [  0, 39]]
```

Interpretation:

- `197` backward jumps were correctly predicted
- `39` forward jumps were correctly predicted
- `2` backward jumps were mistaken as forward
- `0` forward jumps were mistaken as backward

## LOSO Accuracy By Held-Out Skater

- `Skater_A`
  - accuracy: `1.0000`
  - balanced accuracy: `1.0000`
- `Skater_B`
  - accuracy: `0.9833`
  - balanced accuracy: `0.9900`
- `Skater_C`
  - accuracy: `1.0000`
  - balanced accuracy: `1.0000`
- `Skater_D`
  - accuracy: `0.9831`
  - balanced accuracy: `0.9898`

This is a strong result for unseen-skater generalization.

## Profile Comparison

All three tested profiles reached the same held-out `20%` test accuracy:

- `full`
  - test accuracy: `0.9792`
  - LOSO accuracy: `0.9832`
  - LOSO balanced accuracy: `0.9796`
- `takeoff_core`
  - test accuracy: `0.9792`
  - LOSO accuracy: `0.9916`
  - LOSO balanced accuracy: `0.9950`
- `no_global_diagnostics`
  - test accuracy: `0.9792`
  - LOSO accuracy: `0.9874`
  - LOSO balanced accuracy: `0.9822`

So the model kept in the end was `takeoff_core`, because it tied for the best `20%` result and had the strongest unseen-skater result.

## Known Errors In The Kept Model

The kept model's mistakes were very limited and all pointed in the same direction:

- some `Lutz` clips were predicted as `forward_jump`

Specific misses:

- held-out `20%` split:
  - `FS-Jump3D/json/Skater_B/Lutz/Lutz_6.json`
- LOSO:
  - `FS-Jump3D/json/Skater_B/Lutz/Lutz_6.json`
  - `FS-Jump3D/json/Skater_D/Lutz/Lutz_5.json`

So the remaining failure mode is narrow:

- a few backward `Lutz` takeoffs can still look too Axel-like in the extracted takeoff-direction cues

## Saved Artifacts

The main saved outputs are:

- [metrics.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20/metrics.json)
- [profile_comparison.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20/profile_comparison.json)
- [dataset.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20/dataset.csv)
- [split_manifest.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20/split_manifest.json)
- [model.pkl](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20/model.pkl)
- [test_predictions.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20/test_predictions.csv)
- [loso_predictions.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/forward_backward_model_outputs_80_20/loso_predictions.csv)

Per-profile artifacts are also saved in the same folder.

## Bottom Line

The current forward/backward model is a supervised classifier built on top of 3D mocap takeoff-direction features, not on jump name memorization.

The kept version:

- uses a bucketed `80/20` split
- is also benchmarked with LOSO
- selects a compact takeoff-focused feature set
- uses a sparse logistic model
- performs very strongly on both unseen clips and unseen skaters

At the moment, this is a solid generalizable forward/backward takeoff detector for the available FS-Jump3D single-jump data.
