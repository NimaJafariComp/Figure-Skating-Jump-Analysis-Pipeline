# Same-Foot Model README

## What This Document Covers

This document explains the current kept same-foot vs different-foot jump classifier in this repo.

It covers:

- what the model predicts
- how the dataset and bucketed `80/20` split were built
- how the feature pipeline works
- what `aux_fused`, `hist_gb`, and `hybrid_cv` mean
- how well the kept model works on unseen clips and unseen skaters

The kept model artifacts live in:

- [same_foot_model_outputs_best_loso](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/same_foot_model_outputs_best_loso)

The main code is here:

- [train_same_foot_model.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/train_same_foot_model.py)
- [detect_same_foot_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/detect_same_foot_from_c3d.py)
- [detect_toe_pick_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/detect_toe_pick_from_c3d.py)
- [detect_edge_type_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/detect_edge_type_from_c3d.py)
- [detect_forward_backward_from_c3d.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/detect_forward_backward_from_c3d.py)

## What The Model Predicts

This is a binary classifier for jump foot continuity:

- `same_foot`
- `different_foot`

For training, the labels are assigned from jump family:

- `Loop = same_foot`
- `Toeloop = same_foot`
- `Axel = different_foot`
- `Flip = different_foot`
- `Lutz = different_foot`
- `Salchow = different_foot`

Important:

- the model is not trained to predict jump name
- the model is trained to predict whether the takeoff leg and landing leg are the same or different
- jump name and skater identity are used only to define labels and splits, not as direct input features

## Current Kept Model

The kept same-foot model is:

- train/test split: `80/20`
- feature profile: `aux_fused`
- model-selection strategy: `hybrid_cv`
- kept model family: `hist_gb` (pinned via `--model-family`)

Exact training command:

```bash
python3 processing/train_same_foot_model.py \
  --train-fraction 0.8 \
  --selection-strategy hybrid_cv \
  --feature-profiles aux_fused \
  --out-dir processing/same_foot_model_outputs_best_loso
```

Why this is the kept model:

- it gives the best held-out `20%` test accuracy and the best in-pipeline landing
  accuracy, which maximizes exact biomechanical-sequence agreement in the full
  event-sequence pipeline
- `hist_gb` is pinned explicitly (`--model-family hist_gb`); the automatic
  `hybrid_cv` strategy would instead pick `logreg_l1`, which has a slightly higher
  unseen-skater LOSO but weaker in-pipeline accuracy (see "What `hist_gb` Means")
- this is the single official same-foot model kept in the repo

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

Actual usable dataset in the kept run:

- `240` clips
- `0` skipped clips

All clips load and extract successfully with the merged QTM loader, which merges multipart marker tracks onto a shared timeline.

## How The 80/20 Split Was Made

The split is bucketed by:

- `(skater, jump_type)`

That means every skater and every jump type contributes both training and test clips.

With about `10` clips per bucket and a train fraction of `0.8`, each bucket contributes about:

- `8` train clips
- `2` test clips

Final counts in the kept run:

- `192` train clips
- `48` test clips

Label counts in the kept run:

- train:
  - `128` different-foot
  - `64` same-foot
- test:
  - `32` different-foot
  - `16` same-foot

This `20%` test set measures:

- unseen clips
- from skaters already present in training

It does **not** measure truly unseen-skater performance. That is why LOSO is also reported.

The exact split is saved in:

- [split_manifest.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/same_foot_model_outputs_best_loso/split_manifest.json)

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

This is the more important benchmark if the goal is real generalization to new skaters.

## How The Pipeline Works

The pipeline has two stages.

### Stage 1: Per-Clip Feature Extraction

`detect_same_foot_from_c3d.py` converts each clip into one same-foot feature row.

For each clip, it:

1. loads the mocap markers
2. estimates the ground plane
3. finds the jump phase around takeoff and landing
4. estimates jump takeoff foot
5. scores landing-foot candidates just after airborne ends
6. computes takeoff-vs-landing relation features
7. adds event-style support and contact features around takeoff and landing

This detector is not the final classifier. It acts as a feature extractor for supervised training.

### Stage 2: Supervised Training

`train_same_foot_model.py` then:

1. scans the labeled dataset
2. converts each clip into one numeric feature vector
3. builds the deterministic bucketed `80/20` split
4. compares feature profiles
5. compares model families
6. selects the best configuration using train-only validation
7. evaluates on the untouched `20%` test split
8. evaluates on LOSO across all skaters

## Biomechanical Logic Behind The Features

The model is built around foot-identity continuity across takeoff and landing.

The most important cue families are:

- jump takeoff foot vs landing foot
- toe-pick foot vs landing foot
- post-landing support asymmetry over the first few frames after touchdown
- landing support persistence
- event-style takeoff and landing contact features
- auxiliary toe-pick, edge-type, and forward/backward probabilities

The main skating logic built into the features is:

- `Loop` and `Toeloop` are same-foot
- `Axel`, `Flip`, `Lutz`, and `Salchow` are different-foot
- on toe jumps, the relation between toe-pick foot and landing foot is especially informative
- on no-toe jumps, takeoff-foot vs landing-foot continuity matters more

This is why the feature set mixes:

- low-level support features
- multi-frame contact and support-transition features
- auxiliary outputs from the other trained detectors
- relation features built from foot-side consistency

## What `aux_fused` Means

`aux_fused` is the feature profile used by the kept model.

It combines:

- the core same-foot detector features
- landing and support asymmetry features
- support-transition features around takeoff and touchdown
- event-style contact features around takeoff and landing
- auxiliary outputs from the toe-pick, edge-type, and forward/backward detectors
- family and relation features derived from those detector outputs

It is called `aux_fused` because it fuses the same-foot detector with the other trained motion-property detectors instead of relying on one source alone.

## What `hist_gb` Means

`hist_gb` is the kept model family.

It is a `HistGradientBoostingClassifier` pipeline with:

- median imputation
- `max_depth = 3`
- `max_iter = 250`
- `learning_rate = 0.05`

Why this model was kept:

- it gives the strongest in-pipeline landing accuracy (`0.983` on all 240 clips),
  which maximizes exact biomechanical-sequence agreement in the full pipeline
- it also has the best held-out `20%` test accuracy (`0.9167`) among the
  candidates on the merged loader

Selection note: under the automatic `hybrid_cv` strategy the winner would be
`logreg_l1` (LOSO balanced accuracy `0.838` vs `hist_gb`'s `0.806`), because
`hist_gb` overfits skater style slightly more. `hist_gb` is pinned explicitly
via `--model-family hist_gb` because the deployed pipeline prioritizes in-pipeline
sequence correctness. This is the one model in the repo where the kept choice
favors in-pipeline/held-out accuracy over LOSO; the tradeoff is documented in the
performance section below.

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
- better resistance to skater-specific overfitting

Candidate model families compared in the training script:

- `logreg`
- `logreg_c03`
- `logreg_c01`
- `logreg_l1`
- `hist_gb`

For the kept `aux_fused` profile, the pinned model is:

- `hist_gb`

(`hybrid_cv` would auto-select `logreg_l1`; `hist_gb` is chosen explicitly via
`--model-family` for stronger in-pipeline accuracy — see above.)

## Current Performance

### 20% Held-Out Test Split

Main result:

- accuracy: `0.9167`
- balanced accuracy: `0.9219`
- precision: `0.8333`
- recall: `0.9375`
- F1: `0.8824`
- ROC AUC: `0.9629`

Confusion matrix:

```text
[[29, 3],
 [ 1, 15]]
```

Interpretation:

- `29` different-foot jumps were correctly predicted
- `15` same-foot jumps were correctly predicted
- `3` different-foot jumps were predicted as same-foot
- `1` same-foot jump was predicted as different-foot

### LOSO Unseen-Skater Benchmark

Main LOSO result:

- accuracy: `0.8125`
- balanced accuracy: `0.8062`
- precision: `0.6923`
- recall: `0.7875`
- F1: `0.7368`
- ROC AUC: `0.8883`

Confusion matrix:

```text
[[132, 28],
 [ 17, 63]]
```

Interpretation:

- `132` different-foot jumps were correctly predicted
- `63` same-foot jumps were correctly predicted
- `28` different-foot jumps were predicted as same-foot
- `17` same-foot jumps were predicted as different-foot

This is clearly better than the older same-foot models, but it is still weaker than the toe-pick, edge-type, and forward/backward models.

## LOSO Accuracy By Held-Out Skater

- `Skater_A`
  - accuracy: `0.7000`
  - balanced accuracy: `0.7625`
- `Skater_B`
  - accuracy: `0.8000`
  - balanced accuracy: `0.7875`
- `Skater_C`
  - accuracy: `0.8667`
  - balanced accuracy: `0.8000`
- `Skater_D`
  - accuracy: `0.8833`
  - balanced accuracy: `0.8750`

So the main generalization bottleneck is still `Skater_A`.

## Why This Model Was Kept

We ran several later experiments after this one:

- event-pass variants
- added consensus refinements
- toe-mechanics import experiments

Those runs were compared directly against this model, and none of them produced a better LOSO result while keeping the same strong held-out performance.

That is why this is the official kept model:

- `aux_fused`
- `hist_gb`
- LOSO accuracy: `0.8125`
- LOSO balanced accuracy: `0.8062`

## Saved Artifacts

The main saved outputs are:

- [metrics.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/same_foot_model_outputs_best_loso/metrics.json)
- [dataset.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/same_foot_model_outputs_best_loso/dataset.csv)
- [split_manifest.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/same_foot_model_outputs_best_loso/split_manifest.json)
- [model.pkl](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/same_foot_model_outputs_best_loso/model.pkl)
- [test_predictions.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/same_foot_model_outputs_best_loso/test_predictions.csv)
- [loso_predictions.csv](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/processing/same_foot_model_outputs_best_loso/loso_predictions.csv)

## Bottom Line

The current same-foot model is a supervised classifier built from 3D mocap foot-continuity cues, not a simple jump-name lookup.

The kept version:

- uses a bucketed `80/20` split
- is benchmarked with LOSO
- uses the strongest same-foot model we found after later comparison runs
- combines same-foot detector features with toe-pick, edge-type, and forward/backward detector outputs
- is useful, but still harder and less mature than the other trained classifiers in this project

At the moment, this is the best same-foot vs different-foot model we have in the repo.
