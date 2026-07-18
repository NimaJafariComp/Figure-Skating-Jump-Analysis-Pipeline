# Edge-Type Model README

## What This Document Covers

This document explains the current best trained edge-type classifier in this repo.

It covers:

- what the model is trained to predict
- how the dataset and split were built
- how features are extracted from the 3D motion-capture data
- what `full`, `logreg_l1_c01`, and `hybrid_cv` mean
- the entry-glide feature family that drives the current result
- the final accuracy on unseen clips and unseen skaters

The kept model artifacts live in:

- [edge_type_model_outputs_flip_lutz_loso_tuned](edge_type_model_outputs_flip_lutz_loso_tuned)

The main code is here:

- [train_edge_type_model.py](train_edge_type_model.py)
- [detect_edge_type_from_c3d.py](detect_edge_type_from_c3d.py)
- [detect_toe_pick_from_c3d.py](detect_toe_pick_from_c3d.py)

## Data Loading

All models in this repo are trained with the merged QTM loader. QTM JSON exports
split a marker trajectory into multiple "Parts" when the marker is occluded. The
loader merges all parts of a marker into one continuous track on a shared
timeline. With this loader every clip in the dataset loads successfully; no clips
are skipped.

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
- feature profile: `full`
- model-selection strategy: `hybrid_cv`
- selected model family: `logreg_l1_c01`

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

Dataset size for this task:

- `4` skaters
- `2` jump types
- `10` clips per `(skater, jump_type)`
- `80` clips total

All `80` clips load and extract successfully with the merged loader; no clips are skipped.

## How The 80/20 Split Was Made

The split is bucketed by:

- `(skater, jump_type)`

That means each skater contributes both `Flip` and `Lutz` examples to both train and test.

Final counts in the kept run:

- `64` train clips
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

- [split_manifest.json](edge_type_model_outputs_flip_lutz_loso_tuned/split_manifest.json)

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

1. loads the marker trajectories with the merged QTM loader
2. estimates the ground plane
3. finds takeoff and landing from jump geometry
4. estimates the takeoff foot
5. scores candidate frames near takeoff
6. computes edge-related biomechanical features

`train_edge_type_model.py` additionally computes entry-glide features over the
approach to the jump (see below).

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

The model combines two cue families.

### Takeoff-window cues

Behind-skater / frontal-plane edge cues measured in a short window at takeoff:

- ankle roll / inversion-eversion proxy
- knee-over-blade behavior
- hip and pelvis alignment relative to the takeoff foot
- direction of the entry curve relative to the free leg
- short-window change in these cues into takeoff

Because there are no explicit blade markers, the blade orientation is approximated from the foot segment (heel, toe, ankle, knee markers).

### Entry-glide cues

The entry-glide family measures the approach arc over roughly the last half
second before takeoff (a 38-frame window ending 8 frames before takeoff):

- `entry_curve_total_deg`: total signed curvature of the hip path in the ground
  plane, signed by the takeoff-foot side
- `entry_curve_sign`: the sign of that curvature
- `entry_lean_body`: mean lateral offset of the hip relative to the support
  foot, normalized by body scale
- `entry_free_lat_body`: mean lateral position of the free foot relative to the
  support foot, normalized by body scale

This is the same cue a technical panel uses for an edge call: a Flip is entered
on a back inside edge, so the entry arc curves strongly in the rotation
direction, while a Lutz is entered on a back outside edge with a shallow or
counter-curved entry arc.

On this dataset `entry_curve_total_deg` alone separates the two classes with a
clear margin on every skater:

- `Flip`: `-105.8` to `-40.4` degrees
- `Lutz`: `-28.8` to `+16.1` degrees

## What `full` Means

`full` is the feature profile used by the kept model. It contains every
extracted feature: the raw takeoff-window detector features, the
body-size-normalized versions, the short-window temporal change features, and
the entry-glide family.

Alternative profiles (`normalized_full`, `normalized_core`,
`normalized_core_temporal`, `generalization_core`) also reach perfect LOSO once
the entry-glide features are included, so the profile choice is no longer the
deciding factor; the entry-glide cues are.

### Profile comparison in the kept run

| profile | 20% test accuracy | LOSO accuracy |
| --- | --- | --- |
| `full` (kept) | 1.000 | 1.000 |
| `normalized_full` | 1.000 | 1.000 |
| `normalized_core` | 1.000 | 1.000 |
| `normalized_core_temporal` | 1.000 | 1.000 |
| `generalization_core` | 1.000 | 1.000 |
| `frontal_core` | 0.750 | 0.625 |

`frontal_core` is the only profile without the entry-glide features, which
isolates their contribution.

## What `logreg_l1_c01` Means

`logreg_l1_c01` is a logistic regression pipeline with:

- median imputation for missing values
- standard scaling
- `class_weight="balanced"`
- L1 (lasso) regularization with strength `C=0.1`

In code, it is:

```python
Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                penalty="elasticnet",
                l1_ratio=1.0,
                solver="saga",
                C=0.10,
            ),
        ),
    ]
)
```

The strong L1 penalty drives most feature weights to zero, so the fitted model
concentrates on the few genuinely discriminative features (dominated by the
entry-glide cues) instead of skater-specific style features.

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

## Current Performance

### Held-Out 20% Test

From [metrics.json](edge_type_model_outputs_flip_lutz_loso_tuned/metrics.json):

- accuracy: `1.0000`
- balanced accuracy: `1.0000`
- F1: `1.0000`
- ROC AUC: `1.0000`

Confusion matrix:

```text
[[8, 0],
 [0, 8]]
```

### LOSO

- accuracy: `1.0000`
- balanced accuracy: `1.0000`
- F1: `1.0000`
- ROC AUC: `1.0000`

By held-out skater:

- `Skater_A`: `1.00`
- `Skater_B`: `1.00`
- `Skater_C`: `1.00`
- `Skater_D`: `1.00`

### Two accuracies: model task vs pipeline coverage

The `1.000` figures above are the model's own task: deciding inside vs outside
edge on the `80` Flip/Lutz clips it is trained for.

The full event-sequence pipeline additionally forces an edge label on the four
non-edge jump types (Axel, Loop, Salchow, Toeloop), which are outside this
model's trained domain. Measured across all `240` clips, edge agreement is only
`162 / 240 = 0.675`. That number is a pipeline-coverage diagnostic, not a model
metric — the edge model is not intended to edge-classify those jumps. Report the
Flip/Lutz `1.000` as the edge-model accuracy.

### Why LOSO reaches 1.000

LOSO trains on three skaters and tests on the fourth, so a perfect score means
the decision transfers to an unseen skater. It works because the decision rests
on `entry_curve_total_deg` — the signed curvature of the approach arc — which
encodes the physical Flip/Lutz difference and separates the two classes with a
real gap on every skater (Flip `-40°` to `-106°`; Lutz `-29°` to `+16°`; no
overlap even within a skater). A boundary fit on three skaters therefore still
cleanly classifies the fourth. Labels never enter the feature computation, so
this is a genuine generalization result, subject to the caveats above (clean
mocap, correctly-executed single jumps).

## What Improved Relative To The Earlier Edge Model

The earlier best edge model used only takeoff-window features and reached:

- `20%` balanced accuracy: `0.9375`
- LOSO balanced accuracy: `0.8353`

The kept model adds the entry-glide feature family and reaches:

- `20%` balanced accuracy: `1.0000`
- LOSO balanced accuracy: `1.0000`

The gain comes from measuring the entry arc, which encodes the physical
definition of the Flip/Lutz difference, instead of relying only on subtle blade
geometry in a few frames at takeoff.

## Honest Caveats

The perfect score should be read in context:

- the dataset is `80` clean single-jump clips from `4` skaters, captured with
  lab-grade optical mocap and performed with correct technique
- deliberately mis-edged jumps ("flutzes"/"lips") would by definition sit near
  the decision boundary and are not present in this dataset
- noisier input (for example monocular video pose estimates) will shrink the
  entry-curvature margin

So the claim supported by this run is: entry-arc curvature is a near-perfect
Flip/Lutz discriminator in clean 3D mocap of correctly executed jumps.

## Saved Artifacts

Main saved files:

- [metrics.json](edge_type_model_outputs_flip_lutz_loso_tuned/metrics.json)
- [profile_comparison.json](edge_type_model_outputs_flip_lutz_loso_tuned/profile_comparison.json)
- [split_manifest.json](edge_type_model_outputs_flip_lutz_loso_tuned/split_manifest.json)
- [dataset.csv](edge_type_model_outputs_flip_lutz_loso_tuned/dataset.csv)
- [test_predictions.csv](edge_type_model_outputs_flip_lutz_loso_tuned/test_predictions.csv)
- [loso_predictions.csv](edge_type_model_outputs_flip_lutz_loso_tuned/loso_predictions.csv)
- [model.pkl](edge_type_model_outputs_flip_lutz_loso_tuned/model.pkl)

Note: the pickled model requires `scikit-learn 1.8.0` to load.

## Short Summary

The kept Flip-vs-Lutz edge model:

- learns from 3D mocap-derived biomechanical features
- combines takeoff-window cues with entry-glide arc cues
- reaches `100%` on the held-out `20%` test split
- reaches `100%` unseen-skater LOSO accuracy on all four skaters

That makes it the best edge model in the current workspace.
