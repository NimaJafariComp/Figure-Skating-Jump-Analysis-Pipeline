# Vision AI - Figure-Skating Jump Analysis Pipeline

An interpretable pipeline that represents a complex athletic action (a figure-skating jump), not as a single class label, but as a **wiring diagram of biomechanical sub-events**: which events occurred, in what order, and how they relate. The input is 3D motion-capture data; the output is a symbolic event sequence and a structured clustering of jumps by shared event-order structure.

Instead of a black-box classifier that emits `"Axel"` or `"Lutz"`, this pipeline decomposes each jump into four biomechanical sub-events, **takeoff direction, edge type, toe-pick use, and landing-foot relation**, assigns human-readable symbolic labels, and analyzes the ordering and relations among them.

<p align="center">
  <img src="figures/jump_figures/axel/axel_7_frames_106_194_loop.gif" alt="Axel motion-capture animation" width="15%" />
  <img src="figures/jump_figures/flip/flip_7_frames_132_220_loop.gif" alt="Flip motion-capture animation" width="15%" />
  <img src="figures/jump_figures/loop/loop_4_frames_100_220_loop.gif" alt="Loop motion-capture animation" width="15%" />
  <img src="figures/jump_figures/lutz/lutz_4_frames_82_170_loop.gif" alt="Lutz motion-capture animation" width="15%" />
  <img src="figures/jump_figures/salchow/salchow_8_frames_63_151_loop.gif" alt="Salchow motion-capture animation" width="15%" />
  <img src="figures/jump_figures/toeloop/toeloop_2_frames_86_174_loop.gif" alt="Toeloop motion-capture animation" width="15%" />
</p>

## Why this exists

- **Explainable event representation**, each jump is described by readable events such as `toe-pick yes`, `backward jump`, `outside edge`, `land same`.
- **Interpretable process structure**, ordering matrices and Hasse structures capture relations among events, making a result closer to a process diagram than an unstructured feature vector.
- **Component-level error analysis**, when the system fails, the symbolic sequence localizes the error to edge prediction, landing relation, event ordering, or a dataset labeling issue.
- **Structured clustering**, jumps are grouped by shared event-order structure, surfacing clean families, mixed families, and recurring outliers.
- **Domain communication**, outputs are readable by people who understand skating, enabling discussion in terms of events and relations rather than marker coordinates or model probabilities.

## Event vocabulary

Each clip yields exactly one symbol from each of four event groups:

| Meaning | Symbol | | Meaning | Symbol |
|---|---|---|---|---|
| forward jump | `e1` | | toe-pick yes | `e5` |
| backward jump | `e2` | | toe-pick no | `e6` |
| takeoff edge outside | `e3` | | land same foot | `e7` |
| edge inside | `e4` | | land different foot | `e8` |

Expected biomechanical signatures per jump family:

| Jump | Signature | | Jump | Signature |
|---|---|---|---|---|
| Toeloop | `e5, e2, e3, e7` | | Salchow | `e6, e2, e4, e8` |
| Flip | `e5, e2, e4, e8` | | Loop | `e6, e2, e3, e7` |
| Lutz | `e5, e2, e3, e8` | | Axel | `e6, e1, e3, e8` |

## Repository structure

```
Figure-Skating-Jump-Analysis-Pipeline/
├── FS-Jump3D/                         # motion-capture dataset and renderer
│   ├── json/                          # QTM marker trajectories; recommended input
│   │   └── Skater_{A..D}/{Axel,Comb,Flip,Loop,Lutz,Salchow,Toeloop}/*.json
│   └── visualization.py                # Plotly renderer for JSON/C3D clips
├── processing/                        # detection, model inference, and evaluation
│   ├── detect_*_from_c3d.py           # four low-level detectors; accept JSON or C3D
│   ├── train_*_model.py               # per-property classifier training
│   ├── run_event_sequence_*_from_c3d.py # natural, forced, staged, and stagedV2 runners
│   ├── benchmark_event_sequences.py   # expected-signature benchmark
│   ├── *_MODEL_README.md              # retained-model documentation
│   ├── *_model_outputs_*/             # retained model.pkl, metrics, manifests, predictions
│   ├── event_sequence_outputs_all_json/              # natural-order results + benchmarks
│   ├── event_sequence_outputs_forced_order_all_json/ # forced-order results + benchmarks
│   ├── event_sequence_outputs_staged_all_json/       # staged-order results + benchmarks
│   └── event_sequence_outputs_stagedV2/              # stagedV2 results + benchmarks
├── clustering/
│   ├── legacy/                        # matrix/catalog Hasse pipeline and recorded results
│   │   ├── newAlgV4.py                # per-sequence M_c + consensus matrix M
│   │   ├── summary*.csv, plot_consensus.py
│   │   └── hasse/                     # Hasse catalog, graph, and reachability clustering
│   └── new clustering/                # direct sequence-to-DAG Hasse engine
│       ├── engine.py, input_loader.py, run.py
│       ├── results.md                 # recorded two-stage run
│       └── webapp/                    # local interactive UI
├── figures/                           # architecture figures, confusion matrices, Hasse DAGs
├── main.tex                           # current paper/report source
├── Makefile                           # paper build target
└── reference.md                       # lab notebook: setup, debugging, outputs, final results
```

> **Note on the `c3d` modality:** `FS-Jump3D/c3d/` (~289 MB) is excluded via `.gitignore` to keep the repo lean. The tracked `FS-Jump3D/json/` modality is the recommended pipeline input (see below).

## Data

The pipeline uses the **FS-Jump3D** dataset: four skaters (`Skater_A`–`Skater_D`) across six single-jump families (Axel, Flip, Loop, Lutz, Salchow, Toeloop). Combination jumps (`Comb`) are generally excluded from training and benchmarking.

**Use the JSON modality** for the main pipeline. This is an empirical decision specific to this dataset copy:

- `Skater_A` Salchow and Toeloop are **swapped on the `c3d` side** relative to the `json` side, which created systematic confusion in older c3d-based outputs. JSON-aligned inputs remove that artifact.
- The JSON loader was fixed to **merge all QTM marker `Parts`** into one continuous trajectory rather than using only the first segment; otherwise some clips appear truncated and cause downstream detector failures.

The excluded `c3d/` clips come from the published FS-Jump3D dataset and are not required for the recommended JSON workflow.

## Scripts

### Processing (`processing/`)

| Script | Role |
|---|---|
| `detect_toe_pick_from_c3d.py` | Core low-level marker loader and toe-pick detector. Despite the name it supports both `.c3d` and `.json`, and provides shared utilities: file iteration, marker loading, stable naming, ground-frame inference, and the QTM JSON multi-part merge logic. |
| `detect_forward_backward_from_c3d.py` | Computes geometric signals around takeoff to estimate a forward vs backward approach; outputs feed the direction classifier. |
| `detect_edge_type_from_c3d.py` | Extracts takeoff-edge cues for inside-vs-outside discrimination (critical for separating Flip from Lutz). |
| `detect_same_foot_from_c3d.py` | Determines which skate carries weight just before takeoff and which skate first becomes the stable weight-bearing skate after landing. It compares each foot's proximity to the ice, planted duration, and whether the takeoff or opposite skate becomes the landing support; for toe jumps it also compares the toe-pick skate with the landing skate. |
| `train_toe_pick_model.py` | Trains toe-pick vs non-toe-pick (positives: Flip, Lutz, Toeloop; negatives: Axel, Loop, Salchow). Saves `model.pkl`, dataset snapshots, split manifests, metrics. |
| `train_forward_backward_model.py` | Trains the takeoff-direction classifier (Axel = forward, other single jumps = backward). |
| `train_edge_type_model.py` | Trains the edge classifier; main kept task is `flip_lutz` (Flip = inside, Lutz = outside). |
| `train_same_foot_model.py` | Trains the landing-relation classifier (Loop, Toeloop = same-foot; Axel, Flip, Lutz, Salchow = different-foot). |
| `run_event_sequence_from_c3d.py` | Main event-sequence runner: loads a clip, runs all four detectors, reconstructs the exact model feature vectors, predicts the four properties, maps to `e1`–`e8`, and orders by clip-specific anchor times. |
| `run_event_sequence_forced_order_from_c3d.py` | Wrapper that reorders symbols into fixed `e1`→`e8` order (ablation/comparison). |
| `run_event_sequence_staged_order_from_c3d.py` | Original staged-order wrapper (`e1–e4`, then `e5/e6`, then `e7/e8`). |
| `run_event_sequence_stagedV2_order_from_c3d.py` | V2 staged-order wrapper used for the direct Hasse clustering results: within each stage, `anchor_frame → window_start → duration`, with no model-name tie-breaker. |
| `benchmark_event_sequences.py` | Benchmarks event sequences against biomechanical expectations: exact event-family correctness, per-component and per-jump accuracy, and failure cases. |

### Motion-capture figure rendering

`FS-Jump3D/visualization.py` adapts the official FS-Jump3D developers' Plotly visualizer and original 84-keypoint rig for this repository's QTM JSON/C3D clips. It constructs the same indexed pose representation that the provider's `.npy` visualization notebook expects, then saves interactive HTML frames by default or PNG images for the paper.

```bash
uv run --with numpy --with plotly --with 'kaleido==0.2.1' \
  FS-Jump3D/visualization.py \
  FS-Jump3D/json/Skater_A/Axel/Axel_1.json \
  --frames 109,133,145,161,185 \
  --format png --hide-labels
```

Frames are written to `figures/jump_frames` unless `--out-dir` is specified. The bundled Kaleido version in the example produces PNGs without Chrome; interactive HTML does not require Kaleido. The original visualizer and rig are credited in the script header and come from the [official FS-Jump3D repository](https://github.com/ryota-skating/FS-Jump3D).

### Legacy clustering (`clustering/legacy/`)

| Script | Role |
|---|---|
| `newAlgV4.py` | Builds per-sequence ordering matrices `M_c` and one consensus matrix `M` for a chosen event subset, the bridge between symbolic sequences and graph-level clustering. |
| `Alg_Most_Rel_W.py` | Relation-based analysis utility over symbolic event structures. |
| `find_best_I_order.py` | Searches event orders / candidate subsets to identify useful input orderings for matrix construction. |
| `search_best_centroid_distinct.py` | Searches for centroid-like representatives / distinct grouping structures among sequence-derived matrices. |
| `plot_consensus.py` | Visualization helper for consensus-matrix inspection. |
| `hasse/graphG_hasse.py` | Builds the graph of candidate Hasse-diagram matrices, computes adjacency, and derives the reduced graph used in clustering. |
| `hasse/hasse clustering.py` | Matches `M_c` matrices to Hasse nodes, evaluates coverage/reachability, and finds small high-coverage combinations of Hasse structures. |

### New clustering (`clustering/new clustering/`)

| File | Role |
|---|---|
| `engine.py` | Constructs Hasse DAG candidates directly from event sequences, computes qualifying subsets, and returns source clusters. |
| `input_loader.py` | Loads sequence data from JSON or CSV. |
| `run.py` | Command-line entry point for the direct sequence-to-DAG engine. |
| `webapp/` | Local UI for initial runs and cluster refinements. |
| `results.md` | Records the two-stage figure-skating run and final cluster map. |

## End-to-end pipeline

1. **Input clip**, a motion-capture clip from `FS-Jump3D/json`, grouped by skater and jump family.
2. **Detector pass**, four detectors (toe-pick, forward/backward, edge-type, same-foot) act as a **biomechanical feature extractor**, producing engineered numerical features, timing windows, anchor frames, and confidence cues (not the final labels).
3. **Feature-based model inference**, the event-sequence runner reconstructs the exact feature vectors used in training and applies the kept `model.pkl` artifacts, keeping training and inference distributions aligned.
4. **Symbolic event construction**, the four property predictions map to event IDs `e1`–`e8`.
5. **Event ordering**, natural (by anchor times), forced (`e1`→`e8`), or **stagedV2** (`e1–e4`, then `e5/e6`, then `e7/e8`). StagedV2 orders within each stage by `anchor_frame → window_start → duration`, preserving natural-like timing for `e1–e4` while stabilizing the later biomechanical stages.
6. **Benchmarking**, the symbolic sequence is compared against expected per-family signatures.
7. **Legacy clustering**, the staged `summary.csv` feeds `newAlgV4.py`, which builds ordering matrices for matching against a precomputed Hasse catalog.
8. **New clustering**, the direct engine consumes JSON or CSV sequences, constructs Hasse DAG candidates, and supports targeted re-clustering of a mixed cluster.

### Legacy iterative Hasse clustering

The legacy pipeline uses small event subsets (≤ ~5 nodes at a time), so it clusters iteratively rather than once over the full vocabulary:

1. **Coarse split**, subset `{e5,e6,e7,e8}` isolates strong Toeloop and Loop clusters, leaving a mixed Axel/Salchow cluster and a mixed Flip/Lutz cluster.
2. **Axel vs Salchow**, restrict to the mixed cluster and use a direction-focused subset (`{e1,e2}` / `{e1,e2,e5,e6}`).
3. **Flip vs Lutz**, restrict to the mixed cluster and use an edge-focused subset (`{e3,e4}` / `{e3,e4,e5,e8}`).

This produces a six-family partition while keeping clustering closer to **structure discovery over event-order relations** than ordinary centroid clustering.

### New direct sequence-to-DAG clustering

The new engine does not use legacy `M_c` matrices or a precomputed Hasse catalog. It derives candidate Hasse DAGs from each sequence, selects qualifying subsets using `r` and coverage threshold `t`, then returns source subsets. The recorded figure-skating run separates the high-confidence groups first and re-clusters the mixed Flip/Lutz group with edge events enabled.

## Models

Four per-property classifiers, all trained on `FS-Jump3D/json` with engineered geometric/timing features (not end-to-end deep learning), deterministic splits bucketed by `(skater, jump_type)`, and model-family comparison (e.g. logistic regression vs histogram gradient boosting). Jump name and skater identity define labels/splits but are **not** input features.

Kept artifacts loaded by the event-sequence runner:

- `processing/toe_pick_model_outputs_80_20_traincv/model.pkl`
- `processing/edge_type_model_outputs_flip_lutz_loso_tuned/model.pkl`
- `processing/forward_backward_model_outputs_80_20/model.pkl`
- `processing/same_foot_model_outputs_best_loso/model.pkl`

| Task | Feature profile | Model | Test acc | LOSO acc |
|---|---|---|---|---|
| Toe-pick | `full` | `hist_gb` | 0.958 | 0.892 |
| Forward/backward | `takeoff_core` | `logreg` | 0.979 | 0.996 |
| Edge type (Flip vs Lutz) | `full` | `logreg_l1_c01` | 1.000 | 1.000 |
| Same-foot vs different-foot | `aux_fused` | `hist_gb` | 0.917 | 0.812 |

All four models are trained with the merged QTM loader on the full dataset, with no clips skipped. Dataset and split sizes per task:

| Task | Total clips | Train | Held-out test | LOSO folds |
|---|---|---|---|---|
| Toe-pick | 240 | 192 | 48 | 4 (one per skater) |
| Forward/backward | 240 | 192 | 48 | 4 |
| Same-foot | 240 | 192 | 48 | 4 |
| Edge type | 80 (Flip/Lutz only) | 64 | 16 | 4 |

The `Test acc` column is the untouched held-out `20%` split; `LOSO acc` is leave-one-skater-out across all clips. LOSO is treated as the stronger generalization benchmark (a proxy for transfer to unseen athletes). The same-foot model is the most integrative: its `aux_fused` profile fuses auxiliary outputs (toe-pick/edge/direction probabilities) from the other branches.

The same-foot model is the one deliberate exception to LOSO-first selection: its `hist_gb` family is pinned (`--model-family hist_gb`) because it maximizes in-pipeline landing accuracy (0.983 on all 240 clips) and held-out test accuracy, which in turn maximizes exact biomechanical-sequence agreement. The automatic `hybrid_cv` strategy would instead pick `logreg_l1` (LOSO balanced accuracy 0.838 vs `hist_gb`'s 0.806); we accept the small LOSO cost for the pipeline gain.

**Edge model scope — two different accuracies.** The edge classifier is a binary Flip-vs-Lutz (inside-vs-outside edge) model, so its headline `1.000 / 1.000` is measured on the 80 Flip/Lutz clips it is trained for. When the full pipeline nonetheless forces an edge label on the other four jump types (Axel, Loop, Salchow, Toeloop), edge agreement across all 240 clips is only **67.5%** — expected, because those jumps are outside the model's trained domain and it was never meant to edge-classify them. Report the Flip/Lutz number as the edge-model accuracy; the all-jumps number is a pipeline-coverage diagnostic, not a model metric.

**Why the edge model reaches 1.000 LOSO.** LOSO trains on three skaters and tests on the fourth, so a perfect score means the decision transfers to a skater the model never saw. This is possible here because the edge decision rests on the `entry_curve_total_deg` feature — the total signed curvature of the hip path over the ~0.5 s approach before takeoff — which reflects the physical definition of the two jumps: a Flip enters on a curved back-inside edge, a Lutz on a shallow/counter-curved back-outside edge. On this dataset that single feature separates the classes with a real gap on **every** skater (Flip entries curve −40° to −106°; Lutz entries −29° to +16°; no overlap even within a skater), so a boundary fit on three skaters still cleanly classifies the fourth. It is a genuine LOSO result (labels never enter feature computation, and each held-out skater is scored by a model trained without them), but see the caveats below: it holds for 80 clean single-jump mocap clips of correctly-executed technique, and a deliberately mis-edged jump would sit on the boundary by definition.

**What the kept feature profiles mean:** Each low-level script computes a task-specific candidate feature bank. A profile is the declared subset of that same bank supplied to a classifier during training and inference; it is not a second detector or a different measurement procedure. Profiles are compared on the training split to test whether a compact cue set generalizes better across skaters, while the final held-out split remains untouched until model selection is complete.

- **`full` (toe-pick)**, keeps the entire engineered cue set rather than a pruned subset: toe-gap geometry, heel-to-toe behavior, opposite-foot unloading, toe lag relative to pelvis motion, release timing, lingering-contact penalties, same-foot push penalties, and free-leg overswing penalties. Favors broad cue coverage over aggressive pruning.
- **`takeoff_core` (forward/backward)**, keeps the most causal approach-to-takeoff signals: blade-travel alignment, heel/ankle lead cues, torso/shoulder orientation relative to travel, timing-to-takeoff, and takeoff-foot confidence. Avoids skater-style-specific global diagnostics.
- **`full` (edge type)**, uses the complete edge-feature set: takeoff-window blade/knee/hip geometry, body-size-normalized versions, short-window temporal change features, and the entry-glide arc features (`entry_curve_total_deg`, `entry_curve_sign`, `entry_lean_body`, `entry_free_lat_body`). The entry-arc curvature encodes the physical Flip-vs-Lutz edge difference and drives the perfect result.
- **`aux_fused` (same-foot)**, fuses same-foot detector features with auxiliary model outputs: landing-support asymmetry, post-touchdown persistence, takeoff/landing side consistency, toe-pick side cues, and auxiliary toe-pick/edge/direction probabilities. Models landing as a relational decision supported by the rest of the pipeline.

**Selection strategies:**

- **`train_cv`**, ordinary stratified cross-validation on the training split only, keeping the test split untouched for final evaluation (used by the kept toe-pick model).
- **`hybrid_cv`**, more conservative; balances clip-level and skater-aware validation during selection (used by the forward/backward, edge, and same-foot models, where robustness to unseen skaters matters more).

## Results

**Event-sequence benchmark** (staged, `processing/event_sequence_outputs_staged_all_json/benchmark_edge_flip_lutz_only.json`). Exact-match scoring ignores the edge label for the four non-edge jump types (Axel, Loop, Salchow, Toeloop), scoring edge only where it is meaningful (Flip, Lutz):

- **234 / 240 = 97.5%** exact biomechanically-correct clips.
- Component accuracy across all 240 clips: toe-pick **99.2%**, direction **99.6%**, landing **98.3%**.
- Edge accuracy, reported two ways:
  - **Flip/Lutz only (the model's task): 80 / 80 = 100%.**
  - **All jump types (out-of-domain coverage): 162 / 240 = 67.5%** — the Flip/Lutz classifier applied to jumps it was not trained on.
- Per-family exact, Axel 100%, Salchow 100%, Loop 97.5%, Toeloop 97.5%, Flip 95.0%, Lutz 95.0%.

With the entry-glide edge features the Flip/Lutz edge decision is now solved (100%), and the pinned `hist_gb` landing model keeps in-pipeline landing at 98.3%. The remaining six exact-match losses are spread thinly across the toe-pick and landing branches with no single dominant failure mode.

### Model evaluation visualizations

The four panels below are count-based confusion matrices from the saved held-out test predictions. Rows are true labels and columns are predicted labels.

![Held-out component-classifier confusion matrices](figures/readme/model_confusion_matrices.png)

### Legacy clustering results

The legacy matrix/catalog pipeline ran on 240 staged JSON sequences:

- Weighted cluster quality **230 / 240 = 95.8%**, mean cluster purity **96.0%**.
- Per-family purity, Loop 100%, Axel 100%, Flip 97.4%, Salchow 95.2%, Lutz 94.7%, Toeloop 88.6%.

The JSON-only result improved on the earlier c3d-based **210/240 = 87.5%**, driven mainly by the Skater_A Salchow/Toeloop **data-alignment correction**, not a model retraining breakthrough.

### New clustering results

The new direct sequence-to-DAG engine used the stagedV2 event sequences in two stages. It loaded 240 rows, assigned 239 rows to source clusters, and placed 234 rows in their expected family; its recorded results are in [`clustering/new clustering/results.md`](<clustering/new clustering/results.md>):

1. Initial run (`r=5`, `t=95%`, `{e1,e2,e5,e6,e7,e8}`) produced five clusters: Axel 40, Toeloop 41, Flip/Lutz mixed 76, Loop 40, and Salchow 42.
2. Refining the 76-row Flip/Lutz cluster (`r=2`, `t=100%`, `{e1,e2,e3,e4,e5,e6}`) produced Lutz 38 and Flip 38. The final Hasse graphs are non-linear: `e2` and the edge event (`e3` for Lutz, `e4` for Flip) both point to `e5`; landing was not included in this refinement.

The final map contains six clusters: Axel 40, Toeloop 41, Lutz 38, Flip 38, Loop 40, and Salchow 42. Assigned-row purity is 234/239 = 97.9%; input-level correct coverage is 234/240 = 97.5% because one row is unassigned.


## Broader relevance

The repository demonstrates a reusable process-analysis template: define a domain event vocabulary → derive interpretable signals → train small reliable sub-event classifiers → convert trials into symbolic sequences → benchmark against expert rules → cluster the symbolic structures. The same architecture could be adapted to other sports (gymnastics, diving, sprinting, pitching, kicking) or, more speculatively, to non-sport processes (clinical reasoning, manufacturing workflows, robotics, HCI, tutoring) wherever a process can be decomposed into ordered, interpretable sub-events. These are methodological possibilities, not results demonstrated here.

## Further reading

See [`reference.md`](reference.md) for the experimental lab notebook (setup, debugging notes, clustering outputs, and final results), and the per-component notes under [`processing/`](processing/) (`*_README.md`) and [`clustering/`](clustering/).
