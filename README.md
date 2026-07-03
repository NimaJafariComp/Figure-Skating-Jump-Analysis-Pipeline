# Figure-Skating Jump Analysis Pipeline

An interpretable pipeline that represents a complex athletic action — a figure-skating jump — not as a single class label, but as a **wiring diagram of biomechanical sub-events**: which events occurred, in what order, and how they relate. The input is 3D motion-capture data; the output is a symbolic event sequence and a structured clustering of jumps by shared event-order structure.

Instead of a black-box classifier that emits `"Axel"` or `"Lutz"`, this pipeline decomposes each jump into four biomechanical sub-events — **takeoff direction, edge type, toe-pick use, and landing-foot relation** — assigns human-readable symbolic labels, and analyzes the ordering and relations among them.

## Why this exists

- **Explainable event representation** — each jump is described by readable events such as `toe-pick yes`, `backward jump`, `outside edge`, `land same`.
- **Interpretable process structure** — ordering matrices and Hasse structures capture relations among events, making a result closer to a process diagram than an unstructured feature vector.
- **Component-level error analysis** — when the system fails, the symbolic sequence localizes the error to edge prediction, landing relation, event ordering, or a dataset labeling issue.
- **Structured clustering** — jumps are grouped by shared event-order structure, surfacing clean families, mixed families, and recurring outliers.
- **Domain communication** — outputs are readable by people who understand skating, enabling discussion in terms of events and relations rather than marker coordinates or model probabilities.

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
├── FS-Jump3D/              # raw motion-capture dataset
│   └── json/               # QTM-exported marker trajectories (tracked; recommended input)
│       └── Skater_{A..D}/{Axel,Comb,Flip,Loop,Lutz,Salchow,Toeloop}/*.json
├── processing/             # detectors, model training, event-sequence generation, benchmarking
│   ├── detect_*_from_c3d.py            # biomechanical detectors (support .c3d and .json)
│   ├── train_*_model.py                # per-property classifier training
│   ├── run_event_sequence_*_from_c3d.py# event-sequence runners (natural/forced/staged order)
│   ├── benchmark_event_sequences.py    # benchmark against biomechanical expectations
│   ├── *_README.md                     # per-component notes
│   └── *_model_outputs_*/              # kept model.pkl artifacts + metrics + manifests
├── clustering/             # symbolic ordering analysis + Hasse-style clustering
│   ├── newAlgV4.py                     # per-sequence M_c + consensus matrix M
│   ├── Alg_Most_Rel_W.py, find_best_I_order.py, search_best_centroid_distinct.py
│   ├── plot_consensus.py, summary*.csv
│   └── hasse/                          # Hasse-diagram graph + clustering
├── figures/                # pipeline architecture diagrams and frames
└── reference.md            # lab notebook: setup, debugging, outputs, final results
```

> **Note on the `c3d` modality:** `FS-Jump3D/c3d/` (~289 MB) is excluded via `.gitignore` to keep the repo lean. The tracked `FS-Jump3D/json/` modality is the recommended pipeline input (see below).

## Data

The pipeline uses the **FS-Jump3D** dataset: four skaters (`Skater_A`–`Skater_D`) across six single-jump families (Axel, Flip, Loop, Lutz, Salchow, Toeloop). Combination jumps (`Comb`) are generally excluded from training and benchmarking.

**Use the JSON modality** for the main pipeline. This is an empirical decision specific to this dataset copy:

- `Skater_A` Salchow and Toeloop are **swapped on the `c3d` side** relative to the `json` side, which created systematic confusion in older c3d-based outputs. JSON-aligned inputs remove that artifact.
- The JSON loader was fixed to **merge all QTM marker `Parts`** into one continuous trajectory rather than using only the first segment; otherwise some clips appear truncated and cause downstream detector failures.

The excluded `c3d/` clips come from the published FS-Jump3D dataset and are not required for the recommended JSON workflow.

## End-to-end pipeline

1. **Input clip** — a motion-capture clip from `FS-Jump3D/json`, grouped by skater and jump family.
2. **Detector pass** — four detectors (toe-pick, forward/backward, edge-type, same-foot) act as a **biomechanical feature extractor**, producing engineered numerical features, timing windows, anchor frames, and confidence cues — *not* the final labels.
3. **Feature-based model inference** — the event-sequence runner reconstructs the exact feature vectors used in training and applies the kept `model.pkl` artifacts, keeping training and inference distributions aligned.
4. **Symbolic event construction** — the four property predictions map to event IDs `e1`–`e8`.
5. **Event ordering** — natural (by anchor times), forced (`e1`→`e8`), or **staged** (`e1–e4`, then `e5/e6`, then `e7/e8`). Staged ordering is used for downstream clustering: it preserves biomechanical structure while reducing local timing ambiguity.
6. **Benchmarking** — the symbolic sequence is compared against expected per-family signatures.
7. **Clustering** — the staged `summary.csv` feeds symbolic clustering; `newAlgV4.py` builds ordering matrices and the Hasse pipeline groups related structures.

### Iterative Hasse clustering

The Hasse pipeline is designed around **small event subsets (≤ ~5 nodes at a time)**, so clustering is applied iteratively rather than once over the full vocabulary:

1. **Coarse split** — subset `{e5,e6,e7,e8}` isolates strong Toeloop and Loop clusters, leaving a mixed Axel/Salchow cluster and a mixed Flip/Lutz cluster.
2. **Axel vs Salchow** — restrict to the mixed cluster and use a direction-focused subset (`{e1,e2}` / `{e1,e2,e5,e6}`).
3. **Flip vs Lutz** — restrict to the mixed cluster and use an edge-focused subset (`{e3,e4}` / `{e3,e4,e5,e8}`).

This works around the event-set-size constraint while still yielding a full six-family partition, and keeps the clustering closer to **structure discovery over event-order relations** than to ordinary centroid clustering.

## Models

Four per-property classifiers, all trained on `FS-Jump3D/json` with engineered geometric/timing features (not end-to-end deep learning), deterministic splits bucketed by `(skater, jump_type)`, and model-family comparison (e.g. logistic regression vs histogram gradient boosting). Jump name and skater identity define labels/splits but are **not** input features.

Kept artifacts loaded by the event-sequence runner:

- `processing/toe_pick_model_outputs_80_20_traincv/model.pkl`
- `processing/edge_type_model_outputs_flip_lutz_loso_tuned/model.pkl`
- `processing/forward_backward_model_outputs_80_20/model.pkl`
- `processing/same_foot_model_outputs_best_loso/model.pkl`

| Task | Feature profile | Model | Test acc | LOSO acc |
|---|---|---|---|---|
| Toe-pick | `full` | `hist_gb` | 0.958 | 0.879 |
| Forward/backward | `takeoff_core` | `logreg_l1` | 0.979 | 0.992 |
| Edge type (Flip vs Lutz) | `normalized_full` | `logreg_c03` | 0.938 | 0.835 |
| Same-foot vs different-foot | `aux_fused` | `hist_gb` | 0.938 | 0.798 |

Leave-one-skater-out (LOSO) is treated as the stronger generalization benchmark — a proxy for transfer to unseen athletes. The same-foot model is the most integrative: its `aux_fused` profile fuses auxiliary outputs (toe-pick/edge/direction probabilities) from the other branches.

## Results

**Event-sequence benchmark** (staged, Flip/Lutz edge-specific — `processing/event_sequence_outputs_staged_all_json/benchmark_edge_flip_lutz_only.json`):

- **229 / 240 = 95.4%** exact biomechanically-correct clips.
- Component accuracy — toe-pick **97.9%**, direction **99.6%**, edge **62.5%**, landing **97.9%**.
- Per-family exact — Axel 100%, Salchow 100%, Toeloop 97.5%, Flip 95.0%, Loop 92.5%, Lutz 87.5%.

The main remaining weakness is the Flip/Lutz edge decision; the rest of the symbolic pipeline is already very strong.

**Staged JSON-only clustering:**

- Weighted cluster quality **230 / 240 = 95.8%**, mean cluster purity **96.0%**.
- Per-family purity — Loop 100%, Axel 100%, Flip 97.4%, Salchow 95.2%, Lutz 94.7%, Toeloop 88.6%.

The JSON-only result improved on the earlier c3d-based **210/240 = 87.5%** — driven mainly by the Skater_A Salchow/Toeloop **data-alignment correction**, not a model retraining breakthrough.

**Two-stage Hasse run (new pipeline, 239 sequences):** an initial pass (`r=5`, `t=95%`, subset `{e1,e2,e5,e6,e7,e8}`) yields 5 clusters with one mixed Flip+Lutz pool (C3, 76 rows sharing `e2→e5→e8`); refining C3 (`r=2`, `t=100%`, all events) splits it via the `e3→e2` (outside → Lutz) vs `e4→e2` (inside → Flip) edge, giving a complete six-family partition: Axel 40, Toeloop 44, Lutz 37, Flip 39, Loop 37, Salchow 42.

## Broader relevance

The repository demonstrates a reusable process-analysis template: define a domain event vocabulary → derive interpretable signals → train small reliable sub-event classifiers → convert trials into symbolic sequences → benchmark against expert rules → cluster the symbolic structures. The same architecture could be adapted to other sports (gymnastics, diving, sprinting, pitching, kicking) or, more speculatively, to non-sport processes (clinical reasoning, manufacturing workflows, robotics, HCI, tutoring) wherever a process can be decomposed into ordered, interpretable sub-events. These are methodological possibilities, not results demonstrated here.

## Further reading

See [`reference.md`](reference.md) for the experimental lab notebook (setup, debugging notes, clustering outputs, and final results), and the per-component notes under [`processing/`](processing/) (`*_README.md`) and [`clustering/`](clustering/).
