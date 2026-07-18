# Hasse Clustering Results — Figure Skating

## Input Ordering: StagedV2

These direct sequence-to-DAG results use the V2 staged event ordering from
`processing/event_sequence_outputs_stagedV2`.

StagedV2 keeps the biomechanical stage structure:

1. `e1–e4`: direction and takeoff edge
2. `e5/e6`: toe-pick state
3. `e7/e8`: landing relation

Within each stage, events are ordered by:

```text
anchor_frame → window_start → duration
```

No model name is used as a tie-breaker. This makes the `e1–e4` portion
natural-timing-like while keeping toe-pick and landing in stable downstream
stages. Exact residual ties retain stable input order.

## Run 1: Initial Clustering

**Parameters:** r=5, t=95%
**Features used:** e1, e2, e5, e6, e7, e8 (e3, e4 excluded)
**Why exclude e3/e4:** Edge models e3 (flip indicator) and e4 (lutz indicator) are jump-specific. Non-flip/non-lutz jumps have near-uniform low scores on e3/e4 — no discriminative signal, adds noise, degrades clustering of axel/loop/salchow/toe.

**Result:** 5 clusters

| Cluster | n  | % total | DAG edges        | Jump type                         |
|---------|----|---------|------------------|-----------------------------------|
| C1      | 40 | 16.7%   | e1->e6, e6->e8   | Axel                              |
| C2      | 41 | 17.2%   | e2->e5, e5->e7   | Toeloop                           |
| C3      | 76 | 31.7%   | e2->e5, e5->e8   | Flip + Lutz mixed (see Run 2)     |
| C4      | 40 | 16.7%   | e2->e6, e6->e7   | Loop                              |
| C5      | 42 | 17.5%   | e2->e6, e6->e8   | Salchow                           |

---

## Run 2: Refinement of C3

**Input:** C3 members (76 rows)
**Parameters:** r=2, t=100%
**Features used:** e1, e2, e3, e4, e5, e6
**Why include e3/e4 here:** C3 is the flip/lutz suspect pool. e3 and e4 are the discriminating signal between these two jump types — exactly the right context to activate them.

**Result:** 2 sub-clusters

| Cluster | n  | % of C3 | DAG edges              | Jump type |
|---------|----|---------|------------------------|-----------|
| C3.1    | 38 | 50.0%   | e2->e5, e3->e5 | Lutz      |
| C3.2    | 38 | 50.0%   | e2->e5, e4->e5 | Flip      |

Key: e3 = outside edge -> Lutz (C3.1), e4 = inside edge -> Flip (C3.2).
The final graphs are non-linear: direction and edge are separate parents of
the toe-pick event. Landing is intentionally absent from this refinement. Individual rows
may contain either local order between direction and edge, but the cluster
graph retains their shared causal/ordering relation into `e5` rather than
forcing a direction-to-edge chain.

---

## Final Cluster Map

| Cluster   | n       | Jump type |
|-----------|---------|-----------|
| C1        | 40      | Axel      |
| C2        | 41      | Toeloop   |
| C3.1      | 38      | Lutz      |
| C3.2      | 38      | Flip      |
| C4        | 40      | Loop      |
| C5        | 42      | Salchow   |
| **Assigned total** | **239** | —         |

The run loaded 240 rows. One row was not assigned to a selected source DAG.
Family-pure members total 234: Axel 40/40, Toeloop 39/41, Lutz 38/38,
Flip 38/38, Loop 39/40, and Salchow 40/42. This is 234/239 = 97.9% purity
among assigned rows, or 234/240 = 97.5% input-level correct coverage.

---

## Why Not Run r=6 + All e_i on Initial Pass?

Two reasons:

**1. Computation.** Hasse diagram complexity scales combinatorially with r (max DAG path length). r=6 with 8 features = far more candidate edge combinations to evaluate. Runtime blows up — impractical on full dataset.

**2. Signal quality.** e3/e4 are badly behaved on axel/loop/salchow/toe jumps — near-zero scores, no variance. Forcing them into Run 1 would pollute the Hasse structure with spurious edges and produce worse initial clusters. Two-stage approach is both faster and cleaner: coarse separation with relevant edges first, then targeted refinement with domain-specific features only where they matter.
