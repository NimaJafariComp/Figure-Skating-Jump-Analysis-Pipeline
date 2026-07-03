# Hasse Sequence Clustering — interpreted spec

This is **my interpretation** of the Step 1–6 algorithm, with assumptions flagged.
Correct anything that's wrong before we rely on it.

## Input
- A collection of **sequences**; each sequence is a list of event labels (`e1`,
  `e2`, … — arbitrary tokens). Provided as JSON: a list of lists of strings.

## Preprocessing (optional)
- The user may supply a set of events `E`.
- Each sequence is replaced by its subsequence of terms in `E` (order
  preserved). Without a filter, the sequence is unchanged.
- **Repeats never drop a row.** Repeated events are handled in Step 1 with
  AlgV4 position-set semantics (changed 2026-06-09; before that, any repeat —
  originally even of a filtered-out event — dropped the whole row).
- **Rows emptied by the filter are out of scope**: they contain no selected
  event, so they are excluded from `n` and from the analysis, and reported
  separately (loaded rows vs valid rows). Decided 2026-06-09; previously they
  counted toward `n` while covering nothing, which silently made `t = 100`
  unsatisfiable. Note: a row with exactly one selected event stays in `n` but
  can never be covered (no edge possible) — flagged, currently accepted.
- **ASSUMPTION:** a sequence emptied by this replacement still counts toward `n`
  (the valid-sequence count) but has an empty `S_i` (covers nothing). "Ignored
  and counted." If instead emptied sequences should be removed from `n`, say so.

## Step 1 — per-sequence DAG set `S_i`
For each sequence, `S_i` = all DAGs `Y` with:
1. vertices = a nonempty subset of the sequence's **distinct** elements,
   **no isolated vertices**;
2. **only-if** order constraint: if there is a path `e_s → e_t` in `Y`, then
   `max(P_s) < min(P_t)` in the sequence, where `P_x` is the set of positions
   where `x` occurs (AlgV4 rule: every occurrence of `e_s` before every
   occurrence of `e_t`). For distinct terms this reduces to "`e_s` appears
   before `e_t`" (NOT iff — forward edges suffice);
3. `Y` is a **transitive reduction** (its own Hasse diagram);
4. `Y` has **at least one edge** (no edgeless DAGs).

The allowed pairs `max(P_s) < min(P_t)` form a transitive partial order `R`,
so `S_i` = Hasse DAGs of all nonempty transitively-closed sub-relations of
`R`. A sequence where every event pair overlaps (e.g. `[a, b, a]`) has an
empty `R`, hence an empty `S_i` — counted in `n`, covers nothing.

**Consequence used by the implementation:** a forward-edge, transitively-reduced
DAG corresponds 1:1 to a non-empty **transitively-closed forward relation**
(a partial order whose comparabilities all go forward in the sequence). We
enumerate those closed relations, then take each one's Hasse diagram. Vertices =
endpoints of Hasse edges, so "no isolated vertices" holds automatically.

## Step 2 — `S`
`S` = union of all `S_i`, deduplicated. **DAG identity is labeled**: two DAGs are
equal iff they have the same edge set over the same event labels. (Events are
global, shared across sequences.)

## Step 3 — qualifying subsets `C`
Given `r` (positive int), `t` (0–100), and `n` = number of valid sequences:
find every subset `{Y_1,…,Y_k} ⊆ S` with
- `1 ≤ k ≤ r`;
- **coverage** ≥ `n·t/100`, where coverage = number of indices `i` such that
  `S_i` contains at least one `Y_j`. (Integer test: `100·coverage ≥ n·t`.)
- **antichain**: no two members `Y_a, Y_b` have `TC(Y_a) ⊆ TC(Y_b)` or
  `TC(Y_b) ⊆ TC(Y_a)` (transitive closures compared as labeled edge sets).

`C` = the collection of **all** such subsets (not just minimal/maximal ones).

**ASSUMPTION:** subsets are non-empty (`k ≥ 1`). The empty set is excluded even
when `t = 0`.

## Step 4 — graph `P`
Vertices = `C`. Arrow `A → B` (where `A = {Y_i}`, `B = {Z_j}`) iff
**for every `Y_i ∈ A` there exists `Z_j ∈ B` with `TC(Z_j) ⊆ TC(Y_i)`**.
- No self-loops.
- If any pair has arrows **both** ways (`A → B` and `B → A`), **halt with an alert**.

## Step 5 — sources
Source vertices of `P` = those with in-degree 0.

## Step 6 — output
The source subsets, each DAG rendered compactly (left-to-right, curved edges in
the eventual web UI; edge-list / ASCII in the core engine).

## Efficiency (correct optimizations only)
- Step 3: sort DAGs by coverage desc; branch-and-bound with **suffix-union
  upper-bound pruning**; incremental coverage tracking.
  - *Reverted as incorrect:* dominated-DAG removal, maximal-covering shortcut —
    they changed `C` and broke the source computation. Not used.
- Steps 4–6: find sources directly — for each vertex, look for a single incoming
  arrow and stop early. (Trade-off: the pure source-only path does not visit
  every pair, so it cannot guarantee detecting a bidirectional arrow. The
  reference implementation checks pairs and detects bidirectionals; see
  `find_sources(..., detect_bidirectional=True)`.)
- Step 2: parallelize per-sequence enumeration across cores (multiprocessing).
- Runtime: CPU-bound tight loops — PyPy gives a large speedup with no code
  changes; a faster GPU does not help.
