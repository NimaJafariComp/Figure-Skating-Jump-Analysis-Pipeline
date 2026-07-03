# Hasse Clustering Guide

## Purpose

These two scripts work together:

- [hasse clustering.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/clustering/hasse/hasse%20clustering.py:1)
- [graphG_hasse.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/clustering/hasse/graphG_hasse.py:1)

Their job is to:

1. build a graph of all Hasse-diagram matrices for a chosen event set
2. match each per-sequence `M_c` matrix from `AlgV4` to one Hasse node
3. analyze reachability and coverage over that Hasse graph

So conceptually:

- `AlgV4` gives one matrix per sequence
- `graphG_hasse.py` gives the full universe of Hasse matrices and the graph between them
- `hasse clustering.py` connects the two

## Mathematical View

The formal version of Hasse clustering can be stated like this.

You start with:

- a finite set `X`
- a collection of sequences
  - `s^(1), ..., s^(p)`
- a chosen subset of events
  - `J = {e1, ..., em}`

So `m = |J|` is the number of events being studied.

The output is a finite collection:

```text
C = {C1, ..., Cl}
```

where each `Ci` is a nonempty set of size at most `r`, and each element of each `Ci` is an `m x m` binary matrix.

In the paper-style description, those matrices are path matrices of graphs in the category `R(J)`.

## Formal Algorithm Meaning

### Step 1

For each sequence `s^(i)`, apply the sequence-to-matrix algorithm and obtain a matrix `M_i`.

In our codebase, this corresponds to:

- `AlgV4` producing one `M_c` matrix per input sequence

### Step 2

Each `M_i` is interpreted as the path matrix of a graph `G_i` on vertex set `J`.

This means:

- each sequence gets converted into a graph-shaped ordering object
- the matrix records the reachability/order relations among the events in `J`

### Step 3

For each candidate graph `H` in `R(J)`, define:

```text
a(H) = { G_i : there exists a morphism G_i -> H in R(J) }
```

Interpretation:

- `a(H)` is the set of sequence-graphs that can map into `H`
- so `H` represents or covers those sequence-level structures

This is exactly the idea behind reachability / coverage in the code.

### Step 4

Find all subsets `C` of `R(J)` such that:

- `|C| <= r`
- the union of the covered sequence-graphs reaches at least `t%` of the total sequences

In symbols, the requirement is:

```text
| { 1 <= i <= p : G_i belongs to union_{H in C} a(H) } | / p >= t%
```

Interpretation:

- choose at most `r` representative Hasse objects
- together they must explain at least `t%` of the input sequences

### Step 5

Build a directed graph `G_cp` whose vertices are the candidate subsets `C`.

There is an arrow:

```text
C' -> C''
```

if every graph in `C'` can be mapped into some graph in `C''`.

Interpretation:

- `C''` is at least as informative or as general as `C'`

### Step 6

Keep only the vertices with no incoming arrows.

These are the optimal combinations.

They are optimal because:

- they still satisfy the size and coverage constraints
- and no strictly more informative valid combination dominates them

### Step 7 and 8

Convert those optimal graph-combinations back into sets of path matrices.

Those final matrix-sets are the output clusters.

## Intuitive Meaning

So the mathematical Hasse clustering algorithm is trying to answer:

- what small sets of ordering-pattern graphs explain most of the observed sequences?
- and among those, which sets are maximal in information without being dominated by a better valid set?

That is why the output is not just one matrix.

It is a set of optimal combinations of matrices.

## The Most Important Input Rule

The `M_c` matrices coming from `AlgV4` must match the Hasse-diagram matrices used in `graphG_hasse.py`.

That means all of the following must agree:

1. the same event set
2. the same event order
3. the same matrix size `n x n`
4. the same interpretation of `1` and `0`

If your Hasse diagrams are built for `n = 4` events, then the `M_c` matrices from `AlgV4` must also be `4 x 4`.

If your Hasse diagrams are built for some other `n`, then the `AlgV4` outputs must use that same `n`.

This is the main compatibility condition in the whole pipeline.

## How The Two Scripts Divide The Work

## `graphG_hasse.py`

This script builds the Hasse graph itself.

It:

1. loads a JSON file containing Hasse-diagram matrices
2. turns each matrix into a graph node
3. compares matrices pairwise
4. adds directed edges based on matrix inclusion order
5. computes a transitive reduction
6. saves adjacency matrices to CSV

It returns:

- the full directed graph `G`
- the transitive reduction `G_reduced`

## `hasse clustering.py`

This script uses the graph built above and maps the sequence-level matrices into it.

It:

1. loads the `M_c` matrices from `AlgV4`
2. removes the diagonal
3. builds the Hasse graph
4. matches every `M_c` to a Hasse node if an exact matrix match exists
5. computes reachability counts
6. saves coverage / reachability outputs
7. provides plotting and interactive exploration tools

So the current code implements the core matching / reachability / coverage part of the mathematical algorithm, and also contains the combination-search step through `find_best_combos(...)`.

## Inputs

## Input 1: `M_c` matrices from `AlgV4`

Current file used in [hasse clustering.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/clustering/hasse/hasse%20clustering.py:1):

- [M_c_matrices_diagonal_1 ('e3', 'e4', 'e5', 'e6').json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/clustering/M_c_matrices_diagonal_1%20('e3',%20'e4',%20'e5',%20'e6').json)

Each record contains:

- `name`
- `M_c`
- `P`

Important:

- `hasse clustering.py` removes the diagonal before matching
- so the Hasse matrices and `M_c` matrices are compared in diagonal-free form

## Input 2: the Hasse-diagram matrix set

Current file used in [graphG_hasse.py](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/clustering/hasse/graphG_hasse.py:1):

- [hasse_diagrams_n4.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/clustering/hasse/hasse_diagrams_n4.json)

This file is the catalog of all Hasse-diagram matrices for the chosen event set.

Each matrix in that JSON becomes one graph node.

## Matching Requirement

This is the key pipeline assumption:

- every `M_c` matrix must be comparable against the matrices in `hasse_diagrams_n4.json`

So if the Hasse JSON was generated for:

```text
[e3, e4, e5, e6]
```

then the `AlgV4` matrices must also use:

```text
[e3, e4, e5, e6]
```

in that same row/column order.

If the event order changes, the matrices will no longer match correctly even if they describe the same logical relations.

Mathematically, this is because all graphs and path matrices must live in the same category `R(J)`.

If the chosen event set `J` or its ordering changes, then the matrices are no longer describing the same objects.

## How `graphG_hasse.py` Works

### Step 1: Load all Hasse matrices

It reads the Hasse JSON file and converts each matrix into a NumPy array.

### Step 2: Create one node per matrix

Each Hasse matrix becomes one node in a directed graph.

The node stores:

- its index
- the matrix itself

### Step 3: Compare matrices pairwise

For each pair of matrices, the script checks whether one matrix is less than or equal to the other entrywise.

If so, it adds a directed edge.

So an edge means something like:

```text
this node is below / simpler / contained in the other node in the matrix-order sense
```

This is the practical code version of the morphism relation used in the mathematical description.

### Step 4: Build the transitive reduction

The script also computes a transitive reduction.

That reduced graph keeps only the essential Hasse-style edges and removes redundant transitive arrows.

This reduced graph is often the more useful one for interpretation.

## Outputs of `graphG_hasse.py`

Current saved outputs include:

- `final_graph_adjacency-hasse_n5.csv`
- `final_graph_adjacency-hasse_n5_transitive_reduction.csv`

These filenames currently say `n5`, but the script is actually loading `hasse_diagrams_n4.json`.

So when interpreting results, use the loaded JSON file as the true source of `n`, not just the output filename.

### What those CSVs mean

- full adjacency CSV:
  - shows all directed edges in the full graph `G`
- transitive-reduction adjacency CSV:
  - shows only the essential Hasse edges in `G_reduced`

If row `i`, column `j` is `1`, there is a directed edge from node `i` to node `j`.

## How `hasse clustering.py` Works

### Step 1: Load `M_c` matrices

It reads the JSON output from `AlgV4`.

### Step 2: Remove the diagonal

Because the saved `AlgV4` matrices have the diagonal set to `1` for JSON output convenience, the script removes that diagonal before matching.

That way, the matrices are compared in their true ordering form.

### Step 3: Build the Hasse graph

It calls:

```python
_, G = build_graph()
```

Since `build_graph()` returns:

```python
G, G_reduced
```

this assignment means the script is actually using the transitive reduction as `G`.

That is an important detail.

So in practice, the clustering analysis is working on the reduced Hasse graph.

### Step 4: Match each `M_c` to a Hasse node

For each input sequence matrix, it looks for an exact matrix match among the Hasse nodes.

If found:

- that sequence is assigned to that Hasse node

If not found:

- the match index is `None`

### Step 5: Compute reachability

For every matched `M_c`, the script finds:

- the node it matched to
- all descendants reachable from that node in the Hasse graph

This creates:

- `reach_sets[d]`
  - which `M_c` sequence indices are covered by node `d`
- `n(d)`
  - how many sequence matrices reach node `d`

This is the main coverage idea in the clustering stage.

This corresponds to the mathematical set:

```text
a(H)
```

for each Hasse node `H`.

That is, each node collects the sequence-graphs that can map into it.

## What The Reachability Outputs Mean

If a Hasse node `d` has a large `n(d)`, that means:

- many input sequence matrices map to `d` or to nodes above it that can reach `d`

So `d` is a broadly covered structural pattern.

This is useful for:

- identifying common ordering structures
- choosing representative Hasse nodes
- building node combinations that cover many sequences

## Outputs of `hasse clustering.py`

### 1. Reach sets JSON

- [reach_sets_all_nodes.json](/Users/nimajafari/Programming/research/vision-Ai/figure_skating/new%20way/clustering/hasse/reach_sets_all_nodes.json)

This stores, for each Hasse node, the list of `M_c` indices that reach it.

Meaning:

- which sequence matrices are covered by each node

### 2. Reachability counts CSV

- `n_d_counts.csv`

This stores summary statistics by Hasse node.

The script intends this file to summarize quantities like:

- `n(d)`
- size of reach set
- descendant-related counts

### 3. Graph visualizations

The script creates:

- a colored NetworkX plot
- a Seaborn heatmap
- an interactive Dash app for selecting nodes and inspecting coverage

These are for analysis and interpretation, not just raw data export.

## Optional Combination Search

The script also contains:

- `find_best_combos(...)`

This tries to find combinations of Hasse nodes that together cover a required fraction of the input sequence matrices.

This is useful when you want:

- a small set of representative Hasse nodes
- high coverage over the dataset

It builds a combination graph `G_cp` and identifies top combinations with no incoming arrows.

So this is more like a representative-set search on top of the reachability analysis.

This is the part of the code that most closely corresponds to lines 4 to 6 of the formal algorithm.

In other words:

- choose combinations of nodes up to size `r`
- require a coverage threshold `t`
- then remove dominated combinations using the directed graph on combinations

## What The Matrices Mean

## `M_c`

This is the per-sequence matrix from `AlgV4`.

It describes event-order relations for one single input sequence.

## Hasse-node matrix

This is one candidate structural ordering pattern from the Hasse catalog.

Each Hasse node corresponds to one such matrix.

## Consensus interpretation

The whole Hasse-clustering pipeline asks:

- which canonical Hasse pattern does each sequence resemble exactly?
- how do those matched patterns sit inside the larger Hasse order?
- which nodes or node combinations cover the most sequences?

In the mathematical language, it is looking for optimal subsets of `R(J)` that cover at least `t%` of the observed sequence-graphs while using at most `r` representatives.

## How To Run

## Build the Hasse graph alone

```bash
python3 clustering/hasse/graphG_hasse.py
```

## Run the full Hasse clustering analysis

```bash
python3 "clustering/hasse/hasse clustering.py"
```

## Practical Workflow

The intended workflow is:

1. choose the event set of size `n`
2. generate `n x n` per-sequence matrices using `AlgV4`
3. generate or provide the matching `n`-event Hasse-diagram matrix catalog
4. run `graphG_hasse.py`
5. run `hasse clustering.py`
6. inspect reachability, coverage, and representative combinations

## Most Important Takeaway

The most important thing to remember is:

- the `M_c` matrices from `AlgV4`
- and the Hasse matrices used by `graphG_hasse.py`

must describe the same `n` events in the same order.

If that input contract is satisfied, then the Hasse clustering stage can meaningfully match sequence-level structures to Hasse nodes and analyze coverage across the whole dataset.

The mathematical picture is:

- `AlgV4` gives sequence-level path matrices
- the Hasse catalog gives the candidate objects in `R(J)`
- reachability defines which candidate objects cover which sequences
- combination search finds small high-coverage representative sets
- the best sets are the ones not dominated by a more informative valid alternative
