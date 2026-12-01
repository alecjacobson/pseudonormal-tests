# Reproduce the tolerance sweep

Use the existing benchmark environment and pinned Warp source recorded in
[provenance](../warp-tolerance-grid/provenance.json). No dataset download,
libigl rebuild, new sample generation, or Warp library rebuild is needed.
The optional `plots` dependencies are needed only for the final figure.

`warp_tolerance_query.py` extracts the pinned native normal-query body. It exposes
its existing epsilon and the sliver threshold as runtime float32 arguments.
It preserves the BVH traversal, distance comparisons, classification formulas,
angle calculation, normalization, accumulation, and final sign test. The only
other additions read outputs after the original sign calculation. Pi, zero
comparisons, normalization's zero threshold, and the triangle closest-point
routine are unchanged.

The original mesh source hash is checked before use. Default queries must match
the cached signs, selected faces, and public closest points on **every** model.
The GPU test also compares the runtime epsilon grid directly against Warp's
unmodified public query on three representative meshes; repeated parameter rows
check indexing, and a deliberately rejecting sliver threshold checks that the
second parameter is used. Missing query results count as failures. Nonfinite
final dot products are counted even if the returned sign matches the reference.

Run from the repository root. The shell wrapper holds the machine-wide shared
GPU lock through initialization, queries, result transfer and cleanup. Batches
release the lock between processes. Output directories support resuming, but
reject mismatched settings or harness hashes.

```bash
./gpu_tolerance_sweep.sh --test

for offset in $(seq 0 200 2367); do
    ./gpu_tolerance_sweep.sh --output results/warp-tolerance-grid \
        --offset "$offset" --limit 200 || break
done
uv run --no-sync python sweep_warp_tolerances.py \
    --output results/warp-tolerance-grid --summarize
uv run --no-sync python audit_warp_tolerance_sweep.py results/warp-tolerance-grid

for offset in $(seq 0 200 4962); do
    ./gpu_tolerance_sweep.sh --cohort full \
        --configurations results/warp-tolerance-grid/full_validation_candidates.json \
        --output results/warp-tolerance-full --offset "$offset" --limit 200 || break
done
uv run --no-sync python sweep_warp_tolerances.py \
    --output results/warp-tolerance-full --summarize
uv run --no-sync python audit_warp_tolerance_sweep.py results/warp-tolerance-full

for offset in $(seq 0 200 4962); do
    ./gpu_tolerance_sweep.sh --cohort full \
        --configurations results/warp-tolerance-grid/refined_candidates.json \
        --output results/warp-tolerance-refined --offset "$offset" --limit 200 || break
done
uv run --no-sync python sweep_warp_tolerances.py \
    --output results/warp-tolerance-refined --summarize
uv run --no-sync python audit_warp_tolerance_sweep.py results/warp-tolerance-refined
uv run --no-sync python plot_warp_tolerance_sweep.py
```

All random choices come from the previous benchmark's cached points; no RNG is
called in the sweep. The original seed is `20261123`, with each model using
`SeedSequence([seed, int(file_id)])`. Geometry remains at its original scale,
with mesh vertices and query points rounded once to float32 for Warp. The
reference sign and distance are the cached libigl winding sign and double
unsigned distance. The cutoff is fixed at `d > 1e-5 * bbd` for every setting.

Published `per_model.csv.gz` and `transitions.csv.gz` files identify models by
Thingi10K `file_id` and queries by the original point index. A transition is
`resolved` or `introduced` relative to the original default Warp query; `away`
indicates whether it passes the distance cutoff. `taxonomy_resolution.csv`
counts only original failures by their previously diagnosed cause.

Local `points/<file_id>.npz` files preserve signs and diagnostic codes for every
configuration and queried point. Diagnostic codes are 0 for a finite nonzero
final dot, 1 for nonfinite, 2 for zero, and 3 for no query result. These caches,
the original dataset, and the per-model JSON resume checkpoints are ignored by
Git. Hashes, compact results, and per-batch timings are published. The auditor
recounts all saved signs, checks original per-model failure/sample counts,
exports transitions, and verifies that fixes and regressions balance.
