# Warp sign-normal tolerance sweep

Changing only the existing tolerance numbers improves the aggregate sign error
rate, but every changed setting tested on the full dataset introduces regressions.
The best of 67 fully evaluated pairs is **epsilon `3e-4`, sliver threshold `1e-4`**:
**8,114 disagreements instead of 12,016**, a **32.47% net reduction**. It repairs
7,884 old failures and introduces **3,982 new failures**. This is a measured
tradeoff on these cached queries, not a regression-free replacement for Warp's
defaults. Upstream Warp is unchanged.

## Which numbers were swept?

The pinned [native query](https://github.com/NVIDIA/warp/blob/915c3d4f56432e557339752eb619a7930c813d66/warp/native/mesh.h#L602-L782)
has two positive tolerances:

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `epsilon` | `1e-3` | Multiplied by mesh average edge length to give a distance tolerance `delta`. The same value controls BVH traversal slack, the distance band for adding/resetting contributing normals, vertex classification (`distance² < delta²`), and edge classification. |
| Sliver threshold | `1e-6` | Reject a triangle when `length(cross(e0,e1)) / (dot(e0,e0)+dot(e1,e1)+dot(e2,e2))` is smaller than this dimensionless ratio. |

The triangle closest-point routine uses exact zero comparisons, and the pinned
normalization helper has `kEps = 0`. Neither adds another positive tolerance.
Pi and the factor two are mathematical angle weights. The unclamped `acos`
calculation has no tolerance parameter to adjust. All of these stayed unchanged.
The single epsilon remained coupled across its existing uses; this experiment
did not introduce separate distance, vertex, or edge tolerances.

## Experiment and full-set results

The first grid covered 17 epsilon values from zero through `0.03`, and ten sliver
thresholds from zero through `0.001`: **170 combinations**. It queried all
**12,058 cached raw failures plus 4,736 previously correct controls**, across
2,368 models. The controls are the first two correct cached points per affected
model. This grid took 34.16 seconds of summed batch elapsed time.

A broad pass evaluated 42 pairs on the full dataset. A refinement around the
promising epsilon range evaluated 31 pairs, six overlapping: **67 distinct pairs
on all 4,963 models and 49,630,000 points**. No new points were sampled. Both the
failed and previously correct sets were queried afresh for every configuration;
these are actual BVH queries, not reweighting a fixed list of cached triangles.

The reference remains the cached libigl winding sign. The evaluation mask uses
the original double mesh distance, **`d > 1e-5 * bbd`**, giving **49,613,294 eligible
points**. Meshes retain their original scales. Warp receives vertices and query
points rounded once to float32. The query radius remains `2 * bbd`.

| Setting | Epsilon | Sliver | Old failures repaired | New failures | Total disagreements | % of eligible points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original defaults | `1e-3` | `1e-6` | 0 | 0 | **12,016** | 0.0242193% |
| Best epsilon with original sliver | `3e-4` | `1e-6` | 7,076 | 3,901 | **8,841** | 0.0178198% |
| Best tested pair | `3e-4` | `1e-4` | 7,884 | 3,982 | **8,114** | 0.0163545% |
| Nearby pair with fewer regressions | `4e-4` | `1e-4` | 6,993 | 3,097 | **8,120** | 0.0163666% |
| Winner on failures and small controls | `1e-6` | `3e-4` | 10,988 | 38,892 | **39,920** | 0.0804623% |
| Zero epsilon, original sliver | `0` | `1e-6` | 10,764 | 209,783 | **211,035** | 0.425360% |

The best pair reduces the number of models with counted disagreements from
2,359 to 1,355, while introducing failures in 602 models. Its raw, unfiltered
count is 8,158 versus 12,058 originally. The nearby `4e-4, 1e-4` pair has only
six more total failures but 885 fewer newly introduced failures. The data do
not establish a uniquely best constant for meshes or points outside this set.
The full set was used to choose the refined range and report the best pair;
it is a complete regression check of the cached benchmark, not an independent
holdout estimate of generalization.

![Full-set tolerance tradeoff](tolerance_tradeoff.png)

[All 67 full-set results](combined_summary.csv) include raw counts, eligible
counts, fixes, regressions, affected models and output diagnostics. For context,
the [cached libigl PR comparison](../pr2586-warp-cutoff-1e-5-4963/FINDINGS.md)
reported 158 float and 62 double pseudonormal disagreements on this same mask.
Libigl was not rerun for this sweep.

## Why the failure-only result was misleading

On the small cohort, `epsilon=1e-6, sliver=3e-4` leaves only **1,028** original
counted failures and creates **two** control failures: 1,030 total. On the full
correct set, it creates **38,892** failures, giving 39,920 total. Every nondefault
pair among the 67 full-set settings introduces at least one counted regression.

The single epsilon serves competing purposes: narrowing it limits inclusion of
nearby triangles, while also tightening the numerically sensitive feature tests
and the tolerance for treating incident triangles as equally close. Raising the
sliver threshold can avoid bad vertex-angle calculations by skipping additional
triangles, but changes which geometry is considered by the query. The observed
tradeoffs are consistent with these coupled uses; we did not assign an exact
cause to every newly introduced failure in this experiment.

For the best pair, the original failure categories change as follows:

| Original diagnosed category | Original failures | Still wrong | Repaired |
| --- | ---: | ---: | ---: |
| Wrong contributing triangle set | 9,197 | 2,838 | 6,359 |
| Inconsistent edge/face classification | 1,438 | 1,019 | 419 |
| Nonfinite vertex-angle weight | 1,381 | 275 | 1,106 |
| Total original failures | 12,016 | 4,132 | 7,884 |

The 3,982 newly wrong points are additional to the remaining 4,132. Category
labels describe each point's original cause; they do not certify the cause of
its new result. All per-point transitions are retained.

## Normal and closest-point effects

Among eligible points, nonfinite final dot products fall from **1,443** at the
defaults to **284** at the best pair. These include points whose returned sign
happens to match the reference; a NaN comparison still selects Warp's inside
branch. The angle calculation itself has not been repaired. No query failed to
return a result in either complete full-set pass.

Closest points are not always preserved. The maximum displacement from the
original Warp closest point, divided by `bbd`, is:

| Setting | Maximum closest-point displacement / bbd |
| --- | ---: |
| `epsilon=3e-4, sliver=1e-6` | 0.00205633 |
| `epsilon=3e-4, sliver=1e-4` | 0.00372368 |
| `epsilon=1e-6, sliver=3e-4` | 0.189295 |

These are **closest-point displacements**, not unsigned-distance errors. A
narrower traversal band can change the selected closest point even with the
sliver threshold fixed. Increasing the sliver threshold also removes triangles
from consideration. The sweep therefore supports a lower aggregate sign error,
with explicit regressions and geometry-query changes; it does not establish that
a tolerance change preserves distance accuracy or improves every kind of input.

## Reproducibility, verification, and timing

The [runtime harness](../../warp_tolerance_query.py) extracts the pinned source
body, replaces only the sliver literal with a runtime argument, and supplies the
existing epsilon from a float32 parameter array. It reads diagnostics after the
unchanged sign computation. It keeps the original arithmetic, traversal,
classification, angle calculation, normalization and accumulation order.

The kernel compiled once in **0.384 seconds** and its cached module was reused
for every parameter setting and batch. The Warp native library was not rebuilt.
The public-query equivalence test checks all 17 epsilons on three representative
meshes, plus repeated parameter rows and a rejecting sliver threshold. A separate
metric test checks fixes, regressions, nonfinite dots and missing results.
Every default query matches the cached sign, triangle index and public closest
point exactly, on every point of both full passes.

Independent auditors recounted all saved signs, verified original sample/failure
counts, and checked that original failures minus fixes plus regressions equals
the new count. The six repeated settings also have identical full summary rows.
Audits passed for [the initial grid](../warp-tolerance-grid/audit.json),
[the broad full pass](../warp-tolerance-full/audit.json), and
[the refined full pass](audit.json).

Summed per-batch elapsed times were **373.58 seconds** for the 42-setting broad
pass and **315.18 seconds** for the 31-setting refinement. Queries plus result
transfer accounted for 32.22 and 23.16 seconds respectively; the remainder was
loading, mesh construction/upload, statistics and checkpoint writing. Passes
partly overlapped under shared GPU admission, so these are diagnostic run times,
not uncontended performance benchmarks. The CPU quota was four cores. No data
was downloaded.

[Reproduction instructions](REPRODUCE.md) cover the GPU lock, batching, resume,
audit and plot commands. [Provenance](../warp-tolerance-grid/provenance.json)
records native/harness hashes and the pinned Warp revision. Published compressed
per-model tables and transition tables retain `file_id` and original point
indices; local point caches preserve every queried sign and diagnostic code.
