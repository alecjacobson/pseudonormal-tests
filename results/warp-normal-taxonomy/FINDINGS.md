# Why Warp pseudonormal signs disagree

We traced **all 12,058 raw Warp `mesh_query_point_sign_normal` disagreements**
from the cached 4,963-model / 49.63-million-point comparison. **12,016** satisfy
the current `d > 1e-5 * bbd` cutoff; the remaining 42 are reported separately.
Coordinates retain their original scales.

## Taxonomy of the 12,016 counted failures

| Primary cause | Points | % of failures | Models |
| --- | ---: | ---: | ---: |
| Wrong triangle set in the normal sum | 9,197 | 76.54% | 2,211 |
| Correct set, inconsistent edge/face classification | 1,438 | 11.97% | 89 |
| NaN vertex-angle weight from unclamped `acos` | 1,381 | 11.49% | 208 |
| Correct set, consistently wrong feature classification | 0 | 0% | 0 |
| Other isolated face-normal/dot-product failures | 0 | 0% | 0 |

This disjoint partition identifies nonfinite angle weights first, then triangle
membership, then classification. Causes also overlap; the overlapping counts
below make this explicit. For every counted case, the exact local sign check
on both the original double geometry and the rounded float geometry agrees
with the winding reference.

### Wrong triangle set: 9,197

Warp sums normals from triangles with distances within
`epsilon * average_edge_length` of a running minimum (`epsilon = 0.001`).
It does not require them to meet at the selected closest feature. Here,
**9,167 have extra triangles only**; **30 have both extra and missing incident
triangles**. Every extra triangle is strictly farther under exact distance
comparison; none is an exact-distance tie.

Holding float face normals and classifications fixed, replacing the contributors
by the exact closest feature's incident triangles fixes **9,156 / 9,197**.
Correcting feature labels fixes another **35**. The remaining **six** also need
the closest point to correspond to that feature: Warp selected a different,
non-minimizing triangle. Correcting that point resolves those six.

Example: **37012:1692** (model:point). Triangle 976 is closest, at distance
`0.499753952`; triangle 1101 is farther, at `0.500246048`. Their difference is
below Warp's tolerance `0.001788330`. Both receive `2π` face weights, but their
opposing normals cancel to exactly zero. The zero dot product takes the inside
branch, although the point is outside. Removing the extra triangle fixes it.

Successive small improvements to the running minimum do not necessarily remove
previously accumulated triangles. **1,037 counted failures retain a contributor
outside the final float distance band**. Removing only these stale contributors
fixes **603** failures: 569 in this category and 34 NaN-angle cases. These are
overlapping counts, not an additional category.

### Correct set, inconsistent classification: 1,438

The exact closest feature is an **edge in every case**. Warp includes the right
two incident triangles, but classifies one contribution as face-interior,
giving it `2π` instead of `π`. There are 1,438 edge-to-face misclassifications
and two additional wrong-edge labels within these points.

The edge test subtracts large, nearly equal quantities:

```cpp
len_cp_sq * edge_norm_sq - dot(edge, cp) * dot(edge, cp)
```

Cancellation makes the computed squared line distance too large. Reevaluating
the same tolerance on the same cached float closest coordinates using
long-double cross products correctly classifies **all 1,438 points**. For these
misclassified contributions, the line distance is at most **0.0121 times the
existing epsilon**: arithmetic, rather than an insufficient geometric tolerance,
explains these failures.

Correcting only feature labels in the original GPU normal sum fixes all 1,438.
Changing only angle accuracy, face-normal accuracy, or the closest point fixes
none of this group.

Example: **37285:2819**. Triangles 492 and 663 meet at the exact closest edge.
Warp assigns triangle 492 a face weight of `2π` and triangle 663 an edge weight
of `π`; equal edge weights restore the outside sign.

On the misclassified triangles, Warp's closest-point barycentric support is
already correct for **1,401 points**. Carrying feature information would avoid
reconstructing it from rounded Cartesian coordinates there. The other **37**
also have a wrong float barycentric feature on at least one of those triangles;
carrying Warp's current barycentrics alone is not an exact oracle. The cached
libigl PR float route agrees with the reference on all 1,438 points.

### NaN vertex-angle weights: 1,381

Every retained face normal is finite and nonzero. The invalid value arises in:

```cpp
acosf(dot(normalize(edge_a), normalize(edge_b)))
```

The dot product rounds above 1. **1,511 retained contributions** have an
out-of-domain argument; all are above +1, none below −1. Their NaN weights
contaminate the accumulated normal. The final `dot > 0` comparison is false
for NaN, so Warp reports inside. All these points should be outside. Its
successful-query flag does not detect this condition.

**Clamping only the NaN-producing angle inputs to [-1,1], retaining the same
triangle set and all other values, fixes all 1,381 signs.** Recomputing angles
using long-double `atan2(norm(cross), dot)` also fixes all 1,381; that is a
diagnostic calculation, not a test of a new float GPU `atan2` implementation.

Example: **116877:7452**, triangle 461. The correct eight incident triangles
are present and all vertex classifications agree. Triangle 461's cosine is
`1.0000001192092896`, causing the NaN. Its sliver ratio is about `4.97e-5`,
above Warp's `1e-6` rejection threshold.

**719** of these points have the correct triangle set; **662** also have extra
triangles. The angle-only repair succeeds in both subsets, explaining why this
category takes precedence in the primary taxonomy.

## Overlapping conditions and slivers

| Condition, regardless of primary category | Counted points |
| --- | ---: |
| Extra nonincident contributors | 9,859 |
| Missing incident contributors | 31 |
| An omitted incident face was rejected as a sliver | 2 |
| Contributor outside the final float distance band | 1,037 |
| Returned triangle is not an exact distance minimizer | 96 |
| At least one incorrect per-triangle feature label | 2,992 |
| Nonfinite corner-angle weight | 1,381 |
| Nonfinite or zero retained face normal | 0 |

The two sliver omissions are **39499:5983** (also a NaN-angle case) and
**48336:2842** (wrong-set category). Sliver rejection is not the main explanation
for this cohort. Improving face-normal precision alone changes some
cancellation-sensitive wrong-set sums, but no counted case requires more
accurate face normals once the other identified problems are corrected.

## Combined replay and libigl comparison

Keeping Warp's original float face normals, using the exact incident set and
feature labels, clamping NaN-producing corner cosines, and using the coherent
closest point resolves **all 12,016 counted disagreements**. None of the
**4,736 previously correct controls** changes under this combined replay.

Controls are the first two correct cached points per affected model. This is
attribution, not full regression validation of a replacement query. No Warp
library code was changed. A production fix still needs validation on the full
set of previously correct samples.

The cached libigl PR float route has valid outputs and agrees with the reference
on **12,000 / 12,016** points; its remaining 16 disagreements are in the wrong-set
primary category. Exact predicates provide the subroutine comparisons even
where libigl float also disagrees.

## The 42 excluded disagreements

| Primary category | Points |
| --- | ---: |
| Wrong triangle set | 25 |
| Finite arithmetic / closest-point construction near the surface | 7 |
| Original winding reference disagrees with exact original-geometry sign | 9 |
| Original outside query rounds exactly onto the float mesh | 1 |

For the nine reference disagreements, a separate direct long-double solid-angle
sum gives winding 1, agreeing with the exact original-geometry inside sign.
Eight round onto the float surface; the other moves outside the rounded mesh.
The separate one-point input-geometry case is outside originally and on the
float surface. See `reference_near_surface.csv`.

## Verification and provenance

- Warp commit `915c3d4f56432e557339752eb619a7930c813d66`, original mesh/query settings.
- Exact predicates: [libigl PR #2587](https://github.com/libigl/libigl/pull/2587),
  commit `3c1ca79d2fd09b28b980364ec2c33c606df94a9c`; existing patched backend
  `b434435124d29a2e87d132636fac46e1090c6c2d`.
- Instrumentation is generated from pinned Warp source and records retained
  contributors, branch labels, weights, normals, distances, barycentrics and
  running-minimum state. Internal signing coordinates and public
  `mesh_eval_position` coordinates are recorded separately: their rounding can differ.
- All **12,058 failures + 4,736 controls** reproduce cached signs, selected
  triangles and public closest points. GPU replay of every recorded normal
  sum reproduces the original sign. Separate triangle evaluations reproduce
  every retained weight and normal; separate corner evaluations reproduce
  every angle, including NaNs.
- Exact nearest features and local signs are computed separately on original
  doubles and float-rounded inputs. Feature/distance-order predicates support
  degenerate triangles; exact local signing retains its mesh-validity
  preconditions. This experiment does not certify global embedding/orientation.
- Adapter checks: 312 independent rational triangle-feature comparisons and
  a closed-tetrahedron test pass; strict floating-point compiler flags retained.
- GPU work used machine-wide shared locks in batches of at most 200 models.
  No downloads, performance claims, or upstream source changes.

## Artifacts and reproduction

- `cases.csv`: all raw disagreements, categories, overlapping flags and
  intervention signs, keyed by `file_id,point_index`.
- `per_model.csv`: per-model failure counts and category counts, joined by `file_id`.
- `controls.csv`: controls and intervention results.
- `classification_details.csv`: per-triangle classification evidence.
- `representatives.json`: 23 cases with query/triangle coordinates, normals,
  labels and contributions. JSON `null` represents recorded NaN values.
- `summary.json`, `audit.json`, `provenance.json`, `build_commands.txt`, and
  `point_cache_sha256.json`: aggregate checks and source/binary provenance.
- Local ignored `points/<file_id>.npz`: detailed traces and exact results.

With the pinned checkouts and existing dependency caches, from this repository:

```bash
cmake -S native_taxonomy -B .cache/taxonomy-exact -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
  -DNANOBIND_SOURCE="$PWD/.cache/precision/original/_deps/nanobind-src" \
  -DEIGEN_SOURCE="$PWD/.cache/precision/original/_deps/eigen-src" \
  -DLIBIGL_SOURCE=/home/horde/projects/libigl-exact-rays-shewchuk \
  -DPREDICATES_SOURCE=/home/horde/projects/libigl-predicates
cmake --build .cache/taxonomy-exact -j 4
uv run --no-sync pytest -q test_taxonomy_exact.py
for offset in 0 200 400 600 800 1000 1200 1400 1600 1800 2000 2200; do
  bash gpu_taxonomy.sh --offset "$offset" --limit 200
done
bash gpu_taxonomy.sh --analyze
uv run --no-sync python audit_warp_taxonomy.py
```

The collector skips existing per-model traces; use a fresh output location when
changing instrumentation or source revisions. The published collection record
describes the full cohort; progress records describe individual batches.
