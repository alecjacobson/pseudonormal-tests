"""Count structural failure types and replay isolated GPU counterfactuals."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import warp as wp

from benchmark import load_mesh, write_csv
from dataset_cache import DEFAULT_CACHE, REVISION, write_json
from warp_taxonomy_ablation import angles_kernel, sum_kernel

OUTPUT = Path("results/warp-normal-taxonomy")
VARIANTS = (
    "baseline",
    "clamp_nan_angles",
    "robust_angles",
    "exact_classification",
    "exact_classification_robust_angles",
    "robust_normals",
    "drop_extra_triangles",
    "correct_triangle_set",
    "correct_set_exact_classification",
    "correct_set_robust_angles",
    "correct_set_exact_classification_robust_normals",
    "correct_set_exact_classification_and_point",
    "correct_set_classification_clamp_and_point",
    "exact_closest_point",
    "drop_stale_triangles",
)


def feature_key(face, dimension, local, faces):
    if dimension == 2:
        return (2, int(face))
    if dimension == 0:
        return (0, int(faces[face, local]))
    return (1, *sorted((int(faces[face, local]), int(faces[face, (local + 1) % 3]))))


def main():
    paths = sorted((OUTPUT / "points").glob("*.npz"), key=lambda p: int(p.stem))
    if len(paths) != 2368:
        raise ValueError(f"Expected all 2368 affected models, found {len(paths)}")
    records = []
    all_triangles = []
    offset = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            data = dict(saved)
        vertices, faces = load_mesh(DEFAULT_CACHE / "extracted" / REVISION / "npz" / path.name)
        triangles = vertices.astype(np.float32)[faces[data["triangle_faces"]]]
        data["angle_offset"] = offset
        offset += len(triangles)
        records.append((path.stem, data, faces, triangles))
        all_triangles.append(triangles)
    triangles = np.concatenate(all_triangles)
    device = "cuda:0"
    wp.init()
    a, b, c = [wp.array(triangles[:, i].copy(), dtype=wp.vec3, device=device) for i in range(3)]
    out = wp.empty(len(triangles) * 9, dtype=float, device=device)
    wp.launch(angles_kernel, len(triangles), inputs=[a, b, c, out], device=device)
    angles = out.numpy().reshape(-1, 9)
    del a, b, c, out, triangles, all_triangles
    rows = []
    weights = []
    normals = []
    offsets = [0]
    queries = []
    closest = []
    input_weight_mismatch = 0
    input_normal_mismatch = 0
    corner_angle_mismatch = 0
    for fid, data, faces, triangles in records:
        angle = angles[data["angle_offset"] : data["angle_offset"] + len(triangles)]
        exact_labels = data["triangle_exact_labels"]
        gpu_labels = data["triangle_warp_labels"]
        exact_values = data["triangle_exact_values"]
        gpu_values = data["triangle_warp_values"]
        current_weights = gpu_values[:, 0].copy()
        correct_weights = np.where(
            exact_labels[:, 0] == 2, np.float32(2 * np.pi), np.float32(np.pi)
        ).astype(np.float32)
        vertex = exact_labels[:, 0] == 0
        correct_weights[vertex] = angle[vertex, 3 + exact_labels[vertex, 1]]
        correct_clamped_weights = correct_weights.copy()
        bad_correct = ~np.isfinite(correct_weights)
        correct_clamped_weights[bad_correct] = angle[bad_correct, 6 + exact_labels[bad_correct, 1]]
        accurate_angles = []
        triangle_long = triangles.astype(np.longdouble)
        for local in range(3):
            e = triangle_long[:, (local + 1) % 3] - triangle_long[:, local]
            f = triangle_long[:, (local + 2) % 3] - triangle_long[:, local]
            accurate_angles.append(
                np.arctan2(np.linalg.norm(np.cross(e, f), axis=1), np.sum(e * f, axis=1))
            )
        accurate_angles = np.array(accurate_angles).T
        robust_weights = np.where(gpu_labels[:, 0] == 2, 2 * np.pi, np.pi).astype(float)
        vertex = gpu_labels[:, 0] == 0
        corner_angle_mismatch += int(
            (
                ~np.isclose(
                    angle[vertex, 3 + gpu_labels[vertex, 1]],
                    current_weights[vertex],
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
            ).sum()
        )
        robust_weights[vertex] = accurate_angles[vertex, gpu_labels[vertex, 1]]
        clamped_weights = current_weights.copy()
        bad = ~np.isfinite(current_weights)
        clamped_weights[bad] = angle[bad, 6 + gpu_labels[bad, 1]]
        for q in range(len(data["points"])):
            t = np.flatnonzero(data["trace_queries"] == q)
            u = np.flatnonzero(data["triangle_queries"] == q)
            m = data["trace_map"][t]
            trace_i = data["trace_i"][t]
            trace_f = data["trace_f"][t]
            # Separate evaluation must reproduce the retained contributions.
            same_weight = np.isclose(
                trace_f[:, 0], current_weights[m], rtol=0, atol=0, equal_nan=True
            )
            same_normal = np.isclose(
                trace_f[:, 1:4], gpu_values[m, 1:4], rtol=0, atol=0, equal_nan=True
            ).all(axis=1)
            input_weight_mismatch += int((~same_weight).sum())
            input_normal_mismatch += int((~same_normal).sum())
            set_trace = set(m.tolist())
            ideal = set(u[data["triangle_incident"][u]].tolist())
            extra = set_trace - ideal
            missing = ideal - set_trace
            kept = np.array([i for i in m if i in ideal], dtype=int)
            repaired = np.array([*kept, *sorted(missing)], dtype=int)
            keys = [feature_key(int(f), int(k), int(local), faces) for f, k, local in trace_i]
            exact_keys = [
                feature_key(
                    int(data["triangle_faces"][i]),
                    int(exact_labels[i, 0]),
                    int(exact_labels[i, 1]),
                    faces,
                )
                for i in m
            ]
            incorrect = [a != b for a, b in zip(keys, exact_keys, strict=True)]
            global_key = feature_key(*map(int, data["exact32_labels"][q, :3]), faces)
            wrong_global = [key != global_key for key in keys]
            stats = data["trace_stats"][q]
            state = data["trace_values"][q]
            nearest = int(np.flatnonzero(data["triangle_faces"][u] == stats[1])[0])
            nearest_index = u[nearest]
            stale = trace_f[:, 7] >= np.float32(state[6] + state[7])
            n = data["trace_values"][q, :3].astype(np.longdouble)
            delta = data["points"][q].astype(np.float32).astype(np.longdouble) - state[3:6].astype(
                np.longdouble
            )
            high_dot = np.sum(n * delta)
            row = {
                "file_id": fid,
                "point_index": int(data["point_indices"][q]),
                "is_failure": bool(data["is_failure"][q]),
                "counted": bool(data["reference_d"][q] > 1e-5 * data["bbd"]),
                "d_over_bbd": float(data["reference_d"][q] / data["bbd"]),
                "reference_sign": int(data["reference_sign"][q]),
                "warp_sign": int(stats[2]),
                "igl_float_sign": int(data["igl_float_sign"][q]),
                "igl_float_valid": bool(data["igl_float_valid"][q]),
                "exact32_sign": int(data["exact32_labels"][q, 3]),
                "exact64_sign": int(data["exact64_labels"][q, 3]),
                "exact32_face": int(data["exact32_labels"][q, 0]),
                "exact32_feature_dimension": int(data["exact32_labels"][q, 1]),
                "warp_face": int(stats[1]),
                "num_contributors": len(t),
                "num_incident": len(ideal),
                "num_extra": len(extra),
                "num_missing": len(missing),
                "num_missing_slivers": int(gpu_labels[list(missing), 2].sum()) if missing else 0,
                "num_extra_exact_ties": int((exact_labels[list(extra), 2] == 0).sum())
                if extra
                else 0,
                "num_stale": int(stale.sum()),
                "wrong_nearest_triangle": bool(exact_labels[nearest_index, 2] > 0),
                "num_wrong_local_classifications": sum(incorrect),
                "num_wrong_global_classifications": sum(wrong_global),
                "num_distinct_classifications": len(set(keys)),
                "nonfinite_weight": bool((~np.isfinite(trace_f[:, 0])).any()),
                "nonfinite_normal": bool((~np.isfinite(trace_f[:, 1:4])).any()),
                "zero_normal": bool((np.linalg.norm(trace_f[:, 1:4], axis=1) == 0).any()),
                "acos_out_of_range": bool(
                    np.any(
                        (gpu_labels[m, 0] == 0)
                        & (np.abs(angle[m, :3][np.arange(len(m)), gpu_labels[m, 1]]) > 1)
                    )
                ),
                "normal_sum_finite": bool(np.isfinite(state[:3]).all()),
                "high_precision_dot_sign": -1 if high_dot > 0 else 1,
                "native_dot": float(state[8]),
            }
            tw = trace_f[:, 0]
            tn = trace_f[:, 1:4]

            variants = (
                (tw, tn),
                (np.where(np.isfinite(tw), tw, clamped_weights[m]), tn),
                (robust_weights[m], tn),
                (correct_weights[m], tn),
                (exact_values[m, 0], tn),
                (tw, exact_values[m, 1:4]),
                (current_weights[kept], gpu_values[kept, 1:4]),
                (current_weights[repaired], gpu_values[repaired, 1:4]),
                (correct_weights[repaired], gpu_values[repaired, 1:4]),
                (robust_weights[repaired], gpu_values[repaired, 1:4]),
                (exact_values[repaired, 0], exact_values[repaired, 1:4]),
                (correct_weights[repaired], gpu_values[repaired, 1:4]),
                (correct_clamped_weights[repaired], gpu_values[repaired, 1:4]),
                (tw, tn),
                (tw[~stale], tn[~stale]),
            )
            for name, (w, norm) in zip(VARIANTS, variants, strict=True):
                weights.append(np.asarray(w, dtype=np.float32))
                normals.append(np.asarray(norm, dtype=np.float32).reshape(-1, 3))
                offsets.append(offsets[-1] + len(w))
                queries.append(data["points"][q].astype(np.float32))
                closest.append(
                    data["exact32_values"][q, 4:7]
                    if name
                    in (
                        "exact_closest_point",
                        "correct_set_exact_classification_and_point",
                        "correct_set_classification_clamp_and_point",
                    )
                    else state[3:6]
                )
            rows.append(row)
    count = len(rows) * len(VARIANTS)
    inputs = [
        wp.array(np.array(offsets, dtype=np.int32), dtype=int, device=device),
        wp.array(np.concatenate(weights), dtype=float, device=device),
        wp.array(np.concatenate(normals), dtype=wp.vec3, device=device),
        wp.array(np.array(queries, dtype=np.float32), dtype=wp.vec3, device=device),
        wp.array(np.array(closest, dtype=np.float32), dtype=wp.vec3, device=device),
    ]
    signs = wp.empty(count, dtype=int, device=device)
    sums = wp.empty(count, dtype=wp.vec3, device=device)
    dots = wp.empty(count, dtype=float, device=device)
    wp.launch(sum_kernel, count, inputs=[*inputs, signs, sums, dots], device=device)
    gpu_signs = signs.numpy().reshape(len(rows), len(VARIANTS))
    for row, values in zip(rows, gpu_signs, strict=True):
        for name, value in zip(VARIANTS, values, strict=True):
            row[f"{name}_sign"] = int(value)
        if row["baseline_sign"] != row["warp_sign"]:
            raise AssertionError(("GPU sum replay disagrees", row))
        # A partition of observed failure states; causal repair counts are separate.
        if row["exact64_sign"] != row["reference_sign"]:
            category = "reference_or_original_geometry"
        elif row["exact32_sign"] != row["reference_sign"]:
            category = "float_input_geometry"
        elif row["nonfinite_weight"]:
            category = "nonfinite_vertex_angle"
        elif row["num_extra"] or row["num_missing"]:
            category = "wrong_triangle_set"
        elif row["num_wrong_local_classifications"]:
            category = (
                "inconsistent_feature_classification"
                if row["num_distinct_classifications"] > 1
                else "consistent_wrong_feature_classification"
            )
        else:
            category = "finite_arithmetic_or_closest_point"
        row["category"] = category
    failures = [r for r in rows if r["is_failure"]]
    np.testing.assert_equal(len(failures), 12058)
    np.testing.assert_equal(sum(r["counted"] for r in failures), 12016)
    write_csv(OUTPUT / "cases.csv", failures)
    write_csv(OUTPUT / "controls.csv", [r for r in rows if not r["is_failure"]])
    summary = {
        "models": len(paths),
        "raw_failures": len(failures),
        "counted_failures": sum(r["counted"] for r in failures),
        "controls": len(rows) - len(failures),
        "all_trace_signs_faces_public_closest_match_cache": True,
        "all_gpu_sum_replays_match_trace": True,
        "separate_triangle_weight_mismatch": input_weight_mismatch,
        "separate_triangle_normal_mismatch": input_normal_mismatch,
        "separate_corner_angle_mismatch": corner_angle_mismatch,
    }
    for scope, cohort in [
        ("all", failures),
        ("counted", [r for r in failures if r["counted"]]),
        ("excluded", [r for r in failures if not r["counted"]]),
    ]:
        categories = Counter(r["category"] for r in cohort)
        ablations = {
            name: sum(r[f"{name}_sign"] == r["reference_sign"] for r in cohort) for name in VARIANTS
        }
        flags = {
            key: sum(bool(r[key]) for r in cohort)
            for key in (
                "num_extra",
                "num_missing",
                "num_missing_slivers",
                "num_stale",
                "wrong_nearest_triangle",
                "num_wrong_local_classifications",
                "nonfinite_weight",
                "nonfinite_normal",
                "zero_normal",
            )
        }
        summary[scope] = {
            "categories": dict(categories),
            "fixed_by_ablation": ablations,
            "overlapping_flags": flags,
            "igl_float_agrees": sum(
                r["igl_float_sign"] == r["reference_sign"] and r["igl_float_valid"] for r in cohort
            ),
        }
    summary["controls_changed"] = {
        name: sum(r[f"{name}_sign"] != r["reference_sign"] for r in rows if not r["is_failure"])
        for name in VARIANTS
    }
    write_json(OUTPUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
