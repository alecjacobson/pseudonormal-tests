"""Audit the taxonomy and expose numerical evidence for representative cases."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark import load_mesh, write_csv
from dataset_cache import DEFAULT_CACHE, REVISION, write_json
from exact_mesh_diagnostics import direct_winding

OUTPUT = Path("results/warp-normal-taxonomy")


def key(face, dimension, local, faces):
    if dimension == 2:
        return (2, int(face))
    if dimension == 0:
        return (0, int(faces[face, local]))
    return (1, *sorted((int(faces[face, local]), int(faces[face, (local + 1) % 3]))))


def stable_classifier(triangle, closest, epsilon):
    """Evaluate the same geometric tolerance with long-double cross products."""
    triangle = triangle.astype(np.longdouble)
    closest = closest.astype(np.longdouble)
    delta = closest - triangle
    for corner in range(3):
        if np.sum(delta[corner] * delta[corner]) < np.longdouble(epsilon) ** 2:
            return 0, corner, 0.0
    ratios = []
    for edge in range(3):
        direction = triangle[(edge + 1) % 3] - triangle[edge]
        distance2 = np.sum(np.cross(delta[edge], direction) ** 2) / np.sum(direction**2)
        ratios.append(float(np.sqrt(distance2) / epsilon))
    for edge, ratio in enumerate(ratios):
        if ratio < 1:
            return 1, edge, min(ratios)
    return 2, 0, min(ratios)


def main():
    rows = list(csv.DictReader((OUTPUT / "cases.csv").open()))
    lookup = {(r["file_id"], int(r["point_index"])): r for r in rows}
    categories = Counter()
    details = []
    reference_cases = []
    representatives = []
    totals = Counter()
    point_flags = Counter()
    hashes = {}
    selected = {
        ("37012", 1692),
        ("116877", 7452),
        ("37285", 2819),
        ("39499", 5983),
        ("48336", 2842),
        ("38290", 5600),
    }
    selected.update(
        (r["file_id"], int(r["point_index"]))
        for r in rows
        if r["category"]
        in (
            "reference_or_original_geometry",
            "float_input_geometry",
            "finite_arithmetic_or_closest_point",
        )
    )
    for path in sorted((OUTPUT / "points").glob("*.npz"), key=lambda p: int(p.stem)):
        fid = path.stem
        with np.load(path, allow_pickle=False) as arrays:
            data = dict(arrays)
        hashes[fid] = hashlib.sha256(path.read_bytes()).hexdigest()
        vertices, faces = load_mesh(DEFAULT_CACHE / "extracted" / REVISION / "npz" / path.name)
        vertices32 = vertices.astype(np.float32)
        for q in np.flatnonzero(data["is_failure"]):
            point_index = int(data["point_indices"][q])
            row = lookup[fid, point_index]
            categories[row["category"]] += 1
            trace = np.flatnonzero(data["trace_queries"] == q)
            mapping = data["trace_map"][trace]
            current = data["trace_i"][trace]
            values = data["trace_f"][trace]
            true = data["triangle_exact_labels"][mapping]
            incident = set(
                data["triangle_faces"][
                    (data["triangle_queries"] == q) & data["triangle_incident"]
                ].tolist()
            )
            retained = set(current[:, 0].tolist())
            current_keys = [key(int(f), int(d), int(local), faces) for f, d, local in current]
            expected_keys = [
                key(int(f), int(d), int(local), faces)
                for (f, _, _), (d, local, _) in zip(current, true, strict=True)
            ]
            if data["exact64_labels"][q, 3] != data["reference_sign"][q]:
                expected_category = "reference_or_original_geometry"
            elif data["exact32_labels"][q, 3] != data["reference_sign"][q]:
                expected_category = "float_input_geometry"
            elif not np.isfinite(values[:, 0]).all():
                expected_category = "nonfinite_vertex_angle"
            elif retained != incident:
                expected_category = "wrong_triangle_set"
            elif current_keys != expected_keys:
                expected_category = (
                    "inconsistent_feature_classification"
                    if len(set(current_keys)) > 1
                    else "consistent_wrong_feature_classification"
                )
            else:
                expected_category = "finite_arithmetic_or_closest_point"
            np.testing.assert_equal(row["category"], expected_category)
            counted = data["reference_d"][q] > 1e-5 * data["bbd"]
            np.testing.assert_equal(row["counted"] == "True", counted)
            if counted:
                np.testing.assert_equal(
                    row["correct_set_classification_clamp_and_point_sign"], row["reference_sign"]
                )
            if expected_category == "nonfinite_vertex_angle":
                np.testing.assert_equal(row["clamp_nan_angles_sign"], row["reference_sign"])
            target_key = key(*map(int, data["exact32_labels"][q, :3]), faces)
            wrong_bary = False
            stable_wrong = False
            for i, actual, exact, record in zip(mapping, current, true, values, strict=True):
                face, dimension, local = map(int, actual)
                exact_dim, exact_local = map(int, exact[:2])
                if not np.isfinite(record[0]):
                    cosine = float(data["triangle_warp_values"][i, 11])
                    if dimension != 0 or not abs(cosine) > 1:
                        raise AssertionError(
                            ("Unexplained NaN weight", fid, point_index, face, cosine)
                        )
                    totals["nonfinite_angle_contributions"] += 1
                    totals["cosine_above_one"] += int(cosine > 1)
                    totals["cosine_below_minus_one"] += int(cosine < -1)
                if row["category"] != "inconsistent_feature_classification":
                    continue
                if key(face, dimension, local, faces) == key(face, exact_dim, exact_local, faces):
                    continue
                active = np.flatnonzero(record[10:13] > 0)
                bary_correct = len(active) == exact_dim + 1
                if exact_dim == 0:
                    bary_correct = bary_correct and active[0] == exact_local
                elif exact_dim == 1:
                    bary_correct = bary_correct and set(active) == {
                        exact_local,
                        (exact_local + 1) % 3,
                    }
                stable_dim, stable_local, ratio = stable_classifier(
                    vertices32[faces[face]], record[4:7], data["trace_values"][q, 7]
                )
                stable_correct = key(face, stable_dim, stable_local, faces) == target_key
                wrong_bary |= not bary_correct
                stable_wrong |= not stable_correct
                details.append(
                    {
                        "file_id": fid,
                        "point_index": point_index,
                        "triangle": face,
                        "warp_dimension": dimension,
                        "warp_local_feature": local,
                        "exact_dimension": exact_dim,
                        "exact_local_feature": exact_local,
                        "barycentric_feature_correct": bool(bary_correct),
                        "stable_cartesian_classifier_correct": bool(stable_correct),
                        "closest_line_distance_over_epsilon": ratio,
                        "weight": float(record[0]),
                        "expected_edge_weight": float(np.pi),
                    }
                )
            if row["category"] == "inconsistent_feature_classification":
                point_flags["barycentric_feature_correct_on_all_wrong_triangles"] += int(
                    not wrong_bary
                )
                point_flags["barycentric_feature_wrong_on_some_triangle"] += int(wrong_bary)
                point_flags["stable_cartesian_correct_on_all_wrong_triangles"] += int(
                    not stable_wrong
                )
                point_flags["stable_cartesian_wrong_on_some_triangle"] += int(stable_wrong)
                np.testing.assert_equal(int(data["exact32_labels"][q, 1]), 1)
                np.testing.assert_equal(row["exact_classification_sign"], row["reference_sign"])
            if row["category"] in ("reference_or_original_geometry", "float_input_geometry"):
                p = data["points"][q : q + 1]
                winding = direct_winding(vertices, faces, p)[0]
                with np.load(
                    Path("results/pr2586-warp-cutoff-1e-5-4963/points") / path.name
                ) as baseline:
                    cached = float(baseline["igl_winding"][point_index])
                reference_cases.append(
                    {
                        "file_id": fid,
                        "point_index": point_index,
                        "d_over_bbd": float(row["d_over_bbd"]),
                        "original_exact_sign": int(row["exact64_sign"]),
                        "rounded_exact_sign": int(row["exact32_sign"]),
                        "cached_fast_winding": cached,
                        "direct_longdouble_winding": float(winding),
                        "reference_sign": int(row["reference_sign"]),
                    }
                )
            if (fid, point_index) in selected:
                triangle_rows = []
                for i in np.flatnonzero(data["triangle_queries"] == q):
                    f = int(data["triangle_faces"][i])
                    retained = np.flatnonzero(current[:, 0] == f)
                    triangle_rows.append(
                        {
                            "face": f,
                            "vertices": vertices32[faces[f]].astype(float).tolist(),
                            "incident": bool(data["triangle_incident"][i]),
                            "retained": bool(len(retained)),
                            "exact_feature": data["triangle_exact_labels"][i].tolist(),
                            "warp_feature_and_sliver": data["triangle_warp_labels"][i].tolist(),
                            "gpu_values": data["triangle_warp_values"][i].astype(float).tolist(),
                            "exact_weight_and_normal": data["triangle_exact_values"][i].tolist(),
                        }
                    )
                representatives.append(
                    {
                        "file_id": fid,
                        "point_index": point_index,
                        "category": row["category"],
                        "counted": row["counted"] == "True",
                        "query": data["points"][q].tolist(),
                        "query32": data["points"][q].astype(np.float32).astype(float).tolist(),
                        "reference_sign": int(row["reference_sign"]),
                        "exact32": data["exact32_labels"][q].tolist(),
                        "exact64": data["exact64_labels"][q].tolist(),
                        "trace_state": data["trace_values"][q].astype(float).tolist(),
                        "trace_order": current[:, 0].tolist(),
                        "triangles": triangle_rows,
                    }
                )
    np.testing.assert_equal(len(rows), 12058)
    np.testing.assert_equal(sum(r["counted"] == "True" for r in rows), 12016)
    summary = json.loads((OUTPUT / "summary.json").read_text())
    np.testing.assert_equal(dict(categories), summary["all"]["categories"])
    for field in (
        "separate_triangle_weight_mismatch",
        "separate_triangle_normal_mismatch",
        "separate_corner_angle_mismatch",
    ):
        np.testing.assert_equal(summary[field], 0)
    write_csv(OUTPUT / "classification_details.csv", details)
    write_csv(OUTPUT / "reference_near_surface.csv", reference_cases)

    def finite_json(value):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, list):
            return [finite_json(v) for v in value]
        if isinstance(value, dict):
            return {k: finite_json(v) for k, v in value.items()}
        return value

    write_json(OUTPUT / "representatives.json", finite_json(representatives))
    write_json(OUTPUT / "point_cache_sha256.json", hashes)
    per_model = []
    for fid in hashes:
        cohort = [r for r in rows if r["file_id"] == fid]
        counted = [r for r in cohort if r["counted"] == "True"]
        per_model.append(
            {
                "file_id": fid,
                "raw_failures": len(cohort),
                "counted_failures": len(counted),
                **{
                    category: sum(r["category"] == category for r in counted)
                    for category in sorted(categories)
                },
            }
        )
    write_csv(OUTPUT / "per_model.csv", per_model)
    audit = {
        "models": len(hashes),
        "failures": len(rows),
        "category_counts_match": True,
        "all_nonfinite_weights_explained_by_acos_domain": True,
        "nan_contributions": dict(totals),
        "classification_point_details": dict(point_flags),
        "classification_transitions": dict(
            Counter(f"{r['exact_dimension']}->{r['warp_dimension']}" for r in details)
        ),
        "representatives": len(representatives),
    }
    write_json(OUTPUT / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
