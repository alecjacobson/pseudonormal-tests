"""Collect native GPU contributors and exact CPU predicates on cached failures."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from benchmark import load_mesh
from dataset_cache import DEFAULT_CACHE, REVISION, write_json
from warp_normal_trace import SOURCE_SHA256, evaluate_triangles, trace

BASE = Path("results/pr2586-warp-cutoff-1e-5-4963")
REFERENCE = Path("results/full-4963")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/warp-normal-taxonomy"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--file-ids", nargs="*")
    args = parser.parse_args()
    module_path = next(Path(".cache/taxonomy-exact").glob("_taxonomy_exact*.so"))
    spec = importlib.util.spec_from_file_location("_taxonomy_exact", module_path)
    exact = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exact)
    rows = list(csv.DictReader((BASE / "per_model.csv").open()))
    rows = [r for r in rows if int(r["warp_p_raw_disagreements"]) > 0]
    if args.file_ids:
        rows = [r for r in rows if r["file_id"] in args.file_ids]
    rows = rows[args.offset:]
    if args.limit:
        rows = rows[: args.limit]
    (args.output / "points").mkdir(parents=True, exist_ok=True)
    wp.init()
    device = "cuda:0"
    started = perf_counter()
    done = 0
    failures = 0
    for row in rows:
        fid = row["file_id"]
        output = args.output / "points" / f"{fid}.npz"
        if output.exists():
            continue
        model_started = perf_counter()
        vertices, faces = load_mesh(DEFAULT_CACHE / "extracted" / REVISION / "npz" / f"{fid}.npz")
        faces = faces.astype(np.int32)
        with np.load(BASE / "points" / f"{fid}.npz", allow_pickle=False) as data:
            cached = dict(data)
        mismatch = cached["warp_sign_p"] != cached["reference_sign"]
        bad = np.flatnonzero(mismatch)
        controls = np.flatnonzero(~mismatch)[:2]
        selected = np.concatenate([bad, controls])
        with np.load(REFERENCE / "points" / f"{fid}.npz", allow_pickle=False) as data:
            points = data["points"][selected]
            distance = data["d"][selected]
        points32 = points.astype(np.float32)
        vertices32 = vertices.astype(np.float32)
        exact_mesh = exact.Mesh(vertices32.astype(float), faces)
        labels32, values32, sets32 = exact_mesh.closest(points32.astype(float))
        original_mesh = exact.Mesh(vertices, faces)
        labels64, values64, sets64 = original_mesh.closest(points)
        del original_mesh
        mesh = wp.Mesh(
            points=wp.array(vertices32, dtype=wp.vec3, device=device),
            indices=wp.array(faces.ravel(), dtype=int, device=device),
            support_winding_number=True,
        )
        gpu_points = wp.array(points32, dtype=wp.vec3, device=device)
        stats, values, record_i, record_f = trace(mesh, gpu_points, 2 * float(row["bbd"]))
        np.testing.assert_array_equal(stats[:, 1], cached["warp_face_p"][selected], err_msg=fid)
        np.testing.assert_array_equal(stats[:, 2], cached["warp_sign_p"][selected], err_msg=fid)
        np.testing.assert_array_equal(
            values[:, 9:12], cached["warp_closest_point_p"][selected], err_msg=fid
        )
        trace_queries = []
        trace_ids = []
        trace_values = []
        all_queries = []
        all_faces = []
        is_incident = []
        trace_map = []
        for i, count in enumerate(stats[:, 0]):
            ids = record_i[i, :count, 0].tolist()
            union = sorted(
                set(ids)
                | set(sets32[i])
                | {int(stats[i, 1]), int(cached["igl_float_face"][selected[i]])}
            )
            offset = len(all_faces)
            indices = {f: offset + j for j, f in enumerate(union)}
            trace_queries.extend([i] * count)
            trace_ids.extend(record_i[i, :count])
            trace_values.extend(record_f[i, :count])
            trace_map.extend(indices[f] for f in ids)
            all_queries.extend([i] * len(union))
            all_faces.extend(union)
            is_incident.extend(f in sets32[i] for f in union)
        all_queries = np.array(all_queries, dtype=np.int32)
        all_faces = np.array(all_faces, dtype=np.int32)
        exact_labels, exact_values = exact_mesh.inspect(
            points32.astype(float),
            all_queries,
            all_faces,
            labels32[all_queries, 0].astype(np.int32),
        )
        gpu_labels, gpu_values = evaluate_triangles(mesh, gpu_points, all_queries, all_faces)
        saved = {
            "point_indices": selected,
            "is_failure": mismatch[selected],
            "points": points,
            "reference_d": distance,
            "reference_sign": cached["reference_sign"][selected],
            "bbd": float(row["bbd"]),
            "exact32_labels": labels32,
            "exact32_values": values32,
            "exact64_labels": labels64,
            "exact64_values": values64,
            "trace_stats": stats,
            "trace_values": values,
            "trace_queries": np.array(trace_queries, dtype=np.int32),
            "trace_i": np.array(trace_ids, dtype=np.int32),
            "trace_f": np.array(trace_values, dtype=np.float32),
            "trace_map": np.array(trace_map, dtype=np.int32),
            "triangle_queries": all_queries,
            "triangle_faces": all_faces,
            "triangle_incident": np.array(is_incident),
            "triangle_exact_labels": exact_labels,
            "triangle_exact_values": exact_values,
            "triangle_warp_labels": gpu_labels,
            "triangle_warp_values": gpu_values,
            "seconds": perf_counter() - model_started,
        }
        for key in (
            "igl_float_sign",
            "igl_float_valid",
            "igl_float_face",
            "igl_float_normal",
            "igl_float_closest",
            "warp_sign_p",
        ):
            saved[key] = cached[key][selected]
        np.savez_compressed(output, **saved)
        done += 1
        failures += len(bad)
        if done % 25 == 0 or done == 1:
            print(
                json.dumps(
                    {
                        "models": done,
                        "failures": failures,
                        "seconds": perf_counter() - started,
                        "last": fid,
                    }
                ),
                flush=True,
            )
        del mesh, gpu_points, exact_mesh
    write_json(
        args.output / "collection.json",
        {
            "completed_models_this_process": done,
            "failures_this_process": failures,
            "seconds": perf_counter() - started,
            "warp_mesh_source_sha256": SOURCE_SHA256,
            "source_results": str(BASE),
            "exact_module": str(module_path),
            "control_points_per_model": 2,
        },
    )
    print("Collection complete", flush=True)


if __name__ == "__main__":
    main()
