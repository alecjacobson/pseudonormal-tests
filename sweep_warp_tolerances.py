"""Replay cached queries with runtime Warp tolerances, including regression controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from benchmark import load_mesh, write_csv
from dataset_cache import DEFAULT_CACHE, REVISION, write_json
from warp_tolerance_query import SOURCE_SHA256, query, upload_parameters

BASE = Path("results/pr2586-warp-cutoff-1e-5-4963")
REFERENCE = Path("results/full-4963")
TAXONOMY = Path("results/warp-normal-taxonomy")
CUTOFF = 1e-5
DEFAULT = {"epsilon": 0.001, "sliver": 1e-6}


def configurations():
    """Generate a broad grid including zero and the unchanged defaults."""
    epsilons = [
        0,
        1e-8,
        1e-7,
        3e-7,
        1e-6,
        3e-6,
        1e-5,
        3e-5,
        1e-4,
        3e-4,
        5e-4,
        7e-4,
        1e-3,
        2e-3,
        3e-3,
        1e-2,
        3e-2,
    ]
    slivers = [0, 1e-8, 1e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    values = [DEFAULT] + [{"epsilon": e, "sliver": s} for e in epsilons for s in slivers]
    unique = list({(v["epsilon"], v["sliver"]): v for v in values}.values())
    return [{"name": f"e{v['epsilon']:g}_s{v['sliver']:g}", **v} for v in unique]


def metrics(signs, diagnostics, reference, baseline, away):
    """Count fixes and regressions against the fixed winding-number reference."""
    old_bad = baseline != reference
    bad = signs != reference
    result = {}
    for label, selected in (("raw", np.ones(len(reference), dtype=bool)), ("away", away)):
        result.update(
            {
                f"{label}_points": int(selected.sum()),
                f"{label}_baseline_bad": int((old_bad & selected).sum()),
                f"{label}_bad": int((bad & selected).sum()),
                f"{label}_resolved": int((old_bad & ~bad & selected).sum()),
                f"{label}_introduced": int((~old_bad & bad & selected).sum()),
                f"{label}_nonfinite_dot": int(((diagnostics == 1) & selected).sum()),
                f"{label}_zero_dot": int(((diagnostics == 2) & selected).sum()),
                f"{label}_no_result": int(((diagnostics == 3) & selected).sum()),
            }
        )
    return result


def summarize(output):
    """Aggregate immutable per-model checkpoints without rerunning GPU queries."""
    config = json.loads((output / "config.json").read_text())
    rows = []
    for path in sorted((output / "metrics").glob("*.json")):
        rows.extend(json.loads(path.read_text()))
    if not rows:
        raise ValueError("No completed model checkpoints")
    write_csv(output / "per_model.csv", rows)
    totals = []
    for setting in config["configurations"]:
        selected = [r for r in rows if r["name"] == setting["name"]]
        total = {**setting, "models": len(selected)}
        for key in selected[0]:
            if key.startswith(("raw_", "away_")):
                total[key] = sum(r[key] for r in selected)
        total["models_with_away_bad"] = sum(r["away_bad"] > 0 for r in selected)
        total["models_with_away_regressions"] = sum(r["away_introduced"] > 0 for r in selected)
        total["max_closest_change_bbd"] = max(r["max_closest_change_bbd"] for r in selected)
        total["away_percent"] = 100 * total["away_bad"] / total["away_points"]
        totals.append(total)
    totals.sort(key=lambda r: (r["away_bad"], r["away_introduced"], r["raw_bad"]))
    write_csv(output / "summary.csv", totals)
    write_json(output / "summary.json", {"cohort": config["cohort"], "results": totals})
    print(json.dumps(totals[:8], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=["failures", "full"], default="failures")
    parser.add_argument("--configurations", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
        return
    configs = (
        configurations()
        if args.configurations is None
        else json.loads(args.configurations.read_text())
    )
    if configs[0]["epsilon"] != DEFAULT["epsilon"] or configs[0]["sliver"] != DEFAULT["sliver"]:
        raise ValueError("First configuration must be the unchanged defaults")
    if len({c["name"] for c in configs}) != len(configs):
        raise ValueError("Configuration names must be unique")
    rows = list(csv.DictReader((BASE / "per_model.csv").open()))
    if args.cohort == "failures":
        rows = [r for r in rows if int(r["warp_p_raw_disagreements"]) > 0]
    settings = {
        "cohort": args.cohort,
        "configurations": configs,
        "distance_cutoff": CUTOFF,
        "warp_source_sha256": SOURCE_SHA256,
        "dataset_revision": REVISION,
        "baseline": str(BASE),
        "reference": str(REFERENCE),
        "selected_ids": [r["file_id"] for r in rows],
        "control_selection": "First two previously correct points per affected model"
        if args.cohort == "failures"
        else "All previously correct points",
        "gpu_admission": "shared; not a performance benchmark",
        "source_hashes": {
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in ("warp_tolerance_query.py", "sweep_warp_tolerances.py")
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != settings:
            raise ValueError("Existing output has different settings or harness source")
    else:
        write_json(config_path, settings)
    for subdir in ("points", "metrics", "batches"):
        (args.output / subdir).mkdir(exist_ok=True)
    batch = rows[args.offset : args.offset + args.limit if args.limit else None]
    wp.init()
    started = perf_counter()
    parameters = upload_parameters(configs)
    done = 0
    times = {
        "load_seconds": 0.0,
        "mesh_upload_build_seconds": 0.0,
        "queries_and_download_seconds": 0.0,
        "metrics_and_save_seconds": 0.0,
    }
    for row in batch:
        fid = row["file_id"]
        metrics_path = args.output / "metrics" / f"{fid}.json"
        if metrics_path.exists():
            continue
        at = perf_counter()
        vertices, faces = load_mesh(DEFAULT_CACHE / "extracted" / REVISION / "npz" / f"{fid}.npz")
        if args.cohort == "failures":
            with np.load(TAXONOMY / "points" / f"{fid}.npz") as data:
                points = data["points"]
                distance = data["reference_d"]
                reference = data["reference_sign"]
                baseline = data["warp_sign_p"]
                indices = data["point_indices"]
                baseline_faces = data["trace_stats"][:, 1]
                baseline_closest = data["trace_values"][:, 9:12]
        else:
            with np.load(REFERENCE / "points" / f"{fid}.npz") as data:
                points, distance = data["points"], data["d"]
            with np.load(BASE / "points" / f"{fid}.npz") as data:
                reference, baseline = data["reference_sign"], data["warp_sign_p"]
                baseline_faces, baseline_closest = data["warp_face_p"], data["warp_closest_point_p"]
            indices = np.arange(len(points))
        bbd = float(row["bbd"])
        away = distance > CUTOFF * bbd
        times["load_seconds"] += perf_counter() - at
        at = perf_counter()
        mesh = wp.Mesh(
            points=wp.array(vertices.astype(np.float32), dtype=wp.vec3, device="cuda:0"),
            indices=wp.array(faces.astype(np.int32).ravel(), dtype=int, device="cuda:0"),
            support_winding_number=True,
        )
        gpu_points = wp.array(points.astype(np.float32), dtype=wp.vec3, device="cuda:0")
        wp.synchronize_device("cuda:0")
        times["mesh_upload_build_seconds"] += perf_counter() - at
        at = perf_counter()
        signs, query_faces, closest, diagnostics = query(mesh, gpu_points, 2 * bbd, parameters)
        times["queries_and_download_seconds"] += perf_counter() - at
        at = perf_counter()
        if not np.all(np.isin(signs, [-1, 0, 1])) or not np.all(np.isin(diagnostics, [0, 1, 2, 3])):
            raise ValueError("Query returned invalid signs or diagnostic codes")
        np.testing.assert_array_equal(signs == 0, diagnostics == 3)
        # Reproduction is mandatory on every point, not just a representative model.
        np.testing.assert_array_equal(signs[0], baseline, err_msg=f"{fid}: baseline signs")
        np.testing.assert_array_equal(
            query_faces[0], baseline_faces, err_msg=f"{fid}: baseline faces"
        )
        np.testing.assert_array_equal(
            closest[0], baseline_closest, err_msg=f"{fid}: baseline points"
        )
        records = []
        for i, config in enumerate(configs):
            records.append(
                {
                    "file_id": fid,
                    **config,
                    **metrics(signs[i], diagnostics[i], reference, baseline, away),
                    "max_closest_change_bbd": float(
                        np.max(np.linalg.norm(closest[i].astype(float) - closest[0], axis=1)) / bbd
                    ),
                }
            )
        # Signs and diagnostics preserve all correct-point regressions for later analysis.
        np.savez_compressed(
            args.output / "points" / f"{fid}.npz",
            point_indices=indices,
            signs=signs.astype(np.int8),
            diagnostics=diagnostics.astype(np.int8),
            reference=reference,
            baseline=baseline,
            away=away,
        )
        write_json(metrics_path, records)
        times["metrics_and_save_seconds"] += perf_counter() - at
        done += 1
        if done % 50 == 0 or done == 1:
            print(
                json.dumps(
                    {
                        "models": done,
                        "offset": args.offset,
                        "last": fid,
                        "elapsed_seconds": perf_counter() - started,
                    }
                ),
                flush=True,
            )
        del mesh, gpu_points
    write_json(
        args.output / "batches" / f"{args.offset:05d}.json",
        {
            "completed_this_process": done,
            "offset": args.offset,
            "limit": args.limit,
            "elapsed_seconds": perf_counter() - started,
            **times,
        },
    )


if __name__ == "__main__":
    main()
