"""Independently recount saved sweep signs and export point-level transitions."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmark import write_csv
from dataset_cache import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    config = json.loads((root / "config.json").read_text())
    names = [c["name"] for c in config["configurations"]]
    expected_ids = set(config["selected_ids"])
    actual_ids = {p.stem for p in (root / "points").glob("*.npz")}
    if expected_ids != actual_ids:
        raise ValueError(f"Missing/extra model caches: {expected_ids ^ actual_ids}")
    with (Path(config["baseline"]) / "per_model.csv").open() as stream:
        source_models = {row["file_id"]: row for row in csv.DictReader(stream)}
    totals = defaultdict(Counter)
    category_counts = defaultdict(Counter)
    categories = {}
    with Path("results/warp-normal-taxonomy/cases.csv").open() as stream:
        for row in csv.DictReader(stream):
            categories[row["file_id"], int(row["point_index"])] = row["category"]
    hashes = {}
    with gzip.open(root / "transitions.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "file_id",
                "point_index",
                "configuration",
                "away",
                "reference_sign",
                "baseline_sign",
                "new_sign",
                "transition",
                "diagnostic_code",
                "baseline_failure_category",
            ]
        )
        for path in sorted((root / "points").glob("*.npz")):
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                signs, baseline = data["signs"], data["baseline"]
                reference, away = data["reference"], data["away"]
                diagnostics, indices = data["diagnostics"], data["point_indices"]
            np.testing.assert_array_equal(signs[0], baseline)
            np.testing.assert_array_equal(signs == 0, diagnostics == 3)
            if not np.all(np.isin(signs, [-1, 0, 1])):
                raise ValueError(f"Invalid signs in {path}")
            old_bad = baseline != reference
            source = source_models[path.stem]
            if int(old_bad.sum()) != int(source["warp_p_raw_disagreements"]):
                raise AssertionError(f"Original failure count differs for {path.stem}")
            if int((old_bad & away).sum()) != int(source["warp_p_disagreements"]):
                raise AssertionError(f"Original eligible failure count differs for {path.stem}")
            if config["cohort"] == "full":
                if len(indices) != int(source["num_points"]) or int(away.sum()) != int(
                    source["num_away"]
                ):
                    raise AssertionError(f"Original sample count differs for {path.stem}")
            for i, name in enumerate(names):
                bad = signs[i] != reference
                for prefix, selected in (
                    ("raw", np.ones(len(reference), dtype=bool)),
                    ("away", away),
                ):
                    for label, mask in (
                        ("points", np.ones(len(reference), dtype=bool)),
                        ("baseline_bad", old_bad),
                        ("bad", bad),
                        ("resolved", old_bad & ~bad),
                        ("introduced", ~old_bad & bad),
                        ("nonfinite_dot", diagnostics[i] == 1),
                        ("zero_dot", diagnostics[i] == 2),
                        ("no_result", diagnostics[i] == 3),
                    ):
                        totals[name][f"{prefix}_{label}"] += int(np.count_nonzero(mask & selected))
                for j in np.flatnonzero(old_bad & away):
                    category = categories[path.stem, int(indices[j])]
                    category_counts[name][category + "_total"] += 1
                    category_counts[name][category + "_remaining"] += int(bad[j])
                for j in np.flatnonzero(bad != old_bad):
                    writer.writerow(
                        [
                            path.stem,
                            int(indices[j]),
                            name,
                            bool(away[j]),
                            int(reference[j]),
                            int(baseline[j]),
                            int(signs[i, j]),
                            "resolved" if old_bad[j] else "introduced",
                            int(diagnostics[i, j]),
                            categories.get((path.stem, int(indices[j])), ""),
                        ]
                    )
    summary = {r["name"]: r for r in json.loads((root / "summary.json").read_text())["results"]}
    for name in names:
        for key, value in totals[name].items():
            if value != summary[name][key]:
                raise AssertionError((name, key, value, summary[name][key]))
        for prefix in ("raw", "away"):
            expected = (
                totals[name][prefix + "_baseline_bad"]
                - totals[name][prefix + "_resolved"]
                + totals[name][prefix + "_introduced"]
            )
            if totals[name][prefix + "_bad"] != expected:
                raise AssertionError("Transition counts do not balance")
    write_csv(
        root / "taxonomy_resolution.csv",
        [{"name": name, **category_counts[name]} for name in names],
    )
    write_json(root / "point_cache_sha256.json", hashes)
    write_json(
        root / "audit.json",
        {
            "models": len(actual_ids),
            "configurations": len(names),
            "points": totals[names[0]]["raw_points"],
            "all_counts_match_saved_signs": True,
            "all_default_signs_match_cached_baseline": True,
            "all_transitions_balance": True,
            "original_failure_and_sample_counts_verified": True,
        },
    )
    with (root / "per_model.csv").open("rb") as source:
        with gzip.open(root / "per_model.csv.gz", "wb") as target:
            target.write(source.read())
    print(json.dumps({"models": len(actual_ids), "configurations": len(names), "audit": "passed"}))


if __name__ == "__main__":
    main()
