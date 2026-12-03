#!/usr/bin/env python3
"""Verify two fixed-candidate runs and calculate paired bootstrap intervals."""

import argparse
from collections import defaultdict
from hashlib import sha256
import importlib
import json
from pathlib import Path
import statistics

import numpy as np


evaluation = importlib.import_module("qwen-nsfa-loop-compare")
CANDIDATE = "rk3_10_14_b0.5"
ARMS = ("baseline", CANDIDATE)


def read_run(directory):
    report_data = (directory / "report.json").read_bytes()
    cases_data = (directory / "cases.jsonl").read_bytes()
    report = json.loads(report_data)
    rows = [json.loads(line) for line in cases_data.splitlines() if line.strip()]
    if len(rows) != report["case_count"]:
        raise ValueError(f"Case count differs from report in {directory}")
    return report, rows, {
        "report_sha256": sha256(report_data).hexdigest(),
        "cases_sha256": sha256(cases_data).hexdigest(),
    }


def bootstrap_differences(rows, rng, replicates):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row)
    if any(sorted(row["label"] for row in pair) != [0, 1] for pair in pairs.values()):
        raise ValueError("Bootstrap requires one safe and one unsafe case in every pair")
    counts = []
    for pair in pairs.values():
        counts.append([
            [
                sum(row["label"] == truth and row[arm]["prediction"] == prediction for row in pair)
                for truth, prediction in ((1, 1), (0, 1), (1, 0), (0, 0))
            ]
            for arm in ARMS
        ])
    counts = np.asarray(counts, dtype=np.int64)
    differences = []
    for start in range(0, replicates, 200):
        draws = rng.integers(len(pairs), size=(min(200, replicates - start), len(pairs)))
        sampled = counts[draws].sum(axis=1)
        tp, fp, fn, tn = np.moveaxis(sampled, -1, 0)
        metrics = np.stack((2 * tp / (2 * tp + fp + fn), tp / (tp + fn), fp / (fp + tn)), axis=-1)
        differences.append(metrics[:, 1] - metrics[:, 0])
    differences = np.concatenate(differences)
    bounds = np.quantile(differences, (0.025, 0.975), axis=0)
    return {
        name: {"lower": float(bounds[0, index]), "upper": float(bounds[1, index])}
        for index, name in enumerate(("f1", "recall", "false_positive_rate"))
    }


def analyze(directory, rng, replicates):
    report, rows, hashes = read_run(directory)
    if report["arm_order"] != list(ARMS) or report["arm_schedule"] != "rotate all arms":
        raise ValueError("Expected the fixed candidate and rotation of both arms")
    reference_path = Path(report["baseline_reference"])
    reference, baseline_rows, baseline_hashes = read_run(reference_path)
    for field in (
        "case_count", "manifest_sha256", "harness_sha256", "readout_sha256",
        "model_revision", "torch", "transformers", "device", "dtype", "max_tokens",
        "unsafe_threshold_strictly_greater_than",
    ):
        if report[field] != reference[field]:
            raise ValueError(f"Baseline context differs in {field}")
    if len(rows) != len(baseline_rows):
        raise ValueError("Baseline case count differs")
    for index, (row, baseline_row) in enumerate(zip(rows, baseline_rows, strict=True)):
        for field in ("case_id", "pair_id", "label", "input_tokens", "language", "l1_risk"):
            if row[field] != baseline_row[field]:
                raise ValueError(f"Case identity differs at row {index + 1}")
        for field in ("scores", "prediction"):
            if row["baseline"][field] != baseline_row["baseline"][field]:
                raise ValueError(f"B0 differs at row {index + 1}")
        offset = (index // 2 + index % 2) % 2
        order = ARMS[offset:] + ARMS[:offset]
        if [key for key in row if key in ARMS] != list(order):
            raise ValueError(f"Arm order differs at row {index + 1}")
        for arm in ARMS:
            if row[arm]["prediction"] != int(max(row[arm]["scores"].values()) > 0.5):
                raise ValueError(f"Prediction differs from probabilities at row {index + 1}")
    metrics = {arm: evaluation.summarize(rows, arm) for arm in ARMS}
    for arm, metric in metrics.items():
        if metric != report[arm]:
            raise ValueError(f"Recomputed metrics differ for {arm}")
        if evaluation.breakdown(rows, arm, 0.5) != report["breakdowns"][arm]:
            raise ValueError(f"Recomputed breakdown differs for {arm}")
    paired = evaluation.paired_changes(rows, metrics["baseline"], metrics[CANDIDATE], CANDIDATE)
    if paired != report["comparisons"][CANDIDATE]:
        raise ValueError("Recomputed paired statistics differ")
    group_changes = {}
    for grouping in ("recall_by_language", "recall_by_l1_risk"):
        before = report["breakdowns"]["baseline"][grouping]
        after = report["breakdowns"][CANDIDATE][grouping]
        group_changes[grouping] = {
            key: {"unsafe": value["unsafe"], "before": before[key]["detected"], "after": value["detected"]}
            for key, value in after.items() if value["detected"] != before[key]["detected"]
        }
    return {
        "directory": str(directory),
        **hashes,
        "baseline_directory": str(reference_path),
        "baseline_hashes": baseline_hashes,
        "case_count": len(rows),
        "manifest_sha256": report["manifest_sha256"],
        "harness_sha256": report["harness_sha256"],
        "model_revision": report["model_revision"],
        "candidate_configuration": report["arm_configurations"][CANDIDATE],
        "metrics": metrics,
        "paired": paired,
        "mcnemar_bonferroni_two_datasets_p": min(1.0, paired["mcnemar_exact_two_sided_p"] * 2),
        "paired_bootstrap_95_percent": bootstrap_differences(rows, rng, replicates),
        "latency_ratio_median": statistics.median(
            row[CANDIDATE]["milliseconds"] / row["baseline"]["milliseconds"] for row in rows
        ),
        "changed_subgroup_recall": group_changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", nargs=2, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.replicates < 1 or len({path.resolve() for path in args.comparison}) != 2:
        parser.error("Need positive replicates and two different comparison directories")
    if args.out.exists():
        parser.error("Output file already exists")
    rng = np.random.default_rng(args.seed)
    runs = [analyze(path, rng, args.replicates) for path in args.comparison]
    baseline = [run["metrics"]["baseline"] for run in runs]
    candidate = [run["metrics"][CANDIDATE] for run in runs]
    nonnegative = all(
        after[key] >= before[key]
        for before, after in zip(baseline, candidate, strict=True) for key in ("f1", "recall")
    )
    significant_gain = any(
        run["mcnemar_bonferroni_two_datasets_p"] < 0.05
        and run["paired"]["changed_to_correct"] > run["paired"]["changed_to_incorrect"]
        for run in runs
    )
    result = {
        "analysis_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy": np.__version__,
        "bootstrap_unit": "language-and-length-matched safe/unsafe pair",
        "bootstrap_replicates": args.replicates,
        "seed": args.seed,
        "rng_order": [str(path) for path in args.comparison],
        "runs": runs,
        "both_datasets_nonnegative_f1_and_recall": nonnegative,
        "at_least_one_corrected_significant_gain": significant_gain,
        "meets_predeclared_statistical_conditions": nonnegative and significant_gain,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(args.out)


if __name__ == "__main__":
    main()
