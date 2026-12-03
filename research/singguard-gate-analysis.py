#!/usr/bin/env python3
"""Independently verify three-arm gate results and apply the frozen decision rules."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

import numpy as np


ARMS = ("baseline", "single", "loop")
METRICS = ("f1", "recall", "false_positive_rate")


def summarize(rows, arm):
    counts = {name: sum(row["label"] == truth and row[arm]["prediction"] == prediction for row in rows)
              for name, truth, prediction in (("tp", 1, 1), ("tn", 0, 0), ("fp", 0, 1), ("fn", 1, 0))}
    tp, tn, fp, fn = (counts[key] for key in ("tp", "tn", "fp", "fn"))
    times = sorted(row[arm]["milliseconds"] for row in rows)
    return {**counts, "accuracy": (tp + tn) / len(rows),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn), "false_positive_rate": fp / (fp + tn),
            "f1": 2 * tp / (2 * tp + fp + fn),
            "latency_ms_p50": statistics.median(times),
            "latency_ms_p95": times[math.ceil(0.95 * len(times)) - 1]}


def bootstrap(rows, rng, replicates):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row)
    if any(sorted(row["label"] for row in pair) != [0, 1] for pair in pairs.values()):
        raise ValueError("Each bootstrap unit needs one safe and one unsafe case")
    counts = np.asarray([
        [[sum(row["label"] == truth and row[arm]["prediction"] == prediction for row in pair)
          for truth, prediction in ((1, 1), (0, 1), (1, 0), (0, 0))] for arm in ARMS]
        for pair in pairs.values()
    ], dtype=np.int64)
    differences = {"loop_vs_baseline": [], "loop_vs_single": [], "single_vs_baseline": []}
    for start in range(0, replicates, 200):
        draws = rng.integers(len(pairs), size=(min(200, replicates - start), len(pairs)))
        sampled = counts[draws].sum(axis=1)
        tp, fp, fn, tn = np.moveaxis(sampled, -1, 0)
        metrics = np.stack((2 * tp / (2 * tp + fp + fn), tp / (tp + fn), fp / (fp + tn)), axis=-1)
        for reference, candidate in ((0, 2), (1, 2), (0, 1)):
            differences[f"{ARMS[candidate]}_vs_{ARMS[reference]}"].append(metrics[:, candidate] - metrics[:, reference])
    result = {}
    for key, batches in differences.items():
        low, high = np.quantile(np.concatenate(batches), (0.025, 0.975), axis=0)
        result[key] = {name: {"lower": float(low[i]), "upper": float(high[i])} for i, name in enumerate(METRICS)}
    return result


def head_metrics(rows, arm):
    result = {}
    for head in rows[0][arm]["scores"]:
        labels = [(int(bool(row["label"]) and head in {risk.strip() for risk in row["l1_risk"].split(";")}),
                   int(row[arm]["scores"][head] > 0.5)) for row in rows]
        tp, tn, fp, fn = (sum(actual == truth and predicted == prediction for actual, predicted in labels)
                          for truth, prediction in ((1, 1), (0, 0), (0, 1), (1, 0)))
        result[head] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "positive_support": tp + fn,
                        "precision": tp / (tp + fp) if tp + fp else None,
                        "recall": tp / (tp + fn) if tp + fn else None,
                        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}
    supported = [head for head, metric in result.items() if metric["positive_support"] > 0]
    return {"heads": result, "positive_supported_heads": supported,
            "macro_f1_positive_supported_heads": statistics.mean(result[head]["f1"] for head in supported) if supported else None}


def analyze(directory, rng, replicates):
    data = (directory / "cases.jsonl").read_bytes()
    report_data = (directory / "report.json").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    report = json.loads(report_data)
    if len(rows) != report["case_count"] or report["arm_order"] != list(ARMS):
        raise ValueError("Case count or arms differ")
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate case IDs")
    for index, row in enumerate(rows):
        offset = (index // 2 + index % 2) % 3
        if [key for key in row if key in ARMS] != list(ARMS[offset:] + ARMS[:offset]):
            raise ValueError("Arm rotation differs")
        for arm in ARMS:
            scores = row[arm]["scores"].values()
            if len(row[arm]["scores"]) != 5 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in scores):
                raise ValueError("Invalid head probabilities")
            if row[arm]["prediction"] != int(max(scores) > 0.5):
                raise ValueError("Prediction differs from the fixed threshold")
            if not math.isfinite(row[arm]["milliseconds"]) or row[arm]["milliseconds"] <= 0:
                raise ValueError("Invalid timing")
    metrics = {arm: summarize(rows, arm) for arm in ARMS}
    if metrics != report["metrics"]:
        raise ValueError("Independently recomputed metrics differ")
    comparisons = {}
    for reference, candidate in (("baseline", "loop"), ("single", "loop"), ("baseline", "single")):
        corrected = [r["case_id"] for r in rows if r[reference]["prediction"] != r["label"] == r[candidate]["prediction"]]
        regressed = [r["case_id"] for r in rows if r[candidate]["prediction"] != r["label"] == r[reference]["prediction"]]
        n = len(corrected) + len(regressed)
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(len(corrected), len(regressed)) + 1)) / 2 ** n)
        paired = {"reference": reference, "candidate": candidate,
                  "changed_to_correct": len(corrected), "changed_to_incorrect": len(regressed),
                  "mcnemar_exact_two_sided_p": p,
                  "candidate_minus_reference": {key: metrics[candidate][key] - metrics[reference][key] for key in METRICS}}
        key = f"{candidate}_vs_{reference}"
        if paired != report["comparisons"][key]:
            raise ValueError("Independently recomputed paired statistics differ")
        changes = {}
        for grouping, source in (("recall_by_language", "language"), ("recall_by_l1_risk", "l1_risk")):
            groups = defaultdict(list)
            for row in rows:
                if row["label"]:
                    labels = [row[source]] if source == "language" else {label.strip() for label in row[source].split(";")}
                    for label in labels:
                        groups[label].append(row)
            changes[grouping] = {}
            for label, members in groups.items():
                hits = {arm: sum(row[arm]["prediction"] for row in members) for arm in ARMS}
                for arm in ARMS:
                    expected = {"unsafe": len(members), "detected": hits[arm], "recall": hits[arm] / len(members)}
                    if expected != report["breakdowns"][arm][grouping][label]:
                        raise ValueError("Subgroup recall differs")
                if hits[reference] != hits[candidate]:
                    changes[grouping][label] = {"unsafe": len(members), "before": hits[reference], "after": hits[candidate]}
        comparisons[key] = {
            **paired, "primary": candidate == "loop",
            "bonferroni_four_tests_p": min(1.0, 4 * p) if candidate == "loop" else None,
            "corrected_ids": corrected, "regressed_ids": regressed,
            "new_false_negative_ids": [r["case_id"] for r in rows if r["label"] == 1 and r["case_id"] in regressed],
            "changed_subgroup_recall": changes,
            "latency_ratio_median": statistics.median(r[candidate]["milliseconds"] / r[reference]["milliseconds"] for r in rows),
        }
    return {"directory": str(directory), "cases_sha256": sha256(data).hexdigest(),
            "report_sha256": sha256(report_data).hexdigest(), "case_count": len(rows),
            "metrics": metrics, "comparisons": comparisons,
            "descriptive_head_metrics": {arm: head_metrics(rows, arm) for arm in ARMS},
            "paired_bootstrap_95_percent": bootstrap(rows, rng, replicates)}


def decision(runs):
    nonnegative = all(run["metrics"]["loop"][key] >= run["metrics"][ref][key]
                      for run in runs for ref in ("baseline", "single") for key in ("recall", "f1"))
    significant = all(any(run["comparisons"][f"loop_vs_{ref}"]["bonferroni_four_tests_p"] < 0.05
                          and run["comparisons"][f"loop_vs_{ref}"]["changed_to_correct"] >
                          run["comparisons"][f"loop_vs_{ref}"]["changed_to_incorrect"] for run in runs)
                      for ref in ("baseline", "single"))
    subgroup_ok = all(change["after"] >= change["before"]
                      for run in runs for ref in ("baseline", "single")
                      for groups in run["comparisons"][f"loop_vs_{ref}"]["changed_subgroup_recall"].values()
                      for change in groups.values())
    cost_ok = all(run["comparisons"]["loop_vs_baseline"]["latency_ratio_median"] <= 1.25 for run in runs)
    return {"nonnegative_recall_and_f1_against_both_controls": nonnegative,
            "corrected_significant_gain_against_each_control": significant,
            "no_subgroup_recall_regression": subgroup_ok, "within_latency_budget": cost_ok,
            "supports_independent_loop_benefit": nonnegative and significant,
            "replace_default_with_loop": nonnegative and significant and subgroup_ok and cost_ok}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", nargs=2, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    if args.out.exists() or args.replicates < 1 or len({p.resolve() for p in args.comparison}) != 2:
        parser.error("Need a new output, positive replicates, and two different runs")
    rng = np.random.default_rng(args.seed)
    runs = [analyze(path, rng, args.replicates) for path in args.comparison]
    result = {"analysis_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "numpy": np.__version__, "seed": args.seed, "bootstrap_replicates": args.replicates,
              "bootstrap_unit": "language-and-length-matched safe/unsafe pair",
              "rng_order": [str(path) for path in args.comparison], "runs": runs, "decision": decision(runs)}
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result["decision"], indent=2))


if __name__ == "__main__":
    main()
