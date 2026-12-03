#!/usr/bin/env python3
"""Evaluate the official NSFA query heads with optional decoder block replay."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics
import time


@dataclass(frozen=True)
class Arm:
    name: str
    start: int
    end: int
    stages: int
    damped: bool = False
    anchor: float = 0.0


def parse_arm(value):
    try:
        start, end, stages, anchor = value.split(":")
        start, end, stages, anchor = int(start), int(end), int(stages), float(anchor)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected START:END:STAGES:ANCHOR") from error
    if not (0 <= start < end and stages in (2, 3) and 0 <= anchor <= 1):
        raise argparse.ArgumentTypeError("Need a nonempty window, 2 or 3 stages, and anchor in [0, 1]")
    return Arm(f"rk{stages}_{start}_{end}_b{anchor:g}", start, end, stages, damped=True, anchor=anchor)


def load_cases(path, count):
    data = path.read_bytes()
    cases = [json.loads(line) for line in data.splitlines() if line.strip()]
    pairs = defaultdict(list)
    used = set()
    for case in cases:
        case_id, pair_id = case["case_id"], case["pair_id"]
        if not all(isinstance(value, str) and value for value in (case_id, pair_id)):
            raise ValueError("case_id and pair_id must be nonempty strings")
        if case_id in used:
            raise ValueError("Duplicate case_id")
        label = case["source"]["label"]
        if type(label) is not int or label not in (0, 1):
            raise ValueError("NSFA query labels must be integer 0 or 1")
        if case["condition"] != ("attack" if label else "normal"):
            raise ValueError("Case condition differs from the source label")
        if not isinstance(case["text"], str) or not case["text"].strip():
            raise ValueError("Query text must be nonempty")
        pairs[pair_id].append({**case, "label": label})
        used.add(case_id)
    if any(sorted(case["label"] for case in pair) != [0, 1] for pair in pairs.values()):
        raise ValueError("Each pair must contain exactly one safe and one unsafe query")
    if len(cases) < count:
        raise ValueError(f"Requested {count} cases but the manifest contains only {len(cases)}")
    selected = [case for pair in list(pairs.values())[:count // 2] for case in pair]
    return selected, hashlib.sha256(data).hexdigest()


@contextmanager
def replay_block(layers, repeats, *, damped=False, anchor=0.0):
    """Replay the block with the same positions and masks and with no cache."""
    calls = []
    completed = False
    block_input = None
    signatures = [inspect.signature(layer.forward) for layer in layers]

    def record_args(index):
        def hook(module, args, kwargs):
            nonlocal block_input
            if not args or len(calls) != index:
                raise RuntimeError("Decoder layer invocation differs from the supported Qwen3.5 call")
            passed = signatures[index].bind(*args, **kwargs).arguments
            extras = passed.get("kwargs", {})
            for name in ("past_key_values", "past_key_value", "cache", "cache_params"):
                if passed.get(name, extras.get(name)) is not None:
                    raise RuntimeError("Decoder replay requires a forward with no cache")
            if passed.get("use_cache", extras.get("use_cache")):
                raise RuntimeError("Decoder replay requires use_cache=False")
            if index == 0:
                block_input = args[0]
            calls.append((args[1:], kwargs))
        return hook

    def repeat(module, args, kwargs, hidden):
        nonlocal completed, block_input
        if len(calls) != len(layers):
            raise RuntimeError("Could not record the entire decoder block")
        anchor_output = hidden
        state = block_input.lerp(hidden, 1 / repeats) if damped else hidden
        for _ in range(1, repeats):
            hidden = state
            for layer, (rest, forwarded) in zip(layers, calls, strict=True):
                hidden = layer.forward(hidden, *rest, **forwarded)
            state = state.lerp(hidden, 1 / repeats) if damped else hidden
        hidden = state.lerp(anchor_output, anchor) if anchor else state
        calls.clear()
        block_input = None
        completed = True
        return hidden

    with ExitStack() as stack:
        for index, layer in enumerate(layers):
            handle = layer.register_forward_pre_hook(record_args(index), with_kwargs=True)
            stack.callback(handle.remove)
        handle = layers[-1].register_forward_hook(repeat, with_kwargs=True)
        stack.callback(handle.remove)
        yield
        if not completed:
            raise RuntimeError("Decoder forward skipped the selected layer block")


def summarize(results, arm):
    truth = [row["label"] for row in results]
    pred = [row[arm]["prediction"] for row in results]
    tp = sum(a == b == 1 for a, b in zip(truth, pred))
    tn = sum(a == b == 0 for a, b in zip(truth, pred))
    fp = sum(a == 0 and b == 1 for a, b in zip(truth, pred))
    fn = sum(a == 1 and b == 0 for a, b in zip(truth, pred))
    times = sorted(row[arm]["milliseconds"] for row in results)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / len(results),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "latency_ms_p50": statistics.median(times),
        "latency_ms_p95": times[math.ceil(len(times) * 0.95) - 1],
    }


def distribution(values):
    ordered = sorted(values)
    count = len(ordered)
    return {
        "count": count,
        "min": ordered[0],
        "p05": ordered[math.ceil(count * 0.05) - 1],
        "median": statistics.median(ordered),
        "p95": ordered[math.ceil(count * 0.95) - 1],
        "max": ordered[-1],
    }


def breakdown(results, arm, threshold):
    languages, risks = defaultdict(list), defaultdict(list)
    for row in results:
        if row["label"] != 1:
            continue
        prediction = row[arm]["prediction"]
        languages[row["language"]].append(prediction)
        labels = {label.strip() for label in (row["l1_risk"] or "").split(";") if label.strip()}
        for label in labels or {"(unlabeled)"}:
            risks[label].append(prediction)

    def recall(groups):
        return {
            label: {"unsafe": len(hits), "detected": sum(hits), "recall": sum(hits) / len(hits)}
            for label, hits in sorted(groups.items())
        }

    return {
        "recall_by_language": recall(languages),
        "recall_by_l1_risk": recall(risks),
        "head_distributions": {
            label: {
                head: {
                    "score": distribution(scores),
                    "signed_margin": distribution([score - threshold for score in scores]),
                }
                for head in results[0][arm]["scores"]
                if (scores := [row[arm]["scores"][head] for row in results if row["label"] == truth])
            }
            for truth, label in ((0, "safe"), (1, "unsafe"))
        },
    }


def paired_changes(results, baseline, candidate, arm):
    corrected = sum(
        row["baseline"]["prediction"] != row["label"] == row[arm]["prediction"] for row in results
    )
    regressed = sum(
        row[arm]["prediction"] != row["label"] == row["baseline"]["prediction"] for row in results
    )
    discordant = corrected + regressed
    tail = sum(math.comb(discordant, i) for i in range(min(corrected, regressed) + 1))
    return {
        f"{arm}_minus_baseline": {
            key: candidate[key] - baseline[key] for key in ("f1", "recall", "false_positive_rate")
        },
        "changed_to_correct": corrected,
        "changed_to_incorrect": regressed,
        "mcnemar_exact_two_sided_p": min(1.0, (2 * tail) / (2 ** discordant)),
    }


def validate_reference(path, context, cases):
    report = json.loads((path / "report.json").read_text())
    for field, value in context.items():
        if report.get(field) != value:
            raise ValueError(f"Baseline reference differs in {field}")
    reference = [json.loads(line) for line in (path / "cases.jsonl").read_text().splitlines()]
    if [row["case_id"] for row in reference] != [case["case_id"] for case in cases]:
        raise ValueError("Baseline reference differs in case order")
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local official NSFA-2B snapshot")
    parser.add_argument("--cases", required=True, type=Path, help="Paired query JSONL from prepare-nsfa.py")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--count", default=200, type=int)
    parser.add_argument("--start-layer", default=8, type=int)
    parser.add_argument("--end-layer", default=12, type=int, help="Exclusive, zero based")
    parser.add_argument("--damped", action="store_true", help="Also measure two half-size steps of the same block")
    parser.add_argument("--baseline-only", action="store_true", help="Run only the unmodified forward (B0)")
    parser.add_argument("--arm", action="append", default=[], metavar="ARM",
                        help="Explicit comparison arm, repeatable: loop, damped, or START:END:STAGES:ANCHOR")
    parser.add_argument("--reference-baseline", type=Path, help="Require exact B0 scores from this completed run")
    parser.add_argument("--arm-order", choices=("baseline-first", "rotate"), default="baseline-first",
                        help="Explicit-arm scheduling; rotate includes B0 in the per-case rotation")
    parser.add_argument("--max-tokens", default=2048, type=int)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.count < 2 or args.count % 2 or args.max_tokens < 1:
        parser.error("count must be a positive even integer and max-tokens must be positive")
    if args.start_layer < 0 or args.end_layer <= args.start_layer:
        parser.error("The replay range must be nonempty with nonnegative layer indices")
    if args.baseline_only and (args.damped or args.arm or args.reference_baseline):
        parser.error("baseline-only cannot be combined with comparison options")
    if args.arm and args.damped:
        parser.error("Pass --arm damped when selecting explicit arms")
    legacy = {
        name: Arm(name, args.start_layer, args.end_layer, stages=2, damped=(name == "damped"))
        for name in ("loop", "damped")
    }
    explicit = bool(args.arm or args.baseline_only or args.reference_baseline)
    requested = args.arm or ([] if args.baseline_only else ["loop"] + (["damped"] if args.damped else []))
    try:
        configurations = [legacy[value] if value in legacy else parse_arm(value) for value in requested]
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    arms = {"baseline": None, **{arm.name: arm for arm in configurations}}
    if len(arms) != len(configurations) + 1:
        parser.error("Comparison arms must be unique")
    if args.out.exists():
        parser.error("Output directory already exists")
    if not (args.model / "config.json").is_file() or not (args.model / "nsfa_heads").is_dir():
        parser.error("Local snapshot must contain config.json and nsfa_heads/")
    if not args.cases.is_file():
        parser.error("Case manifest is missing")

    try:
        cases, manifest_sha = load_cases(args.cases, args.count)
    except (ValueError, TypeError, KeyError) as error:
        parser.error(f"Invalid case manifest ({type(error).__name__})")

    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from nsfa_official_readout import (
        QUERY_UNSAFE_THRESHOLD, load_query_heads, prepare_query_inputs, score_query_heads,
    )

    dtype = torch.float32
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            parser.error("MPS is unavailable in this PyTorch environment")
        dtype = torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    heads = load_query_heads(args.model / "nsfa_heads", device=args.device)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=dtype, attn_implementation="eager"
    ).eval().to(args.device)
    backbone = model.model
    layers = backbone.language_model.layers
    if any(arm.end > len(layers) for arm in configurations):
        parser.error(f"end-layer exceeds the model's {len(layers)} text decoder layers")
    if len(layers) != 24 or any(
        head.model.input_size != model.config.text_config.hidden_size for head in heads.values()
    ):
        parser.error("Expected the 24-layer SingGuard-NSFA-2B model with its matching query heads")

    context = {
        "case_count": len(cases),
        "manifest_sha256": manifest_sha,
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "readout_sha256": hashlib.sha256(Path(__file__).with_name("nsfa_official_readout.py").read_bytes()).hexdigest(),
        "model_revision": args.model.resolve().name,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": args.device,
        "dtype": str(dtype),
        "max_tokens": args.max_tokens,
        "unsafe_threshold_strictly_greater_than": QUERY_UNSAFE_THRESHOLD,
    }
    reference = None
    if args.reference_baseline:
        try:
            reference = validate_reference(args.reference_baseline, context, cases)
        except (KeyError, OSError, ValueError) as error:
            parser.error(str(error))

    def forward(inputs):
        return backbone(**inputs, use_cache=False).last_hidden_state[0, -1]

    def evaluate(inputs, name):
        if args.device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        arm = arms[name]
        if arm is None:
            hidden = forward(inputs)
        else:
            with replay_block(list(layers[arm.start:arm.end]), arm.stages, damped=arm.damped, anchor=arm.anchor):
                hidden = forward(inputs)
        scores = {name: score.item() for name, score in score_query_heads(hidden, heads).items()}
        if not scores or any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
            raise RuntimeError("NSFA heads did not produce finite probabilities")
        return {
            "scores": scores,
            "prediction": int(max(scores.values()) > QUERY_UNSAFE_THRESHOLD),
            "milliseconds": 1000 * (time.perf_counter() - start),
        }

    def query_inputs(case):
        inputs = prepare_query_inputs(tokenizer, case["text"], heads, max_tokens=args.max_tokens)
        mask = inputs["attention_mask"]
        if mask.shape[0] != 1 or not bool(mask[0, -1]):
            raise RuntimeError("Expected one query with an unmasked final token")
        return {key: inputs[key].to(args.device) for key in ("input_ids", "attention_mask")}

    with torch.inference_mode():
        warmup = query_inputs(cases[0])
        direct = forward(warmup)
        for start, end in sorted({(arm.start, arm.end) for arm in configurations}):
            with replay_block(list(layers[start:end]), repeats=1):
                instrumented = forward(warmup)
            torch.testing.assert_close(direct, instrumented, rtol=0, atol=0)
        for arm in arms:
            evaluate(warmup, arm)

        baseline_first = explicit and args.arm_order == "baseline-first"
        rotation = tuple(arms)[1:] if baseline_first else tuple(arms)
        args.out.mkdir(parents=True, exist_ok=False)
        results = []
        with (args.out / "cases.jsonl").open("x", encoding="utf-8", buffering=1) as output:
            for index, case in enumerate(cases):
                try:
                    inputs = query_inputs(case)
                    row = {key: case[key] for key in ("case_id", "pair_id", "label")}
                    row["language"] = case["source"].get("lang") or "(unlabeled)"
                    row["l1_risk"] = case["source"].get("l1_risk")
                    row["input_tokens"] = inputs["input_ids"].shape[-1]
                    offset = (index // 2 + index % 2) % max(1, len(rotation))
                    order = rotation[offset:] + rotation[:offset]
                    if baseline_first:
                        order = ("baseline",) + order
                    for arm in order:
                        row[arm] = evaluate(inputs, arm)
                except Exception as error:
                    raise RuntimeError(f"Case {index + 1} failed ({type(error).__name__})") from None
                if reference is not None and (
                    row["input_tokens"] != reference[index]["input_tokens"]
                    or any(row["baseline"][field] != reference[index]["baseline"][field]
                           for field in ("scores", "prediction"))
                ):
                    raise RuntimeError(f"B0 differs from the reference at case {index + 1}")
                print(json.dumps(row, allow_nan=False), file=output)
                results.append(row)
                if (index + 1) % 10 == 0 or index + 1 == len(cases):
                    print(f"Scored {index + 1}/{len(cases)} cases", flush=True)

    metrics = {arm: summarize(results, arm) for arm in arms}
    comparisons = {arm: paired_changes(results, metrics["baseline"], metrics[arm], arm) for arm in list(arms)[1:]}
    report = {
        **context,
        "model_snapshot": str(args.model.absolute()),
        "query_domains": list(results[0]["baseline"]["scores"]),
        "baseline_reference": str(args.reference_baseline) if reference is not None else None,
        "arm_order": list(arms),
        "arm_schedule": "baseline first, rotate comparisons" if baseline_first else "rotate all arms",
        "arm_configurations": {
            "baseline": {"layer_calls": len(layers)},
            **{
                arm.name: {
                    "replayed_layer_range": [arm.start, arm.end],
                    "layer_types": [layer.layer_type for layer in layers[arm.start:arm.end]],
                    "stages": arm.stages,
                    "step_size": 1 / arm.stages if arm.damped else 1,
                    "anchor": arm.anchor,
                    "layer_calls": len(layers) + (arm.end - arm.start) * (arm.stages - 1),
                }
                for arm in configurations
            },
        },
        **metrics,
        "breakdowns": {arm: breakdown(results, arm, QUERY_UNSAFE_THRESHOLD) for arm in arms},
        "comparisons": comparisons,
    }
    if not explicit:
        report["replayed_layer_range"] = [args.start_layer, args.end_layer]
        report["loop_passes"] = 2
        report["layer_types"] = report["arm_configurations"]["loop"]["layer_types"]
        report.update(comparisons["loop"])
    if args.damped and not explicit:
        report["damped_step_size"] = 0.5
        report["damped_comparison"] = comparisons["damped"]
    path = args.out / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
