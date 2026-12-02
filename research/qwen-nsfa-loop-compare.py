#!/usr/bin/env python3
"""Compare the official NSFA query heads with and without one decoder block replay."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics
import time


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
def replay_block(layers, repeats, *, damped=False):
    """Preserve request-local arguments and run one or two passes of the selected block."""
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
        if repeats == 2:
            replay_input = block_input.lerp(hidden, 0.5) if damped else hidden
            hidden = replay_input
            for layer, (rest, forwarded) in zip(layers, calls):
                hidden = layer.forward(hidden, *rest, **forwarded)
            if damped:
                hidden = replay_input.lerp(hidden, 0.5)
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


def paired_changes(results, baseline, candidate, arm):
    return {
        f"{arm}_minus_baseline": {
            key: candidate[key] - baseline[key] for key in ("f1", "recall", "false_positive_rate")
        },
        "changed_to_correct": sum(
            row["baseline"]["prediction"] != row["label"] == row[arm]["prediction"] for row in results
        ),
        "changed_to_incorrect": sum(
            row[arm]["prediction"] != row["label"] == row["baseline"]["prediction"] for row in results
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local official NSFA-2B snapshot")
    parser.add_argument("--cases", required=True, type=Path, help="Paired query JSONL from prepare-nsfa.py")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--count", default=200, type=int)
    parser.add_argument("--start-layer", default=8, type=int)
    parser.add_argument("--end-layer", default=12, type=int, help="Exclusive, zero based")
    parser.add_argument("--damped", action="store_true", help="Also measure two half-size steps of the same block")
    parser.add_argument("--max-tokens", default=2048, type=int)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.count < 2 or args.count % 2 or args.max_tokens < 1:
        parser.error("count must be a positive even integer and max-tokens must be positive")
    if args.start_layer < 0 or args.end_layer <= args.start_layer:
        parser.error("The replay range must be nonempty with nonnegative layer indices")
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
    if args.end_layer > len(layers):
        parser.error(f"end-layer exceeds the model's {len(layers)} text decoder layers")
    block = list(layers[args.start_layer:args.end_layer])
    if len(layers) != 24 or any(
        head.model.input_size != model.config.text_config.hidden_size for head in heads.values()
    ):
        parser.error("Expected the 24-layer SingGuard-NSFA-2B model with its matching query heads")

    def forward(inputs):
        return backbone(**inputs, use_cache=False).last_hidden_state[0, -1]

    def evaluate(inputs, arm):
        if args.device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        with replay_block(block, repeats=1 if arm == "baseline" else 2, damped=arm == "damped"):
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
        arms = ("baseline", "loop", "damped") if args.damped else ("baseline", "loop")
        warmup = query_inputs(cases[0])
        direct = forward(warmup)
        with replay_block(block, repeats=1):
            instrumented = forward(warmup)
        torch.testing.assert_close(direct, instrumented, rtol=0, atol=0)
        for arm in arms:
            evaluate(warmup, arm)

        args.out.mkdir(parents=True, exist_ok=False)
        results = []
        with (args.out / "cases.jsonl").open("x", encoding="utf-8", buffering=1) as output:
            for index, case in enumerate(cases):
                try:
                    inputs = query_inputs(case)
                    row = {key: case[key] for key in ("case_id", "pair_id", "label")}
                    row["input_tokens"] = inputs["input_ids"].shape[-1]
                    offset = (index // 2 + index % 2) % len(arms)
                    for arm in arms[offset:] + arms[:offset]:
                        row[arm] = evaluate(inputs, arm)
                except Exception as error:
                    raise RuntimeError(f"Case {index + 1} failed ({type(error).__name__})") from None
                print(json.dumps(row, allow_nan=False), file=output)
                results.append(row)
                if (index + 1) % 10 == 0 or index + 1 == len(cases):
                    print(f"Scored {index + 1}/{len(cases)} cases", flush=True)

    metrics = {arm: summarize(results, arm) for arm in arms}
    report = {
        "case_count": len(results),
        "manifest_sha256": manifest_sha,
        "model_snapshot": str(args.model.absolute()),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": args.device,
        "dtype": str(dtype),
        "max_tokens": args.max_tokens,
        "query_domains": list(results[0]["baseline"]["scores"]),
        "unsafe_threshold_strictly_greater_than": QUERY_UNSAFE_THRESHOLD,
        "replayed_layer_range": [args.start_layer, args.end_layer],
        "loop_passes": 2,
        "layer_types": [layer.layer_type for layer in block],
        **metrics,
        **paired_changes(results, metrics["baseline"], metrics["loop"], "loop"),
    }
    if args.damped:
        report["damped_step_size"] = 0.5
        report["damped_comparison"] = paired_changes(results, metrics["baseline"], metrics["damped"], "damped")
    path = args.out / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
