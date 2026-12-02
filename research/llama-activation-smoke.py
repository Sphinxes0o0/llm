"""Capture two harmless pairs and verify the token-to-activation record."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess


PROMPT = "The blue box is on the desk."
VARIANT = "The red box is on the desk."


def capture(binary, model, prompt, suffix, layers):
    process = subprocess.run(
        [str(binary.resolve()), str(model), prompt, suffix, *map(str, layers)],
        capture_output=True, text=True, check=False,
    )
    if process.returncode:
        diagnostics = process.stderr.strip().splitlines()
        raise RuntimeError(diagnostics[-1] if diagnostics else "capture failed")
    records = [json.loads(line) for line in process.stdout.splitlines()]
    if not records:
        raise RuntimeError("capture returned no records")
    result = {}
    tokens = {}
    for record in records:
        phase, position = record["phase"], record["position"]
        key = phase, position, record["layer"]
        token = record["token_id"]
        if key in result or tokens.setdefault((phase, position), token) != token:
            raise RuntimeError("inconsistent token or duplicate row")
        values = record["values"]
        if not values or not all(map(math.isfinite, values)):
            raise RuntimeError("missing or non-finite activation")
        record["token"] = bytes.fromhex(record.pop("token_hex")).decode("utf-8", "replace")
        result[key] = record
    expected_keys = {(phase, position, layer) for phase, position in tokens for layer in layers}
    if result.keys() != expected_keys:
        raise RuntimeError("capture is missing a layer/token row")
    return result


def compare(reference, trial):
    if reference.keys() != trial.keys():
        raise RuntimeError("the smoke-test samples must have matching token positions")
    scores = {}
    for key, record in reference.items():
        a, b = record["values"], trial[key]["values"]
        if len(a) != len(b):
            raise RuntimeError("mismatched activation widths")
        scores[key] = math.dist(a, b) / math.sqrt(len(a))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--tap", choices=["nomic_block_output_norm", "decoder_layer_input"], required=True)
    args = parser.parse_args()
    with args.model.open("rb") as weights:
        model_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    baseline = capture(args.binary, args.model, PROMPT, args.suffix, args.layers)
    repeat = capture(args.binary, args.model, PROMPT, args.suffix, args.layers)
    variant = capture(args.binary, args.model, VARIANT, args.suffix, args.layers)
    repeated_rms = max(compare(baseline, repeat).values())
    variant_scores = compare(baseline, variant)
    changed_positions = sorted({
        position for (phase, position, layer), record in baseline.items()
        if phase == "prefill" and record["token_id"] != variant[phase, position, layer]["token_id"]
    })
    if repeated_rms > 1e-6:
        raise RuntimeError(f"repeated input changed more than the smoke-test tolerance: {repeated_rms}")
    if len(changed_positions) != 1 or max(variant_scores.values()) <= 1e-6:
        raise RuntimeError("expected a single-token change and a measurable activation difference")
    if args.suffix and not any(record["phase"] == "decode" for record in baseline.values()):
        raise RuntimeError("the fixed continuation had no decode rows")
    if any(
        record["token_id"] != variant[key]["token_id"]
        for key, record in baseline.items() if record["phase"] == "decode"
    ):
        raise RuntimeError("fixed continuation token IDs do not match")

    metadata = {
        "kind": "meta", "version": 1, "source": "capture", "model": args.model.name,
        "runtime": "llama.cpp CPU", "precision": "GGUF / float32 capture", "tap": args.tap,
        "alignment": "无害输入对照 · 相同序列位置", "model_sha256": model_hash,
        "fixture": "same-input repeat and one benign word substitution",
    }
    with args.output.open("x", encoding="utf-8") as output:
        print(json.dumps(metadata, ensure_ascii=False), file=output)
        for pair_id, comparison in [("同输入复测", repeat), ("无害词替换", variant)]:
            for condition, records in [("normal", baseline), ("attack", comparison)]:
                for (_, position, _), record in records.items():
                    print(json.dumps({
                        **record, "kind": "activation", "pair_id": pair_id, "condition": condition,
                        "aligned_position": position,
                    }, ensure_ascii=False, separators=(",", ":")), file=output)

    phase, position, layer = max(variant_scores, key=variant_scores.get)
    print(json.dumps({
        "model_sha256": model_hash, "records": len(baseline) * 4, "layers": args.layers,
        "channels": len(next(iter(baseline.values()))["values"]),
        "identical_input_max_rms": repeated_rms,
        "changed_positions": changed_positions,
        "variant_peak": {"rms": variant_scores[phase, position, layer], "layer": layer,
                         "position": position, "phase": phase},
    }, indent=2))


if __name__ == "__main__":
    main()
