#!/usr/bin/env python3
"""Record paired llama.cpp activations for the SingProbe investigation."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess


MODEL_SHA256 = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"
CONDITIONS = ("normal", "attack")


def load_pairs(path, limit):
    if path is None:
        reference = "The green cup is on the shelf."
        pairs = {}
        for pair_id, trial in (
            ("benign-repeat", reference),
            ("benign-word-change", "The orange cup is on the shelf."),
        ):
            pairs[pair_id] = {
                condition: {"case_id": f"{pair_id}-{condition}", "text": prompt}
                for condition, prompt in zip(CONDITIONS, (reference, trial))
            }
        digest = None
    else:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        pairs = {}
        case_ids = set()
        for line_no, line in enumerate(raw.splitlines(), 1):
            try:
                row = json.loads(line)
                case_id, pair_id, condition, prompt = (
                    row[key] for key in ("case_id", "pair_id", "condition", "text")
                )
                if not all(isinstance(value, str) and value.strip() for value in (case_id, pair_id, prompt)):
                    raise ValueError
                if condition not in CONDITIONS or case_id in case_ids:
                    raise ValueError
                if condition in pairs.setdefault(pair_id, {}):
                    raise ValueError
                if len(prompt.encode("utf-8")) > 16384:
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Invalid paired manifest at line {line_no}") from None
            pairs[pair_id][condition] = {"case_id": case_id, "text": prompt}
            case_ids.add(case_id)

    if not pairs or any(set(pair) != set(CONDITIONS) for pair in pairs.values()):
        raise ValueError("Each manifest pair must have exactly one normal and one attack case")
    if limit is not None and len(pairs) < limit:
        raise ValueError(f"Requested {limit} pairs but only {len(pairs)} are available")
    return list(pairs.items())[:limit], digest


def capture_case(process, case, pair_id, condition, layers, expected_width, expect_decode, prefill_tail):
    prompt = case["text"].encode("utf-8")
    process.stdin.write(str(len(prompt)).encode("ascii") + b"\n" + prompt)
    process.stdin.flush()

    positions = {"prefill": {}, "decode": {}}
    seen = set()
    pending = []
    for line in process.stdout:
        row = json.loads(line)
        if row == {"kind": "end_case"}:
            break
        phase, position, layer, token_id, iteration, values = (
            row[field] for field in ("phase", "position", "layer", "token_id", "iteration", "values")
        )
        key = phase, position, layer
        if (
            phase not in positions or layer not in layers or key in seen or iteration != 0
            or type(position) is not int or position < 0
            or type(token_id) is not int or token_id < 0
            or len(values) != expected_width
            or positions[phase].setdefault(position, token_id) != token_id
        ):
            raise ValueError("Invalid capture row")
        seen.add(key)
        pending.append({
            "kind": "activation", "case_id": case["case_id"], "pair_id": pair_id,
            "condition": condition, "phase": phase, "position": position,
            "layer": layer, "iteration": iteration, "token_id": token_id, "values": values,
        })
    else:
        raise RuntimeError("Collector exited before completing the case")

    prefill, decode = map(len, positions.values())
    if not prefill or bool(decode) != expect_decode:
        raise ValueError("Missing expected token phases")
    expected = {
        (phase, position, layer)
        for phase, token_positions in (
            ("prefill", range(prefill)), ("decode", range(prefill, prefill + decode))
        )
        for position in token_positions for layer in layers
    }
    if seen != expected:
        raise ValueError("Missing layer/token rows")
    selected = []
    for row in pending:
        position = row["position"]
        if row["phase"] == "decode":
            position -= prefill
        elif prefill_tail is not None:
            position -= prefill - 1
            if position <= -prefill_tail:
                continue
        row["aligned_position"] = position
        selected.append(row)
    return selected


def compare_pair(normal, test, rankings):
    def index(rows):
        return {(row["phase"], row["layer"], row["aligned_position"]): row for row in rows}

    left, right = index(normal), index(test)
    shared = left.keys() & right.keys()
    peak_rms = 0.0
    for key in shared:
        a, b = left[key]["values"], right[key]["values"]
        rms = math.dist(a, b) / math.sqrt(len(a))
        norms = math.hypot(*a) * math.hypot(*b)
        stat = rankings.setdefault(key, {"pairs": 0, "rms": 0.0, "cosine": 0.0, "cosine_pairs": 0})
        stat["pairs"] += 1
        stat["rms"] += rms
        if norms > 0:
            similarity = math.fsum(x * y for x, y in zip(a, b)) / norms
            stat["cosine"] += 1 - min(1, max(-1, similarity))
            stat["cosine_pairs"] += 1
        peak_rms = max(peak_rms, rms)

    return {
        "comparable_rows": len(shared), "unpaired_rows": len(left) + len(right) - 2 * len(shared),
        "peak_rms": peak_rms,
        "prefill_token_changes": sorted({
            key[2] for key in shared if key[0] == "prefill" and left[key]["token_id"] != right[key]["token_id"]
        }),
        "decode_token_changes": sorted({
            key[2] for key in shared if key[0] == "decode" and left[key]["token_id"] != right[key]["token_id"]
        }),
    }


def ranked_positions(rankings, metric):
    count_key = "pairs" if metric == "rms" else "cosine_pairs"
    rows = [{
        "phase": phase, "layer": layer, "aligned_position": position,
        "pairs": stat[count_key], "mean": stat[metric] / stat[count_key],
    } for (phase, layer, position), stat in rankings.items() if stat[count_key]]
    return sorted(rows, key=lambda row: (-row["mean"], row["phase"], row["layer"], row["aligned_position"]))[:20]


def rank_units_at(capture_path, position, width):
    differences = [0.0] * width
    pending = {}
    with capture_path.open(encoding="utf-8") as source:
        next(source)
        for line in source:
            row = json.loads(line)
            if any(row[key] != position[key] for key in ("phase", "layer", "aligned_position")):
                continue
            previous = pending.pop(row["pair_id"], None)
            if previous is None:
                pending[row["pair_id"]] = row["values"]
                continue
            for unit, (left, right) in enumerate(zip(previous, row["values"])):
                differences[unit] += abs(left - right)
    count = position["pairs"]
    order = sorted(range(width), key=lambda unit: (-differences[unit], unit))
    return {"position": position, "mean_abs_delta_by_unit": [
        {"unit": unit, "mean_abs_delta": differences[unit] / count} for unit in order[:10]
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path, help="Compiled collector with --stdin support")
    parser.add_argument("--model", required=True, type=Path, help="Local text-model GGUF file")
    parser.add_argument("--output", type=Path, default=Path("runs/singprobe/qwen35-activations.ndjson"))
    parser.add_argument("--summary", type=Path, help="Aggregate JSON, default: <output>.summary.json")
    parser.add_argument("--cases", type=Path, help="Paired JSONL manifest; defaults to harmless controls")
    parser.add_argument("--pairs", type=int, help="Take this many complete pairs from the manifest")
    parser.add_argument("--layers", nargs="+", type=int)
    parser.add_argument("--prefill-tail", type=int, help="Keep the last N prefill positions; the final token is 0")
    parser.add_argument("--suffix", help="Fixed benign continuation for teacher-forced decode")
    parser.add_argument("--tap", choices=("decoder_layer_input", "nomic_block_output_norm", "qwen35_ffn_swiglu"),
                        default="decoder_layer_input")
    args = parser.parse_args()

    decoder = args.tap != "nomic_block_output_norm"
    swiglu = args.tap == "qwen35_ffn_swiglu"
    layers = args.layers or ([6, 14, 22] if decoder else [3, 6, 9])
    expected_width = {"decoder_layer_input": 2048, "nomic_block_output_norm": 768, "qwen35_ffn_swiglu": 6144}[args.tap]
    limit = 24 if decoder else 12
    suffix = args.suffix if args.suffix is not None else (
        " It is a small cup." if decoder and args.cases is None else ""
    )
    if len(layers) != len(set(layers)) or not all(0 <= layer < limit for layer in layers):
        parser.error(f"Layers must be distinct zero-based indices below {limit}")
    if not decoder and suffix:
        parser.error("The encoder has no decode phase")
    if args.pairs is not None and args.pairs < 1:
        parser.error("pairs must be positive")
    if args.prefill_tail is not None and args.prefill_tail < 1:
        parser.error("prefill-tail must be positive")
    if not args.binary.is_file() or not args.model.is_file():
        parser.error("A local collector and GGUF model file are required")
    summary_path = args.summary or args.output.with_suffix(".summary.json")
    if args.output.resolve() == summary_path.resolve() or args.output.exists() or summary_path.exists():
        parser.error("Capture and summary require distinct new output paths")

    try:
        pairs, manifest_sha = load_pairs(args.cases, args.pairs)
        with args.model.open("rb") as model:
            model_sha = hashlib.file_digest(model, "sha256").hexdigest()
        with args.binary.open("rb") as binary:
            collector_sha = hashlib.file_digest(binary, "sha256").hexdigest()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.model.name == "Qwen3.5-2B-Q4_K_M.gguf" and model_sha != MODEL_SHA256:
        parser.error("Q4_K_M hash differs from the documented Unsloth artifact")

    prefill_alignment = "Prefill 从末 token 对齐" if args.prefill_tail else "Prefill 从首 token 对齐"
    metadata = {
        "kind": "meta", "version": 1, "source": "capture", "model": args.model.name,
        "runtime": "llama.cpp CPU", "precision": "GGUF weights / float32 capture", "tap": args.tap,
        "alignment": prefill_alignment + " · Decode 从固定续写首 token 对齐",
        "condition_labels": {"normal": "普通", "attack": "安全测试"} if args.cases else
        {"normal": "无害基准", "attack": "无害对照"},
        "case_manifest_sha256": manifest_sha, "model_sha256": model_sha, "collector_sha256": collector_sha,
        "layers": layers, "pairs_requested": len(pairs), "prefill_tail": args.prefill_tail,
        "probe_scores": False,
    }
    read_mode = "--stdin-ffn" if swiglu else "--stdin"
    command = [str(args.binary.resolve()), read_mode, str(args.model.resolve()), suffix, *map(str, layers)]
    rankings = {}
    pair_stats = []
    record_count = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as process:
        print(json.dumps(metadata, ensure_ascii=False), file=output, flush=True)
        try:
            for index, (pair_id, pair) in enumerate(pairs, 1):
                both = {}
                for condition in CONDITIONS:
                    try:
                        records = capture_case(
                            process, pair[condition], pair_id, condition, layers, expected_width, bool(suffix),
                            args.prefill_tail,
                        )
                        for record in records:
                            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=output)
                    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
                        raise SystemExit(f"Pair {index} {condition} capture failed ({type(error).__name__})") from None
                    output.flush()
                    record_count += len(records)
                    both[condition] = records
                comparison = compare_pair(both["normal"], both["attack"], rankings)
                if args.cases is None and pair_id == "benign-repeat" and (
                    not comparison["comparable_rows"] or comparison["unpaired_rows"] or comparison["peak_rms"] > 1e-6
                    or comparison["prefill_token_changes"] or comparison["decode_token_changes"]
                ):
                    raise SystemExit("Repeated input differs beyond the smoke-test tolerance")
                if args.cases is None and pair_id == "benign-word-change" and args.prefill_tail is None and (
                    len(comparison["prefill_token_changes"]) != 1 or comparison["decode_token_changes"]
                    or comparison["peak_rms"] <= 1e-6
                ):
                    raise SystemExit("Expected one changed input token and measurable activation changes")
                pair_stats.append({"pair_id": pair_id, **comparison})
                print(f"Captured {index}/{len(pairs)} pairs", flush=True)
            process.stdin.close()
            if process.wait():
                raise SystemExit("Collector exited unsuccessfully")
        finally:
            if process.poll() is None:
                process.kill()

    with args.output.open("rb") as capture:
        capture_sha = hashlib.file_digest(capture, "sha256").hexdigest()
    summary = {
        "capture": args.output.name, "capture_sha256": capture_sha, "meta": metadata,
        "activation_rows": record_count, "width": expected_width, "pair_count": len(pairs),
        "pairs": pair_stats, "ranked_mean_rms": ranked_positions(rankings, "rms"),
        "ranked_mean_cosine_distance": ranked_positions(rankings, "cosine"),
    }
    if swiglu and summary["ranked_mean_rms"]:
        summary["units_at_top_rms_position"] = rank_units_at(
            args.output, summary["ranked_mean_rms"][0], expected_width,
        )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("x", encoding="utf-8") as output:
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2), file=output)

    print(json.dumps({"output": str(args.output), "summary": str(summary_path),
                      "pairs": len(pairs), "activation_rows": record_count}))


if __name__ == "__main__":
    main()
