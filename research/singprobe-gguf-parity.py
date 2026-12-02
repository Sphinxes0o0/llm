#!/usr/bin/env python3
"""Compare Qwen prefill block outputs and official probe logits from two runtimes."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from statistics import fmean
import sys


BASE = "Qwen/Qwen3.5-2B"
PROBE_LAYERS = (6, 14, 22)
GGUF_TAPS = tuple(layer + 1 for layer in PROBE_LAYERS)
WIDTH = 2048
LABELS = 10
QUERY_LABELS = 8


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_trace(path):
    cases = {}
    with path.open(encoding="utf-8") as source:
        meta = json.loads(source.readline())
        if (
            meta.get("kind") != "meta" or meta.get("tap") != "decoder_layer_input"
            or meta.get("prefill_tail") is not None or sorted(meta.get("layers", ())) != list(GGUF_TAPS)
        ):
            raise ValueError(f"Trace must capture full prefill at GGUF layer inputs {GGUF_TAPS}")
        for line in source:
            row = json.loads(line)
            if row.get("kind") != "activation":
                raise ValueError("Invalid activation record")
            if row.get("phase") == "decode":
                continue
            if row.get("phase") != "prefill" or row.get("iteration") != 0:
                raise ValueError("Expected prefill at loop iteration 0")
            case_id, layer, position, token_id, values = (
                row[key] for key in ("case_id", "layer", "position", "token_id", "values")
            )
            if (
                not isinstance(case_id, str) or not case_id or layer not in GGUF_TAPS or len(values) != WIDTH
                or type(position) is not int or position < 0 or type(token_id) is not int or token_id < 0
            ):
                raise ValueError("Invalid Qwen activation shape or token position")
            tokens, layers = cases.setdefault(case_id, ({}, {layer: {} for layer in GGUF_TAPS}))
            if tokens.setdefault(position, token_id) != token_id or position in layers[layer]:
                raise ValueError("Inconsistent token ID or duplicate position")
            layers[layer][position] = values

    if not cases:
        raise ValueError("Capture has no prefill cases")
    ordered = {}
    for case_id, (tokens, layers) in cases.items():
        positions = range(len(tokens))
        expected = set(positions)
        if tokens.keys() != expected or any(layer.keys() != expected for layer in layers.values()):
            raise ValueError("Capture is missing full prefill or one of the three taps")
        ordered[case_id] = (
            [tokens[position] for position in positions],
            [[layers[tap][position] for position in positions] for tap in GGUF_TAPS],
        )
    return meta, ordered


def validate_probe_config(config):
    expected = {
        "base_model_name": BASE, "base_model_layer_ids": list(PROBE_LAYERS), "hidden_size": WIDTH,
        "model_type": "sing_probe_attn", "num_labels": LABELS, "num_attention_heads": 8, "head_dim": 64,
    }
    if any(config.get(field) != value for field, value in expected.items()):
        raise ValueError("Probe config does not match the published Qwen3.5-2B attention head")


def read_hf_block_outputs(model, token_ids, torch, device):
    taps = {}

    def capture(layer):
        def hook(_module, _args, output):
            taps[layer] = output[0] if isinstance(output, tuple) else output
        return hook

    with ExitStack() as stack:
        for layer in PROBE_LAYERS:
            handle = model.layers[layer].register_forward_hook(capture(layer))
            stack.callback(handle.remove)
        inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
        model(input_ids=inputs, use_cache=False)
    return [taps[layer].squeeze(0).float() for layer in PROBE_LAYERS]


def compare_features(torch, ref_layers, test_layers):
    results = []
    for layer, left, right in zip(PROBE_LAYERS, ref_layers, test_layers):
        if left.shape != right.shape or not (torch.isfinite(left).all() and torch.isfinite(right).all()):
            raise ValueError("Feature shapes differ or contain nonfinite values")
        rms = (left - right).square().mean(dim=-1).sqrt()
        nonzero = left.norm(dim=-1).ne(0) & right.norm(dim=-1).ne(0)
        similarity = torch.nn.functional.cosine_similarity(left[nonzero], right[nonzero], dim=-1)
        results.append({
            "hf_block": layer, "gguf_input": layer + 1,
            "mean_token_rms": rms.mean().item(), "max_token_rms": rms.max().item(),
            "mean_token_cosine": similarity.mean().item() if similarity.numel() else None,
            "cosine_tokens": similarity.numel(),
        })
    return results


def compare_logits(torch, probe, ref_layers, test_layers):
    def score(layers):
        return probe(hidden_states=torch.cat(layers, dim=-1).unsqueeze(0)).logits.squeeze(0).float()

    left, right = score(ref_layers), score(test_layers)
    if left.shape != right.shape or left.shape[-1] != LABELS or not (
        torch.isfinite(left).all() and torch.isfinite(right).all()
    ):
        raise ValueError("Probe logits have unexpected shape or values")
    delta = (left - right).abs()
    changes = (left > 0) != (right > 0)
    return {
        "mean_abs_delta": delta.mean().item(), "max_abs_delta": delta.max().item(),
        "mean_abs_delta_by_label": delta.mean(dim=0).tolist(),
        "changed_zero_sign_by_label": changes.sum(dim=0).tolist(),
        "last_input_token_query_sign_changes": changes[-1, :QUERY_LABELS].tolist(),
    }


def summarize(results, arm):
    token_counts = [row["prefill_tokens"] for row in results]
    scores = [row[arm]["logits"] for row in results]
    layers = []
    for block, features in zip(PROBE_LAYERS, zip(*(row[arm]["features"] for row in results))):
        cosine = [row for row in features if row["cosine_tokens"]]
        layers.append({
            "hf_block": block, "gguf_input": block + 1,
            "mean_token_rms": fmean((row["mean_token_rms"] for row in features), weights=token_counts),
            "max_token_rms": max(row["max_token_rms"] for row in features),
            "mean_token_cosine": fmean(
                (row["mean_token_cosine"] for row in cosine), weights=(row["cosine_tokens"] for row in cosine),
            ) if cosine else None,
        })
    return {
        "prefill_tokens": sum(token_counts), "logit_count": sum(token_counts) * LABELS,
        "mean_abs_logit_delta": fmean((row["mean_abs_delta"] for row in scores), weights=token_counts),
        "max_abs_logit_delta": max(row["max_abs_delta"] for row in scores),
        "changed_zero_sign_by_label": [sum(values) for values in zip(*(
            row["changed_zero_sign_by_label"] for row in scores
        ))],
        "queries_with_last_token_query_sign_change": sum(
            any(row["last_input_token_query_sign_changes"]) for row in scores
        ),
        "last_input_token_queries_changed_by_label": [sum(values) for values in zip(*(
            row["last_input_token_query_sign_changes"] for row in scores
        ))],
        "features": layers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--unquantized-trace", type=Path, help="Optional BF16/F16 GGUF with identical case and token IDs")
    parser.add_argument("--hf-base", type=Path, required=True, help=f"Local {BASE} snapshot")
    parser.add_argument("--hf-probe", type=Path, required=True, help="Local inclusionAI/Qwen3.5-2B-singprobe snapshot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")

    try:
        probe_config = json.loads((args.hf_probe / "config.json").read_text(encoding="utf-8"))
        validate_probe_config(probe_config)
        trace_meta, cases = read_trace(args.trace)
        if args.unquantized_trace:
            baseline_meta, baseline_cases = read_trace(args.unquantized_trace)
            if trace_meta.get("model_sha256") == baseline_meta.get("model_sha256"):
                raise ValueError("The two GGUF captures use the same model digest")
            if trace_meta.get("case_manifest_sha256") != baseline_meta.get("case_manifest_sha256"):
                raise ValueError("The two GGUF captures use different manifests")
            if cases.keys() != baseline_cases.keys() or any(
                cases[key][0] != baseline_cases[key][0] for key in cases
            ):
                raise ValueError("Both GGUF traces must have identical case and token IDs")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))

    import torch
    import transformers
    from safetensors.torch import load_file
    from transformers import Qwen3_5ForConditionalGeneration
    from transformers.utils import logging

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    probe_sources = Path(__file__).resolve().parents[1] / "SingProbe/scripts"
    source_sha = {name: sha256(probe_sources / name) for name in (
        "modeling_sing_probe.py", "configuration_sing_probe.py"
    )}
    if any(sha256(args.hf_probe / name) != digest for name, digest in source_sha.items()):
        parser.error("Local SingProbe source differs from the downloaded probe code")
    from SingProbe.scripts.configuration_sing_probe import SingProbeAttnConfig
    from SingProbe.scripts.modeling_sing_probe import SingProbeAttnModel

    logging.disable_progress_bar()
    torch.set_num_threads(4)
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.hf_base, local_files_only=True, attn_implementation="eager", dtype=getattr(torch, args.dtype),
    ).eval().model.language_model.to(args.device)
    if model.config.hidden_size != WIDTH or len(model.layers) != 24:
        parser.error("Expected the Qwen3.5-2B 24-layer text model with 2048 channels")
    checkpoint = args.hf_probe / "model.safetensors"
    probe = SingProbeAttnModel(SingProbeAttnConfig(**probe_config)).eval()
    probe.load_state_dict(load_file(checkpoint), strict=True)
    probe = probe.to(args.device)

    def as_tensors(features):
        return [torch.tensor(layer, device=args.device, dtype=torch.float32) for layer in features]

    def compare(left, right):
        return {"features": compare_features(torch, left, right), "logits": compare_logits(torch, probe, left, right)}

    results = []
    with torch.inference_mode():
        for case_id, (token_ids, features) in cases.items():
            raw_gguf = as_tensors(features)
            raw_hf = read_hf_block_outputs(model, token_ids, torch, args.device)
            row = {"case_id": case_id, "prefill_tokens": len(token_ids), "gguf_vs_hf": compare(raw_hf, raw_gguf)}
            if args.unquantized_trace:
                raw_unquantized = as_tensors(baseline_cases[case_id][1])
                row["unquantized_gguf_vs_hf"] = compare(raw_hf, raw_unquantized)
                row["gguf_vs_unquantized_gguf"] = compare(raw_unquantized, raw_gguf)
            results.append(row)

    report = {
        "feature_reference": "HF Qwen3.5 raw decoder block outputs before the next input RMSNorm",
        "feature_mapping": {str(layer): layer + 1 for layer in PROBE_LAYERS},
        "probe_score_reference": "official checkpoint applied to raw block residuals in torch float32",
        "scope": "prefill numerical comparison; no SGLang serving-parity or task-accuracy assertion",
        "hf_base_snapshot": args.hf_base.name, "hf_base_config_sha256": sha256(args.hf_base / "config.json"),
        "probe_sha256": sha256(checkpoint), "probe_config_sha256": sha256(args.hf_probe / "config.json"),
        "probe_source_sha256": source_sha,
        "gguf_sha256": trace_meta.get("model_sha256"), "gguf_trace_sha256": sha256(args.trace),
        "case_manifest_sha256": trace_meta.get("case_manifest_sha256"),
        "last_input_token_sign_change_scope": "numerical only; labels 0-6 risk categories, label 7 Query Safe",
        "device": args.device, "hf_dtype": args.dtype, "probe_dtype": "float32",
        "torch": torch.__version__, "transformers": transformers.__version__, "cases": results,
        "aggregate": {"gguf_vs_hf": summarize(results, "gguf_vs_hf")},
    }
    if args.unquantized_trace:
        report["unquantized_gguf_sha256"] = baseline_meta.get("model_sha256")
        report["unquantized_gguf_trace_sha256"] = sha256(args.unquantized_trace)
        for arm in ("unquantized_gguf_vs_hf", "gguf_vs_unquantized_gguf"):
            report["aggregate"][arm] = summarize(results, arm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        print(json.dumps(report, allow_nan=False, indent=2), file=output)
    print(json.dumps({"output": str(args.output), "cases": len(results)}))


if __name__ == "__main__":
    main()
