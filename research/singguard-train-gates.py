#!/usr/bin/env python3
"""Train matched single-pass and replay residual gates, then evaluate frozen selections."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import importlib
import json
import math
from pathlib import Path
import random
import time
import unicodedata

import torch
from torch.nn import functional as F
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from nsfa_official_readout import load_query_heads, prepare_query_inputs, score_query_heads


gated = importlib.import_module("singguard-gated")
evaluation = importlib.import_module("qwen-nsfa-loop-compare")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")


def source_hashes():
    return {
        name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("singguard-train-gates.py", "singguard-gated.py",
                     "qwen-nsfa-loop-compare.py", "nsfa_official_readout.py")
    }


def text_keys(prepared):
    return {" ".join(unicodedata.normalize("NFKC", case["text"]).casefold().split())
            for case, _, _ in prepared}


class Experiment:
    def __init__(self, model_path, device):
        self.device = device
        dtype = torch.float16 if device == "mps" else torch.float32
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, dtype=dtype, attn_implementation="eager"
        ).eval().to(device)
        self.model.requires_grad_(False)
        self.layers = self.model.model.language_model.layers
        if len(self.layers) != 24:
            raise ValueError("Expected the 24-layer SingGuard-NSFA-2B backbone")
        self.heads = load_query_heads(model_path / "nsfa_heads", device=device)
        for head in self.heads.values():
            head.model.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.context = {
            "model_revision": model_path.resolve().name,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": device, "dtype": str(dtype), "max_tokens": 2048,
            "source_sha256": source_hashes(),
        }

    def prepare(self, path, count):
        if count < 2 or count % 2:
            raise ValueError("Manifest counts must be positive even integers")
        cases, digest = evaluation.load_cases(path, count)
        prepared = []
        for case in cases:
            risks = {part.strip() for part in (case["source"]["l1_risk"] or "").split(";") if part.strip()}
            if case["label"] and (not risks or not risks.issubset(self.heads)):
                raise ValueError("Unsafe case has missing or unrecognized risk labels")
            inputs = prepare_query_inputs(self.tokenizer, case["text"], self.heads, max_tokens=2048)
            inputs = {key: inputs[key].to(self.device) for key in ("input_ids", "attention_mask")}
            targets = torch.tensor(
                [float(case["label"] == 1 and name in risks) for name in self.heads],
                device=self.device,
            )
            prepared.append((case, inputs, targets))
        return prepared, digest

    def hidden(self, inputs, gates):
        with gates.apply(self.layers) if gates is not None else nullcontext():
            return self.model.model(**inputs, use_cache=False).last_hidden_state[0, -1]

    def logits(self, inputs, gates):
        return gated.query_logits(self.hidden(inputs, gates), self.heads)

    @torch.no_grad()
    def verify_identity(self, prepared):
        for _, inputs, _ in prepared[:2]:
            hidden = self.hidden(inputs, None)
            probabilities = gated.query_logits(hidden, self.heads).softmax(-1)[:, 1]
            official = torch.stack(list(score_query_heads(hidden, self.heads).values()))
            torch.testing.assert_close(probabilities, official, rtol=1e-6, atol=1e-7)
            for mode in ("single", "loop"):
                gates = gated.ResidualGates(mode).to(self.device)
                torch.testing.assert_close(self.hidden(inputs, gates), hidden, rtol=0, atol=0)

    def synchronize(self):
        if self.device == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def score(self, inputs, gates):
        self.synchronize()
        start = time.perf_counter()
        logits = self.logits(inputs, gates)
        probabilities = logits.softmax(-1)[:, 1].cpu().tolist()
        milliseconds = (time.perf_counter() - start) * 1000
        if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
            raise ValueError("Non-finite classification probabilities")
        return {
            "scores": dict(zip(self.heads, probabilities, strict=True)),
            "prediction": int(max(probabilities) > 0.5),
            "milliseconds": milliseconds,
        }, logits


def identity_row(case, inputs):
    return {
        "case_id": case["case_id"], "pair_id": case["pair_id"], "label": case["label"],
        "language": case["source"]["lang"], "l1_risk": case["source"]["l1_risk"],
        "input_tokens": inputs["input_ids"].shape[-1],
    }


def validate(experiment, prepared, gates, pos_weight, directory):
    directory.mkdir()
    rows, losses = [], []
    experiment.score(prepared[0][1], gates)
    with (directory / "cases.jsonl").open("x", encoding="utf-8") as output:
        for case, inputs, targets in prepared:
            score, logits = experiment.score(inputs, gates)
            loss = F.binary_cross_entropy_with_logits(
                logits[:, 1] - logits[:, 0], targets, pos_weight=pos_weight
            ).item()
            row = {**identity_row(case, inputs), "candidate": score}
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            rows.append(row)
            losses.append(loss)
    summary = evaluation.summarize(rows, "candidate")
    summary["weighted_loss"] = sum(losses) / len(losses)
    write_json(directory / "report.json", summary)
    return summary


def checkpoint_rank(checkpoint):
    metric = checkpoint["validation"]
    return (-metric["recall"], -metric["f1"], metric["weighted_loss"],
            checkpoint["epoch"], checkpoint["seed"])


def train(args, experiment):
    train_cases, train_sha = experiment.prepare(args.train_manifest, args.train_count)
    validation, validation_sha = experiment.prepare(args.validation_manifest, args.validation_count)
    if text_keys(train_cases) & text_keys(validation):
        raise ValueError("Training and validation texts overlap")
    experiment.verify_identity(train_cases)
    positive = torch.stack([item[2] for item in train_cases]).sum(0)
    if bool((positive == 0).any()):
        raise ValueError("Every query risk head needs positive training examples")
    pos_weight = (len(train_cases) - positive) / positive
    context = {
        **experiment.context, "train_sha256": train_sha, "validation_sha256": validation_sha,
        "train_count": len(train_cases), "validation_count": len(validation),
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "positive_class_weights": dict(zip(experiment.heads, pos_weight.cpu().tolist(), strict=True)),
        "start_layer": 10, "end_layer_exclusive": 14, "trainable_parameters": 8,
        "gate_bounds": [0.0, 2.0], "optimizer": "Adam", "gradient_clip_norm": 1.0,
        "seed_order": args.seeds,
    }
    write_json(args.out / "protocol.json", context)
    baseline = validate(experiment, validation, None, pos_weight, args.out / "baseline-validation")
    print("Baseline validation", json.dumps(baseline), flush=True)
    finalists = {"single": [], "loop": []}
    for seed_index, seed in enumerate(args.seeds):
        modes = ("single", "loop") if seed_index % 2 == 0 else ("loop", "single")
        for mode in modes:
            torch.manual_seed(seed)
            run = args.out / f"{mode}-seed-{seed}"
            run.mkdir()
            gates = gated.ResidualGates(mode).to(experiment.device)
            optimizer = torch.optim.Adam(gates.parameters(), lr=args.learning_rate)
            started = time.perf_counter()

            def save(epoch, metrics):
                checkpoint = {
                    **context, "mode": mode, "seed": seed, "epoch": epoch,
                    "values": gates.values.detach().cpu().tolist(), "validation": metrics,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                path = run / f"checkpoint-{epoch}.json"
                write_json(path, checkpoint)
                return {**checkpoint, "path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}

            checkpoints = [save(0, baseline)]
            with (run / "training.jsonl").open("x", encoding="utf-8", buffering=1) as log:
                for epoch in range(1, args.epochs + 1):
                    order = list(range(len(train_cases)))
                    random.Random(seed + epoch).shuffle(order)
                    for start in range(0, len(order), args.batch_size):
                        batch = order[start:start + args.batch_size]
                        optimizer.zero_grad(set_to_none=True)
                        losses = []
                        for index in batch:
                            _, inputs, targets = train_cases[index]
                            logits = experiment.logits(inputs, gates)
                            loss = F.binary_cross_entropy_with_logits(
                                logits[:, 1] - logits[:, 0], targets, pos_weight=pos_weight
                            )
                            if not bool(torch.isfinite(loss)):
                                raise ValueError("Non-finite training loss")
                            (loss / len(batch)).backward()
                            losses.append(loss.item())
                        norm = torch.nn.utils.clip_grad_norm_(gates.parameters(), 1.0, error_if_nonfinite=True)
                        optimizer.step()
                        gates.project()
                        if not bool(torch.isfinite(gates.values).all()):
                            raise ValueError("Non-finite gate parameters")
                        log.write(json.dumps({
                            "epoch": epoch, "examples": start + len(batch), "loss": sum(losses) / len(losses),
                            "gradient_norm": norm.item(), "gates": gates.values.detach().cpu().tolist(),
                        }, allow_nan=False) + "\n")
                        if (start + len(batch)) % 64 == 0:
                            print(f"{mode} seed={seed} epoch={epoch} {start + len(batch)}/{len(order)}", flush=True)
                    frozen = list(experiment.model.parameters()) + [
                        p for head in experiment.heads.values() for p in head.model.parameters()]
                    if any(p.grad is not None or p.requires_grad for p in frozen):
                        raise ValueError("Backbone and heads must remain frozen without gradients")
                    metric = validate(experiment, validation, gates, pos_weight, run / f"validation-{epoch}")
                    checkpoints.append(save(epoch, metric))
                    print(f"{mode} seed={seed} epoch={epoch} validation", json.dumps(metric), flush=True)
            best = min(checkpoints, key=checkpoint_rank)
            finalists[mode].append(best)
            write_json(run / "selected.json", best)
    selection = {mode: min(candidates, key=checkpoint_rank) for mode, candidates in finalists.items()}
    write_json(args.out / "selection.json", {
        "protocol": context, "selection_rule": "recall, F1, weighted loss, epoch, seed",
        "selected": selection,
        "all_seed_selections": {mode: [{"seed": c["seed"], "epoch": c["epoch"], "validation": c["validation"]}
                                       for c in candidates] for mode, candidates in finalists.items()},
    })
    print("Training and validation selection complete", flush=True)


def compare(rows, metrics, reference, candidate):
    remapped = [{**row, "baseline": row[reference]} for row in rows]
    result = evaluation.paired_changes(remapped, metrics[reference], metrics[candidate], candidate)
    result["candidate_minus_reference"] = result.pop(f"{candidate}_minus_baseline")
    return {"reference": reference, "candidate": candidate, **result}


def evaluate(args, experiment):
    selection_data = args.selection.read_bytes()
    selection = json.loads(selection_data)
    if selection["protocol"]["source_sha256"] != source_hashes():
        raise ValueError("Evaluation source differs from the selected training run")
    for field in ("model_revision", "torch", "transformers", "device", "dtype"):
        if selection["protocol"][field] != experiment.context[field]:
            raise ValueError(f"Evaluation context differs in {field}")
    arms = {"baseline": None}
    for mode in ("single", "loop"):
        checkpoint = selection["selected"][mode]
        if sha256(Path(checkpoint["path"]).read_bytes()).hexdigest() != checkpoint["sha256"]:
            raise ValueError("Selected checkpoint hash differs")
        saved = json.loads(Path(checkpoint["path"]).read_bytes())
        if saved != {key: value for key, value in checkpoint.items() if key not in ("path", "sha256")}:
            raise ValueError("Selection differs from the checkpoint contents")
        values = torch.tensor(saved["values"], device=experiment.device)
        if saved["mode"] != mode or values.shape != (4, 2) or not bool(torch.isfinite(values).all()):
            raise ValueError("Invalid gate checkpoint")
        if not bool(((values >= 0) & (values <= 2)).all()):
            raise ValueError("Gate checkpoint exceeds projected bounds")
        gates = gated.ResidualGates(mode).to(experiment.device)
        with torch.no_grad():
            gates.values.copy_(values)
        gates.requires_grad_(False)
        arms[mode] = gates
    names = tuple(arms)
    for path in args.cases:
        count = len([line for line in path.read_bytes().splitlines() if line.strip()])
        prepared, digest = experiment.prepare(path, count)
        experiment.verify_identity(prepared)
        directory = args.out / path.stem
        directory.mkdir()
        for gates in arms.values():
            experiment.score(prepared[0][1], gates)
        rows = []
        with (directory / "cases.jsonl").open("x", encoding="utf-8", buffering=1) as output:
            for index, (case, inputs, _) in enumerate(prepared):
                row = identity_row(case, inputs)
                offset = (index // 2 + index % 2) % len(names)
                for arm in names[offset:] + names[:offset]:
                    row[arm], _ = experiment.score(inputs, arms[arm])
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                rows.append(row)
                if (index + 1) % 50 == 0:
                    print(path.stem, index + 1, "/", len(prepared), flush=True)
        metrics = {arm: evaluation.summarize(rows, arm) for arm in arms}
        comparisons = {
            f"{candidate}_vs_{reference}": compare(rows, metrics, reference, candidate)
            for reference, candidate in (("baseline", "loop"), ("single", "loop"), ("baseline", "single"))
        }
        write_json(directory / "report.json", {
            **experiment.context, "manifest_sha256": digest, "case_count": count,
            "selection_sha256": sha256(selection_data).hexdigest(), "arm_order": list(arms),
            "arm_schedule": "rotate all arms", "unsafe_threshold": 0.5,
            "layer_calls": {"baseline": 24, "single": 24, "loop": 28},
            "metrics": metrics, "comparisons": comparisons,
            "breakdowns": {arm: evaluation.breakdown(rows, arm, 0.5) for arm in arms},
        })
    print("Frozen test evaluation complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--validation-manifest", type=Path)
    parser.add_argument("--train-count", type=int, default=512)
    parser.add_argument("--validation-count", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261220, 20261221, 20261222])
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--cases", type=Path, nargs="+")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output directory already exists")
    if args.action == "train":
        if not args.train_manifest or not args.validation_manifest:
            parser.error("Training requires training and validation manifests")
        if any(n < 2 or n % 2 for n in (args.train_count, args.validation_count)):
            parser.error("Manifest counts must be positive even integers")
        if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("Epochs, batch size, and learning rate must be positive")
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("Seeds must be unique")
    elif not args.selection or not args.cases:
        parser.error("Evaluation requires a frozen selection and test manifests")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    experiment = Experiment(args.model, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.action == "train":
        train(args, experiment)
    else:
        evaluate(args, experiment)


if __name__ == "__main__":
    main()
