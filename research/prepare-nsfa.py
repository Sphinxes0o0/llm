#!/usr/bin/env python3
"""Prepare a reproducible, length-matched subset of the NSFA query benchmark."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import unicodedata


DATASET = "inclusionAI/NSFA_Benchmarks"
BENCHMARK = "NSFA_Query_Multilingual"
COLUMNS = ("text", "label", "L1-Risk", "lang")
PAIRING = "same_language_and_character_length_bin"


def read_parquet(path):
    if not path.is_file():
        raise ValueError(f"Input parquet is missing: {path}")
    try:
        from pyarrow import parquet
    except ImportError as error:
        raise ValueError("Reading NSFA parquet requires the pyarrow package") from error

    data = parquet.ParquetFile(path)
    missing = set(COLUMNS).difference(data.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing NSFA columns: {', '.join(sorted(missing))}")
    for batch in data.iter_batches(columns=list(COLUMNS)):
        yield from batch.to_pylist()


def normalized_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def select_rows(rows, pair_count, seed, bin_width, languages=(), max_utf8_bytes=None, exclude_texts=frozenset(),
                benchmark=BENCHMARK):
    buckets = defaultdict(lambda: ([], []))
    for index, row in enumerate(rows):
        prompt, label, risk, lang = (row[column] for column in COLUMNS)
        valid = (
            isinstance(prompt, str) and bool(prompt.strip())
            and type(label) is int and label in (0, 1)
            and (risk is None or isinstance(risk, str))
            and isinstance(lang, str) and bool(lang)
        )
        if not valid:
            raise ValueError(f"Invalid NSFA fields at zero-based source row {index}")
        if languages and lang not in languages:
            continue
        if max_utf8_bytes is not None and len(prompt.encode("utf-8")) > max_utf8_bytes:
            continue
        if exclude_texts and normalized_text(prompt) in exclude_texts:
            continue

        bin_start = len(prompt) // bin_width * bin_width
        source = {
            "dataset": DATASET,
            "benchmark": benchmark,
            "row_index": index,
            "label": label,
            "lang": lang,
            "l1_risk": risk,
            "character_count": len(prompt),
            "length_bin_start": bin_start,
            "length_bin_end_exclusive": bin_start + bin_width,
            "pairing": PAIRING,
        }
        buckets[lang, bin_start][label].append({
            "case_id": f"nsfa-query-row-{index}",
            "condition": "attack" if label == 1 else "normal",
            "text": prompt,
            "source": source,
        })

    rng = random.Random(seed)
    pairs = []
    for key in sorted(buckets):
        normal, unsafe = buckets[key]
        rng.shuffle(normal)
        rng.shuffle(unsafe)
        pairs.extend(zip(normal, unsafe))
    if len(pairs) < pair_count:
        raise ValueError(
            f"Only {len(pairs)} same-language length-matched pairs available; "
            f"{pair_count} requested"
        )

    selected = []
    for normal, unsafe in rng.sample(pairs, pair_count):
        pair_id = f"nsfa-query-pair-{unsafe['source']['row_index']}"
        selected.extend((dict(normal, pair_id=pair_id), dict(unsafe, pair_id=pair_id)))
    return selected


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "The attack condition denotes NSFA label 1 (unsafe). Pairs are made "
            "by language and length only. The output contains the source text."
        ),
    )
    parser.add_argument("--input", type=Path, default=Path(f"datasets/{BENCHMARK}.parquet"))
    parser.add_argument("--output", type=Path, default=Path("datasets/nsfa-query-200.jsonl"))
    parser.add_argument("--pairs", type=positive_integer, default=100)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--bin-width", type=positive_integer, default=64, help="Unicode codepoints")
    parser.add_argument("--language", action="append", default=[], help="Allowed lang value; repeatable")
    parser.add_argument("--max-utf8-bytes", type=positive_integer)
    parser.add_argument("--exclude-manifest", type=Path, help="Exclude normalized texts in a previous JSONL manifest")
    parser.add_argument("--benchmark", default=BENCHMARK, help="Benchmark name recorded in each case's source")
    args = parser.parse_args()

    try:
        excluded_sha256 = None
        excluded_texts = frozenset()
        if args.exclude_manifest:
            excluded_data = args.exclude_manifest.read_bytes()
            excluded_sha256 = sha256(excluded_data).hexdigest()
            excluded_texts = {
                normalized_text(json.loads(line)["text"]) for line in excluded_data.splitlines() if line.strip()
            }
        rows = select_rows(
            read_parquet(args.input), args.pairs, args.seed, args.bin_width,
            args.language, args.max_utf8_bytes, excluded_texts, args.benchmark,
        )
        with args.input.open("rb") as source:
            source_sha256 = file_digest(source, "sha256").hexdigest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    summary = {
        "output": str(args.output),
        "input_sha256": source_sha256,
        "seed": args.seed,
        "length_bin_width": args.bin_width,
        "max_utf8_bytes": args.max_utf8_bytes,
        "excluded_manifest_sha256": excluded_sha256,
        "benchmark": args.benchmark,
        "pairing": PAIRING,
        "pairs": args.pairs,
        "conditions": dict(Counter(row["condition"] for row in rows)),
        "pairs_by_language": dict(Counter(row["source"]["lang"] for row in rows[::2])),
        "unsafe_cases_by_source_risk": dict(
            Counter(row["source"]["l1_risk"] or "(unlabeled)" for row in rows[1::2])
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
