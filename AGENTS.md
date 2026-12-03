# Repository Guidelines

## Project Structure

Start with [research/README.md](research/README.md). `research/` holds the Python experiment scripts, C++17 llama.cpp capture harness, QAIRT host Dockerfile, smoke checks, and experiment reports. SingProbe collects model activations, and SingGuard evaluates an independent safety classifier. Open `qairt-activation-viewer.html` to inspect NDJSON traces in a browser. `WORKLOG.md` records experiment results and decisions.

## Build and Run Locally

Run commands from the repository root.

- Follow the `clang++ -std=c++17` build in the [SingProbe capture guide](research/singprobe-gguf-capture.md) to link llama.cpp and ggml and produce `build/llama-activation-capture`. The guide also shows how to generate a trace for the viewer.
- Use the Python 3.12 `uv run` commands in the [SingGuard experiment guide](research/singguard-loop-transformer-research-topic.md) to prepare the NSFA sample and run the classifier comparison.
- Run `docker build --platform linux/arm64 -t llm-qairt-host:ubuntu24.04 - < research/qairt-host.Dockerfile` to build the QAIRT host image. Follow the [QAIRT setup guide](research/qairt-linux-setup.md) for SDK setup and conversion.

## Coding Style

Use four spaces in Python and C++, and two in the viewer's JavaScript. Follow existing naming patterns, including `snake_case` for Python and C++ functions, `camelCase` for JavaScript functions, and hyphenated names for new CLI scripts and research notes.

## Testing and Reproducibility

Run `python3 -m compileall -q research` for a syntax check. Use the smoke scripts in `research/` for behavior checks. For capture changes, verify the repeated-input control and import the resulting trace in the viewer. For SingGuard changes, start with `--count 2` and a fresh output directory before running the full comparison. Keep weights, datasets, SDKs, and raw outputs in ignored local paths such as `models/`, `datasets/`, and `runs/`.

## Work Log and Traceability

Update `WORKLOG.md` during work whenever a milestone completes, a decision changes, or an attempt fails. Before handoff or interruption, record progress, blockers, and the next command or recovery step.

Record the date, purpose, changes, decision rationale, validation results, reproducible commands, model/data revisions or hashes, configuration, device, and artifact paths as applicable. Identify the code commit used for each experiment and hash its inputs and outputs. Keep credentials out of logs.

## Commits and Pull Requests

Promptly commit each independently verified change or important decision with its log update. Use focused commits and imperative subjects such as “Record a disjoint 200-query SingGuard replication.” Record checkpoint commit IDs in subsequent logs or handoffs for reproduction, resumption, and rollback. In pull requests, summarize changes, validation and hardware limits, link relevant reports or issues, and attach screenshots for visible viewer changes.
