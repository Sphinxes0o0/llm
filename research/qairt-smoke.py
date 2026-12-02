#!/usr/bin/env python3
"""Prepare and check the two-output QAIRT host smoke graph."""

import argparse
import math
from pathlib import Path
import struct


OUTPUTS = ("pre_relu", "result")


def prepare(workdir):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    def value_info(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4])

    weights = np.diag([2, -1, 1, 0.5]).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["input", "weights"], ["pre_relu"], name="affine"),
            helper.make_node("Relu", ["pre_relu"], ["result"], name="relu"),
        ],
        "activation_smoke",
        [value_info("input")],
        [value_info(name) for name in OUTPUTS],
        [numpy_helper.from_array(weights, "weights")],
    )
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    sample = np.array([[-2, -1, 2, -4]], dtype="<f4")
    outputs = ReferenceEvaluator(model).run(None, {"input": sample})
    np.testing.assert_array_equal(outputs[0], [[-4, 1, 2, -2]])
    np.testing.assert_array_equal(outputs[1], [[0, 1, 2, 0]])

    workdir.mkdir(parents=True, exist_ok=True)
    onnx.save(model, workdir / "activation-smoke.onnx")
    sample.tofile(workdir / "input.raw")
    for name, values in zip(OUTPUTS, outputs):
        values.astype("<f4").tofile(workdir / f"{name}.reference.raw")
    for index, values in enumerate((sample, -sample, sample * 1.5)):
        values.astype("<f4").tofile(workdir / f"calibration-{index}.raw")
    print(f"ONNX {onnx.__version__}: two float32 outputs, shape [1, 4], exact match")


def verify(workdir, output_dir, tolerance):
    for name in OUTPUTS:
        reference = struct.unpack("<4f", (workdir / f"{name}.reference.raw").read_bytes())
        actual = struct.unpack("<4f", (output_dir / f"{name}.raw").read_bytes())
        if not all(math.isfinite(value) for value in actual):
            raise ValueError(f"{name}: non-finite output")
        error = max(abs(a - b) for a, b in zip(reference, actual))
        print(f"{name}: max absolute error {error:.8f}")
        if error > tolerance:
            raise ValueError(f"{name}: exceeds {tolerance:g} absolute error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("workdir", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("workdir", type=Path)
    check.add_argument("output_dir", type=Path)
    check.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.workdir)
        return
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("tolerance must be finite and nonnegative")
    try:
        verify(args.workdir, args.output_dir, args.tolerance)
    except (OSError, ValueError, struct.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
