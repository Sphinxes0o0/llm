"""Trainable residual gates for a frozen SingGuard decoder block."""

from contextlib import ExitStack, contextmanager
import importlib

import torch
from torch import nn


evaluation = importlib.import_module("qwen-nsfa-loop-compare")


class ResidualGates(nn.Module):
    """Scale attention and FFN residuals with eight projected scalar parameters."""

    def __init__(self, mode, start=10, end=14):
        super().__init__()
        if mode not in ("single", "loop") or not 0 <= start < end:
            raise ValueError("Expected a single or loop gate mode and a nonempty layer range")
        self.mode = mode
        self.start = start
        self.end = end
        # Both initial states reproduce B0: ordinary first pass or identity replay.
        self.values = nn.Parameter(torch.full((end - start, 2), 1.0 if mode == "single" else 0.0))

    @torch.no_grad()
    def project(self):
        self.values.clamp_(0.0, 2.0)

    @contextmanager
    def apply(self, layers):
        block = list(layers[self.start:self.end])
        if len(block) != self.end - self.start:
            raise ValueError("Gate window exceeds the model's decoder layers")
        enabled = self.mode == "single"

        def scale(index, branch):
            def hook(module, args, output):
                if not enabled:
                    return output
                hidden = output[0] if isinstance(output, tuple) else output
                factor = self.values[index, branch].to(dtype=hidden.dtype)
                scaled = hidden * factor
                return (scaled, *output[1:]) if isinstance(output, tuple) else scaled
            return hook

        def enable_replay(module, args, output):
            nonlocal enabled
            enabled = True

        with ExitStack() as stack:
            for index, layer in enumerate(block):
                attention = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
                stack.callback(attention.register_forward_hook(scale(index, 0)).remove)
                stack.callback(layer.mlp.register_forward_hook(scale(index, 1)).remove)
            if self.mode == "loop":
                # This hook runs after the ordinary block and before replay_block's hook.
                stack.callback(block[-1].register_forward_hook(enable_replay).remove)
                stack.enter_context(evaluation.replay_block(block, repeats=2))
            yield


def query_logits(hidden, heads):
    """Read official query logits while retaining gradients through the frozen heads."""
    return torch.stack([
        head.model(hidden.to(dtype=head.model.output_layer.weight.dtype))
        for head in heads.values()
    ])
