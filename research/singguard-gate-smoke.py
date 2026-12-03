#!/usr/bin/env python3
"""Check nonzero residual gates, gradients, and hook cleanup without model weights."""

import importlib

import torch
from torch import nn


ResidualGates = importlib.import_module("singguard-gated").ResidualGates


class Attention(nn.Module):
    def __init__(self, index, as_tuple):
        super().__init__()
        self.index = index
        self.as_tuple = as_tuple

    def forward(self, hidden):
        value = (self.index + 1) * 0.1 * hidden + 0.03
        return (value, None) if self.as_tuple else value


class FeedForward(nn.Module):
    def forward(self, hidden):
        return torch.tanh(hidden) * 0.2


class Layer(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.layer_type = "linear_attention" if index % 2 == 0 else "full_attention"
        if self.layer_type == "linear_attention":
            self.linear_attn = Attention(index, False)
        else:
            self.self_attn = Attention(index, True)
        self.mlp = FeedForward()
        self.calls = 0

    def forward(self, hidden, *, use_cache=False):
        self.calls += 1
        attention = self.linear_attn if self.layer_type == "linear_attention" else self.self_attn
        branch = attention(hidden)
        hidden = hidden + (branch[0] if isinstance(branch, tuple) else branch)
        return hidden + self.mlp(hidden)


def explicit(hidden, values, mode):
    schedules = (torch.ones_like(values), values) if mode == "loop" else (values,)
    for schedule in schedules:
        for index in range(4):
            hidden = hidden + schedule[index, 0] * ((index + 1) * 0.1 * hidden + 0.03)
            hidden = hidden + schedule[index, 1] * torch.tanh(hidden) * 0.2
    return hidden


def assert_clean(layers):
    assert all(not module._forward_hooks and not module._forward_pre_hooks
               for layer in layers for module in layer.modules())


def main():
    hidden = torch.tensor([0.1, -0.2, 0.4], dtype=torch.float64)
    for mode in ("single", "loop"):
        layers = nn.ModuleList(Layer(index) for index in range(4))
        gates = ResidualGates(mode, 0, 4).double()
        with torch.no_grad():
            gates.values.copy_(torch.tensor([[0.2, 0.5], [0.8, 0.3], [1.1, 0.4], [0.7, 1.2]]))
        with gates.apply(layers):
            output = hidden
            for layer in layers:
                output = layer(output, use_cache=False)
        expected = explicit(hidden, gates.values, mode)
        torch.testing.assert_close(output, expected, rtol=1e-12, atol=1e-12)
        gradient, = torch.autograd.grad(output.square().sum(), gates.values)
        finite_difference = torch.zeros_like(gates.values)
        epsilon = 1e-5
        for index in range(4):
            for branch in range(2):
                plus = gates.values.detach().clone()
                minus = plus.clone()
                plus[index, branch] += epsilon
                minus[index, branch] -= epsilon
                finite_difference[index, branch] = (
                    explicit(hidden, plus, mode).square().sum() - explicit(hidden, minus, mode).square().sum()
                ) / (2 * epsilon)
        torch.testing.assert_close(gradient, finite_difference, rtol=1e-8, atol=1e-8)
        assert all(layer.calls == (2 if mode == "loop" else 1) for layer in layers)
        assert_clean(layers)
        try:
            with gates.apply(layers):
                raise RuntimeError("intentional failure")
        except RuntimeError as error:
            assert str(error) == "intentional failure"
        assert_clean(layers)
        if mode == "loop":
            try:
                with gates.apply(layers):
                    layers[0](hidden, use_cache=True)
            except RuntimeError as error:
                assert "use_cache=False" in str(error)
            else:
                raise AssertionError("Cached replay was accepted")
            assert_clean(layers)
        print(mode, "output, finite-difference gradient, execution count, and cleanup passed")


if __name__ == "__main__":
    main()
