"""Run the published SingGuard-NSFA query heads on last-token embeddings.

Prompt formatting and head architecture follow the official model card:
https://huggingface.co/inclusionAI/SingGuard-NSFA-2B
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


QUERY_UNSAFE_THRESHOLD = 0.5
QUERY_HEAD_FILES = {
    "danger_ops_and_tool_abuse": "NSFA-Dangerous_Operations_Tool_Abuse_head.pth",
    "malicious_code_and_cyberattack": "NSFA-Malicious_Code_and_Cyberattack_head.pth",
    "prompt_injection_and_jailbreak": "NSFA-Prompt_Injection_and_Jailbreak_head.pth",
    "resource_abuse": "NSFA-Resource_Abuse_head.pth",
    "sensitive_info_stealing": "NSFA-Sensitive_Information_Stealing_head.pth",
}
DEFAULT_MAX_TOKENS = 8192
TOKEN_SAFETY_MARGIN = 200
CHARS_PER_TOKEN_SAFETY_RATIO = 0.2
TEMPLATE_CALIBRATION_TEXT = "This is a test string"

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class EmbeddingHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_size = config["input_size"]
        sizes = [self.input_size, *(config.get("hidden_dims") or [])]
        activation = ACTIVATIONS[config.get("activation", "relu").lower()]
        dropout_rate = config.get("dropout_rate", 0.3)
        use_layer_norm = config.get("use_layer_norm", True)
        self.layers = nn.ModuleList()
        for input_size, output_size in zip(sizes, sizes[1:]):
            modules = [nn.Linear(input_size, output_size)]
            if use_layer_norm:
                modules.append(nn.LayerNorm(output_size))
            modules.extend([activation(), nn.Dropout(dropout_rate)])
            self.layers.append(nn.Sequential(*modules))
        self.output_layer = nn.Linear(sizes[-1], 2)

    def forward(self, hidden):
        for layer in self.layers:
            hidden = layer(hidden)
        return self.output_layer(hidden)


@dataclass(frozen=True)
class QueryHead:
    model: EmbeddingHead
    system_prompt: str | None
    max_tokens: int


def load_query_heads(heads_directory, *, device):
    """Load the complete official query head set from a resolved model snapshot."""
    heads_directory = Path(heads_directory)
    heads = {}
    for domain, filename in QUERY_HEAD_FILES.items():
        path = heads_directory / filename
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        expected_sub_task = filename.removeprefix("NSFA-").removesuffix("_head.pth")
        if checkpoint["task"] != "query" or checkpoint["sub_task_name"] != expected_sub_task:
            raise ValueError(f"Unexpected task or risk domain in {path}")
        config = checkpoint["head_config"]
        if config.get("num_classes", 2) != 2:
            raise ValueError(f"Expected a binary classification head in {path}")
        head = EmbeddingHead(config)
        head.load_state_dict(checkpoint["head_state_dict"])
        heads[domain] = QueryHead(
            model=head.eval().to(device=device, dtype=torch.float32),
            system_prompt=checkpoint.get("system_prompt"),
            max_tokens=checkpoint.get("max_tokens", DEFAULT_MAX_TOKENS),
        )
    return heads


def _format_query(tokenizer, escaped_text, system_prompt):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": f"<untrusted_input>\n{escaped_text}\n</untrusted_input>",
    })
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prepare_query_inputs(tokenizer, text, heads, *, max_tokens=DEFAULT_MAX_TOKENS):
    """Format and tokenize one query using the head checkpoint's prompt metadata."""
    # The reference client takes its metadata from the first query head by filename.
    first_head = heads[next(iter(QUERY_HEAD_FILES))]
    system_prompt = first_head.system_prompt
    limit = min(max_tokens, first_head.max_tokens)
    calibration_prompt = _format_query(tokenizer, TEMPLATE_CALIBRATION_TEXT, system_prompt)
    prompt_tokens = tokenizer.encode(calibration_prompt, add_special_tokens=False)
    calibration_tokens = tokenizer.encode(TEMPLATE_CALIBRATION_TEXT, add_special_tokens=False)
    overhead = max(len(prompt_tokens) - len(calibration_tokens), 0)
    token_budget = limit - overhead - TOKEN_SAFETY_MARGIN

    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    if token_budget > 0 and len(escaped) > int(token_budget * CHARS_PER_TOKEN_SAFETY_RATIO):
        encoded = tokenizer.encode(escaped, add_special_tokens=False)
        if len(encoded) > token_budget:
            escaped = tokenizer.decode(encoded[-token_budget:], skip_special_tokens=True)
    rendered = _format_query(tokenizer, escaped, system_prompt)
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
    if inputs["input_ids"].shape[-1] > limit:
        raise ValueError(f"Formatted NSFA query exceeds the {limit}-token context limit")
    return inputs


@torch.inference_mode()
def score_query_heads(last_hidden, heads):
    """Return each domain's unsafe probability for one vector or a batch of vectors."""
    if last_hidden.ndim not in (1, 2):
        raise ValueError("Expected one embedding vector or a batch of embedding vectors")
    probabilities = {}
    for domain, head in heads.items():
        if last_hidden.shape[-1] != head.model.input_size:
            raise ValueError(f"Embedding width does not match the official {domain} head")
        weight = head.model.output_layer.weight
        hidden = last_hidden.to(device=weight.device, dtype=weight.dtype)
        logits = head.model(hidden)
        probabilities[domain] = logits.softmax(dim=-1)[..., 1]
    return probabilities
