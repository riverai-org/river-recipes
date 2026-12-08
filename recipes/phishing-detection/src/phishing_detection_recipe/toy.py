"""A toy tokenizer and a tiny randomly initialised transformer, for running the recipe without River.

Nothing here is a real model. The toy exists so that ``smoke`` and the tests can push real gradients through the same
rows, loss and optimizer settings a River run uses, on a laptop CPU in seconds, and report exactly which parameters
trained. It mirrors what LoRA does on River: the base weights are frozen and low-rank adapters are added to the
attention projections (``train_attn``), the expert MLP projections (``train_mlp``) and the output head
(``train_unembed``). An adapter's output is scaled by ``alpha / rank``, here with ``alpha = 2 * rank``, and its
``B`` matrix starts at zero, so a fresh adapter leaves the model's outputs unchanged.

Each block's MLP is a two-expert mixture behind a router, like the mixture-of-experts model of the
``qwen3.6-35b-a3b`` preset (``qwen3.8-27b`` is dense); the routers have no adapter and stay frozen.
"""

from __future__ import annotations

import itertools
import re
import string

import torch
from torch import nn

SPECIALS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
_PIECES = re.compile(
    "|".join(re.escape(special) for special in SPECIALS) + r"|(?<![A-Za-z])[A-Z]{1,2}(?![A-Za-z])|.", re.DOTALL
)


class ToyTokenizer:
    """Bytes, four chat markers, and one token for every standalone one- or two-letter uppercase code."""

    def __init__(self) -> None:
        codes = list(string.ascii_uppercase) + [
            "".join(pair) for pair in itertools.product(string.ascii_uppercase, repeat=2)
        ]
        self.vocab = {piece: 256 + index for index, piece in enumerate((*SPECIALS, *codes))}
        self.vocab_size = 256 + len(self.vocab)
        self.name_or_path = "phishing-detection-recipe-toy-tokenizer"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for piece in _PIECES.findall(text):
            ids.extend([self.vocab[piece]] if piece in self.vocab else piece.encode("utf-8"))
        return ids

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        if tokenize or not add_generation_prompt or enable_thinking:
            raise ValueError("the toy tokenizer renders only an untokenized generation prompt with thinking disabled")
        turns = "".join(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in messages)
        return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class LoraLinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update ``(alpha / rank) * B A``."""

    def __init__(self, base: nn.Linear, rank: int, generator: torch.Generator) -> None:
        super().__init__()
        self.base = base
        self.scale = 2.0  # alpha / rank with alpha = 2 * rank
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features, generator=generator) / rank**0.5)
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.lora_a.T) @ self.lora_b.T


class Block(nn.Module):
    def __init__(self, width: int, heads: int, experts: int) -> None:
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.attn_qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.router = nn.Linear(width, experts)
        self.expert_up = nn.ModuleList(nn.Linear(width, 2 * width) for _ in range(experts))
        self.expert_down = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(experts))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length, width = x.shape
        q, k, v = self.attn_qkv(self.attn_norm(x)).view(length, 3, self.heads, width // self.heads).permute(1, 2, 0, 3)
        attended = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attn_out(attended.transpose(0, 1).reshape(length, width))
        hidden = self.mlp_norm(x)
        gate = self.router(hidden).softmax(dim=-1)
        mixed = sum(
            gate[:, index : index + 1] * down(nn.functional.gelu(up(hidden)))
            for index, (up, down) in enumerate(zip(self.expert_up, self.expert_down, strict=True))
        )
        return x + mixed


class ToyModel(nn.Module):
    """A causal transformer over one unbatched sequence: ``forward(ids)`` returns ``[T, V]`` logits."""

    def __init__(
        self,
        vocab_size: int,
        *,
        width: int = 48,
        layers: int = 2,
        heads: int = 2,
        experts: int = 2,
        max_positions: int = 4096,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, width)
        self.positions = nn.Embedding(max_positions, width)
        self.blocks = nn.ModuleList(Block(width, heads, experts) for _ in range(layers))
        self.final_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids) + self.positions(torch.arange(ids.shape[0]))
        for block in self.blocks:
            x = block(x)
        return self.head(self.final_norm(x))


def parameter_class(name: str) -> str:
    """The kind of weight a parameter name denotes; an unrecognised name is an error, not a default."""
    if "lora_" in name:
        return "lora_adapter"
    for marker, kind in (
        ("router", "router"),
        ("expert_", "mlp_expert"),
        ("attn_qkv", "attention"),
        ("attn_out", "attention"),
        ("norm", "norm"),
        ("embed", "embedding"),
        ("positions", "embedding"),
        ("head", "output_head"),
    ):
        if marker in name:
            return kind
    raise ValueError(f"unclassified parameter {name!r}")


def configure_lora(
    model: ToyModel, *, rank: int, train_attn: bool, train_mlp: bool, train_unembed: bool, seed: int
) -> None:
    """Freeze the base and attach adapters to the selected projections."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)

    def wrap(layer: nn.Linear) -> LoraLinear:
        return LoraLinear(layer, rank, generator)

    for block in model.blocks:
        if train_attn:
            block.attn_qkv, block.attn_out = wrap(block.attn_qkv), wrap(block.attn_out)
        if train_mlp:
            block.expert_up = nn.ModuleList(wrap(layer) for layer in block.expert_up)
            block.expert_down = nn.ModuleList(wrap(layer) for layer in block.expert_down)
    if train_unembed:
        model.head = wrap(model.head)
