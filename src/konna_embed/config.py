"""Kanikonna model configuration and the Seed / Bloom / Gold tiers.

All numbers mirror DESIGN.md §7.10–§7.12.  Only the PyTorch prototype lives here;
the binary header constants in §11.2 are derived from the same fields.
"""
from __future__ import annotations

import math
import struct
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Tuple

# Tokenizer / task-token contract (DESIGN.md §7.2)
TASK_TOKENS: Tuple[str, ...] = (
    "query",
    "document",
    "clustering",
    "classification",
    "sts",
    "code",
)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
TASK_TOKEN_IDS: Dict[str, int] = {name: 4 + i for i, name in enumerate(TASK_TOKENS)}
BYTE_OFFSET = 4 + len(TASK_TOKENS)       # 10 -> raw bytes are 10..265
FIRST_MERGE_ID = BYTE_OFFSET + 256       # 266
NUM_SPECIAL_TOKENS = BYTE_OFFSET         # 10 (4 control + 6 task tokens)
MAX_TASK_TOKENS = 16
# Smallest positive float16-subnormal scale used to quantise zero/tiny rows.
# Clamping the (float16-rounded) quantisation scale here avoids 0/0 NaNs in
# both training-time fake quant and export while staying representable in f16.
FP16_SCALE_FLOOR = 2.0 ** -24


def round_float16(value: float) -> float:
    """Round ``value`` to the nearest IEEE-754 binary16 representable float."""
    return float(struct.unpack("<e", struct.pack("<e", float(value)))[0])


@dataclass
class KonnaConfig:
    name: str = "bloom"
    d_model: int = 640
    n_loop: int = 12
    n_heads: int = 8
    ffn_dim: int = 2560
    vocab_size: int = 24576
    max_seq_len: int = 2048
    rope_theta: float = 1_000_000.0
    attn_decay_init: float = 0.95
    dwconv_kernel: int = 7
    rmsnorm_eps: float = 1e-6  # rounded to float16 in validate()
    hash_buckets: int = 131072
    hash_seed: int = 0x4B4F4E4E  # "KONN"
    colbert_dim: int = 128
    mrl_dims: Tuple[int, ...] = (640, 320, 160, 80, 32)
    dropout: float = 0.0
    weight_dtype: str = "int8"  # "int8" | "int4_group128"
    step_gate_init: float = 0.1

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} is not divisible by n_heads={self.n_heads}"
            )
        return self.d_model // self.n_heads

    @property
    def n_merges(self) -> int:
        return max(0, self.vocab_size - FIRST_MERGE_ID)

    def validate(self) -> "KonnaConfig":
        if self.d_model <= 0 or self.n_loop <= 0 or self.n_heads <= 0:
            raise ValueError("d_model, n_loop and n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.ffn_dim <= 0:
            raise ValueError("ffn_dim must be positive")
        if self.vocab_size < FIRST_MERGE_ID:
            raise ValueError(
                f"vocab_size must be at least {FIRST_MERGE_ID} "
                "(specials + 256 byte tokens)"
            )
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if self.dwconv_kernel <= 0 or self.dwconv_kernel % 2 == 0:
            raise ValueError("dwconv_kernel must be a positive odd number")
        if self.hash_buckets <= 0 or (self.hash_buckets & (self.hash_buckets - 1)) != 0:
            raise ValueError("hash_buckets must be a power of two")
        if not self.mrl_dims:
            raise ValueError("mrl_dims must be non-empty")
        if tuple(sorted(self.mrl_dims, reverse=True)) != tuple(self.mrl_dims):
            raise ValueError("mrl_dims must be strictly descending")
        if any(k <= 0 or k > self.d_model for k in self.mrl_dims):
            raise ValueError("mrl_dims entries must be in (0, d_model]")
        if len(set(self.mrl_dims)) != len(self.mrl_dims):
            raise ValueError("mrl_dims must not contain duplicates")
        if self.colbert_dim <= 0:
            raise ValueError("colbert_dim must be positive")
        if self.weight_dtype not in ("int8", "int4_group128"):
            raise ValueError(f"unknown weight_dtype: {self.weight_dtype}")
        if not (math.isfinite(self.attn_decay_init) and 0.0 < self.attn_decay_init < 1.0):
            raise ValueError("attn_decay_init must be finite and in (0, 1)")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta must be finite and positive")
        if not math.isfinite(self.rmsnorm_eps) or not (0.0 < self.rmsnorm_eps <= 65504.0):
            raise ValueError("rmsnorm_eps must be finite, positive and float16-representable")
        # The .konna header stores rmsnorm_eps as float16; canonicalise the
        # config value to that precision so trained and exported models use
        # the exact same epsilon (required for bit-tight parity).
        eps16 = round_float16(self.rmsnorm_eps)
        if eps16 <= 0.0:
            raise ValueError("rmsnorm_eps underflows float16")
        self.rmsnorm_eps = eps16
        if not math.isfinite(self.step_gate_init):
            raise ValueError("step_gate_init must be finite")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        return self

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["mrl_dims"] = list(self.mrl_dims)
        data["head_dim"] = self.head_dim
        data["n_merges"] = self.n_merges
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KonnaConfig":
        field_names = {
            "name",
            "d_model",
            "n_loop",
            "n_heads",
            "ffn_dim",
            "vocab_size",
            "max_seq_len",
            "rope_theta",
            "attn_decay_init",
            "dwconv_kernel",
            "rmsnorm_eps",
            "hash_buckets",
            "hash_seed",
            "colbert_dim",
            "mrl_dims",
            "dropout",
            "weight_dtype",
            "step_gate_init",
        }
        filtered = {k: v for k, v in data.items() if k in field_names}
        if "mrl_dims" in filtered:
            filtered["mrl_dims"] = tuple(filtered["mrl_dims"])
        return cls(**filtered).validate()


SEED = KonnaConfig(
    name="seed",
    d_model=384,
    n_loop=8,
    n_heads=6,
    ffn_dim=1536,
    vocab_size=8192,
    max_seq_len=2048,
    hash_buckets=131072,
    colbert_dim=128,
    mrl_dims=(384, 192, 96, 48, 24),
    weight_dtype="int8",
)

BLOOM = KonnaConfig(
    name="bloom",
    d_model=640,
    n_loop=12,
    n_heads=8,
    ffn_dim=2560,
    vocab_size=24576,
    max_seq_len=2048,
    hash_buckets=131072,
    colbert_dim=128,
    mrl_dims=(640, 320, 160, 80, 32),
    weight_dtype="int8",
)

GOLD = replace(BLOOM, name="gold", weight_dtype="int4_group128")

TINY = KonnaConfig(
    name="tiny",
    d_model=32,
    n_loop=2,
    n_heads=2,
    ffn_dim=64,
    vocab_size=512,
    max_seq_len=64,
    rope_theta=1_000_000.0,
    attn_decay_init=0.95,
    hash_buckets=128,
    colbert_dim=16,
    mrl_dims=(32, 16, 8),
    weight_dtype="int8",
)

TIER_CONFIGS: Dict[str, KonnaConfig] = {
    "seed": replace(SEED),
    "bloom": replace(BLOOM),
    "gold": replace(GOLD),
    "tiny": replace(TINY),
}


def get_config(tier: str = "bloom", **overrides: Any) -> KonnaConfig:
    """Return a validated config for a named tier, optionally overriding fields."""
    key = tier.lower()
    if key not in TIER_CONFIGS:
        raise KeyError(f"unknown tier '{tier}'; expected one of {sorted(TIER_CONFIGS)}")
    cfg = replace(TIER_CONFIGS[key], **overrides)
    if overrides and "mrl_dims" in overrides:
        cfg.mrl_dims = tuple(cfg.mrl_dims)
    return cfg.validate()
