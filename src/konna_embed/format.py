"""`.konna` binary container (DESIGN.md §11.2) and weight quantisation helpers.

The format is little-endian and consists of a 96-byte header followed by ten
16-byte-aligned blobs in fixed order.  This module is the canonical Python
implementation of the serialiser/deserialiser; it deliberately contains no C
inference runtime.

Resolved format details (also recorded in NOTES.md):

* Header is the natural C layout (96 bytes): 4 zero padding bytes appear after
  ``flags`` so ``file_size`` is 8-byte aligned.  ``reserved[0]`` stores
  ``dwconv_kernel`` and ``reserved[1:3]`` stores ``rmsnorm_eps`` as float16.
* Blob 1 (embedding) uses the tier weight dtype (INT8 per-row or INT4 group128).
* Blob 2 is concatenated fixed-order quantised block matrices followed by
  float32 norm gains and decay_raw.  See ``BLOCK_MATRIX_SPECS``.
* Blobs 4 (sparse hash weights) and 5 (W_lex) are INT8 + one float16 per-tensor
  scale appended after the data.
* Blob 6 (ColBERT projection) is always INT8 per-row + float16 row scales.
* Blob 7 is float16 QAT alpha; blob 8 is ``uint32 n_merges`` followed by
  ``(uint32 left, uint32 right)`` pairs in rank order (new id = 266 + rank),
  replacing the underspecified uint8-rank line in DESIGN.md §11.2 for
  vocabularies with more than 255 merges.
* Blob 9 is ``uint32 n_special`` followed by special/task ids; blob 10 is
  three float32 fusion weights.
"""
from __future__ import annotations

import ctypes
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .config import (
    BOS_ID,
    EOS_ID,
    FIRST_MERGE_ID,
    FP16_SCALE_FLOOR,
    PAD_ID,
    TASK_TOKEN_IDS,
    TASK_TOKENS,
    UNK_ID,
    KonnaConfig,
    round_float16,
)
from .tokenizer import ByteBPETokenizer

MAGIC = b"NEMB"
FORMAT_VERSION = 1
HEADER_SIZE = 96
ALIGNMENT = 16
NUM_MRL_LEVELS = 5
INT4_GROUP_SIZE = 128

FLAG_INT8_WEIGHTS = 1 << 0
FLAG_INT4_GROUP128 = 1 << 1
FLAG_BINARY_VEC = 1 << 2

WEIGHT_DTYPE_TO_CODE = {"int8": 0, "int4_group128": 1}
CODE_TO_WEIGHT_DTYPE = {0: "int8", 1: "int4_group128"}

# Header struct: 4s magic, 3x uint32 (version, flags, pad), uint64 file_size,
# 8 uint32 dims, 2 float32, 2 uint32, 5 uint32 mrl, uint8 dtype, 3 reserved.
_HEADER_STRUCT = struct.Struct("<4sIIIQIIIIIIIIffII5IB3s")
assert _HEADER_STRUCT.size == HEADER_SIZE

DEFAULT_FUSION_WEIGHTS = (0.5, 0.2, 0.3)


def align_up(offset: int, alignment: int = ALIGNMENT) -> int:
    return (offset + alignment - 1) // alignment * alignment


def _validate_mrl_levels(levels: Sequence[int], d_model: int) -> None:
    """Validate canonical MRL header layout: positive descending then zeros."""
    seen_zero = False
    prev = None
    for value in levels:
        k = int(value)
        if k < 0:
            raise ValueError("mrl_levels entries must be non-negative")
        if k == 0:
            seen_zero = True
            continue
        if seen_zero:
            raise ValueError("non-zero mrl_levels must precede zero padding")
        if k > d_model:
            raise ValueError(f"mrl level {k} exceeds d_model {d_model}")
        if prev is not None and k >= prev:
            raise ValueError("non-zero mrl_levels must be strictly descending")
        prev = k


# ------------------------------------------------------------------ header
@dataclass
class KonnaHeader:
    version: int = FORMAT_VERSION
    flags: int = FLAG_INT8_WEIGHTS | FLAG_BINARY_VEC
    file_size: int = 0
    vocab_size: int = 24576
    d_model: int = 640
    n_loop: int = 12
    n_heads: int = 8
    ffn_dim: int = 2560
    max_seq: int = 2048
    hash_buckets: int = 131072
    colbert_dim: int = 128
    rope_theta: float = 1_000_000.0
    attn_decay_init: float = 0.95
    n_task_tokens: int = len(TASK_TOKENS)
    hash_seed: int = 0x4B4F4E4E
    mrl_levels: Tuple[int, ...] = (640, 320, 160, 80, 32)
    weight_dtype: str = "int8"
    dwconv_kernel: int = 7
    rmsnorm_eps: float = 1e-6

    @classmethod
    def from_config(
        cls,
        config: KonnaConfig,
        *,
        file_size: int = 0,
        weight_dtype: Optional[str] = None,
    ) -> "KonnaHeader":
        config.validate()
        dtype = weight_dtype or config.weight_dtype
        if dtype not in WEIGHT_DTYPE_TO_CODE:
            raise ValueError(f"unsupported weight_dtype: {dtype}")
        levels = list(config.mrl_dims)
        if len(levels) > NUM_MRL_LEVELS:
            raise ValueError(
                f"header supports at most {NUM_MRL_LEVELS} MRL levels; "
                f"got {len(levels)}"
            )
        while len(levels) < NUM_MRL_LEVELS:
            levels.append(0)
        flags = 0
        if dtype == "int8":
            flags |= FLAG_INT8_WEIGHTS
        else:
            flags |= FLAG_INT4_GROUP128
        flags |= FLAG_BINARY_VEC
        if not (0 < config.dwconv_kernel < 256):
            raise ValueError("dwconv_kernel must fit in uint8 for export")
        return cls(
            version=FORMAT_VERSION,
            flags=flags,
            file_size=file_size,
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            n_loop=config.n_loop,
            n_heads=config.n_heads,
            ffn_dim=config.ffn_dim,
            max_seq=config.max_seq_len,
            hash_buckets=config.hash_buckets,
            colbert_dim=config.colbert_dim,
            rope_theta=float(config.rope_theta),
            attn_decay_init=float(config.attn_decay_init),
            n_task_tokens=len(TASK_TOKENS),
            hash_seed=int(config.hash_seed) & 0xFFFFFFFF,
            mrl_levels=tuple(int(x) for x in levels),
            weight_dtype=dtype,
            dwconv_kernel=int(config.dwconv_kernel),
            rmsnorm_eps=float(config.rmsnorm_eps),
        )

    def pack(self) -> bytes:
        if self.version != FORMAT_VERSION:
            raise ValueError(f"unsupported .konna version {self.version}")
        if self.weight_dtype not in WEIGHT_DTYPE_TO_CODE:
            raise ValueError(f"unsupported weight_dtype {self.weight_dtype}")
        if int(self.flags) < 0 or int(self.flags) > 0xFFFFFFFF:
            raise ValueError(f"header flags out of uint32 range: {self.flags}")
        flags = int(self.flags)
        if flags & ~0x7:
            raise ValueError(f"unknown .konna header flags 0x{flags:x}")
        expected_flag = (
            FLAG_INT8_WEIGHTS
            if self.weight_dtype == "int8"
            else FLAG_INT4_GROUP128
        )
        other_flag = (
            FLAG_INT4_GROUP128
            if self.weight_dtype == "int8"
            else FLAG_INT8_WEIGHTS
        )
        if not (flags & expected_flag):
            raise ValueError(f"weight_dtype={self.weight_dtype} flag not set")
        if flags & other_flag:
            raise ValueError(
                f"weight_dtype={self.weight_dtype} has conflicting weight flag"
            )
        if not (0 <= int(self.file_size) <= 0xFFFFFFFFFFFFFFFF):
            raise ValueError("file_size out of uint64 range")
        code = WEIGHT_DTYPE_TO_CODE[self.weight_dtype]
        levels = [int(x) for x in self.mrl_levels]
        if len(levels) != NUM_MRL_LEVELS:
            raise ValueError(f"mrl_levels must have {NUM_MRL_LEVELS} entries")
        _validate_mrl_levels(levels, int(self.d_model))
        if not (0 < int(self.dwconv_kernel) < 256):
            raise ValueError("dwconv_kernel must be in 1..255")
        if int(self.dwconv_kernel) % 2 == 0:
            raise ValueError("dwconv_kernel must be odd")
        if not math.isfinite(float(self.rmsnorm_eps)) or not (
            0.0 < float(self.rmsnorm_eps) <= 65504.0
        ):
            raise ValueError("rmsnorm_eps must be finite and float16-positive")
        if not math.isfinite(float(self.rope_theta)) or float(self.rope_theta) <= 0:
            raise ValueError("rope_theta must be finite and positive")
        if not (
            math.isfinite(float(self.attn_decay_init))
            and 0.0 < float(self.attn_decay_init) < 1.0
        ):
            raise ValueError("attn_decay_init must be finite and in (0, 1)")
        if int(self.n_task_tokens) < 0 or int(self.n_task_tokens) > len(TASK_TOKENS):
            raise ValueError("n_task_tokens exceeds supported task tokens")
        # Validate the dimensions through the same rules as the model config.
        self.to_konna_config()
        eps_bytes = struct.pack("<e", float(self.rmsnorm_eps))
        if len(eps_bytes) != 2:
            raise ValueError("unexpected float16 size")
        reserved = bytes([int(self.dwconv_kernel)]) + eps_bytes
        return _HEADER_STRUCT.pack(
            MAGIC,
            int(self.version),
            flags,
            0,  # natural-alignment padding
            int(self.file_size),
            int(self.vocab_size),
            int(self.d_model),
            int(self.n_loop),
            int(self.n_heads),
            int(self.ffn_dim),
            int(self.max_seq),
            int(self.hash_buckets),
            int(self.colbert_dim),
            float(self.rope_theta),
            float(self.attn_decay_init),
            int(self.n_task_tokens),
            int(self.hash_seed) & 0xFFFFFFFF,
            *levels,
            code,
            reserved,
        )

    @classmethod
    def unpack(cls, data: bytes) -> "KonnaHeader":
        if len(data) < HEADER_SIZE:
            raise ValueError(
                f"truncated .konna header: {len(data)} bytes < {HEADER_SIZE}"
            )
        unpacked = _HEADER_STRUCT.unpack_from(data, 0)
        magic = unpacked[0]
        if magic != MAGIC:
            raise ValueError(f"bad .konna magic {magic!r}; expected {MAGIC!r}")
        (
            _magic,
            version,
            flags,
            _pad,
            file_size,
            vocab_size,
            d_model,
            n_loop,
            n_heads,
            ffn_dim,
            max_seq,
            hash_buckets,
            colbert_dim,
            rope_theta,
            attn_decay_init,
            n_task_tokens,
            hash_seed,
            *rest,
        ) = unpacked
        levels = tuple(int(x) for x in rest[:NUM_MRL_LEVELS])
        dtype_code = int(rest[NUM_MRL_LEVELS])
        reserved = bytes(rest[NUM_MRL_LEVELS + 1])
        if version != FORMAT_VERSION:
            raise ValueError(
                f"unsupported .konna version {version}; expected {FORMAT_VERSION}"
            )
        if dtype_code not in CODE_TO_WEIGHT_DTYPE:
            raise ValueError(f"unknown weight_dtype code {dtype_code}")
        weight_dtype = CODE_TO_WEIGHT_DTYPE[dtype_code]
        if flags & ~0x7:
            raise ValueError(f"unknown .konna header flags 0x{flags:x}")
        if weight_dtype == "int8" and not (flags & FLAG_INT8_WEIGHTS):
            raise ValueError("weight_dtype=int8 but INT8 flag not set")
        if weight_dtype == "int8" and (flags & FLAG_INT4_GROUP128):
            raise ValueError("weight_dtype=int8 but INT4 flag is set")
        if weight_dtype == "int4_group128" and not (flags & FLAG_INT4_GROUP128):
            raise ValueError("weight_dtype=int4_group128 but INT4 flag not set")
        if weight_dtype == "int4_group128" and (flags & FLAG_INT8_WEIGHTS):
            raise ValueError("weight_dtype=int4_group128 but INT8 flag is set")
        if n_task_tokens > len(TASK_TOKENS):
            raise ValueError(
                f"n_task_tokens={n_task_tokens} exceeds supported task tokens "
                f"({len(TASK_TOKENS)})"
            )
        if colbert_dim <= 0:
            raise ValueError("colbert_dim must be positive in header")
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("invalid d_model / n_heads in header")
        if n_loop <= 0 or ffn_dim <= 0 or max_seq <= 0:
            raise ValueError("invalid n_loop / ffn_dim / max_seq in header")
        if vocab_size < FIRST_MERGE_ID:
            raise ValueError("vocab_size below special+byte token floor in header")
        if hash_buckets <= 0 or (hash_buckets & (hash_buckets - 1)) != 0:
            raise ValueError("hash_buckets must be a positive power of two")
        if not (
            math.isfinite(float(rope_theta)) and float(rope_theta) > 0.0
        ):
            raise ValueError("rope_theta must be finite and positive in header")
        if not (
            math.isfinite(float(attn_decay_init))
            and 0.0 < float(attn_decay_init) < 1.0
        ):
            raise ValueError("attn_decay_init must be finite and in (0, 1)")
        if _pad != 0:
            raise ValueError("non-zero header padding is not valid in v1")
        _validate_mrl_levels(levels, d_model)
        dwconv_kernel = int(reserved[0]) if reserved[0] != 0 else 7
        if dwconv_kernel <= 0 or dwconv_kernel % 2 == 0:
            raise ValueError("invalid dwconv_kernel in header")
        try:
            rmsnorm_eps = float(struct.unpack("<e", reserved[1:3])[0])
        except Exception as exc:
            raise ValueError("invalid rmsnorm_eps encoding in header") from exc
        if rmsnorm_eps == 0.0:
            # Legacy zeroed reserved bytes -> documented default.
            rmsnorm_eps = round_float16(1e-6)
        if not math.isfinite(rmsnorm_eps) or rmsnorm_eps <= 0.0:
            raise ValueError("invalid rmsnorm_eps in header")
        header = cls(
            version=version,
            flags=flags,
            file_size=file_size,
            vocab_size=vocab_size,
            d_model=d_model,
            n_loop=n_loop,
            n_heads=n_heads,
            ffn_dim=ffn_dim,
            max_seq=max_seq,
            hash_buckets=hash_buckets,
            colbert_dim=colbert_dim,
            rope_theta=rope_theta,
            attn_decay_init=attn_decay_init,
            n_task_tokens=n_task_tokens,
            hash_seed=hash_seed,
            mrl_levels=levels,
            weight_dtype=weight_dtype,
            dwconv_kernel=dwconv_kernel,
            rmsnorm_eps=rmsnorm_eps,
        )
        header.to_konna_config()  # runs full KonnaConfig validation
        return header

    def to_konna_config(self) -> KonnaConfig:
        mrl_dims = tuple(k for k in self.mrl_levels if k > 0)
        cfg = KonnaConfig(
            name=f"konna-{self.weight_dtype}",
            d_model=self.d_model,
            n_loop=self.n_loop,
            n_heads=self.n_heads,
            ffn_dim=self.ffn_dim,
            vocab_size=self.vocab_size,
            max_seq_len=self.max_seq,
            rope_theta=float(self.rope_theta),
            attn_decay_init=float(self.attn_decay_init),
            dwconv_kernel=int(self.dwconv_kernel),
            rmsnorm_eps=float(self.rmsnorm_eps),
            hash_buckets=self.hash_buckets,
            hash_seed=int(self.hash_seed),
            colbert_dim=self.colbert_dim,
            mrl_dims=mrl_dims,
            weight_dtype=self.weight_dtype,
        )
        return cfg.validate()


# -------------------------------------------------------- byte/tensor helpers
def _require_torch():
    try:
        import torch  # lazy import keeps header/tokenizer parsing torch-free
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PyTorch is required for .konna tensor export/load; "
            "install torch on the training/export machine"
        ) from exc
    return torch


def tensor_to_bytes(tensor, dtype) -> bytes:
    _require_torch()
    t = tensor.detach().cpu().contiguous()
    if t.dtype != dtype:
        t = t.to(dtype).contiguous()
    if t.numel() == 0:
        return b""
    return ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())


def bytes_to_tensor(data: bytes, dtype, shape: Sequence[int]):
    torch = _require_torch()
    if not data:
        return torch.empty(tuple(shape), dtype=dtype)
    t = torch.frombuffer(bytearray(data), dtype=dtype).clone()
    numel = 1
    for dim in shape:
        numel *= int(dim)
    if t.numel() != numel:
        raise ValueError(f"blob has {t.numel()} elements; expected {numel}")
    return t.reshape(tuple(shape))


def _fp16_round_torch(x):
    torch = _require_torch()
    return x.to(torch.float16).to(x.dtype)


def _fp16_scale_torch(x):
    return _fp16_round_torch(x).clamp_min(FP16_SCALE_FLOOR)


# ------------------------------------------------------ matrix quantisation
def matrix_group_count(cols: int, group_size: int = INT4_GROUP_SIZE) -> int:
    return (int(cols) + group_size - 1) // group_size


def matrix_payload_size(rows: int, cols: int, weight_dtype: str) -> int:
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0:
        raise ValueError("matrix dimensions must be positive")
    n = rows * cols
    if weight_dtype == "int8":
        return n + 2 * rows
    if weight_dtype == "int4_group128":
        groups = matrix_group_count(cols)
        padded_cols = groups * INT4_GROUP_SIZE
        return rows * (padded_cols // 2) + 2 * rows * groups
    raise ValueError(f"unsupported weight dtype {weight_dtype}")


def encode_matrix(weight, weight_dtype: str) -> bytes:
    """Quantise a 2-D tensor and encode as data bytes followed by scales."""
    torch = _require_torch()
    if weight.dim() != 2:
        raise ValueError(f"expected 2-D weight, got shape {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    w = weight.detach().float().cpu()
    if weight_dtype == "int8":
        scale = _fp16_scale_torch(
            (w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0).detach()
        )
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0).to(torch.int8)
        scales = scale.reshape(rows).to(torch.float16)
        return tensor_to_bytes(q, torch.int8) + tensor_to_bytes(
            scales, torch.float16
        )
    if weight_dtype == "int4_group128":
        groups = matrix_group_count(cols)
        padded_cols = groups * INT4_GROUP_SIZE
        flat = w
        if padded_cols != cols:
            flat = torch.cat(
                [flat, flat.new_zeros((rows, padded_cols - cols))], dim=1
            )
        grouped = flat.reshape(rows, groups, INT4_GROUP_SIZE)
        scale = _fp16_scale_torch(
            (grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0).detach()
        )
        q = torch.clamp(torch.round(grouped / scale), -7.0, 7.0).to(torch.int8)
        nibbles = q.reshape(rows, padded_cols).to(torch.int16) & 0x0F
        packed = (
            nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
        ).to(torch.uint8)
        scales = scale.reshape(rows, groups).to(torch.float16)
        return tensor_to_bytes(packed, torch.uint8) + tensor_to_bytes(
            scales, torch.float16
        )
    raise ValueError(f"unsupported weight dtype {weight_dtype}")


def decode_matrix(data: bytes, offset: int, rows: int, cols: int, weight_dtype: str):
    """Decode one quantised matrix, returning (float32 tensor, new_offset)."""
    torch = _require_torch()
    rows, cols = int(rows), int(cols)
    size = matrix_payload_size(rows, cols, weight_dtype)
    if offset < 0 or offset + size > len(data):
        raise ValueError("truncated matrix payload in .konna blob")
    if weight_dtype == "int8":
        data_bytes = rows * cols
        q = bytes_to_tensor(
            data[offset : offset + data_bytes], torch.int8, (rows, cols)
        )
        scales = bytes_to_tensor(
            data[offset + data_bytes : offset + size],
            torch.float16,
            (rows,),
        ).float()
        return q.float() * scales.unsqueeze(1), offset + size
    if weight_dtype == "int4_group128":
        groups = matrix_group_count(cols)
        padded_cols = groups * INT4_GROUP_SIZE
        packed_bytes = rows * (padded_cols // 2)
        packed = bytes_to_tensor(
            data[offset : offset + packed_bytes],
            torch.uint8,
            (rows, padded_cols // 2),
        )
        scales = bytes_to_tensor(
            data[offset + packed_bytes : offset + size],
            torch.float16,
            (rows, groups),
        ).float()
        p = packed.to(torch.int16)
        lo = p & 0x0F
        hi = (p >> 4) & 0x0F
        lo = torch.where(lo >= 8, lo - 16, lo)
        hi = torch.where(hi >= 8, hi - 16, hi)
        vals = torch.stack([lo, hi], dim=-1).reshape(rows, padded_cols).float()
        grouped = vals.reshape(rows, groups, INT4_GROUP_SIZE)
        deq = (grouped * scales.unsqueeze(-1)).reshape(rows, padded_cols)
        return deq[:, :cols], offset + size
    raise ValueError(f"unsupported weight dtype {weight_dtype}")


def encode_vector_int8(vector) -> bytes:
    torch = _require_torch()
    w = vector.detach().float().cpu().reshape(-1)
    if w.numel() == 0:
        raise ValueError("cannot encode an empty vector")
    scale = _fp16_scale_torch(
        (w.abs().amax().clamp_min(1e-8) / 127.0).detach()
    )
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0).to(torch.int8)
    scale16 = scale.reshape(()).to(torch.float16)
    return tensor_to_bytes(q, torch.int8) + tensor_to_bytes(
        scale16, torch.float16
    )


def vector_int8_payload_size(n: int) -> int:
    if int(n) <= 0:
        raise ValueError("vector length must be positive")
    return int(n) + 2


def decode_vector_int8(data: bytes, offset: int, n: int):
    torch = _require_torch()
    size = vector_int8_payload_size(n)
    if offset < 0 or offset + size > len(data):
        raise ValueError("truncated vector payload in .konna blob")
    q = bytes_to_tensor(data[offset : offset + n], torch.int8, (n,))
    scale = bytes_to_tensor(
        data[offset + n : offset + size], torch.float16, (1,)
    ).float()[0]
    return q.float() * scale, offset + size


# --------------------------------------------------------------- blob specs
def block_matrix_specs(config: KonnaConfig) -> List[Tuple[str, Tuple[int, int]]]:
    """Fixed byte order of quantised matrices in blob 2."""
    d = config.d_model
    return [
        ("block.attn.qkv_beta.weight", (4 * d, d)),
        ("block.attn.o_proj.weight", (d, d)),
        ("block.attn.dwconv.weight", (d, config.dwconv_kernel)),
        ("block.ffn.w_gate_up.weight", (2 * config.ffn_dim, d)),
        ("block.ffn.w_down.weight", (d, config.ffn_dim)),
    ]


def block_vector_specs(config: KonnaConfig) -> List[Tuple[str, int]]:
    """Float32 vectors at the end of blob 2."""
    return [
        ("block.norm1.weight", config.d_model),
        ("block.norm2.weight", config.d_model),
        ("block.attn.decay_raw", config.n_heads),
    ]


@dataclass
class LoadedKonna:
    header: KonnaHeader
    config: KonnaConfig
    state_dict: Dict[str, Any]
    tokenizer: ByteBPETokenizer
    alpha: Any
    fusion_weights: Tuple[float, float, float]
    blob_offsets: List[int]
    blob_sizes: List[int]


def _encode_merges(tokenizer: ByteBPETokenizer, config: KonnaConfig) -> bytes:
    merges = list(tokenizer.merges)
    for rank, (left, right, new_id) in enumerate(merges):
        if int(new_id) != FIRST_MERGE_ID + rank:
            raise ValueError(
                f"merge rank {rank} has id {new_id}; expected {FIRST_MERGE_ID + rank}"
            )
        if not (0 <= int(left) < int(new_id) and 0 <= int(right) < int(new_id)):
            raise ValueError(f"invalid merge pair at rank {rank}: {(left, right)}")
        if int(new_id) >= config.vocab_size:
            raise ValueError(
                f"merge id {new_id} exceeds vocab_size {config.vocab_size}"
            )
    if len(merges) > config.n_merges:
        raise ValueError(
            f"tokenizer has {len(merges)} merges; config allows {config.n_merges}"
        )
    parts = [struct.pack("<I", len(merges))]
    for left, right, _new_id in merges:
        parts.append(struct.pack("<II", int(left), int(right)))
    return b"".join(parts)


def _decode_tokenizer(data: bytes, offset: int, header: KonnaHeader):
    if offset + 4 > len(data):
        raise ValueError("truncated merge blob")
    (n_merges,) = struct.unpack_from("<I", data, offset)
    offset += 4
    needed = offset + n_merges * 8
    if needed > len(data):
        raise ValueError("truncated merge pair table")
    tok = ByteBPETokenizer(
        vocab_size=header.vocab_size, hash_seed=header.hash_seed
    )
    for rank in range(n_merges):
        left, right = struct.unpack_from("<II", data, offset)
        offset += 8
        new_id = FIRST_MERGE_ID + rank
        if left >= new_id or right >= new_id or new_id >= header.vocab_size:
            raise ValueError(f"invalid merge ids at rank {rank}: {(left, right)}")
        if (left, right) in tok._pair_to_merge:
            raise ValueError(f"duplicate merge pair at rank {rank}: {(left, right)}")
        if left not in tok._id_to_bytes or right not in tok._id_to_bytes:
            raise ValueError(f"merge rank {rank} references an unknown token")
        tok.merges.append((left, right, new_id))
        tok._pair_to_merge[(left, right)] = (rank, new_id)
        tok._id_to_bytes[new_id] = (
            tok._id_to_bytes[left] + tok._id_to_bytes[right]
        )
    return tok, offset


def _encode_specials(header: KonnaHeader) -> bytes:
    n_tasks = int(header.n_task_tokens)
    if n_tasks > len(TASK_TOKENS):
        raise ValueError("n_task_tokens exceeds TASK_TOKENS")
    ids = [PAD_ID, BOS_ID, EOS_ID, UNK_ID] + [
        TASK_TOKEN_IDS[name] for name in TASK_TOKENS[:n_tasks]
    ]
    return struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}I", *ids)


def _decode_specials(data: bytes, offset: int, header: KonnaHeader):
    if offset + 4 > len(data):
        raise ValueError("truncated special-token blob")
    (n_special,) = struct.unpack_from("<I", data, offset)
    offset += 4
    expected_n = 4 + int(header.n_task_tokens)
    if n_special != expected_n:
        raise ValueError(
            f"special count {n_special} != expected {expected_n} from header"
        )
    if offset + n_special * 4 > len(data):
        raise ValueError("truncated special-token id table")
    ids = list(struct.unpack_from(f"<{n_special}I", data, offset))
    offset += n_special * 4
    expected = [PAD_ID, BOS_ID, EOS_ID, UNK_ID] + [
        TASK_TOKEN_IDS[name] for name in TASK_TOKENS[: header.n_task_tokens]
    ]
    if ids != expected:
        raise ValueError(
            f"unsupported special/task token layout in v1 file: {ids}"
        )
    return ids, offset


def blob_layout(
    config: KonnaConfig,
    tokenizer: ByteBPETokenizer,
    *,
    weight_dtype: Optional[str] = None,
) -> List[int]:
    """Return the payload sizes of all ten blobs for the given config."""
    dtype = weight_dtype or config.weight_dtype
    sizes: List[int] = []
    # 1 embedding
    sizes.append(
        matrix_payload_size(config.vocab_size, config.d_model, dtype)
    )
    # 2 block matrices + vectors
    block_size = 0
    for _key, (rows, cols) in block_matrix_specs(config):
        block_size += matrix_payload_size(rows, cols, dtype)
    for _key, length in block_vector_specs(config):
        block_size += 4 * length
    sizes.append(block_size)
    # 3 step gates
    sizes.append(4 * config.n_loop)
    # 4 sparse bucket weights
    sizes.append(vector_int8_payload_size(config.hash_buckets))
    # 5 W_lex
    sizes.append(vector_int8_payload_size(config.d_model))
    # 6 ColBERT projection (always INT8)
    sizes.append(matrix_payload_size(config.colbert_dim, config.d_model, "int8"))
    # 7 QAT alpha
    sizes.append(2 * config.d_model)
    # 8 merges
    sizes.append(4 + 8 * len(tokenizer.merges))
    # 9 specials
    sizes.append(4 + 4 * (4 + len(TASK_TOKENS)))
    # 10 fusion weights
    sizes.append(4 * 3)
    return sizes


# ----------------------------------------------------------------- writing
def write_konna(
    path: Union[str, Path],
    state_dict: Dict[str, Any],
    config: KonnaConfig,
    tokenizer: ByteBPETokenizer,
    *,
    alpha: Optional[Any] = None,
    fusion_weights: Sequence[float] = DEFAULT_FUSION_WEIGHTS,
    weight_dtype: Optional[str] = None,
) -> KonnaHeader:
    """Serialise a Konna model state dict + tokenizer into a `.konna` file."""
    torch = _require_torch()
    config = config.validate()
    dtype = weight_dtype or config.weight_dtype
    if dtype not in WEIGHT_DTYPE_TO_CODE:
        raise ValueError(f"unsupported weight_dtype: {dtype}")
    if len(fusion_weights) != 3:
        raise ValueError("fusion_weights must have 3 entries")
    fusion_vals = [float(x) for x in fusion_weights]
    if not all(math.isfinite(x) for x in fusion_vals):
        raise ValueError("fusion_weights must be finite")
    if sum(fusion_vals) <= 0:
        raise ValueError("fusion_weights must have a positive sum")
    if tokenizer.vocab_size > config.vocab_size:
        raise ValueError(
            f"tokenizer vocab {tokenizer.vocab_size} exceeds model vocab "
            f"{config.vocab_size}"
        )

    def require(key: str):
        if key not in state_dict:
            raise KeyError(f"missing state_dict key for export: {key}")
        return state_dict[key]

    embed = require("embed.weight")
    if tuple(embed.shape) != (config.vocab_size, config.d_model):
        raise ValueError(
            f"embed.weight shape {tuple(embed.shape)} != "
            f"{(config.vocab_size, config.d_model)}"
        )

    blobs: List[bytes] = []
    # 1 embedding
    blobs.append(encode_matrix(embed, dtype))

    # 2 loop block matrices, then non-quantised float32 vectors
    block_parts: List[bytes] = []
    for key, (rows, cols) in block_matrix_specs(config):
        tensor = require(key)
        if key == "block.attn.dwconv.weight":
            if tuple(tensor.shape) != (rows, 1, cols):
                raise ValueError(
                    f"{key} shape {tuple(tensor.shape)} != {(rows, 1, cols)}"
                )
            tensor = tensor.reshape(rows, cols)
        elif tuple(tensor.shape) != (rows, cols):
            raise ValueError(
                f"{key} shape {tuple(tensor.shape)} != {(rows, cols)}"
            )
        block_parts.append(encode_matrix(tensor, dtype))
    for key, length in block_vector_specs(config):
        tensor = require(key)
        if tuple(tensor.shape) != (length,):
            raise ValueError(
                f"{key} shape {tuple(tensor.shape)} != {(length,)}"
            )
        block_parts.append(tensor_to_bytes(tensor, torch.float32))
    blobs.append(b"".join(block_parts))

    # 3 step gates
    step_gates = require("step_gates")
    if tuple(step_gates.shape) != (config.n_loop,):
        raise ValueError(
            f"step_gates shape {tuple(step_gates.shape)} != {(config.n_loop,)}"
        )
    blobs.append(tensor_to_bytes(step_gates, torch.float32))

    # 4 sparse bucket weights, 5 W_lex
    bucket_weights = require("sparse_head.bucket_weights")
    if tuple(bucket_weights.shape) != (config.hash_buckets,):
        raise ValueError("sparse bucket weight shape mismatch")
    blobs.append(encode_vector_int8(bucket_weights))

    w_lex = require("sparse_head.w_lex")
    if tuple(w_lex.shape) != (config.d_model,):
        raise ValueError("sparse_head.w_lex shape mismatch")
    blobs.append(encode_vector_int8(w_lex))

    # 6 ColBERT projection
    w_col = require("colbert_head.proj.weight")
    if tuple(w_col.shape) != (config.colbert_dim, config.d_model):
        raise ValueError("colbert_head.proj.weight shape mismatch")
    blobs.append(encode_matrix(w_col, "int8"))

    # 7 QAT alpha
    if alpha is None:
        if "dense_head.alpha" in state_dict:
            alpha = state_dict["dense_head.alpha"]
        else:
            alpha = torch.ones(config.d_model)
    alpha_t = alpha.detach().cpu().float().reshape(-1)
    if alpha_t.numel() != config.d_model:
        raise ValueError(
            f"alpha has {alpha_t.numel()} entries; expected {config.d_model}"
        )
    blobs.append(tensor_to_bytes(alpha_t, torch.float16))

    # 8 merges, 9 specials
    blobs.append(_encode_merges(tokenizer, config))
    header_for_specials = KonnaHeader.from_config(
        config, file_size=0, weight_dtype=dtype
    )
    blobs.append(_encode_specials(header_for_specials))

    # 10 fusion weights
    fusion_t = torch.tensor(fusion_vals, dtype=torch.float32)
    blobs.append(tensor_to_bytes(fusion_t, torch.float32))

    if len(blobs) != 10:
        raise AssertionError(f"expected 10 blobs, encoded {len(blobs)}")

    # Compute aligned layout and file size.
    offset = HEADER_SIZE
    parts: List[bytes] = []
    offsets: List[int] = []
    for payload in blobs:
        aligned = align_up(offset)
        if aligned > offset:
            parts.append(b"\x00" * (aligned - offset))
            offset = aligned
        offsets.append(offset)
        parts.append(payload)
        offset += len(payload)
    file_size = offset
    header = KonnaHeader.from_config(config, file_size=file_size, weight_dtype=dtype)
    header_bytes = header.pack()
    if len(header_bytes) != HEADER_SIZE:
        raise AssertionError("header pack size mismatch")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header_bytes)
        for part in parts:
            f.write(part)
    return header


# ----------------------------------------------------------------- reading
def read_konna_header(path: Union[str, Path]) -> KonnaHeader:
    with Path(path).open("rb") as f:
        data = f.read(HEADER_SIZE)
    return KonnaHeader.unpack(data)


def inspect_konna(path: Union[str, Path]) -> Dict[str, Any]:
    """Read header and validate file size / alignment without torch."""
    path = Path(path)
    size = path.stat().st_size
    header = read_konna_header(path)
    if header.file_size != size:
        raise ValueError(
            f"header file_size={header.file_size} != actual size={size}"
        )
    config = header.to_konna_config()
    return {
        "header": header,
        "config": config,
        "file_size": size,
        "magic": MAGIC.decode("ascii"),
    }


def load_konna(path: Union[str, Path]) -> LoadedKonna:
    """Parse a `.konna` file into dequantised float32 model tensors + tokenizer."""
    torch = _require_torch()
    path = Path(path)
    data = path.read_bytes()
    header = KonnaHeader.unpack(data[:HEADER_SIZE])
    if header.file_size != len(data):
        raise ValueError(
            f"header file_size={header.file_size} != actual size={len(data)}"
        )
    config = header.to_konna_config()
    dtype = header.weight_dtype
    offset = HEADER_SIZE
    blob_offsets: List[int] = []
    blob_sizes: List[int] = []
    state_dict: Dict[str, Any] = {}

    def take_blob(expected_size: int) -> bytes:
        nonlocal offset
        aligned = align_up(offset)
        offset = aligned
        if offset + expected_size > len(data):
            raise ValueError(
                f"blob {len(blob_offsets) + 1} truncated: need {expected_size} bytes "
                f"at offset {offset}, file is {len(data)} bytes"
            )
        blob_offsets.append(offset)
        blob_sizes.append(expected_size)
        payload = data[offset : offset + expected_size]
        offset += expected_size
        return payload

    # 1 embedding
    embed_size = matrix_payload_size(config.vocab_size, config.d_model, dtype)
    blob = take_blob(embed_size)
    embed, end = decode_matrix(blob, 0, config.vocab_size, config.d_model, dtype)
    if end != len(blob):
        raise AssertionError("embedding blob size mismatch")
    state_dict["embed.weight"] = embed

    # 2 block
    block_size = sum(
        matrix_payload_size(rows, cols, dtype)
        for _key, (rows, cols) in block_matrix_specs(config)
    ) + sum(4 * length for _key, length in block_vector_specs(config))
    blob = take_blob(block_size)
    pos = 0
    for key, (rows, cols) in block_matrix_specs(config):
        tensor, pos = decode_matrix(blob, pos, rows, cols, dtype)
        if key == "block.attn.dwconv.weight":
            tensor = tensor.reshape(rows, 1, cols)
        state_dict[key] = tensor
    for key, length in block_vector_specs(config):
        if pos + 4 * length > len(blob):
            raise ValueError("truncated float block vectors in blob 2")
        raw = blob[pos : pos + 4 * length]
        pos += 4 * length
        state_dict[key] = bytes_to_tensor(raw, torch.float32, (length,))
    if pos != len(blob):
        raise AssertionError("block blob size mismatch")

    # 3 step gates
    step_gates = take_blob(4 * config.n_loop)
    state_dict["step_gates"] = bytes_to_tensor(
        step_gates, torch.float32, (config.n_loop,)
    )

    # 4, 5 sparse vectors
    blob = take_blob(vector_int8_payload_size(config.hash_buckets))
    state_dict["sparse_head.bucket_weights"], _ = decode_vector_int8(
        blob, 0, config.hash_buckets
    )
    blob = take_blob(vector_int8_payload_size(config.d_model))
    state_dict["sparse_head.w_lex"], _ = decode_vector_int8(
        blob, 0, config.d_model
    )

    # 6 ColBERT projection (always INT8)
    col_size = matrix_payload_size(config.colbert_dim, config.d_model, "int8")
    blob = take_blob(col_size)
    state_dict["colbert_head.proj.weight"], _ = decode_matrix(
        blob, 0, config.colbert_dim, config.d_model, "int8"
    )

    # 7 alpha
    alpha_blob = take_blob(2 * config.d_model)
    alpha = bytes_to_tensor(
        alpha_blob, torch.float16, (config.d_model,)
    ).float()
    state_dict["dense_head.alpha"] = alpha

    # 8 merges
    # Parse count first to determine exact payload length.
    merge_probe_offset = align_up(offset)
    if merge_probe_offset + 4 > len(data):
        raise ValueError("truncated merge blob")
    (n_merges,) = struct.unpack_from("<I", data, merge_probe_offset)
    merge_size = 4 + 8 * n_merges
    merge_blob = take_blob(merge_size)
    tokenizer, merge_end = _decode_tokenizer(merge_blob, 0, header)
    if merge_end != len(merge_blob):
        raise AssertionError("merge blob size mismatch")
    if n_merges > config.n_merges:
        raise ValueError("tokenizer merges exceed config vocab budget")

    # 9 specials
    spec_probe_offset = align_up(offset)
    if spec_probe_offset + 4 > len(data):
        raise ValueError("truncated special-token blob")
    (n_special,) = struct.unpack_from("<I", data, spec_probe_offset)
    spec_size = 4 + 4 * n_special
    spec_blob = take_blob(spec_size)
    _ids, spec_end = _decode_specials(spec_blob, 0, header)
    if spec_end != len(spec_blob):
        raise AssertionError("special-token blob size mismatch")

    # 10 fusion weights
    fusion_blob = take_blob(12)
    fusion = tuple(
        float(x)
        for x in bytes_to_tensor(fusion_blob, torch.float32, (3,)).tolist()
    )

    if offset != len(data):
        raise ValueError(
            f"unexpected trailing data: parsed {offset} of {len(data)} bytes"
        )

    return LoadedKonna(
        header=header,
        config=config,
        state_dict=state_dict,
        tokenizer=tokenizer,
        alpha=alpha,
        fusion_weights=(fusion[0], fusion[1], fusion[2]),
        blob_offsets=blob_offsets,
        blob_sizes=blob_sizes,
    )


def model_from_konna(path: Union[str, Path]):
    """Build a PyTorch ``KonnaModel`` from a `.konna` file (for parity/eval)."""
    from .model import KonnaModel

    loaded = load_konna(path)
    model = KonnaModel(loaded.config)
    model.load_state_dict(loaded.state_dict, strict=True)
    model.set_weight_qat_mode("none")
    model.eval()
    return model, loaded.tokenizer, loaded


