"""Four-stage (S1–S3) training loop for Kanikonna (DESIGN.md §8–§9).

Stage S0 (optional masked byte LM) is skipped per the E5-Mistral recommendation
(DESIGN.open decision D2).  S1 aligns the student to cached teacher vectors,
S2 adds hard negatives / cross-encoder margins / sparse + ColBERT + self-KD +
KoLeo, and S3 enables output QAT and low-LR polishing.

Run on a GPU machine; the VM used for coding does not execute this module.
"""
from __future__ import annotations

import contextlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .data import PairRecord, encode_texts, task_tokens_for_sides
from .distill import AlignmentMap, geometric_distillation_loss
from .losses import (
    build_false_negative_mask,
    ce_margin_loss,
    koleo_loss,
    l2norm,
    maxsim_infonce_loss,
    maxsim_scores,
    mrl_infonce_loss,
    qat_consistency_loss,
    self_kd_loss,
    sparse_infonce_loss,
)
from .model import KonnaModel


# ---------------------------------------------------------------------------
@dataclass
class TrainingConfig:
    stage: str = "s1"
    batch_size: int = 8
    grad_accum: int = 1
    epochs: int = 10
    total_steps: int = 100_000
    lr: Optional[float] = None
    min_lr: float = 1e-5
    warmup_steps: int = 500
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    max_length: int = 256
    num_hard_negatives: Optional[int] = None
    tau: float = 0.02
    tau_sparse: float = 0.02
    tau_colbert: float = 0.05
    ce_margin: float = 0.1
    teacher_dim: int = 4096
    use_distill: bool = True
    require_teachers: bool = False
    loop_steps: Optional[int] = None
    bf16: bool = True
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "auto"
    log_every: int = 10
    save_every: int = 1000
    save_on_last: bool = True
    output_dir: str = "checkpoints"
    # Optional ablation overrides for stage features
    enable_sparse: Optional[bool] = None
    enable_colbert: Optional[bool] = None
    enable_koleo: Optional[bool] = None
    enable_ce: Optional[bool] = None
    enable_qat: Optional[bool] = None
    enable_weight_qat: Optional[bool] = None
    hash_buckets: int = 131072
    hash_seed: int = 0x4B4F4E4E

    def __post_init__(self) -> None:
        self.stage = str(self.stage).lower()
        if self.stage not in ("s1", "s2", "s3"):
            raise ValueError("stage must be one of s1, s2, s3 (s0 is skipped)")
        if int(self.batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        if int(self.grad_accum) <= 0:
            raise ValueError("grad_accum must be positive")
        if int(self.epochs) <= 0:
            raise ValueError("epochs must be positive")
        if int(self.total_steps) < 0:
            raise ValueError("total_steps must be non-negative (0 = unlimited)")
        if self.lr is not None and float(self.lr) <= 0:
            raise ValueError("lr must be positive when provided")
        if float(self.min_lr) < 0:
            raise ValueError("min_lr must be non-negative")
        if int(self.warmup_steps) < 0:
            raise ValueError("warmup_steps must be non-negative")
        if float(self.weight_decay) < 0:
            raise ValueError("weight_decay must be non-negative")
        if int(self.max_length) <= 0:
            raise ValueError("max_length must be positive")
        if self.loop_steps is not None and int(self.loop_steps) <= 0:
            raise ValueError("loop_steps must be positive when provided")
        if self.num_hard_negatives is not None and int(self.num_hard_negatives) < 0:
            raise ValueError("num_hard_negatives must be non-negative")
        if float(self.tau) <= 0 or float(self.tau_sparse) <= 0 or float(self.tau_colbert) <= 0:
            raise ValueError("tau values must be positive")
        if float(self.ce_margin) < 0:
            raise ValueError("ce_margin must be non-negative")
        if int(self.teacher_dim) <= 0:
            raise ValueError("teacher_dim must be positive")
        if float(self.grad_clip) < 0:
            raise ValueError("grad_clip must be non-negative")
        if int(self.log_every) < 0 or int(self.save_every) < 0:
            raise ValueError("log_every/save_every must be non-negative")
        if int(self.hash_buckets) <= 0 or (
            int(self.hash_buckets) & (int(self.hash_buckets) - 1)
        ) != 0:
            raise ValueError("hash_buckets must be a power of two")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    def resolved_lr(self) -> float:
        if self.lr is not None:
            return float(self.lr)
        return {"s1": 2e-4, "s2": 5e-5, "s3": 1e-5}[self.stage.lower()]

    def resolved_num_hard_negatives(self) -> int:
        if self.num_hard_negatives is not None:
            return int(self.num_hard_negatives)
        return {"s1": 0, "s2": 1, "s3": 1}[self.stage.lower()]

    @classmethod
    def for_stage(cls, stage: str, **overrides: Any) -> "TrainingConfig":
        cfg = cls(stage=stage, **overrides)
        if stage.lower() not in ("s1", "s2", "s3"):
            raise ValueError("stage must be one of s1, s2, s3 (s0 is optional/skipped)")
        return cfg


@dataclass
class StageFlags:
    use_distill: bool
    use_sparse: bool
    use_colbert: bool
    use_self_kd: bool
    use_koleo: bool
    use_ce: bool
    use_qat: bool
    use_weight_qat: bool
    qat_mode: str


def resolve_stage_flags(config: TrainingConfig) -> StageFlags:
    stage = config.stage.lower()
    if stage not in ("s1", "s2", "s3"):
        raise ValueError("stage must be one of s1, s2, s3")
    is_s2 = stage in ("s2", "s3")
    use_sparse = is_s2 if config.enable_sparse is None else bool(config.enable_sparse)
    use_colbert = is_s2 if config.enable_colbert is None else bool(config.enable_colbert)
    use_koleo = is_s2 if config.enable_koleo is None else bool(config.enable_koleo)
    use_ce = is_s2 if config.enable_ce is None else bool(config.enable_ce)
    use_qat = (stage == "s3") if config.enable_qat is None else bool(config.enable_qat)
    use_weight_qat = (
        use_qat
        if config.enable_weight_qat is None
        else bool(config.enable_weight_qat)
    )
    return StageFlags(
        use_distill=bool(config.use_distill),
        use_sparse=use_sparse,
        use_colbert=use_colbert,
        use_self_kd=use_sparse and use_colbert,
        use_koleo=use_koleo,
        use_ce=use_ce,
        use_qat=use_qat,
        use_weight_qat=use_weight_qat,
        qat_mode="int8" if use_qat else "none",
    )


# --------------------------------------------------------------- tensor utils
def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hash_dicts_to_tensor(
    feats: Sequence[Dict[int, float]],
    hash_buckets: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.zeros((len(feats), hash_buckets), dtype=dtype, device=device)
    for row, feature_map in enumerate(feats):
        if not feature_map:
            continue
        indices = list(feature_map.keys())
        values = [feature_map[i] for i in indices]
        idx_t = torch.tensor(indices, dtype=torch.long, device=device)
        val_t = torch.tensor(values, dtype=dtype, device=device)
        out[row].index_add_(0, idx_t, val_t)
    return out


def make_torch_batch(
    tokenizer,
    records: Sequence[PairRecord],
    config: TrainingConfig,
    device: torch.device,
    rng: Optional[random.Random] = None,
    *,
    hash_buckets: Optional[int] = None,
    hash_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Tokenize query / positive / hard-negative texts into a tensor batch."""
    query_texts: List[str] = []
    doc_texts: List[str] = []
    query_tasks: List[str] = []
    doc_tasks: List[str] = []
    positive_indices: List[int] = []
    teacher_q_rows: List[Optional[List[float]]] = []
    teacher_doc_rows: List[Optional[List[float]]] = []
    teacher_pos_rows: List[Optional[List[float]]] = []
    ce_pairs: List[Tuple[int, int, int, float, float]] = []
    num_hard = config.resolved_num_hard_negatives()
    hash_buckets = config.hash_buckets if hash_buckets is None else hash_buckets
    hash_seed = config.hash_seed if hash_seed is None else hash_seed

    for rec_idx, rec in enumerate(records):
        q_task, d_task = task_tokens_for_sides(rec.task)
        query_texts.append(rec.query)
        query_tasks.append(q_task)
        n_available = len(rec.negatives)
        if num_hard <= 0 or n_available == 0:
            chosen_neg_indices: List[int] = []
        elif n_available <= num_hard:
            chosen_neg_indices = list(range(n_available))
        elif rng is None:
            chosen_neg_indices = list(range(num_hard))
        else:
            chosen_neg_indices = rng.sample(range(n_available), num_hard)

        # positive first, then selected hard negatives
        pos_doc_idx = len(doc_texts)
        doc_texts.append(rec.positive)
        doc_tasks.append(d_task)
        positive_indices.append(pos_doc_idx)
        teacher_q_rows.append(rec.teacher_q)
        teacher_doc_rows.append(rec.teacher_pos)
        teacher_pos_rows.append(rec.teacher_pos)
        for orig_idx in chosen_neg_indices:
            doc_idx = len(doc_texts)
            doc_texts.append(rec.negatives[orig_idx])
            doc_tasks.append(d_task)
            if orig_idx < len(rec.teacher_negs):
                teacher_doc_rows.append(rec.teacher_negs[orig_idx])
            else:
                teacher_doc_rows.append(None)
            if (
                rec.reranker_pos is not None
                and orig_idx < len(rec.reranker_negs)
                and rec.reranker_negs[orig_idx] is not None
            ):
                ce_pairs.append(
                    (
                        rec_idx,
                        pos_doc_idx,
                        doc_idx,
                        float(rec.reranker_pos),
                        float(rec.reranker_negs[orig_idx]),
                    )
                )

    q_batch = encode_texts(
        query_texts,
        tokenizer,
        tasks=query_tasks,
        max_length=config.max_length,
        hash_buckets=hash_buckets,
        hash_seed=hash_seed,
    )
    d_batch = encode_texts(
        doc_texts,
        tokenizer,
        tasks=doc_tasks,
        max_length=config.max_length,
        hash_buckets=hash_buckets,
        hash_seed=hash_seed,
    )

    def to_ids_tensors(enc, key):
        return torch.tensor(enc[key], dtype=torch.long, device=device)

    q_hash = hash_dicts_to_tensor(
        q_batch["hash_feats"], hash_buckets, device, torch.float32
    )
    d_hash = hash_dicts_to_tensor(
        d_batch["hash_feats"], hash_buckets, device, torch.float32
    )

    batch: Dict[str, Any] = {
        "query": {
            "input_ids": to_ids_tensors(q_batch, "input_ids"),
            "attention_mask": to_ids_tensors(q_batch, "attention_mask"),
            "pool_mask": to_ids_tensors(q_batch, "pool_mask"),
            "hash_feats": q_hash,
        },
        "doc": {
            "input_ids": to_ids_tensors(d_batch, "input_ids"),
            "attention_mask": to_ids_tensors(d_batch, "attention_mask"),
            "pool_mask": to_ids_tensors(d_batch, "pool_mask"),
            "hash_feats": d_hash,
        },
        "positive_indices": torch.tensor(
            positive_indices, dtype=torch.long, device=device
        ),
        "num_docs": len(doc_texts),
        "ce_pairs": ce_pairs,
    }

    # Positive-pair teacher vectors are enough for geometric distillation.
    # Full document-pool vectors (positives + hard negatives) are additionally
    # required for teacher-based false-negative masking.
    all_teacher_q = bool(teacher_q_rows) and all(
        x is not None for x in teacher_q_rows
    )
    all_teacher_pos = all(x is not None for x in teacher_pos_rows)
    all_teacher_d = all(x is not None for x in teacher_doc_rows)
    if all_teacher_q and all_teacher_pos:
        batch["teacher_q_pos"] = l2norm(
            torch.tensor(teacher_q_rows, dtype=torch.float32, device=device)
        )
        batch["teacher_doc_pos"] = l2norm(
            torch.tensor(teacher_pos_rows, dtype=torch.float32, device=device)
        )
    else:
        batch["teacher_q_pos"] = None
        batch["teacher_doc_pos"] = None
    if all_teacher_q and all_teacher_d:
        batch["teacher_q"] = batch["teacher_q_pos"]
        batch["teacher_doc"] = l2norm(
            torch.tensor(teacher_doc_rows, dtype=torch.float32, device=device)
        )
    else:
        batch["teacher_q"] = None
        batch["teacher_doc"] = None
    return batch


# --------------------------------------------------------------- model batch
def compute_batch_loss(
    model: KonnaModel,
    align_map: Optional[AlignmentMap],
    tokenizer,
    records: Sequence[PairRecord],
    config: TrainingConfig,
    flags: StageFlags,
    device: torch.device,
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Forward + composite loss for one micro-batch (before .backward())."""
    batch = make_torch_batch(
        tokenizer,
        records,
        config,
        device,
        rng,
        hash_buckets=model.config.hash_buckets,
        hash_seed=model.config.hash_seed,
    )
    q = batch["query"]
    d = batch["doc"]
    pos_idx = batch["positive_indices"]

    use_autocast = config.bf16 and device.type in ("cuda", "mps")
    if use_autocast and device.type == "cuda":
        try:
            use_autocast = bool(torch.cuda.is_bf16_supported())
        except Exception:
            use_autocast = False
    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        q_out = model(
            q["input_ids"],
            attention_mask=q["attention_mask"],
            pool_mask=q["pool_mask"],
            hash_feats=q["hash_feats"] if flags.use_sparse else None,
            qat_mode=flags.qat_mode,
            loop_steps=config.loop_steps,
        )
        d_out = model(
            d["input_ids"],
            attention_mask=d["attention_mask"],
            pool_mask=d["pool_mask"],
            hash_feats=d["hash_feats"] if flags.use_sparse else None,
            qat_mode=flags.qat_mode,
            loop_steps=config.loop_steps,
        )

    # Loss arithmetic in FP32 for numerical stability.
    q_dense_float = {k: v.float() for k, v in q_out.dense_float.items()}
    d_dense_float = {k: v.float() for k, v in d_out.dense_float.items()}
    q_dense = {k: v.float() for k, v in q_out.dense.items()}
    d_dense = {k: v.float() for k, v in d_out.dense.items()}
    full_dim = max(q_dense_float.keys())

    # False-negative mask from cached teacher similarities (positive-aware).
    fn_mask = None
    if batch["teacher_q"] is not None and batch["teacher_doc"] is not None:
        teacher_sim = batch["teacher_q"] @ batch["teacher_doc"].transpose(0, 1)
        fn_mask = build_false_negative_mask(
            teacher_sim, threshold=0.95, positive_indices=pos_idx
        )

    terms: Dict[str, torch.Tensor] = {}
    terms["mrl"] = mrl_infonce_loss(
        q_dense_float,
        d_dense_float,
        tau=config.tau,
        false_neg_mask=fn_mask,
        positive_indices=pos_idx,
    )
    total = terms["mrl"]

    # Sparse head loss over the full document pool (positives + hard negs).
    q_sparse = d_sparse = None
    if flags.use_sparse and q_out.sparse is not None and d_out.sparse is not None:
        q_sparse = q_out.sparse.float()
        d_sparse = d_out.sparse.float()
        terms["sparse"] = sparse_infonce_loss(
            q_sparse,
            d_sparse,
            tau=config.tau_sparse,
            false_neg_mask=fn_mask,
            positive_indices=pos_idx,
        )
        total = total + 0.5 * terms["sparse"]

    # ColBERT + self-KD over the full document pool (positives + hard negs).
    if flags.use_colbert and q_out.colbert is not None and d_out.colbert is not None:
        q_colbert = q_out.colbert.float()
        d_colbert = d_out.colbert.float()
        q_attn = q["attention_mask"].bool()
        d_attn = d["attention_mask"].bool()
        terms["colbert"] = maxsim_infonce_loss(
            q_colbert,
            d_colbert,
            query_mask=q_attn,
            doc_mask=d_attn,
            tau_col=config.tau_colbert,
            positive_indices=pos_idx,
        )
        total = total + 0.5 * terms["colbert"]

        if flags.use_self_kd and q_sparse is not None and d_sparse is not None:
            dense_scores = l2norm(q_dense_float[full_dim]) @ l2norm(
                d_dense_float[full_dim]
            ).transpose(0, 1)
            sparse_scores = q_sparse @ d_sparse.transpose(0, 1)
            colbert_scores = maxsim_scores(
                q_colbert, d_colbert, q_attn, d_attn
            )
            terms["self_kd"] = self_kd_loss(
                dense_scores,
                sparse_scores,
                colbert_scores,
                temperature=(
                    config.tau,
                    config.tau_sparse,
                    config.tau_colbert,
                ),
            )
            total = total + 0.5 * terms["self_kd"]

    # QAT consistency (S3): quantized dense slice vs float dense slice.
    if flags.use_qat:
        qat_loss = qat_consistency_loss(q_dense, q_dense_float) + qat_consistency_loss(
            {k: v[pos_idx] for k, v in d_dense.items()},
            {k: v[pos_idx] for k, v in d_dense_float.items()},
        )
        terms["qat"] = qat_loss
        total = total + 1.0 * qat_loss

    # KoLeo regularizer on pre-quantization dense vectors.
    if flags.use_koleo:
        koleo_input = torch.cat(
            [q_dense_float[full_dim], d_dense_float[full_dim][pos_idx]], dim=0
        )
        terms["koleo"] = koleo_loss(koleo_input)
        total = total + 0.1 * terms["koleo"]

    # Cross-encoder margin loss from cached reranker logits.
    if flags.use_ce and batch["ce_pairs"]:
        q_full = l2norm(q_dense_float[full_dim])
        d_full = l2norm(d_dense_float[full_dim])
        cos_pos_list = []
        cos_neg_list = []
        r_pos_list = []
        r_neg_list = []
        for q_i, pos_i, neg_i, r_pos, r_neg in batch["ce_pairs"]:
            cos_pos_list.append((q_full[q_i] * d_full[pos_i]).sum())
            cos_neg_list.append((q_full[q_i] * d_full[neg_i]).sum())
            r_pos_list.append(r_pos)
            r_neg_list.append(r_neg)
        cos_pos_t = torch.stack(cos_pos_list)
        cos_neg_t = torch.stack(cos_neg_list)
        r_pos_t = torch.tensor(r_pos_list, device=device, dtype=torch.float32)
        r_neg_t = torch.tensor(r_neg_list, device=device, dtype=torch.float32)
        terms["ce"] = ce_margin_loss(
            cos_pos_t,
            cos_neg_t,
            r_pos=r_pos_t,
            r_neg=r_neg_t,
            margin=config.ce_margin,
        )
        total = total + 1.0 * terms["ce"]

    # Geometric distillation (S1+ when positive-pair teacher vectors exist).
    distill_skipped = False
    if flags.use_distill:
        if batch["teacher_q_pos"] is not None and align_map is not None:
            tq = batch["teacher_q_pos"]
            td = batch["teacher_doc_pos"]
            student_q = l2norm(q_out.pooled.float())
            student_d = l2norm(d_out.pooled.float()[pos_idx])
            dist = geometric_distillation_loss(
                align_map, student_q, student_d, tq, td, tau=config.tau
            )
            terms["distill_align"] = dist["align"]
            terms["distill_rel"] = dist["rel"]
            terms["distill_tea"] = dist["tea"]
            total = total + dist["total"]
        else:
            distill_skipped = True
            if config.require_teachers:
                raise ValueError(
                    "batch is missing teacher vectors and require_teachers=True"
                )

    # Guard against NaN/Inf.
    if not torch.isfinite(total):
        raise FloatingPointError("non-finite training loss")

    stats = {k: float(v.detach().cpu()) for k, v in terms.items()}
    stats["total"] = float(total.detach().cpu())
    stats["distill_skipped"] = float(distill_skipped)
    return total, stats


# ----------------------------------------------------------- checkpointing
def save_checkpoint(
    path: Union[str, Path],
    model: KonnaModel,
    align_map: Optional[AlignmentMap],
    optimizer: Optional[torch.optim.Optimizer],
    *,
    step: int,
    epoch: int,
    next_batch: int,
    config: TrainingConfig,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "step": step,
        "epoch": epoch,
        "next_batch": next_batch,
        "model": model.state_dict(),
        "konna_config": model.config.to_dict(),
        "training_config": config.to_dict(),
        "step_gates": model.step_gates.detach().cpu().tolist(),
    }
    if align_map is not None:
        payload["align_map"] = align_map.state_dict()
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path: Union[str, Path],
    model: KonnaModel,
    align_map: Optional[AlignmentMap] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Any = "cpu",
) -> Dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    if align_map is not None and "align_map" in payload:
        align_map.load_state_dict(payload["align_map"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload


def build_optimizer(
    model: KonnaModel,
    align_map: Optional[AlignmentMap],
    config: TrainingConfig,
) -> torch.optim.Optimizer:
    """AdamW with weight decay only on 2D+ tensors (no decay for norms/gates)."""
    params = list(model.parameters())
    if align_map is not None:
        params.extend(list(align_map.parameters()))
    decay = [p for p in params if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in params if p.requires_grad and p.ndim < 2]
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.resolved_lr(), betas=config.betas)


def lr_multiplier(
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float = 0.0,
) -> float:
    floor = max(0.0, min(1.0, float(min_ratio)))
    if warmup_steps > 0 and step < warmup_steps:
        return max(floor, float(step + 1) / float(warmup_steps))
    if total_steps <= warmup_steps:
        return max(floor, 1.0)
    progress = min(
        1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(floor, cosine)


def set_optimizer_lr(
    optimizer: torch.optim.Optimizer, lr: float
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


# ----------------------------------------------------------------- training
def train(
    model: KonnaModel,
    tokenizer,
    records: Sequence[PairRecord],
    config: TrainingConfig,
    *,
    align_map: Optional[AlignmentMap] = None,
    resume_from: Optional[Union[str, Path]] = None,
    progress_cb=None,
) -> Dict[str, Any]:
    """Train the student model; returns final summary stats."""
    from .data import StratifiedBatchSampler

    flags = resolve_stage_flags(config)
    device = resolve_device(config.device)
    set_seed(config.seed)
    model.to(device)
    model.train()
    if flags.use_weight_qat:
        model.set_weight_qat_mode(model.config.weight_dtype)
    else:
        model.set_weight_qat_mode("none")
    if flags.use_distill and align_map is None:
        align_map = AlignmentMap(model.config.d_model, config.teacher_dim).to(device)
    if align_map is not None:
        align_map.to(device)

    optimizer = build_optimizer(model, align_map if flags.use_distill else None, config)
    base_lr = config.resolved_lr()
    min_lr_ratio = (
        min(1.0, max(0.0, float(config.min_lr) / base_lr))
        if base_lr > 0
        else 0.0
    )

    step = 0
    start_epoch = 0
    start_batch = 0
    if resume_from is not None:
        payload = load_checkpoint(
            resume_from,
            model,
            align_map if flags.use_distill else None,
            optimizer,
            map_location=device,
        )
        step = int(payload.get("step", 0))
        start_epoch = int(payload.get("epoch", 0))
        start_batch = int(payload.get("next_batch", 0))
    set_optimizer_lr(
        optimizer,
        base_lr * lr_multiplier(
            step,
            config.warmup_steps,
            config.total_steps,
            min_ratio=min_lr_ratio,
        ),
    )

    sampler = StratifiedBatchSampler(
        records, config.batch_size, seed=config.seed, epochs=config.epochs
    )
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(config.seed)
    stats_window: List[Dict[str, float]] = []
    last_stats: Dict[str, Any] = {}
    last_epoch = start_epoch
    last_next_batch = start_batch

    for epoch in range(start_epoch, config.epochs):
        batches = sampler.batches_for_epoch(epoch)
        if not batches:
            break
        accum = 0
        optimizer.zero_grad(set_to_none=True)
        begin = start_batch if epoch == start_epoch else 0
        for batch_idx in range(begin, len(batches)):
            if step >= config.total_steps and config.total_steps > 0:
                break
            batch_records = batches[batch_idx]
            loss, stats = compute_batch_loss(
                model,
                align_map if flags.use_distill else None,
                tokenizer,
                batch_records,
                config,
                flags,
                device,
                rng=rng,
            )
            (loss / max(1, config.grad_accum)).backward()
            stats_window.append(stats)
            accum += 1

            is_last_batch = batch_idx == len(batches) - 1
            if accum >= config.grad_accum or is_last_batch:
                if config.grad_clip and config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters())
                        + (
                            list(align_map.parameters())
                            if flags.use_distill and align_map is not None
                            else []
                        ),
                        config.grad_clip,
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                step += 1
                last_epoch = epoch
                last_next_batch = batch_idx + 1
                set_optimizer_lr(
                    optimizer,
                    base_lr
                    * lr_multiplier(
                        step,
                        config.warmup_steps,
                        config.total_steps,
                        min_ratio=min_lr_ratio,
                    ),
                )

                if stats_window:
                    all_keys = sorted(
                        set().union(*(s.keys() for s in stats_window))
                    )
                    avg: Dict[str, float] = {}
                    for k in all_keys:
                        vals = [s[k] for s in stats_window if k in s]
                        if vals:
                            avg[k] = sum(vals) / len(vals)
                    last_stats = avg
                    if config.log_every > 0 and step % config.log_every == 0:
                        logged = dict(avg)
                        logged["step"] = float(step)
                        logged["lr"] = float(optimizer.param_groups[0]["lr"])
                        print(
                            "[train] "
                            + json.dumps(
                                {k: round(v, 6) for k, v in logged.items()}
                            )
                        )
                    stats_window = []
                if progress_cb is not None:
                    progress_cb(step, epoch, batch_idx, last_stats)

                if config.save_every > 0 and step % config.save_every == 0:
                    save_checkpoint(
                        out_dir / f"checkpoint-{step:07d}.pt",
                        model,
                        align_map if flags.use_distill else None,
                        optimizer,
                        step=step,
                        epoch=epoch,
                        next_batch=batch_idx + 1,
                        config=config,
                    )
            if step >= config.total_steps and config.total_steps > 0:
                break
        if step >= config.total_steps and config.total_steps > 0:
            break
        start_batch = 0

    if config.save_on_last:
        save_checkpoint(
            out_dir / "last.pt",
            model,
            align_map if flags.use_distill else None,
            optimizer,
            step=step,
            epoch=last_epoch,
            next_batch=last_next_batch,
            config=config,
        )
    return {
        "steps": step,
        "last": last_stats,
        "output_dir": str(out_dir),
    }
