"""Memory estimator for transformer inference and training.

All numbers are approximations. The goal is to get within ~10-20% of what a
real run would consume — close enough to choose hardware and sweep settings,
not close enough to skip a profiler.

Key conventions:
- Sizes are tracked in *bytes* internally. The result reports GiB (1024^3).
- "Per GPU" means after sharding/parallelism; "total" means summed across GPUs.
- We follow the activation-memory accounting from the Megatron / "Reducing
  Activation Recomputation" paper, simplified.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .fetch import ModelSpec, _normalize_dtype


# Bytes per element for each precision label
BYTES_PER_DTYPE: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


def _dtype_bytes(label: str) -> float:
    return BYTES_PER_DTYPE[_normalize_dtype(label)]


# ---------------------------------------------------------------------------
# Param counting
# ---------------------------------------------------------------------------

def _dense_layer_params(spec: ModelSpec, intermediate: int | None = None) -> int:
    """Params in one dense transformer block (attention + GLU MLP + 2 norms)."""
    h = spec.hidden_size
    hq = spec.num_attention_heads * spec.head_dim
    hkv = spec.num_key_value_heads * spec.head_dim
    inter = intermediate if intermediate is not None else spec.intermediate_size

    # Q,K,V,O projections (no bias assumed; small if present)
    attn = h * hq + h * hkv * 2 + hq * h
    # GLU MLP: gate, up, down
    mlp = 3 * h * inter
    # 2 RMSNorms / LayerNorms
    norms = 2 * h
    return attn + mlp + norms


def _moe_layer_params(spec: ModelSpec) -> int:
    """Params in one MoE transformer block."""
    h = spec.hidden_size
    hq = spec.num_attention_heads * spec.head_dim
    hkv = spec.num_key_value_heads * spec.head_dim

    attn = h * hq + h * hkv * 2 + hq * h

    moe_inter = spec.moe_intermediate_size or spec.intermediate_size
    routed = spec.num_experts * 3 * h * moe_inter
    # Router
    router = h * spec.num_experts

    shared = 0
    if spec.n_shared_experts:
        shared_inter = spec.raw_config.get("_shared_expert_intermediate_size", moe_inter)
        shared = spec.n_shared_experts * 3 * h * shared_inter

    norms = 2 * h
    return attn + routed + router + shared + norms


def total_params_computed(spec: ModelSpec) -> int:
    """Compute total params from config. Used as fallback when HF metadata absent."""
    n_layers = spec.num_hidden_layers
    if spec.is_moe:
        dense_prefix = min(spec.first_k_dense_replace, n_layers)
        moe_layers = n_layers - dense_prefix
        per_layer_total = (
            dense_prefix * _dense_layer_params(spec)
            + moe_layers * _moe_layer_params(spec)
        )
    else:
        per_layer_total = n_layers * _dense_layer_params(spec)

    embed = spec.vocab_size * spec.hidden_size
    lm_head = 0 if spec.tie_word_embeddings else embed
    final_norm = spec.hidden_size

    return per_layer_total + embed + lm_head + final_norm


def total_params(spec: ModelSpec) -> int:
    if spec.total_params:
        return spec.total_params
    return total_params_computed(spec)


def active_params(spec: ModelSpec) -> int:
    """Params used per token at inference (matters for MoE FLOPS, not memory)."""
    if not spec.is_moe:
        return total_params(spec)
    # Approximate: dense layers full + MoE layers use top-k experts + shared
    h = spec.hidden_size
    moe_inter = spec.moe_intermediate_size or spec.intermediate_size
    n_layers = spec.num_hidden_layers
    dense_prefix = min(spec.first_k_dense_replace, n_layers)
    moe_layers = n_layers - dense_prefix

    per_dense = _dense_layer_params(spec)
    # Per MoE layer: attention + topk experts + shared + router
    hq = spec.num_attention_heads * spec.head_dim
    hkv = spec.num_key_value_heads * spec.head_dim
    attn = h * hq + h * hkv * 2 + hq * h
    active_experts = spec.num_experts_per_tok * 3 * h * moe_inter
    shared = 0
    if spec.n_shared_experts:
        shared_inter = spec.raw_config.get("_shared_expert_intermediate_size", moe_inter)
        shared = spec.n_shared_experts * 3 * h * shared_inter
    router = h * spec.num_experts
    per_moe = attn + active_experts + shared + router + 2 * h

    embed = spec.vocab_size * h
    lm_head = 0 if spec.tie_word_embeddings else embed
    return dense_prefix * per_dense + moe_layers * per_moe + embed + lm_head + h


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

ParallelKind = Literal["none", "ddp", "fsdp", "zero1", "zero2", "zero3"]
TrainingMethod = Literal["full", "lora", "qlora", "dora"]
OptimizerKind = Literal["adamw", "adamw_8bit", "adafactor", "lion", "sgd", "sgd_momentum"]


@dataclass
class InferenceConfig:
    batch_size: int = 1
    seq_len: int = 4096  # prompt + generation total
    weight_dtype: str | None = None  # default: spec.torch_dtype (or quantized)
    kv_dtype: str = "fp16"
    serving_overhead_frac: float = 0.0  # frac of VRAM reserved by vLLM/TensorRT-LLM
    vram_per_gpu_bytes: int = 80 * (1024 ** 3)  # used to compute the slack absolutely
    num_gpus: int = 1
    tensor_parallel: int = 1  # TP degree (must divide num_gpus)
    pipeline_parallel: int = 1  # PP degree


@dataclass
class TrainingConfig:
    micro_batch_size: int = 1
    seq_len: int = 4096
    weight_dtype: str | None = None  # default: bf16 (or spec dtype)
    method: TrainingMethod = "full"
    optimizer: OptimizerKind = "adamw"
    grad_dtype: str = "fp32"
    fp32_master_weights: bool = True  # bf16+fp32 master vs pure bf16
    grad_checkpointing: bool = False
    flash_attention: bool = True

    # LoRA
    lora_rank: int = 16
    lora_targets: Literal["attn", "attn_mlp", "all"] = "attn"
    lora_train_embed: bool = False
    lora_dtype: str = "bf16"
    qlora_base_dtype: str = "int4"

    # Parallelism
    num_gpus: int = 1
    parallel: ParallelKind = "none"
    tensor_parallel: int = 1
    pipeline_parallel: int = 1

    # Offload
    optimizer_offload: bool = False
    param_offload: bool = False  # ZeRO-Offload param offload


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class EstimateResult:
    mode: Literal["inference", "training"]
    per_gpu_buckets: dict[str, int] = field(default_factory=dict)  # bytes
    total_buckets: dict[str, int] = field(default_factory=dict)  # bytes (sum across GPUs)
    notes: list[str] = field(default_factory=list)

    @property
    def per_gpu_bytes(self) -> int:
        return sum(self.per_gpu_buckets.values())

    @property
    def per_gpu_gib(self) -> float:
        return self.per_gpu_bytes / (1024 ** 3)

    def breakdown_gib(self) -> dict[str, float]:
        return {k: v / (1024 ** 3) for k, v in self.per_gpu_buckets.items()}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _weight_bytes_per_param(spec: ModelSpec, override: str | None) -> float:
    """Bytes/param for the base weights, honoring quantized checkpoints."""
    if override:
        return _dtype_bytes(override)
    if spec.quantization:
        # Try common quantization_config schemas
        qc = spec.quantization
        bits = qc.get("bits") or qc.get("w_bit") or qc.get("weight_bits")
        if bits:
            return float(bits) / 8.0
        method = (qc.get("quant_method") or qc.get("method") or "").lower()
        if "int4" in method or "4bit" in method or "awq" in method or "gptq" in method:
            return 0.5
        if "int8" in method or "8bit" in method:
            return 1.0
        if "fp8" in method:
            return 1.0
    return _dtype_bytes(spec.torch_dtype)


def _optimizer_state_bytes_per_trainable(opt: OptimizerKind, fp32_master: bool) -> float:
    """Bytes per trainable param for optimizer state (NOT including grads / master)."""
    # AdamW: m,v in fp32 = 8 B/param. With fp32 master, that's separate (added later).
    table = {
        "adamw": 8.0,
        "adamw_8bit": 2.0,
        "adafactor": 4.0,
        "lion": 4.0,  # only m
        "sgd": 0.0,
        "sgd_momentum": 4.0,
    }
    return table[opt]


def _activations_per_layer_bytes(
    seq: int, batch: int, hidden: int, n_heads: int, dtype_bytes: float, flash: bool
) -> int:
    """Per-layer activation bytes for training forward (no recompute).

    Following the Megatron activation-recomputation paper, simplified:
        per_layer = s*b*h*~34*bytes  + (s^2*b*a*~5*bytes if not flash else 0)

    Flash attention drops the materialized s^2 attention scores.
    """
    sbh = seq * batch * hidden
    base = int(sbh * 34 * dtype_bytes)
    if not flash:
        s2ba = seq * seq * batch * n_heads
        base += int(s2ba * 5 * dtype_bytes)
    return base


def _trainable_params_lora(spec: ModelSpec, cfg: TrainingConfig) -> int:
    """Approximate adapter param count for LoRA / QLoRA / DoRA."""
    h = spec.hidden_size
    hq = spec.num_attention_heads * spec.head_dim
    hkv = spec.num_key_value_heads * spec.head_dim
    n_layers = spec.num_hidden_layers
    r = cfg.lora_rank

    attn_per_layer = r * (h + hq) + 2 * r * (h + hkv) + r * (hq + h)  # q,k,v,o
    mlp_per_layer = 3 * r * (h + spec.intermediate_size)  # gate,up,down

    if cfg.lora_targets == "attn":
        per_layer = attn_per_layer
    elif cfg.lora_targets == "attn_mlp":
        per_layer = attn_per_layer + mlp_per_layer
    else:  # "all"
        per_layer = attn_per_layer + mlp_per_layer

    total = per_layer * n_layers

    # DoRA adds a magnitude vector per target module column
    if cfg.method == "dora":
        # Approx: one extra vector of size out_features per LoRA-adapted linear
        if cfg.lora_targets == "attn":
            total += n_layers * (hq + 2 * hkv + h)
        else:
            total += n_layers * (hq + 2 * hkv + h + 2 * spec.intermediate_size + h)

    if cfg.lora_train_embed:
        total += spec.vocab_size * h * (1 if spec.tie_word_embeddings else 2)

    return total


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def estimate_inference(spec: ModelSpec, cfg: InferenceConfig) -> EstimateResult:
    res = EstimateResult(mode="inference")

    n_params = total_params(spec)
    bpw = _weight_bytes_per_param(spec, cfg.weight_dtype)

    # Weight memory, sharded across TP * PP
    parallel_div = max(1, cfg.tensor_parallel * cfg.pipeline_parallel)
    weights_total = int(n_params * bpw)
    weights_per_gpu = weights_total // parallel_div

    # KV cache: 2 * n_layers * n_kv_heads * head_dim * seq * batch * dtype_bytes
    # KV cache is sharded by TP (heads split) and PP (layers split). Critical
    # caveat: KV cannot be sharded across more ranks than there are KV heads —
    # vLLM and TensorRT-LLM replicate KV across the extra ranks instead. So
    # the effective KV-TP shard is capped at num_key_value_heads.
    kv_dtype_bytes = _dtype_bytes(cfg.kv_dtype)
    kv_total = int(
        2
        * spec.num_hidden_layers
        * spec.num_key_value_heads
        * spec.head_dim
        * cfg.seq_len
        * cfg.batch_size
        * kv_dtype_bytes
    )
    effective_kv_tp = min(cfg.tensor_parallel, max(1, spec.num_key_value_heads))
    kv_div = max(1, effective_kv_tp * cfg.pipeline_parallel)
    kv_per_gpu = kv_total // kv_div

    # Activations (small for inference): scratch ~ 2 * batch * seq * hidden * dtype
    # plus a logits buffer for the generation step (vocab × hidden × dtype, batch wise)
    act_per_gpu = int(
        2 * cfg.batch_size * cfg.seq_len * spec.hidden_size * bpw
        + cfg.batch_size * spec.vocab_size * bpw
    ) // max(1, cfg.tensor_parallel)

    # CUDA / runtime overhead floor (~1 GiB)
    cuda_overhead = 1 * (1024 ** 3)
    # Serving slack: vLLM/TensorRT-LLM pre-reserve `frac * VRAM`. This is the
    # gpu_memory_utilization knob on vLLM. It is a fraction of *total VRAM*,
    # not of currently-used memory — that's the whole point: slack scales
    # with the GPU, not with what your model happens to use.
    serving = int(cfg.vram_per_gpu_bytes * cfg.serving_overhead_frac)

    res.per_gpu_buckets = {
        "Weights": weights_per_gpu,
        "KV cache": kv_per_gpu,
        "Activations": act_per_gpu,
        "CUDA / runtime": cuda_overhead,
        "Serving overhead": serving,
    }
    res.total_buckets = {
        "Weights": weights_total,
        "KV cache": kv_total,
    }

    if spec.is_moe:
        res.notes.append(
            f"MoE: {spec.num_experts} experts, top-{spec.num_experts_per_tok}. "
            "All experts are resident in memory; only top-k are active per token."
        )
    if spec.quantization:
        method = spec.quantization.get("quant_method") or spec.quantization.get("method") or "quantized"
        res.notes.append(f"Checkpoint is {method}; weight precision read from quantization_config.")
    if cfg.tensor_parallel > spec.num_key_value_heads >= 1:
        res.notes.append(
            f"TP={cfg.tensor_parallel} exceeds num_kv_heads={spec.num_key_value_heads}; "
            f"KV cache is replicated across the extra ranks (frameworks can't shard KV further)."
        )
    return res


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def estimate_training(spec: ModelSpec, cfg: TrainingConfig) -> EstimateResult:
    res = EstimateResult(mode="training")

    n_params = total_params(spec)
    weight_dtype = cfg.weight_dtype or ("bf16" if not spec.quantization else spec.torch_dtype)
    bpw = _dtype_bytes(weight_dtype)

    # Trainable params depend on method
    if cfg.method in ("lora", "qlora", "dora"):
        n_trainable = _trainable_params_lora(spec, cfg)
        # Base weights frozen — at QLoRA's int4 quant for QLoRA, native dtype otherwise
        if cfg.method == "qlora":
            base_bpw = _dtype_bytes(cfg.qlora_base_dtype)
        else:
            base_bpw = bpw if not spec.quantization else _weight_bytes_per_param(spec, None)
        base_weights = int((n_params - n_trainable) * base_bpw)
        adapter_bpw = _dtype_bytes(cfg.lora_dtype)
        adapter_weights = int(n_trainable * adapter_bpw)
        weights_total = base_weights + adapter_weights
    else:
        n_trainable = n_params
        weights_total = int(n_params * bpw)

    grad_bpw = _dtype_bytes(cfg.grad_dtype)
    grads_total = int(n_trainable * grad_bpw)

    opt_bpp = _optimizer_state_bytes_per_trainable(cfg.optimizer, cfg.fp32_master_weights)
    opt_total = int(n_trainable * opt_bpp)

    # fp32 master weights only apply when training in mixed precision (bf16/fp16 weights)
    master_total = 0
    if cfg.fp32_master_weights and weight_dtype in ("bf16", "fp16") and cfg.method == "full":
        master_total = int(n_trainable * 4)
    elif cfg.fp32_master_weights and weight_dtype in ("bf16", "fp16") and cfg.method in ("lora", "qlora", "dora"):
        master_total = int(n_trainable * 4)

    # Sharding factors per bucket
    pp = max(1, cfg.pipeline_parallel)
    tp = max(1, cfg.tensor_parallel)
    dp = max(1, cfg.num_gpus // (pp * tp))

    # ZeRO/FSDP shards across DP only
    if cfg.parallel == "zero3" or cfg.parallel == "fsdp":
        weight_div, grad_div, opt_div, master_div = dp * tp * pp, dp * tp * pp, dp * tp * pp, dp * tp * pp
    elif cfg.parallel == "zero2":
        weight_div, grad_div, opt_div, master_div = tp * pp, dp * tp * pp, dp * tp * pp, dp * tp * pp
    elif cfg.parallel == "zero1":
        weight_div, grad_div, opt_div, master_div = tp * pp, tp * pp, dp * tp * pp, dp * tp * pp
    else:  # none, ddp
        weight_div, grad_div, opt_div, master_div = tp * pp, tp * pp, tp * pp, tp * pp

    # CPU offload zeros the corresponding bucket on GPU
    if cfg.optimizer_offload:
        opt_total_gpu = 0
        master_total_gpu = 0
        offload_note = "Optimizer state (and fp32 master) offloaded to CPU."
    else:
        opt_total_gpu = opt_total
        master_total_gpu = master_total
        offload_note = None

    if cfg.param_offload:
        # Param offload: a working set still lives on GPU; we approximate as 25% resident
        weights_resident = int(weights_total * 0.25)
    else:
        weights_resident = weights_total

    weights_per_gpu = weights_resident // weight_div
    grads_per_gpu = grads_total // grad_div
    opt_per_gpu = opt_total_gpu // opt_div
    master_per_gpu = master_total_gpu // master_div

    # Activations: per layer × n_layers, scaled by ckpt mode and TP/PP
    n_layers = spec.num_hidden_layers
    # Each PP rank holds ~ n_layers/PP layers; TP shards within layer.
    layers_per_pp_rank = max(1, n_layers // pp)
    per_layer_act = _activations_per_layer_bytes(
        cfg.seq_len, cfg.micro_batch_size, spec.hidden_size,
        spec.num_attention_heads, bpw, cfg.flash_attention,
    )
    if cfg.grad_checkpointing:
        # Only the layer-input is kept (≈ s*b*h*bytes), recomputation does the rest
        per_layer_act = int(cfg.seq_len * cfg.micro_batch_size * spec.hidden_size * bpw)

    activations_per_gpu = (per_layer_act * layers_per_pp_rank) // tp

    # CUDA / runtime floor
    cuda_overhead = 1 * (1024 ** 3)

    res.per_gpu_buckets = {
        "Weights (resident)": weights_per_gpu,
        "Gradients": grads_per_gpu,
        "Optimizer state": opt_per_gpu,
        "fp32 master weights": master_per_gpu,
        "Activations": activations_per_gpu,
        "CUDA / runtime": cuda_overhead,
    }
    res.total_buckets = {
        "Weights": weights_total,
        "Gradients": grads_total,
        "Optimizer state": opt_total,
        "fp32 master weights": master_total,
    }

    res.notes.append(
        f"Trainable params: {n_trainable:,} of {n_params:,} "
        f"({100 * n_trainable / max(1, n_params):.2f}%)"
    )
    if cfg.method == "qlora":
        res.notes.append("QLoRA: base frozen at int4 (NF4), adapter in bf16/fp16.")
    if offload_note:
        res.notes.append(offload_note)
    if cfg.param_offload:
        res.notes.append("Param offload: ~25% of weights assumed resident on GPU at peak.")
    if spec.is_moe:
        res.notes.append(
            f"MoE: all {spec.num_experts} experts are trained / stored. "
            "Activations counted from dense-layer formula (under-estimates expert FFN activations)."
        )
    return res


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def estimate(spec: ModelSpec, cfg: InferenceConfig | TrainingConfig) -> EstimateResult:
    if isinstance(cfg, InferenceConfig):
        return estimate_inference(spec, cfg)
    return estimate_training(spec, cfg)
