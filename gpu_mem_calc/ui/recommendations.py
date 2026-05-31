"""Generate ranked, config-aware suggestions to fit a model on the chosen hardware.

Each rec includes an icon, title, description, and an estimated VRAM saving in
GiB so we can sort by impact and the user can see *why* a given suggestion is
worth applying. Estimates are rough — they use the per-bucket numbers we just
computed plus simple ratios — but they're consistent with the rest of the tool.
"""
from __future__ import annotations

from typing import Any

from ..estimate import EstimateResult, InferenceConfig, TrainingConfig


GIB = 1024 ** 3


def _bucket(buckets: dict[str, int], needle: str) -> int:
    """Sum of all buckets whose label contains `needle` (case-insensitive)."""
    needle = needle.lower()
    return sum(v for k, v in buckets.items() if needle in k.lower())


def build_recommendations(
    *,
    result: EstimateResult,
    cfg: InferenceConfig | TrainingConfig,
    spec_quantized: bool,
    capacity_gib: float,
    num_gpus: int,
    deficit_gib: float,
    is_moe: bool,
) -> list[dict[str, Any]]:
    """Return a ranked list of suggestion dicts: {icon, title, description, savings_gib}.

    `deficit_gib` is positive when over budget, negative when fitting.
    """
    recs: list[dict[str, Any]] = []
    buckets = result.per_gpu_buckets
    weights_b = _bucket(buckets, "weights")
    kv_b = _bucket(buckets, "kv")
    act_b = _bucket(buckets, "activation")
    grads_b = _bucket(buckets, "gradient")
    opt_b = _bucket(buckets, "optimizer")
    master_b = _bucket(buckets, "master")

    is_training = isinstance(cfg, TrainingConfig)

    # ----------- Inference-specific -----------
    if isinstance(cfg, InferenceConfig):
        # Quantize weights
        if not spec_quantized and (cfg.weight_dtype in (None, "bf16", "fp16", "fp32")):
            saved = weights_b * 0.75 / GIB  # bf16 -> int4 ≈ -75%
            recs.append({
                "icon": "Q",
                "title": "Quantize weights to int4 (AWQ / GPTQ / bnb)",
                "description": "Drops weight memory ~4× with minimal quality loss for most decoder LLMs.",
                "savings_gib": saved,
            })
            recs.append({
                "icon": "Q",
                "title": "Quantize weights to int8",
                "description": "Halves weight memory; safer than int4 if you're concerned about quality.",
                "savings_gib": weights_b * 0.5 / GIB,
            })
        # KV cache levers
        if kv_b > 1 * GIB:
            if cfg.kv_dtype != "fp8":
                recs.append({
                    "icon": "K",
                    "title": "Use fp8 KV cache",
                    "description": "Halves KV-cache memory (vLLM / TensorRT-LLM); virtually no quality impact.",
                    "savings_gib": kv_b * 0.5 / GIB,
                })
            recs.append({
                "icon": "L",
                "title": f"Reduce context length (currently {cfg.seq_len})",
                "description": "KV cache scales linearly with sequence length. Halving context halves the cache.",
                "savings_gib": kv_b * 0.5 / GIB,
            })
            if cfg.batch_size > 1:
                recs.append({
                    "icon": "B",
                    "title": f"Reduce batch size (currently {cfg.batch_size})",
                    "description": "KV cache scales linearly with batch size; halving batch halves cache.",
                    "savings_gib": kv_b * 0.5 / GIB,
                })
        # Tensor parallel
        if num_gpus > 1 and cfg.tensor_parallel < num_gpus:
            target_tp = num_gpus // cfg.pipeline_parallel
            new_div = max(1, target_tp * cfg.pipeline_parallel)
            cur_div = max(1, cfg.tensor_parallel * cfg.pipeline_parallel)
            saved = (weights_b + kv_b) * (1 - cur_div / new_div) / GIB
            recs.append({
                "icon": "T",
                "title": f"Increase tensor parallel to {target_tp}× (currently {cfg.tensor_parallel}×)",
                "description": "Shards weights and KV cache across GPUs.",
                "savings_gib": saved,
            })
        # Serving overhead
        if cfg.serving_overhead_frac > 0.05:
            recs.append({
                "icon": "S",
                "title": "Lower serving slack (vLLM gpu_memory_utilization)",
                "description": "If you're not using continuous batching at scale, you may not need 10% slack.",
                "savings_gib": _bucket(buckets, "serving") / GIB,
            })

    # ----------- Training-specific -----------
    if is_training:
        cfgT: TrainingConfig = cfg  # type: ignore
        # Switch to QLoRA / LoRA
        if cfgT.method == "full":
            saved_full_to_qlora = (weights_b * 0.875 + grads_b + opt_b + master_b) / GIB
            recs.append({
                "icon": "Q",
                "title": "Switch to QLoRA",
                "description": "Freezes the base model in int4 and trains a small adapter. Removes gradients, optimizer state, and master copies for the base.",
                "savings_gib": saved_full_to_qlora,
            })
            recs.append({
                "icon": "L",
                "title": "Switch to LoRA",
                "description": "Trains adapters on top of frozen base. Eliminates optimizer/grad/master memory for the base.",
                "savings_gib": (grads_b + opt_b + master_b) / GIB,
            })
        elif cfgT.method == "lora":
            recs.append({
                "icon": "Q",
                "title": "Switch from LoRA to QLoRA",
                "description": "Same adapter, but the frozen base lives in int4 instead of bf16.",
                "savings_gib": weights_b * 0.875 / GIB,
            })

        # 8-bit AdamW
        if cfgT.optimizer == "adamw" and opt_b > 0:
            recs.append({
                "icon": "O",
                "title": "Use 8-bit AdamW (bitsandbytes)",
                "description": "Drops optimizer state from 8 B/param to ~2 B/param.",
                "savings_gib": opt_b * 0.75 / GIB,
            })

        # Gradient checkpointing
        if not cfgT.grad_checkpointing and act_b > 1 * GIB:
            recs.append({
                "icon": "C",
                "title": "Enable gradient checkpointing",
                "description": "Trades ~30% extra compute for a 5–10× drop in activation memory.",
                "savings_gib": act_b * 0.85 / GIB,
            })

        # Flash attention
        if not cfgT.flash_attention and act_b > 0:
            recs.append({
                "icon": "F",
                "title": "Enable flash attention",
                "description": "Skips materializing the s² attention matrix; dominant for long sequences.",
                "savings_gib": act_b * 0.4 / GIB,
            })

        # FSDP / ZeRO-3
        if cfgT.parallel in ("none", "ddp", "zero1", "zero2") and num_gpus > 1:
            target = "FSDP" if cfgT.parallel != "fsdp" else "ZeRO-3"
            extra_div = num_gpus / max(1, cfgT.tensor_parallel * cfgT.pipeline_parallel)
            if extra_div > 1:
                save = (weights_b + grads_b + opt_b + master_b) * (1 - 1 / extra_div) / GIB
                recs.append({
                    "icon": "Z",
                    "title": f"Shard with {target}",
                    "description": "Splits weights, grads, and optimizer state across all data-parallel ranks.",
                    "savings_gib": save,
                })

        # CPU offload
        if not cfgT.optimizer_offload and (opt_b + master_b) > 0:
            recs.append({
                "icon": "↓",
                "title": "Offload optimizer state to CPU (ZeRO-Offload)",
                "description": "Removes optimizer + master from GPU at the cost of slower steps.",
                "savings_gib": (opt_b + master_b) / GIB,
            })

        # fp32 master weights toggle
        if cfgT.fp32_master_weights and master_b > 0:
            recs.append({
                "icon": "P",
                "title": "Drop fp32 master weights (pure bf16)",
                "description": "Risky for some training recipes; saves a fp32 copy of trainables.",
                "savings_gib": master_b / GIB,
            })

        # Sequence length / batch
        if act_b > 2 * GIB:
            recs.append({
                "icon": "L",
                "title": f"Reduce sequence length (currently {cfgT.seq_len})",
                "description": "Activations scale linearly with seq len (and quadratically without flash-attn).",
                "savings_gib": act_b * 0.5 / GIB,
            })
        if cfgT.micro_batch_size > 1:
            recs.append({
                "icon": "B",
                "title": "Reduce micro-batch size; use gradient accumulation",
                "description": "Smaller micro-batch shrinks activations; gradient accumulation preserves effective batch.",
                "savings_gib": act_b * (1 - 1 / cfgT.micro_batch_size) / GIB,
            })

    # ----------- Universal -----------
    if num_gpus < 8:
        recs.append({
            "icon": "G",
            "title": f"Use more GPUs (currently {num_gpus})",
            "description": "Most static buckets shard linearly with TP / FSDP / ZeRO-3.",
            "savings_gib": 0.0,
        })
    if capacity_gib < 80:
        recs.append({
            "icon": "+",
            "title": "Move to a larger GPU (H100 80, H200 141, B200 192)",
            "description": "If sharding isn't an option, capacity per GPU is the only lever left.",
            "savings_gib": 0.0,
        })

    if is_moe:
        recs.append({
            "icon": "E",
            "title": "Expert parallelism for MoE",
            "description": "All experts live in memory regardless of top-k routing; EP shards experts across ranks.",
            "savings_gib": 0.0,
        })

    # Rank: by savings descending. Items with 0 saving (categorical advice) sort to the end.
    recs.sort(key=lambda r: r.get("savings_gib", 0.0), reverse=True)

    # Cap to top 6 to keep the panel scannable
    return recs[:6]
