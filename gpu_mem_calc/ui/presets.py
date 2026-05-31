"""Scenario presets — clicking one populates session_state defaults."""
from __future__ import annotations

from typing import Any


# Each preset writes a flat dict of session_state keys -> values.
# Keys must match the widget keys used in app.py.
SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    # HF / transformers inference. Models device_map='auto' semantics:
    # naive layer-wise pipeline parallel — one GPU active at a time, no
    # speedup, just enough to fit the model. When the user bumps # GPUs
    # while this preset is active, app.py auto-rewrites PP=num_gpus.
    "GPU inference (HF / transformers)": {
        "mode": "Inference",
        "inf_batch": 1,
        "inf_seq": 4096,
        "inf_weight_dtype": "(checkpoint native)",
        "inf_kv_dtype": "fp16",
        "inf_serving": 0.0,  # raw HF — no vLLM-style pre-reservation
        "inf_gpu": "H100 80GB",
        "inf_n": 1,
        "inf_vram": 80,
        "inf_tp": 1,
        "inf_pp": 1,
    },
    "vLLM serving (high throughput)": {
        "mode": "Inference",
        "inf_batch": 32,
        "inf_seq": 8192,
        "inf_weight_dtype": "fp8",
        "inf_kv_dtype": "fp8",
        "inf_serving": 0.10,
        "inf_gpu": "H100 80GB",
        "inf_n": 2,
        "inf_vram": 80,
        "inf_tp": 2,
        "inf_pp": 1,
    },
    "Full fine-tuning (FSDP)": {
        "mode": "Training",
        "train_method": "full",
        "train_optimizer": "adamw",
        "train_weight_dtype": "bf16",
        "train_fp32_master": True,
        "train_micro_batch": 1,
        "train_seq": 4096,
        "train_grad_ckpt": True,
        "train_flash": True,
        "train_gpu": "H100 80GB",
        "train_n": 8,
        "train_vram": 80,
        "train_parallel": "fsdp",
        "train_tp": 1,
        "train_pp": 1,
        "train_opt_offload": False,
        "train_param_offload": False,
    },
    "QLoRA fine-tuning": {
        "mode": "Training",
        "train_method": "qlora",
        "train_optimizer": "adamw_8bit",
        "train_weight_dtype": "bf16",
        "train_fp32_master": False,
        "train_micro_batch": 1,
        "train_seq": 2048,
        "train_grad_ckpt": True,
        "train_flash": True,
        "train_lora_rank": 16,
        "train_lora_targets": "attn",
        "train_qlora_base": "int4",
        "train_gpu": "RTX 4090 24GB",
        "train_n": 1,
        "train_vram": 24,
        "train_parallel": "none",
        "train_tp": 1,
        "train_pp": 1,
        "train_opt_offload": False,
        "train_param_offload": False,
    },
    "Multi-GPU FSDP": {
        "mode": "Training",
        "train_method": "full",
        "train_optimizer": "adamw",
        "train_weight_dtype": "bf16",
        "train_fp32_master": True,
        "train_micro_batch": 2,
        "train_seq": 4096,
        "train_grad_ckpt": True,
        "train_flash": True,
        "train_gpu": "H100 80GB",
        "train_n": 8,
        "train_vram": 80,
        "train_parallel": "fsdp",
        "train_tp": 1,
        "train_pp": 1,
        "train_opt_offload": False,
        "train_param_offload": False,
    },
    "MoE inference (large)": {
        "mode": "Inference",
        "inf_batch": 1,
        "inf_seq": 8192,
        "inf_weight_dtype": "(checkpoint native)",
        "inf_kv_dtype": "fp16",
        "inf_serving": 0.0,  # raw inference — slack only applies under vLLM/TensorRT
        "inf_gpu": "H100 80GB",
        "inf_n": 8,
        "inf_vram": 80,
        "inf_tp": 8,
        "inf_pp": 1,
    },
}


def apply_preset(name: str, session_state) -> None:
    """Write preset values into Streamlit session state."""
    values = SCENARIO_PRESETS.get(name)
    if not values:
        return
    for k, v in values.items():
        session_state[k] = v
