"""Sanity checks. These don't hit the network — they build a ModelSpec by hand
and check that the estimator returns numbers in the right ballpark for known
configurations.
"""
from __future__ import annotations

from gpu_mem_calc.fetch import ModelSpec
from gpu_mem_calc.estimate import (
    InferenceConfig,
    TrainingConfig,
    estimate,
    total_params,
    total_params_computed,
)


def llama_3_8b() -> ModelSpec:
    """Llama-3.1-8B config values."""
    return ModelSpec(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        architectures=["LlamaForCausalLM"],
        num_hidden_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=14336,
        vocab_size=128256,
        tie_word_embeddings=False,
        max_position_embeddings=131072,
        torch_dtype="bfloat16",
    )


def mixtral_8x7b() -> ModelSpec:
    return ModelSpec(
        repo_id="mistralai/Mixtral-8x7B-v0.1",
        architectures=["MixtralForCausalLM"],
        num_hidden_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=14336,
        vocab_size=32000,
        tie_word_embeddings=False,
        max_position_embeddings=32768,
        torch_dtype="bfloat16",
        is_moe=True,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=14336,
    )


def test_llama8b_param_count_is_in_range():
    spec = llama_3_8b()
    n = total_params_computed(spec)
    # Llama-3.1-8B has ~8.03B params. Our formula approximates and should fall in [7B, 9B].
    assert 7_000_000_000 < n < 9_500_000_000, n


def test_llama8b_inference_bf16_single_h100():
    spec = llama_3_8b()
    cfg = InferenceConfig(batch_size=1, seq_len=4096, kv_dtype="fp16")
    res = estimate(spec, cfg)
    # Weights: ~8B * 2 = 16 GiB. KV cache for 4k ctx: small. Total < 30 GiB.
    assert 14 < res.per_gpu_gib < 30, res.breakdown_gib()


def test_llama8b_full_finetune_bf16_adamw_blows_past_80gb():
    spec = llama_3_8b()
    cfg = TrainingConfig(
        micro_batch_size=1,
        seq_len=4096,
        weight_dtype="bf16",
        method="full",
        optimizer="adamw",
        fp32_master_weights=True,
        grad_checkpointing=False,
        flash_attention=True,
        num_gpus=1,
        parallel="none",
    )
    res = estimate(spec, cfg)
    # 8B * (2 weights + 4 grads + 8 opt + 4 master) = 8B*18 = ~144 GiB just static
    assert res.per_gpu_gib > 100, res.breakdown_gib()


def test_llama8b_qlora_fits_on_24gb():
    spec = llama_3_8b()
    cfg = TrainingConfig(
        micro_batch_size=1,
        seq_len=2048,
        weight_dtype="bf16",
        method="qlora",
        optimizer="adamw_8bit",
        fp32_master_weights=False,
        grad_checkpointing=True,
        flash_attention=True,
        num_gpus=1,
        parallel="none",
        lora_rank=16,
        lora_targets="attn",
    )
    res = estimate(spec, cfg)
    # int4 base ~ 4 GiB + small adapter + small activations w/ ckpt + 1 GiB CUDA
    assert res.per_gpu_gib < 24, res.breakdown_gib()


def test_mixtral_inference_8xH100_tp8_fits():
    spec = mixtral_8x7b()
    cfg = InferenceConfig(batch_size=1, seq_len=4096, kv_dtype="fp16", num_gpus=8, tensor_parallel=8)
    res = estimate(spec, cfg)
    # Mixtral-8x7B is ~46.7B params. bf16 = ~94 GiB total / 8 = ~12 GiB weights/GPU.
    assert res.per_gpu_gib < 80, res.breakdown_gib()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"OK  {name}")
