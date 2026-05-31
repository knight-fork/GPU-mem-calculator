"""Streamlit UI for the GPU memory calculator.

Run with: `streamlit run app.py`
"""
from __future__ import annotations

import streamlit as st

from gpu_mem_calc.fetch import ModelSpec, fetch_model_spec
from gpu_mem_calc.estimate import (
    InferenceConfig,
    TrainingConfig,
    estimate,
    total_params,
    active_params,
)
from gpu_mem_calc.gpus import GPU_PRESETS


st.set_page_config(page_title="GPU memory calculator", layout="wide")
st.title("GPU memory calculator")
st.caption(
    "Point at any HF model ID, pick a mode + hardware, see a per-bucket VRAM breakdown. "
    "Approximations within ~10–20% — close enough to choose hardware, not close enough to skip a profiler."
)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "spec" not in st.session_state:
    st.session_state.spec = None
if "fetch_error" not in st.session_state:
    st.session_state.fetch_error = None


# ---------------------------------------------------------------------------
# Top row: model fetch
# ---------------------------------------------------------------------------

col_id, col_btn = st.columns([4, 1])
with col_id:
    repo_id = st.text_input(
        "Hugging Face model ID",
        value="meta-llama/Llama-3.1-8B-Instruct",
        help="e.g. meta-llama/Llama-3.1-8B-Instruct, mistralai/Mixtral-8x7B-v0.1, "
        "Qwen/Qwen2.5-72B-Instruct, deepseek-ai/DeepSeek-V2-Lite",
    )
with col_btn:
    st.write("")
    st.write("")
    fetch_clicked = st.button("Fetch", use_container_width=True)

if fetch_clicked and repo_id.strip():
    try:
        with st.spinner(f"Fetching {repo_id}..."):
            st.session_state.spec = fetch_model_spec(repo_id.strip())
            st.session_state.fetch_error = None
    except Exception as e:
        st.session_state.spec = None
        st.session_state.fetch_error = str(e)

if st.session_state.fetch_error:
    st.error(st.session_state.fetch_error)
    st.info("You can still build a hypothetical model below by overriding fields.")

spec: ModelSpec | None = st.session_state.spec


# ---------------------------------------------------------------------------
# Spec overview + overrides
# ---------------------------------------------------------------------------

with st.expander("Model spec (fetched, editable)", expanded=spec is not None):
    if spec is None:
        st.info("No model fetched. You can fill these by hand to estimate a hypothetical model.")
        spec = ModelSpec(
            repo_id="(custom)",
            architectures=["LlamaForCausalLM"],
            num_hidden_layers=32,
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=14336,
            vocab_size=128256,
            tie_word_embeddings=False,
            max_position_embeddings=8192,
            torch_dtype="bfloat16",
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        spec.num_hidden_layers = st.number_input("num_hidden_layers", min_value=1, value=int(spec.num_hidden_layers))
        spec.hidden_size = st.number_input("hidden_size", min_value=1, value=int(spec.hidden_size))
        spec.num_attention_heads = st.number_input("num_attention_heads", min_value=1, value=int(spec.num_attention_heads))
        spec.num_key_value_heads = st.number_input("num_key_value_heads", min_value=1, value=int(spec.num_key_value_heads))
    with c2:
        spec.head_dim = st.number_input("head_dim", min_value=1, value=int(spec.head_dim))
        spec.intermediate_size = st.number_input("intermediate_size (dense FFN)", min_value=1, value=int(spec.intermediate_size))
        spec.vocab_size = st.number_input("vocab_size", min_value=1, value=int(spec.vocab_size))
        spec.tie_word_embeddings = st.checkbox("tie_word_embeddings", value=bool(spec.tie_word_embeddings))
    with c3:
        spec.max_position_embeddings = st.number_input(
            "max_position_embeddings", min_value=128, value=int(spec.max_position_embeddings)
        )
        dtype_options = ["bfloat16", "float16", "float32", "float8_e4m3fn"]
        if spec.torch_dtype not in dtype_options:
            dtype_options.insert(0, spec.torch_dtype)
        spec.torch_dtype = st.selectbox(
            "torch_dtype (checkpoint native)", dtype_options, index=dtype_options.index(spec.torch_dtype)
        )

        if spec.is_moe:
            st.markdown("**MoE**")
            spec.num_experts = st.number_input("num_experts", min_value=1, value=int(spec.num_experts or 8))
            spec.num_experts_per_tok = st.number_input(
                "num_experts_per_tok", min_value=1, value=int(spec.num_experts_per_tok or 2)
            )
            spec.moe_intermediate_size = st.number_input(
                "moe_intermediate_size", min_value=1, value=int(spec.moe_intermediate_size or spec.intermediate_size)
            )
        else:
            spec.is_moe = st.checkbox("Is MoE? (override)", value=False)
            if spec.is_moe:
                spec.num_experts = st.number_input("num_experts", min_value=2, value=8)
                spec.num_experts_per_tok = st.number_input("num_experts_per_tok", min_value=1, value=2)
                spec.moe_intermediate_size = st.number_input(
                    "moe_intermediate_size", min_value=1, value=spec.intermediate_size
                )

    if spec.quantization:
        st.markdown(f"**Quantization detected**: `{spec.quantization}`")

    n_total = total_params(spec)
    n_active = active_params(spec)
    cols = st.columns(3)
    cols[0].metric("Total params", f"{n_total/1e9:,.2f} B")
    cols[1].metric("Active params/token", f"{n_active/1e9:,.2f} B")
    cols[2].metric("Architecture", spec.architectures[0] if spec.architectures else "?")


# ---------------------------------------------------------------------------
# Mode + knobs
# ---------------------------------------------------------------------------

st.markdown("---")
mode = st.radio("Mode", ["Inference", "Training"], horizontal=True)


def gpu_picker(prefix: str):
    """Returns (num_gpus, vram_per_gpu_gib)."""
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        gpu_name = st.selectbox(
            "GPU",
            list(GPU_PRESETS.keys()),
            index=list(GPU_PRESETS.keys()).index("H100 80GB"),
            key=f"{prefix}_gpu",
        )
    with c2:
        num_gpus = st.number_input("# GPUs", min_value=1, max_value=1024, value=1, key=f"{prefix}_n")
    with c3:
        default_vram = GPU_PRESETS[gpu_name] or 80
        vram = st.number_input(
            "VRAM/GPU (GiB)",
            min_value=1,
            max_value=2048,
            value=int(default_vram),
            key=f"{prefix}_vram",
        )
    return int(num_gpus), int(vram)


def render_breakdown(result, num_gpus: int, vram_gib: int):
    rows = []
    for k, v in result.per_gpu_buckets.items():
        gib = v / (1024 ** 3)
        rows.append({"Bucket": k, "Per-GPU (GiB)": round(gib, 3)})
    rows.append({"Bucket": "**Total per GPU**", "Per-GPU (GiB)": round(result.per_gpu_gib, 3)})
    st.table(rows)

    fits = result.per_gpu_gib <= vram_gib
    pct = result.per_gpu_gib / vram_gib * 100 if vram_gib else 0
    if fits:
        st.success(f"Fits: {result.per_gpu_gib:.2f} / {vram_gib} GiB per GPU ({pct:.0f}%)")
    else:
        st.error(
            f"Does NOT fit: {result.per_gpu_gib:.2f} / {vram_gib} GiB per GPU ({pct:.0f}%) — "
            "scale up GPUs, shard further, quantize, or shorten context."
        )

    if result.notes:
        with st.expander("Notes"):
            for n in result.notes:
                st.markdown(f"- {n}")


if mode == "Inference":
    st.subheader("Inference")
    c1, c2 = st.columns(2)
    with c1:
        batch = st.number_input("Batch size (concurrent sequences)", min_value=1, value=1)
        max_seq = max(spec.max_position_embeddings, 4096)
        seq = st.slider(
            "Context length (prompt + generation)",
            min_value=128,
            max_value=int(max_seq),
            value=min(4096, int(max_seq)),
            step=128,
        )
    with c2:
        weight_dtype = st.selectbox(
            "Weight precision",
            ["(checkpoint native)", "fp32", "bf16", "fp16", "fp8", "int8", "int4"],
            index=0,
        )
        kv_dtype = st.selectbox("KV-cache precision", ["fp16", "bf16", "fp8", "int8"], index=0)
        serving = st.slider("Serving overhead (vLLM-style slack)", 0.0, 0.30, 0.10, 0.01)

    num_gpus, vram = gpu_picker("inf")
    c1, c2 = st.columns(2)
    with c1:
        tp = st.number_input("Tensor parallel", min_value=1, max_value=num_gpus, value=min(num_gpus, 1))
    with c2:
        pp = st.number_input("Pipeline parallel", min_value=1, max_value=num_gpus, value=1)

    cfg = InferenceConfig(
        batch_size=int(batch),
        seq_len=int(seq),
        weight_dtype=None if weight_dtype.startswith("(") else weight_dtype,
        kv_dtype=kv_dtype,
        serving_overhead_frac=float(serving),
        num_gpus=int(num_gpus),
        tensor_parallel=int(tp),
        pipeline_parallel=int(pp),
    )
    result = estimate(spec, cfg)
    st.markdown("### Per-GPU breakdown")
    render_breakdown(result, num_gpus, vram)


else:  # Training
    st.subheader("Training")

    c1, c2, c3 = st.columns(3)
    with c1:
        method = st.selectbox("Method", ["full", "lora", "qlora", "dora"], index=0)
        optimizer = st.selectbox(
            "Optimizer",
            ["adamw", "adamw_8bit", "adafactor", "lion", "sgd_momentum", "sgd"],
            index=0,
        )
        weight_dtype = st.selectbox(
            "Weight precision (mixed-precision compute dtype)",
            ["bf16", "fp16", "fp32"],
            index=0,
        )
        fp32_master = st.checkbox(
            "fp32 master weights (mixed-precision)",
            value=True,
            help="Off → pure bf16 training, no fp32 master copy",
        )
    with c2:
        micro_batch = st.number_input("Micro-batch / GPU", min_value=1, value=1)
        max_seq = max(spec.max_position_embeddings, 4096)
        seq = st.slider("Sequence length", min_value=128, max_value=int(max_seq), value=min(4096, int(max_seq)), step=128)
        grad_ckpt = st.checkbox("Gradient checkpointing", value=False)
        flash = st.checkbox("Flash attention (no s² scores)", value=True)
    with c3:
        if method in ("lora", "qlora", "dora"):
            lora_rank = st.number_input("LoRA rank", min_value=1, value=16)
            lora_targets = st.selectbox("LoRA targets", ["attn", "attn_mlp", "all"], index=0)
            lora_train_embed = st.checkbox("Also train embeddings/lm_head", value=False)
            qlora_base = st.selectbox(
                "QLoRA base dtype",
                ["int4", "int8", "fp8"],
                index=0,
                disabled=(method != "qlora"),
            )
        else:
            lora_rank = 16
            lora_targets = "attn"
            lora_train_embed = False
            qlora_base = "int4"

    st.markdown("**Hardware & parallelism**")
    num_gpus, vram = gpu_picker("train")
    c1, c2, c3 = st.columns(3)
    with c1:
        parallel = st.selectbox(
            "Parallel strategy",
            ["none", "ddp", "fsdp", "zero1", "zero2", "zero3"],
            index=0 if num_gpus == 1 else 2,
        )
    with c2:
        tp = st.number_input("Tensor parallel", min_value=1, max_value=num_gpus, value=1, key="train_tp")
        pp = st.number_input("Pipeline parallel", min_value=1, max_value=num_gpus, value=1, key="train_pp")
    with c3:
        opt_offload = st.checkbox("CPU offload optimizer state", value=False)
        param_offload = st.checkbox("CPU offload params (ZeRO-Offload)", value=False)

    cfg = TrainingConfig(
        micro_batch_size=int(micro_batch),
        seq_len=int(seq),
        weight_dtype=weight_dtype,
        method=method,
        optimizer=optimizer,
        fp32_master_weights=bool(fp32_master),
        grad_checkpointing=bool(grad_ckpt),
        flash_attention=bool(flash),
        lora_rank=int(lora_rank),
        lora_targets=lora_targets,
        lora_train_embed=bool(lora_train_embed),
        qlora_base_dtype=qlora_base,
        num_gpus=int(num_gpus),
        parallel=parallel,
        tensor_parallel=int(tp),
        pipeline_parallel=int(pp),
        optimizer_offload=bool(opt_offload),
        param_offload=bool(param_offload),
    )
    result = estimate(spec, cfg)
    st.markdown("### Per-GPU breakdown")
    render_breakdown(result, num_gpus, vram)


st.markdown("---")
st.caption(
    "Inference: weight + KV-cache footprint dominates; serving frameworks (vLLM) pre-reserve a slack fraction. "
    "Training: optimizer state + activations + fp32 master typically eat more than the weights themselves. "
    "MoE: all experts are resident in memory; only top-k are active per token."
)
