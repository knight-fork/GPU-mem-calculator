"""Streamlit UI for the GPU memory calculator — dashboard redesign.

Three-zone layout:
    [ Hero: title + model search bar + spec badges                    ]
    [ Left: configuration panel  | Main: verdict, breakdown, recs, etc.]

Widget pattern: every keyed widget uses *only* `key=`, never `value=`/`index=`.
Defaults live in DEFAULTS and are written into session_state once at boot.
This is the canonical pattern that lets presets write to session_state without
triggering Streamlit's "widget created with default value but also had its
value set via the Session State API" warning.

Run with: `streamlit run app.py`
"""
from __future__ import annotations

import streamlit as st

from dataclasses import replace as _dc_replace

from gpu_mem_calc.fetch import ModelSpec, fetch_model_spec
from gpu_mem_calc.estimate import (
    InferenceConfig,
    TrainingConfig,
    estimate,
    total_params,
    active_params,
)
from gpu_mem_calc.gpus import GPU_PRESETS
from gpu_mem_calc.ui import (
    inject_css,
    badge,
    card_open,
    card_close,
    section_label,
    stacked_bar,
    verdict_card,
    fit_matrix_table,
    SCENARIO_PRESETS,
    apply_preset,
)
from gpu_mem_calc.ui.components import badge_row, recommendations_render
from gpu_mem_calc.ui.recommendations import build_recommendations


GIB = 1024 ** 3


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="LLM GPU Capacity Planner",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()


# ---------------------------------------------------------------------------
# Session-state defaults — set ONCE per session.
# Every widget below references these by `key=` and never re-passes the value.
# ---------------------------------------------------------------------------

DEFAULTS: dict = {
    # State
    "spec": None,
    "fetch_error": None,
    "repo_id": "meta-llama/Llama-3.1-8B-Instruct",

    # Mode
    "mode": "Inference",

    # Inference knobs
    "inf_batch": 1,
    "inf_seq": 4096,
    "inf_weight_dtype": "(checkpoint native)",
    "inf_kv_dtype": "fp16",
    "inf_serving": 0.0,  # Only meaningful for vLLM/TensorRT-LLM/SGLang. 0 for raw HF inference.
    "inf_gpu": "H100 80GB",
    "inf_n": 1,
    "inf_vram": 80,
    "inf_tp": 1,
    "inf_pp": 1,

    # Training knobs
    "train_method": "full",
    "train_optimizer": "adamw",
    "train_weight_dtype": "bf16",
    "train_fp32_master": True,
    "train_micro_batch": 1,
    "train_seq": 4096,
    "train_grad_ckpt": False,
    "train_flash": True,
    "train_lora_rank": 16,
    "train_lora_targets": "attn",
    "train_lora_train_embed": False,
    "train_qlora_base": "int4",
    "train_gpu": "H100 80GB",
    "train_n": 1,
    "train_vram": 80,
    "train_parallel": "none",
    "train_tp": 1,
    "train_pp": 1,
    "train_opt_offload": False,
    "train_param_offload": False,

    # NOTE: ovr_* (spec-override widget) keys are intentionally *not* defaulted
    # here. Streamlit clears widget-bound session_state on st.rerun(), so seeding
    # them with constants would force every rerun (e.g. clicking a preset) to
    # snap them back to those constants — overwriting the values the user just
    # fetched. Instead, ovr_* is hydrated from the *current spec* every render,
    # right before the widgets are created. See `_seed_overrides_from_spec`.
}

for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

INF_DTYPES = ["(checkpoint native)", "fp32", "bf16", "fp16", "fp8", "int8", "int4"]
KV_DTYPES = ["fp16", "bf16", "fp8", "int8"]
TRAIN_METHODS = ["full", "lora", "qlora", "dora"]
OPTIMIZERS = ["adamw", "adamw_8bit", "adafactor", "lion", "sgd_momentum", "sgd"]
TRAIN_DTYPES = ["bf16", "fp16", "fp32"]
LORA_TARGETS = ["attn", "attn_mlp", "all"]
QLORA_BASE_DTYPES = ["int4", "int8", "fp8"]
PARALLEL_KINDS = ["none", "ddp", "fsdp", "zero1", "zero2", "zero3"]


def _safe_index(options: list, value, fallback: int = 0) -> int:
    """Return the index of value in options, or fallback if not present."""
    try:
        return options.index(value)
    except ValueError:
        return fallback


def _clamp(v, lo: int = 1) -> int:
    """Coerce value to int and clamp to >= lo. Used for HF configs that may
    return missing/zero structural fields."""
    try:
        return max(int(v), lo)
    except (TypeError, ValueError):
        return lo


def _seed_overrides_from_spec(spec: ModelSpec) -> None:
    """Seed each ovr_* session_state key from the current spec, but only if the
    key is missing. Streamlit clears widget-bound keys on st.rerun(), so this
    has to run every render — not just at fetch time. Existing user edits are
    preserved because we only `setdefault`-style seed."""
    seeds = {
        "ovr_layers": _clamp(spec.num_hidden_layers),
        "ovr_hidden": _clamp(spec.hidden_size),
        "ovr_q_heads": _clamp(spec.num_attention_heads),
        "ovr_kv_heads": _clamp(spec.num_key_value_heads),
        "ovr_head_dim": _clamp(spec.head_dim),
        "ovr_inter": _clamp(spec.intermediate_size),
        "ovr_vocab": _clamp(spec.vocab_size),
        "ovr_tie": bool(spec.tie_word_embeddings),
        "ovr_dtype": spec.torch_dtype,
    }
    if spec.is_moe:
        seeds["ovr_n_experts"] = _clamp(spec.num_experts or 8)
        seeds["ovr_top_k"] = _clamp(spec.num_experts_per_tok or 2)
        seeds["ovr_moe_inter"] = _clamp(spec.moe_intermediate_size or spec.intermediate_size)
    for k, v in seeds.items():
        st.session_state.setdefault(k, v)


def _reset_overrides_to(spec: ModelSpec) -> None:
    """Force-reset every ovr_* slot to the spec's value. Called when the
    user fetches a NEW model, so the previous model's overrides don't bleed
    into the new spec's view."""
    st.session_state["ovr_layers"] = _clamp(spec.num_hidden_layers)
    st.session_state["ovr_hidden"] = _clamp(spec.hidden_size)
    st.session_state["ovr_q_heads"] = _clamp(spec.num_attention_heads)
    st.session_state["ovr_kv_heads"] = _clamp(spec.num_key_value_heads)
    st.session_state["ovr_head_dim"] = _clamp(spec.head_dim)
    st.session_state["ovr_inter"] = _clamp(spec.intermediate_size)
    st.session_state["ovr_vocab"] = _clamp(spec.vocab_size)
    st.session_state["ovr_tie"] = bool(spec.tie_word_embeddings)
    st.session_state["ovr_dtype"] = spec.torch_dtype
    if spec.is_moe:
        st.session_state["ovr_n_experts"] = _clamp(spec.num_experts or 8)
        st.session_state["ovr_top_k"] = _clamp(spec.num_experts_per_tok or 2)
        st.session_state["ovr_moe_inter"] = _clamp(spec.moe_intermediate_size or spec.intermediate_size)


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="hero">'
    '<div class="hero-title"><span class="hero-dot"></span> GPU Memory Calculator</div>'
    '<div class="hero-subtitle">Plan LLM inference and training capacity before launching jobs.</div>'
    '</div>',
    unsafe_allow_html=True,
)

# Search bar row — repo_id has its own session-state slot, NOT shared with the
# input widget's key (we use `key="repo_id_input"`). We persist the typed value
# into "repo_id" only when Fetch is clicked.
st.markdown('<div class="search-row">', unsafe_allow_html=True)
col_search, col_btn = st.columns([7, 1])
with col_search:
    repo_id = st.text_input(
        "model_id",
        value=st.session_state["repo_id"],
        placeholder="e.g. meta-llama/Llama-3.1-8B-Instruct  ·  mistralai/Mixtral-8x7B-v0.1  ·  Qwen/Qwen3-8B",
        label_visibility="collapsed",
    )
with col_btn:
    fetch_clicked = st.button("Fetch model", type="primary", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

if fetch_clicked and repo_id.strip():
    st.session_state["repo_id"] = repo_id.strip()
    try:
        with st.spinner(f"Fetching {repo_id}..."):
            spec_obj = fetch_model_spec(repo_id.strip())
            st.session_state["spec"] = spec_obj
            st.session_state["fetch_error"] = None
            # Force-reset overrides to the freshly fetched spec — the previous
            # model's values must not leak through.
            _reset_overrides_to(spec_obj)
    except Exception as e:
        st.session_state["spec"] = None
        st.session_state["fetch_error"] = str(e)

if st.session_state["fetch_error"]:
    st.error(f"Fetch failed: {st.session_state['fetch_error']}")

# Build a usable spec — fetched, or a hypothetical default
spec: ModelSpec = st.session_state["spec"] or ModelSpec(
    repo_id="(no model loaded — using Llama-3.1-8B defaults)",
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

# Re-seed any ovr_* keys that were cleared by the last st.rerun(). This must
# happen before any widget below reads them via key=. Existing user edits are
# preserved (setdefault only fills missing keys).
_seed_overrides_from_spec(spec)


def _apply_overrides_to(s: ModelSpec) -> ModelSpec:
    """Build the effective spec from the ovr_* widget values. If structural
    fields differ from the fetched ones, clear total_params so the estimator
    recomputes it from the override values (instead of trusting the cached HF
    safetensors metadata, which would silently shadow user edits)."""
    overrides = {
        "num_hidden_layers": int(st.session_state["ovr_layers"]),
        "hidden_size": int(st.session_state["ovr_hidden"]),
        "num_attention_heads": int(st.session_state["ovr_q_heads"]),
        "num_key_value_heads": int(st.session_state["ovr_kv_heads"]),
        "head_dim": int(st.session_state["ovr_head_dim"]),
        "intermediate_size": int(st.session_state["ovr_inter"]),
        "vocab_size": int(st.session_state["ovr_vocab"]),
        "tie_word_embeddings": bool(st.session_state["ovr_tie"]),
        "torch_dtype": st.session_state["ovr_dtype"],
    }
    if s.is_moe:
        overrides["num_experts"] = int(st.session_state["ovr_n_experts"])
        overrides["num_experts_per_tok"] = int(st.session_state["ovr_top_k"])
        overrides["moe_intermediate_size"] = int(st.session_state["ovr_moe_inter"])
    structural_changed = (
        overrides["num_hidden_layers"] != s.num_hidden_layers
        or overrides["hidden_size"] != s.hidden_size
        or overrides["intermediate_size"] != s.intermediate_size
        or overrides["vocab_size"] != s.vocab_size
        or overrides["tie_word_embeddings"] != s.tie_word_embeddings
        or (s.is_moe and (
            overrides["num_experts"] != s.num_experts
            or overrides["moe_intermediate_size"] != s.moe_intermediate_size
        ))
    )
    out = _dc_replace(s, **overrides)
    if structural_changed:
        out = _dc_replace(out, total_params=0, param_dtypes={})
    return out


# Apply overrides ONCE here — every downstream consumer (badges, estimator,
# recommendations, comparison matrix) reads from the same effective spec.
spec = _apply_overrides_to(spec)

# Spec badges
n_total = total_params(spec)
n_active = active_params(spec) if spec.is_moe else n_total
arch = spec.architectures[0] if spec.architectures else "unknown"
badges_html = [
    badge("model", spec.repo_id, kind="accent"),
    badge("arch", arch),
    badge("params", f"{n_total/1e9:.2f} B", kind="purple"),
]
if spec.is_moe:
    badges_html.append(
        badge("MoE", f"{spec.num_experts} experts · top-{spec.num_experts_per_tok}", kind="orange")
    )
    badges_html.append(badge("active/token", f"{n_active/1e9:.2f} B"))
if spec.quantization:
    qmethod = (
        spec.quantization.get("quant_method")
        or spec.quantization.get("method")
        or "quantized"
    )
    badges_html.append(badge("quantization", str(qmethod), kind="yellow"))
badges_html.append(badge("dtype", spec.torch_dtype))
badges_html.append(badge("ctx", f"{spec.max_position_embeddings:,}"))
badges_html.append(badge("vocab", f"{spec.vocab_size:,}"))
badges_html.append(badge("kv heads", f"{spec.num_key_value_heads}/{spec.num_attention_heads}"))
badge_row(badges_html)


# ---------------------------------------------------------------------------
# Scenario presets row — clicking writes session_state then reruns.
# We track the active preset so the matching button can render as primary
# (highlighted). Default on first load is the HF inference preset.
# ---------------------------------------------------------------------------

DEFAULT_PRESET = "GPU inference (HF / transformers)"

if "active_preset" not in st.session_state:
    st.session_state["active_preset"] = DEFAULT_PRESET
    apply_preset(DEFAULT_PRESET, st.session_state)

st.markdown('<div class="section-label" style="margin-top:18px;">Scenarios</div>', unsafe_allow_html=True)
st.markdown('<div class="preset-row">', unsafe_allow_html=True)
preset_cols = st.columns(len(SCENARIO_PRESETS))
for (name, _), col in zip(SCENARIO_PRESETS.items(), preset_cols):
    with col:
        is_active = st.session_state.get("active_preset") == name
        if st.button(
            name,
            key=f"preset_{name}",
            use_container_width=True,
            type=("primary" if is_active else "secondary"),
        ):
            apply_preset(name, st.session_state)
            st.session_state["active_preset"] = name
            st.rerun()
st.markdown('</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Two-column body: [ config | results ]
# ---------------------------------------------------------------------------

left, right = st.columns([1, 2.3], gap="large")


# ============================================================================
# LEFT: configuration panel
# ============================================================================

with left:
    st.markdown('<div class="config-card">', unsafe_allow_html=True)

    card_open("Mode")
    st.radio(
        "mode_radio",
        ["Inference", "Training"],
        horizontal=True,
        label_visibility="collapsed",
        key="mode",
    )
    card_close()

    mode = st.session_state["mode"]

    # -------- INFERENCE --------
    if mode == "Inference":
        card_open("Workload")
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("Batch size", min_value=1, key="inf_batch")
        with c2:
            max_seq = max(spec.max_position_embeddings, 4096)
            # Clamp existing value into the new range (max_position_embeddings
            # may have shrunk after a different model was fetched)
            st.session_state["inf_seq"] = min(int(st.session_state["inf_seq"]), int(max_seq))
            st.slider("Context length", min_value=128, max_value=int(max_seq), step=128, key="inf_seq")
        card_close()

        card_open("Precision")
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("Weights", INF_DTYPES, key="inf_weight_dtype")
        with c2:
            st.selectbox("KV cache", KV_DTYPES, key="inf_kv_dtype")
        st.slider(
            "Serving slack (vLLM / TensorRT only)",
            0.0, 0.30, step=0.01, key="inf_serving",
            help="vLLM and TensorRT-LLM pre-reserve a fraction of VRAM for the paged-KV pool "
                 "(gpu_memory_utilization). Set to 0 for raw transformers / single-GPU inference — "
                 "those frameworks don't pre-reserve memory.",
        )
        card_close()

        card_open("Hardware")
        gpu_keys = list(GPU_PRESETS.keys())
        st.selectbox("GPU", gpu_keys, key="inf_gpu")
        # Keep VRAM in sync with the GPU preset on selection (only when preset has a value)
        preset_vram = GPU_PRESETS[st.session_state["inf_gpu"]]
        if preset_vram and preset_vram != st.session_state.get("_inf_last_gpu_vram"):
            st.session_state["inf_vram"] = preset_vram
            st.session_state["_inf_last_gpu_vram"] = preset_vram
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("# GPUs", min_value=1, max_value=1024, key="inf_n")
        with c2:
            st.number_input("VRAM/GPU (GiB)", min_value=1, max_value=2048, key="inf_vram")

        # When the HF/transformers preset is active and the user bumps GPU
        # count, auto-rewrite parallel knobs to match device_map='auto'
        # semantics: PP=num_gpus, TP=1. We only do this on actual *changes*
        # to inf_n so the user's manual TP/PP edits aren't clobbered.
        last_n_key = "_inf_last_n_for_hf_preset"
        if st.session_state.get("active_preset") == DEFAULT_PRESET:
            current_n = int(st.session_state["inf_n"])
            if st.session_state.get(last_n_key) != current_n:
                st.session_state["inf_pp"] = current_n  # device_map='auto' is naive PP
                st.session_state["inf_tp"] = 1
                st.session_state[last_n_key] = current_n

        c1, c2 = st.columns(2)
        with c1:
            st.session_state["inf_tp"] = min(st.session_state["inf_tp"], st.session_state["inf_n"])
            st.number_input(
                "Tensor parallel", min_value=1, max_value=int(st.session_state["inf_n"]),
                key="inf_tp",
                help="Splits each layer's matrices across GPUs. Supported by vLLM, "
                     "TensorRT-LLM, Megatron, and HF transformers 4.45+ via tp_plan='auto'. "
                     "NOT supported by HF device_map='auto' (use Pipeline parallel instead).",
            )
        with c2:
            st.session_state["inf_pp"] = min(st.session_state["inf_pp"], st.session_state["inf_n"])
            st.number_input(
                "Pipeline parallel", min_value=1, max_value=int(st.session_state["inf_n"]),
                key="inf_pp",
                help="Splits whole layers across GPUs. This is what HF device_map='auto' does — "
                     "naive layer placement, only one GPU active at a time, no speedup.",
            )
        card_close()

        wd = st.session_state["inf_weight_dtype"]
        num_gpus = int(st.session_state["inf_n"])
        vram = int(st.session_state["inf_vram"])
        cfg = InferenceConfig(
            batch_size=int(st.session_state["inf_batch"]),
            seq_len=int(st.session_state["inf_seq"]),
            weight_dtype=None if wd.startswith("(") else wd,
            kv_dtype=st.session_state["inf_kv_dtype"],
            serving_overhead_frac=float(st.session_state["inf_serving"]),
            vram_per_gpu_bytes=vram * (1024 ** 3),
            num_gpus=num_gpus,
            tensor_parallel=int(st.session_state["inf_tp"]),
            pipeline_parallel=int(st.session_state["inf_pp"]),
        )

    # -------- TRAINING --------
    else:
        card_open("Method")
        st.selectbox("Training method", TRAIN_METHODS, key="train_method")
        card_close()

        card_open("Workload")
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("Micro-batch / GPU", min_value=1, key="train_micro_batch")
        with c2:
            max_seq = max(spec.max_position_embeddings, 4096)
            st.session_state["train_seq"] = min(int(st.session_state["train_seq"]), int(max_seq))
            st.slider("Sequence length", min_value=128, max_value=int(max_seq), step=128, key="train_seq")
        card_close()

        card_open("Precision & optimizer")
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("Compute dtype", TRAIN_DTYPES, key="train_weight_dtype")
            st.selectbox("Optimizer", OPTIMIZERS, key="train_optimizer")
        with c2:
            st.checkbox("fp32 master weights", key="train_fp32_master")
            st.checkbox("Gradient checkpointing", key="train_grad_ckpt")
            st.checkbox("Flash attention", key="train_flash")
        card_close()

        if st.session_state["train_method"] in ("lora", "qlora", "dora"):
            with st.expander("Adapter settings", expanded=True):
                c1, c2 = st.columns(2)
                with c1:
                    st.number_input("LoRA rank", min_value=1, key="train_lora_rank")
                    st.selectbox("Targets", LORA_TARGETS, key="train_lora_targets")
                with c2:
                    st.checkbox("Train embeddings/lm_head", key="train_lora_train_embed")
                    st.selectbox(
                        "QLoRA base dtype",
                        QLORA_BASE_DTYPES,
                        key="train_qlora_base",
                        disabled=(st.session_state["train_method"] != "qlora"),
                    )

        card_open("Hardware")
        gpu_keys = list(GPU_PRESETS.keys())
        st.selectbox("GPU", gpu_keys, key="train_gpu")
        preset_vram = GPU_PRESETS[st.session_state["train_gpu"]]
        if preset_vram and preset_vram != st.session_state.get("_train_last_gpu_vram"):
            st.session_state["train_vram"] = preset_vram
            st.session_state["_train_last_gpu_vram"] = preset_vram
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("# GPUs", min_value=1, max_value=1024, key="train_n")
        with c2:
            st.number_input("VRAM/GPU (GiB)", min_value=1, max_value=2048, key="train_vram")
        card_close()

        with st.expander("Sharding · ZeRO / FSDP / TP / PP", expanded=False):
            st.selectbox("Strategy", PARALLEL_KINDS, key="train_parallel")
            c1, c2 = st.columns(2)
            with c1:
                st.session_state["train_tp"] = min(st.session_state["train_tp"], int(st.session_state["train_n"]))
                st.number_input("Tensor parallel", min_value=1, max_value=int(st.session_state["train_n"]), key="train_tp")
            with c2:
                st.session_state["train_pp"] = min(st.session_state["train_pp"], int(st.session_state["train_n"]))
                st.number_input("Pipeline parallel", min_value=1, max_value=int(st.session_state["train_n"]), key="train_pp")

        with st.expander("CPU offload", expanded=False):
            st.checkbox("Offload optimizer state", key="train_opt_offload")
            st.checkbox("Offload params (ZeRO-Offload)", key="train_param_offload")

        cfg = TrainingConfig(
            micro_batch_size=int(st.session_state["train_micro_batch"]),
            seq_len=int(st.session_state["train_seq"]),
            weight_dtype=st.session_state["train_weight_dtype"],
            method=st.session_state["train_method"],
            optimizer=st.session_state["train_optimizer"],
            fp32_master_weights=bool(st.session_state["train_fp32_master"]),
            grad_checkpointing=bool(st.session_state["train_grad_ckpt"]),
            flash_attention=bool(st.session_state["train_flash"]),
            lora_rank=int(st.session_state["train_lora_rank"]),
            lora_targets=st.session_state["train_lora_targets"],
            lora_train_embed=bool(st.session_state["train_lora_train_embed"]),
            qlora_base_dtype=st.session_state["train_qlora_base"],
            num_gpus=int(st.session_state["train_n"]),
            parallel=st.session_state["train_parallel"],
            tensor_parallel=int(st.session_state["train_tp"]),
            pipeline_parallel=int(st.session_state["train_pp"]),
            optimizer_offload=bool(st.session_state["train_opt_offload"]),
            param_offload=bool(st.session_state["train_param_offload"]),
        )
        num_gpus = int(st.session_state["train_n"])
        vram = int(st.session_state["train_vram"])

    # Spec override expander (always available, tucked away).
    # Override widget keys live in their own session-state slots to avoid
    # mutating `spec` in place during render. We apply the overrides AFTER.
    with st.expander("Override model spec (advanced)", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("num_hidden_layers", min_value=1, key="ovr_layers")
            st.number_input("hidden_size", min_value=1, key="ovr_hidden")
            st.number_input("num_attention_heads", min_value=1, key="ovr_q_heads")
            st.number_input("num_key_value_heads", min_value=1, key="ovr_kv_heads")
            st.number_input("head_dim", min_value=1, key="ovr_head_dim")
        with c2:
            st.number_input("intermediate_size", min_value=1, key="ovr_inter")
            st.number_input("vocab_size", min_value=1, key="ovr_vocab")
            st.checkbox("tie_word_embeddings", key="ovr_tie")
            dtype_options = ["bfloat16", "float16", "float32", "float8_e4m3fn"]
            if st.session_state["ovr_dtype"] not in dtype_options:
                dtype_options = [st.session_state["ovr_dtype"]] + dtype_options
            st.selectbox("torch_dtype", dtype_options, key="ovr_dtype")
        if spec.is_moe:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.number_input("num_experts", min_value=1, key="ovr_n_experts")
            with c2:
                st.number_input("top-k", min_value=1, key="ovr_top_k")
            with c3:
                st.number_input("moe_intermediate_size", min_value=1, key="ovr_moe_inter")

    # NOTE: overrides were already applied above (right after _seed_overrides_from_spec)
    # so the badges, estimator, and matrix all use the same effective spec.
    # The override widgets above just edit session_state; the next rerun picks
    # up their new values via _apply_overrides_to.

    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================================
# RIGHT: results
# ============================================================================

with right:
    result = estimate(spec, cfg)
    required_gib = result.per_gpu_gib
    capacity_gib = float(vram)
    headroom_gib = capacity_gib - required_gib
    fits = required_gib <= capacity_gib
    tight = fits and (required_gib / capacity_gib) >= 0.85

    # Compute min_gpus_needed by actually re-running the estimator at higher
    # GPU counts on the same VRAM tier — much more accurate than the linear
    # extrapolation we used before, since it respects KV-shard caps, FSDP
    # sharding rules, and activations that don't shard.
    def _required_at(n_gpus: int) -> float:
        """Re-estimate required per-GPU memory at n_gpus, on the user's vram tier."""
        if isinstance(cfg, InferenceConfig):
            cur_tp, cur_pp = cfg.tensor_parallel, cfg.pipeline_parallel
            if cur_pp > 1 and cur_tp == 1:
                tp, pp = 1, n_gpus
            elif cur_tp > 1 and cur_pp == 1:
                tp, pp = n_gpus, 1
            elif cur_tp == 1 and cur_pp == 1:
                tp, pp = n_gpus, 1
            else:
                tp = min(cur_tp, n_gpus); pp = max(1, n_gpus // tp)
            new = InferenceConfig(
                batch_size=cfg.batch_size, seq_len=cfg.seq_len,
                weight_dtype=cfg.weight_dtype, kv_dtype=cfg.kv_dtype,
                serving_overhead_frac=cfg.serving_overhead_frac,
                vram_per_gpu_bytes=int(capacity_gib * (1024 ** 3)),
                num_gpus=n_gpus, tensor_parallel=tp, pipeline_parallel=pp,
            )
        else:
            par = cfg.parallel if (n_gpus == 1 or cfg.parallel != "none") else "fsdp"
            new = TrainingConfig(
                micro_batch_size=cfg.micro_batch_size, seq_len=cfg.seq_len,
                weight_dtype=cfg.weight_dtype, method=cfg.method, optimizer=cfg.optimizer,
                fp32_master_weights=cfg.fp32_master_weights,
                grad_checkpointing=cfg.grad_checkpointing, flash_attention=cfg.flash_attention,
                lora_rank=cfg.lora_rank, lora_targets=cfg.lora_targets,
                lora_train_embed=cfg.lora_train_embed, qlora_base_dtype=cfg.qlora_base_dtype,
                num_gpus=n_gpus, parallel=par,
                tensor_parallel=min(cfg.tensor_parallel, n_gpus),
                pipeline_parallel=min(cfg.pipeline_parallel, n_gpus),
                optimizer_offload=cfg.optimizer_offload, param_offload=cfg.param_offload,
            )
        return estimate(spec, new).per_gpu_gib

    if fits:
        min_gpus_needed = num_gpus
    else:
        min_gpus_needed = num_gpus
        # Sweep up powers of 2 (1,2,4,8,16,32,64,128) until it fits or we cap out
        for candidate in [1, 2, 4, 8, 16, 32, 64, 128]:
            if candidate <= num_gpus:
                continue
            if _required_at(candidate) <= capacity_gib:
                min_gpus_needed = candidate
                break
        else:
            min_gpus_needed = 128  # capped — the user is in deep trouble

    dom_label, dom_bytes = max(result.per_gpu_buckets.items(), key=lambda kv: kv[1])
    dom_share = dom_bytes / max(1, sum(result.per_gpu_buckets.values()))
    if fits and not tight:
        explain = (
            f"Comfortably fits on {num_gpus}× {capacity_gib:.0f} GiB GPU. "
            f"Dominant bucket: {dom_label} ({dom_share:.0%})."
        )
    elif tight:
        explain = (
            f"Fits, but uses {required_gib/capacity_gib:.0%} of capacity. "
            f"Watch for fragmentation under real workloads."
        )
    else:
        explain = (
            f"Over budget by {required_gib - capacity_gib:.2f} GiB per GPU. "
            f"Dominant bucket: {dom_label} ({dom_share:.0%}). See suggestions below."
        )

    verdict_card(
        fits=fits,
        tight=tight,
        required_gib=required_gib,
        capacity_gib=capacity_gib,
        headroom_gib=headroom_gib,
        min_gpus_needed=min_gpus_needed,
        explanation=explain,
    )

    card_open("Per-GPU memory breakdown", right_html=f'<span class="dim mono">{result.mode}</span>')
    stacked_bar(result.per_gpu_buckets, capacity_bytes=int(capacity_gib * GIB))

    section_label("Detail")
    rows = []
    total_used = sum(result.per_gpu_buckets.values())
    for k, v in result.per_gpu_buckets.items():
        gib = v / GIB
        share = v / max(1, total_used) * 100
        rows.append({"Bucket": k, "Per-GPU (GiB)": f"{gib:.3f}", "Share": f"{share:.1f}%"})
    st.table(rows)

    if result.notes:
        section_label("Notes")
        for n in result.notes:
            st.markdown(
                f'<div class="dim" style="font-size:12.5px; line-height:1.6;">· {n}</div>',
                unsafe_allow_html=True,
            )
    card_close()

    card_open("How to make it fit" if not fits else ("Optimization suggestions" if tight else "Suggestions"))
    deficit = required_gib - capacity_gib
    recs = build_recommendations(
        result=result,
        cfg=cfg,
        spec_quantized=bool(spec.quantization),
        capacity_gib=capacity_gib,
        num_gpus=num_gpus,
        deficit_gib=deficit,
        is_moe=spec.is_moe,
    )
    recommendations_render(recs)
    card_close()

    # Comparison matrix
    card_open(
        "GPU × count fit matrix",
        right_html='<span class="dim mono">same workload, different hardware</span>',
    )

    compare_gpus = [
        ("RTX 4090 24GB", 24),
        ("L40S 48GB", 48),
        ("A100 40GB", 40),
        ("A100 80GB", 80),
        ("H100 80GB", 80),
        ("H200 141GB", 141),
        ("B200 192GB", 192),
    ]
    compare_counts = [1, 2, 4, 8]

    def _eval_at(n_gpus: int, vram_gib: float) -> float:
        """Re-estimate at a given GPU count, while keeping the user's
        parallelism *style*. If they were running PP-dominant (HF auto), we
        scale PP. If TP-dominant (vLLM), we scale TP. If neither (n_gpus=1
        baseline), default to TP scaling for inference and FSDP for training."""
        if isinstance(cfg, InferenceConfig):
            cur_tp, cur_pp = cfg.tensor_parallel, cfg.pipeline_parallel
            if cur_pp > 1 and cur_tp == 1:
                # PP-dominant (HF device_map='auto') — scale PP
                tp, pp = 1, n_gpus
            elif cur_tp > 1 and cur_pp == 1:
                # TP-dominant (vLLM) — scale TP
                tp, pp = n_gpus, 1
            elif cur_tp == 1 and cur_pp == 1:
                # No parallelism set — default to TP for inference comparisons
                tp, pp = n_gpus, 1
            else:
                # Mixed: keep ratio
                tp = min(cur_tp, n_gpus)
                pp = max(1, n_gpus // tp)
            new = InferenceConfig(
                batch_size=cfg.batch_size,
                seq_len=cfg.seq_len,
                weight_dtype=cfg.weight_dtype,
                kv_dtype=cfg.kv_dtype,
                serving_overhead_frac=cfg.serving_overhead_frac,
                vram_per_gpu_bytes=int(vram_gib * (1024 ** 3)),
                num_gpus=n_gpus,
                tensor_parallel=tp,
                pipeline_parallel=pp,
            )
        else:
            par = cfg.parallel if (n_gpus == 1 or cfg.parallel != "none") else "fsdp"
            new = TrainingConfig(
                micro_batch_size=cfg.micro_batch_size,
                seq_len=cfg.seq_len,
                weight_dtype=cfg.weight_dtype,
                method=cfg.method,
                optimizer=cfg.optimizer,
                fp32_master_weights=cfg.fp32_master_weights,
                grad_checkpointing=cfg.grad_checkpointing,
                flash_attention=cfg.flash_attention,
                lora_rank=cfg.lora_rank,
                lora_targets=cfg.lora_targets,
                lora_train_embed=cfg.lora_train_embed,
                qlora_base_dtype=cfg.qlora_base_dtype,
                num_gpus=n_gpus,
                parallel=par,
                tensor_parallel=min(cfg.tensor_parallel, n_gpus),
                pipeline_parallel=min(cfg.pipeline_parallel, n_gpus),
                optimizer_offload=cfg.optimizer_offload,
                param_offload=cfg.param_offload,
            )
        return estimate(spec, new).per_gpu_gib

    matrix_rows = []
    for gname, vram_g in compare_gpus:
        cols = {}
        for n in compare_counts:
            # _eval_at now takes vram so the serving slack (% of VRAM) is
            # computed against this row's GPU, not the user's selected one.
            req = _eval_at(n, float(vram_g))
            ratio = req / vram_g
            if ratio <= 0.85:
                status = "ok"
            elif ratio <= 1.0:
                status = "tight"
            else:
                status = "fail"
            cols[n] = {"status": status, "gib": req, "capacity_gib": float(vram_g)}
        matrix_rows.append({"gpu": gname, "vram": vram_g, "columns": cols})
    fit_matrix_table(matrix_rows)

    st.markdown(
        '<div class="dim mono" style="font-size:11.5px; margin-top:8px;">'
        '✓ comfortable &nbsp;·&nbsp; ▲ &gt; 85% utilization &nbsp;·&nbsp; ✕ does not fit. '
        'Numbers are GiB required per GPU.</div>',
        unsafe_allow_html=True,
    )
    card_close()


# Footer
st.markdown(
    '<div class="dim" style="text-align:center; font-size:11.5px; margin-top:24px;">'
    'Estimates within ~10–20% of real runs. Use a profiler before committing capacity. '
    '<span class="mono">·</span> Sharding assumes balanced placement; MoE keeps all experts resident.'
    '</div>',
    unsafe_allow_html=True,
)
