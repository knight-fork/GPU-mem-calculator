"""Fetch a normalized ModelSpec from a Hugging Face repo ID.

We pull `config.json` and (when present) `model.safetensors.index.json`. The
config gives us structural fields; the index gives us a reliable parameter
count via `metadata.total_size`. MoE field names vary by architecture, so we
detect via `config.architectures` and map them to a single schema.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any

import requests

HF_BASE = "https://huggingface.co"


# Map architecture name (substring match, case-insensitive) -> MoE field names.
# Each entry is (num_experts_field, moe_intermediate_field, shared_experts_field).
MOE_ARCH_MAP: list[tuple[str, str, str | None, str | None]] = [
    ("mixtral", "num_local_experts", "intermediate_size", None),
    ("qwen2moe", "num_experts", "moe_intermediate_size", "shared_expert_intermediate_size"),
    ("qwen3moe", "num_experts", "moe_intermediate_size", None),
    ("deepseek", "n_routed_experts", "moe_intermediate_size", "n_shared_experts"),
    ("dbrx", "num_experts", "ffn_hidden_size", None),
    ("jamba", "num_experts", "intermediate_size", None),
    ("phimoe", "num_local_experts", "intermediate_size", None),
    ("granitemoe", "num_local_experts", "intermediate_size", None),
]


@dataclass
class ModelSpec:
    repo_id: str
    architectures: list[str]

    # Core transformer dims
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    max_position_embeddings: int
    torch_dtype: str  # "bfloat16", "float16", "float32", "float8_e4m3fn", ...

    # MoE (zero / None for dense models)
    is_moe: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    n_shared_experts: int = 0
    first_k_dense_replace: int = 0  # number of leading dense layers in DeepSeek-style MoE
    moe_layer_freq: int = 1  # 1 = every layer is MoE after the dense prefix

    # Quantization (None if checkpoint is unquantized)
    quantization: dict[str, Any] | None = None

    # Total params (preferred: from safetensors index or HF API). 0 if unknown.
    total_params: int = 0
    # Per-dtype param counts from HF safetensors metadata, if available
    param_dtypes: dict[str, int] = field(default_factory=dict)

    # Raw config for inspection / overrides
    raw_config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("raw_config", None)
        return d


def _hf_get(url: str, token: str | None) -> requests.Response:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return requests.get(url, headers=headers, timeout=20)


def _fetch_json(repo_id: str, filename: str, token: str | None) -> dict[str, Any] | None:
    url = f"{HF_BASE}/{repo_id}/resolve/main/{filename}"
    r = _hf_get(url, token)
    if r.status_code == 200:
        return r.json()
    return None


def _fetch_safetensors_metadata(repo_id: str, token: str | None) -> dict[str, Any] | None:
    """Try the HF API endpoint that returns per-dtype param counts."""
    url = f"{HF_BASE}/api/models/{repo_id}"
    r = _hf_get(url, token)
    if r.status_code != 200:
        return None
    info = r.json()
    return info.get("safetensors")


def _detect_moe(config: dict[str, Any]) -> tuple[bool, str | None, str | None, str | None]:
    archs = config.get("architectures") or []
    arch_lower = " ".join(a.lower() for a in archs)
    for key, n_experts, moe_inter, shared in MOE_ARCH_MAP:
        if key in arch_lower:
            return True, n_experts, moe_inter, shared
    # Fallback: if any plausible expert field is present, treat as MoE
    for cand in ("num_local_experts", "num_experts", "n_routed_experts"):
        if cand in config and int(config[cand]) > 1:
            return True, cand, "moe_intermediate_size" if "moe_intermediate_size" in config else "intermediate_size", None
    return False, None, None, None


def fetch_model_spec(repo_id: str, token: str | None = None) -> ModelSpec:
    """Fetch and normalize the structural fields we need.

    Raises RuntimeError if config.json can't be fetched.
    """
    if token is None:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    config = _fetch_json(repo_id, "config.json", token)
    if config is None:
        raise RuntimeError(
            f"Could not fetch config.json for {repo_id!r}. "
            f"If the model is gated, set HF_TOKEN."
        )

    archs = config.get("architectures") or []

    # Multimodal models (e.g. Kimi-VL, LLaVA, Qwen-VL) put the text decoder's
    # transformer dims under a nested config — typically `text_config`,
    # `language_config`, or `llm_config`. The top-level config has 0 layers.
    text_cfg = config
    if int(config.get("num_hidden_layers") or 0) == 0:
        for nested_key in ("text_config", "language_config", "llm_config", "decoder", "language_model"):
            nested = config.get(nested_key)
            if isinstance(nested, dict) and int(nested.get("num_hidden_layers") or 0) > 0:
                text_cfg = nested
                break

    n_layers = int(text_cfg.get("num_hidden_layers") or text_cfg.get("n_layer") or 0)
    hidden = int(text_cfg.get("hidden_size") or text_cfg.get("d_model") or 0)
    n_heads = int(text_cfg.get("num_attention_heads") or text_cfg.get("n_head") or 0)
    n_kv = int(text_cfg.get("num_key_value_heads") or n_heads)
    head_dim = int(text_cfg.get("head_dim") or (hidden // n_heads if n_heads else 0))
    inter = int(text_cfg.get("intermediate_size") or text_cfg.get("ffn_dim") or (4 * hidden))
    vocab = int(text_cfg.get("vocab_size") or config.get("vocab_size") or 0)
    tie = bool(text_cfg.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
    max_pos = int(text_cfg.get("max_position_embeddings") or config.get("max_position_embeddings") or text_cfg.get("n_positions") or 4096)
    dtype = str(text_cfg.get("torch_dtype") or config.get("torch_dtype") or "bfloat16")

    spec = ModelSpec(
        repo_id=repo_id,
        architectures=archs,
        num_hidden_layers=n_layers,
        hidden_size=hidden,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        intermediate_size=inter,
        vocab_size=vocab,
        tie_word_embeddings=tie,
        max_position_embeddings=max_pos,
        torch_dtype=dtype,
        raw_config=config,
    )

    # MoE detection + field mapping. Some multimodal configs hide MoE under
    # text_config too — try the nested config first, then the top-level.
    moe_src = text_cfg if any(k in text_cfg for k in ("num_local_experts", "num_experts", "n_routed_experts")) else config
    is_moe, n_experts_key, moe_inter_key, shared_key = _detect_moe(moe_src)
    if is_moe:
        spec.is_moe = True
        spec.num_experts = int(moe_src.get(n_experts_key, 0)) if n_experts_key else 0
        spec.num_experts_per_tok = int(moe_src.get("num_experts_per_tok") or moe_src.get("moe_top_k") or 2)
        if moe_inter_key:
            spec.moe_intermediate_size = int(moe_src.get(moe_inter_key) or 0)
        if shared_key and shared_key in moe_src:
            v = moe_src[shared_key]
            # DeepSeek's n_shared_experts is a count; Qwen's *_intermediate_size is a width.
            # We store as count when small; otherwise treat as width and approximate count.
            if isinstance(v, int) and v < 64:
                spec.n_shared_experts = v
            else:
                # width-based: approximate as one shared expert with that width
                spec.n_shared_experts = 1
                # Stash width on raw_config so estimator can use it
                spec.raw_config["_shared_expert_intermediate_size"] = int(v)
        spec.first_k_dense_replace = int(moe_src.get("first_k_dense_replace") or 0)
        spec.moe_layer_freq = int(moe_src.get("moe_layer_freq") or 1)

    # Quantization
    qc = config.get("quantization_config")
    if qc:
        spec.quantization = qc

    # Total params: prefer HF API safetensors block, fall back to safetensors index.
    sf = _fetch_safetensors_metadata(repo_id, token)
    if sf and isinstance(sf, dict):
        params_by_dtype = sf.get("parameters") or {}
        if isinstance(params_by_dtype, dict):
            spec.param_dtypes = {k: int(v) for k, v in params_by_dtype.items()}
            spec.total_params = int(sf.get("total") or sum(spec.param_dtypes.values()))

    if spec.total_params == 0:
        idx = _fetch_json(repo_id, "model.safetensors.index.json", token)
        if idx and isinstance(idx, dict):
            meta = idx.get("metadata") or {}
            total_bytes = int(meta.get("total_size") or 0)
            if total_bytes > 0:
                # We don't know dtype mix from the index alone; assume the
                # config's torch_dtype is the dominant precision.
                from .estimate import BYTES_PER_DTYPE
                bpp = BYTES_PER_DTYPE.get(_normalize_dtype(dtype), 2)
                spec.total_params = total_bytes // bpp

    return spec


def _normalize_dtype(s: str) -> str:
    s = s.lower()
    if "bfloat16" in s or s == "bf16":
        return "bf16"
    if "float16" in s or s == "fp16" or s == "half":
        return "fp16"
    if "float32" in s or s == "fp32" or s == "float":
        return "fp32"
    if "float8" in s or "fp8" in s:
        return "fp8"
    if "int8" in s:
        return "int8"
    if "int4" in s or "uint4" in s:
        return "int4"
    return "bf16"
