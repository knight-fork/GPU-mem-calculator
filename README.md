# gpu_mem_calc

A simple GPU memory calculator for LLM inference and training. Point it at a Hugging Face model ID, pick a mode + hardware, and get a per-bucket VRAM breakdown with a fit indicator.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open the URL it prints. Enter a model ID (e.g. `meta-llama/Llama-3.1-8B-Instruct`, `mistralai/Mixtral-8x7B-v0.1`, `Qwen/Qwen2.5-72B-Instruct`, `deepseek-ai/DeepSeek-V2-Lite`), click **Fetch**, then tweak knobs.

Public models work without a token. For gated models, set `HF_TOKEN` in your environment.

## What it computes

**Inference**
- Weights (per-GPU after sharding / TP)
- KV cache: `2 · n_layers · n_kv_heads · head_dim · seq · batch · dtype_bytes`, accounting for GQA
- Activations: a small per-token allowance (flash-attention-friendly: no s² term)
- Serving overhead (vLLM-style pre-reservation slack)

**Training**
- Weights, gradients, optimizer state, optional fp32 master weights
- Activations (with/without gradient checkpointing, with/without flash attention)
- LoRA / QLoRA / DoRA: frozen base + trainable adapter sizing
- FSDP / ZeRO-1/2/3 sharding across GPUs
- CPU offload (optimizer-only or full ZeRO-Offload)

MoE is detected from `config.architectures` and the right expert-count field is used (Mixtral / Qwen / DeepSeek). Quantized checkpoints (`quantization_config`) are read for their bit-width instead of assuming bf16.

## Library use

```python
from gpu_mem_calc.fetch import fetch_model_spec
from gpu_mem_calc.estimate import estimate, InferenceConfig

spec = fetch_model_spec("meta-llama/Llama-3.1-8B-Instruct")
result = estimate(spec, InferenceConfig(batch_size=1, seq_len=4096))
print(result.breakdown_gb())
```
