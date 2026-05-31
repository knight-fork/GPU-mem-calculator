"""GPU presets: name -> VRAM in GiB."""

GPU_PRESETS: dict[str, int] = {
    "Custom": 0,
    "A100 40GB": 40,
    "A100 80GB": 80,
    "H100 80GB": 80,
    "H200 141GB": 141,
    "B200 192GB": 192,
    "L40S 48GB": 48,
    "L4 24GB": 24,
    "RTX 4090 24GB": 24,
    "RTX 5090 32GB": 32,
    "RTX 3090 24GB": 24,
    "RTX A6000 48GB": 48,
    "RTX 6000 Ada 48GB": 48,
    "MI300X 192GB": 192,
    "TPU v5e (HBM 16GB)": 16,
}
