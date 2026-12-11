# MX training and inference with native PyTorch

Training documentation has moved to the mxfp8 section of [Quantized Training](https://pytorch.org/ao/main/workflows/training.html#mxfp8).

Inference documentation has moved to the the mxfp8, nvfp4 and mxfp4 sections of [Quantized Inference](https://pytorch.org/ao/main/workflows/inference.html).

## FSDP2 MXFP8 All-Gather

`MXTensor` and `WeightWithDynamicMXFP8CastTensor` (`torchao.prototype.mx_formats.fsdp_utils`) implement PyTorch FSDP2 `fsdp_pre_all_gather` / `fsdp_post_all_gather` hooks that transmit quantized FP8 payloads (`1 B/elem`) and E8M0 block-32 scales (`1/32 B/elem`, `1.03125 B/elem` total) across FSDP2 all-gather without BF16 dequantization or receive-side re-quantization.

- **Alignment:** Local 2D weight shards `(N_local, K_local)` must have both dimensions divisible by `block_size=32` and shard evenly across the FSDP mesh.
- **Activation Checkpointing:** When combining `fully_shard(..., reshard_after_forward=True)` with `torch.utils.checkpoint.checkpoint`, pass `fsdp_all_gather_both_orientations=True` on `MXFP8Linear` / `MXFP8TrainingOpConfig` (or `all_gather_both_orientations=True` on `WeightWithDynamicMXFP8CastTensor`) so `PRE_BACKWARD` unsharding provides both rowwise recompute-forward and colwise backward MXFP8 views.
- **Environment:** Python 3.10+, PyTorch 2.14+ (CUDA 12.8+ on NVIDIA SM100 GPUs for hardware `KernelPreference.AUTO` MXFP8 GEMMs; CPU / SM89+ supported via `KernelPreference.EMULATED`).
- **Verification (shapes `(512, 256)` and `(256, 512)` with batch `384` across 2 ranks):**

```bash
# Single-process unit tests
pytest -v test/prototype/mx_formats/test_mxfp8_fsdp2.py

# 2-GPU FSDP2 distributed verification
torchrun --standalone --nproc_per_node=2 test/prototype/mx_formats/test_mxfp8_fsdp2.py
```
