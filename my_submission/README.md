# Gated DeltaNet challenge submission

This directory is the submission root. It contains solution.py, the CUDA/Triton kernel implementations, the optional Backbone, six one-page PDFs under docs/, and the nine-slide final_presentation.pptx.

## Run with the organizer handout

Use a CUDA-enabled Python environment with the organizer handout on the import path. The CUDA toolkit (nvcc), a compatible host C++ compiler, and the supplied model checkpoint must already be available. Dependencies are declared in requirements.txt; Linux uses Triton and Windows development uses triton-windows.

From the organizer handout directory:

    python -m pip install -r PATH_TO_SUBMISSION/requirements.txt
    python evaluate.py PATH_TO_SUBMISSION --out score_candidate.json

The default evaluation uses private model weights. On a small development GPU, the organizer's --share-weights option saves memory; the final Linux validation used private weights. Initialization never modifies the supplied weights. This package relies on the organizer's unchanged gdnbench modules and CUDA loader. Its CUDA library is compiled on first import for the current GPU; no compiled build cache is distributed.

## Implementation and attribution

The custom CUDA and Triton kernels, quantized linear helpers, and optimized backbone orchestration are the original implementation described in the accompanying one-pagers and presentation. The model architecture, checkpoint format, model/reference pipeline, dimensions, and submission interface follow the organizer handout for Qwen3.5-0.8B. Gated DeltaNet mathematics and the chunkwise decomposition follow Yang, Kautz and Hatamizadeh, Gated Delta Networks: Improving Mamba2 with Delta Rule (ICLR 2025), and the handout reference.

PyTorch supplies tensor operations, CUDA graph capture, and library matrix multiplications; Triton supplies the GPU kernel language/compiler; CUDA supplies the C++ GPU runtime/compiler. safetensors and huggingface_hub support the organizer's model-loading workflow. The handout, framework sources, and model weights are provided separately and are not included in this package.

Prefill GEMMs use bf16. Decode GDN qkvzba, attention qkv, and the final LM head use bf16 matrix multiplication. MLP gate/up uses groupwise W8A16; MLP down uses W8A16 for B <= 8 and bf16 otherwise. Attention/GDN output projections stay bf16. Current backbone callers do not enable the optional split-K helpers. Decode CUDA graphs are active; prefill runs eagerly.

## Verified local Linux validation

On December 31, 2026, the final corrected runtime passed a fresh native Linux source build and the full organizer development evaluation on Ubuntu 25.04 under WSL2, using an RTX 5060 Laptop GPU (sm120, 8 GB), Python 3.12.16, PyTorch 2.14.0+cu130, Triton 3.8.0, and nvcc 13.0.88.

- All 58 standard kernel correctness cases passed.
- Private-weight backbone comparison passed: tie-aware top-1 98.65654% over 1,712 positions (23 mismatches), strict top-1 97.83878%, mean KL 0.00100378095, and maximum KL 0.00759728483.
- All 16 standard kernel timing shapes and all four standard model timing scenarios completed. End-to-end geometric mean speedup was 4.03986x on this local device.
- All 10 supplemental kernel cases passed, including batch-512 decode, a 16,384-token prefill, and RMSNorm with 1,048,576 rows.
- Three supplemental end-to-end scenarios completed, including a 4,096-token prompt followed by 256 actual decode calls. Their aggregate synthetic comparison matched 264/266 positions (99.24812%), with mean KL 0.00077003120. This supplemental sample is a diagnostic, separate from the organizer development accuracy gate.

The presentation and backbone PDF report this final Linux evaluation. The other five kernel PDFs explicitly retain historical Windows timings. Historical Windows profiling in the deck and backbone PDF is labelled and may refer to the earlier quantized qkv/head candidate. Paired-median speedups can differ from the ratio of displayed median times.

Two larger supplemental model scenarios (B8/T4096 prefill and B64/context1024/decode32) were omitted on the local 8 GB GPU. Competition L4 execution and hidden-test accuracy remain unverified. Local timings describe the stated device and tested shapes.

All five executable source files in this release are byte-for-byte identical to the candidate used for the successful Linux run. Only README, PDFs, and presentation content changed after that run. The archive contains 14 files; model weights, evaluator files, historical score files, native build caches, and bytecode are excluded.
