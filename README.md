# Gated DeltaNet kernel submission

Custom CUDA and Triton kernels, plus an optimized Qwen3.5-0.8B backbone, for the IICPC AI Hackathon Gated DeltaNet challenge. The five kernel entry points cover convolution prefill/decode, GDN prefill/decode, and gated RMSNorm.

The executable source matches the candidate that passed local Linux development validation on December 31, 2026. This repository contains the submission and its documentation; running the evaluation also requires the separately supplied organizer handout and model checkpoint.

## Repository contents

| Path | Purpose |
| --- | --- |
| [`my_submission/solution.py`](my_submission/solution.py) | Organizer entry point: five kernel functions and the optional `Backbone` class |
| [`my_submission/gdn_cuda_kernels.cu`](my_submission/gdn_cuda_kernels.cu) | Convolution, GDN decode, RMSNorm, and fused backbone CUDA kernels |
| [`my_submission/gdn_prefill_triton.py`](my_submission/gdn_prefill_triton.py) | Chunkwise GDN prefill and attention helpers |
| [`my_submission/gdn_int8.py`](my_submission/gdn_int8.py) | Weight quantization and W8A16 linear helpers |
| [`my_submission/backbone.py`](my_submission/backbone.py) | Fused projections, recurrent state, attention caches, and decode CUDA graphs |
| [`my_submission/docs/`](my_submission/docs/) | Six one-page implementation reports |
| [`my_submission/final_presentation.pptx`](my_submission/final_presentation.pptx) | Nine-slide presentation |
| [`scripts/package_submission.py`](scripts/package_submission.py) | CPU-only integrity checks and deterministic submission packaging |
| [`validation/local-linux.json`](validation/local-linux.json) | Recorded environment, results, validation scope, and file hashes |

Model weights, organizer evaluator/framework files, native libraries, generated archives, caches, local logs, and backups are excluded from version control.

## Setup and evaluation

Use Linux with an NVIDIA GPU that supports bf16, a compatible CUDA-enabled PyTorch installation, the CUDA toolkit (`nvcc`), and a compatible host C++ compiler. Install PyTorch for your CUDA environment before installing the submission requirements. The minimum dependency declarations are in [`requirements.txt`](my_submission/requirements.txt); they are separate from the exact tested configuration below.

From the repository root:

```bash
REPO_DIR="$(pwd)"
python -m pip install -r "$REPO_DIR/my_submission/requirements.txt"

# The checkpoint must already exist locally.
export GDN_MODEL_PATH=/absolute/path/to/Qwen3.5-0.8B

# Optional when nvcc is not on PATH:
# export GDN_NVCC=/absolute/path/to/cuda/bin/nvcc

cd /absolute/path/to/organizer/handout
python evaluate.py "$REPO_DIR/my_submission" --out score_candidate.json
```

The handout must provide `evaluate.py`, `gdnbench`, and its evaluation data. Its model loader uses `GDN_MODEL_PATH`, or an existing local Hugging Face checkpoint cache when the variable is unset. No model is bundled here.

Importing `solution.py` compiles the CUDA source for the current GPU through the organizer's `gdnbench.cuda` loader. The generated library is cached in `my_submission/.build/`; Triton also compiles kernels on demand. Allow for compilation and CUDA graph setup on the first run.

Useful evaluator options:

```bash
# Fewer timing repetitions for a development run:
python evaluate.py "$REPO_DIR/my_submission" --quick --out score_quick.json

# Check only the five kernel slots:
python evaluate.py "$REPO_DIR/my_submission" --kernels-only --out score_kernels.json
```

The evaluator uses private model-weight copies by default. Its `--share-weights` option reduces memory for development; the final local Linux results below used private copies. The submission does not mutate the supplied weight tensors.

## Implementation and precision

The backbone fuses related projections, precomputes norm and rotary-position tables, reuses static buffers, and captures decode work in CUDA graphs. Prefill runs eagerly. GDN prefill uses a chunkwise Triton implementation; convolution, GDN decode, and gated RMSNorm use custom CUDA kernels.

| Operation | Active precision |
| --- | --- |
| Prefill matrix multiplications | bf16 |
| Decode GDN qkvzba and attention qkv projections | bf16 |
| Final vocabulary projection / LM head | bf16 |
| Decode MLP gate/up | Groupwise W8A16 |
| Decode MLP down | W8A16 for batch size ≤ 8; bf16 otherwise |
| GDN and attention output projections | bf16 |

W8A16 stores quantized int8 weights with group scales while retaining bf16 activations. Current backbone calls do not enable the optional split-K helpers.

These implementations target the challenge's Qwen3.5-0.8B dimensions, including GDN/RMSNorm width 128 and convolution width 4. They are not general replacements for arbitrary model shapes. Rotary-position tables cover positions 0–4607. `prefill(input_ids, max_len)` must reserve enough cache for the planned prompt and decode sequence within that range. Call `prefill` before `decode`; clone returned decode logits if retaining them, because later calls reuse their storage.

## Local Linux validation

The recorded run used Ubuntu 25.04 under WSL2, an RTX 5060 Laptop GPU (sm120, 8 GB), Python 3.12.16, PyTorch 2.14.0+cu130, Triton 3.8.0, and nvcc 13.0.88. The native CUDA library was compiled freshly from source. See [`validation/local-linux.json`](validation/local-linux.json) for the recorded results and runtime hashes.

| Check | Result |
| --- | --- |
| Standard kernel correctness | 58/58 cases passed |
| Standard kernel timing coverage | All 16 shapes completed |
| Private-weight backbone tie-aware top-1 | 98.65654%; 23 mismatches over 1,712 positions |
| Private-weight backbone strict top-1 | 97.83878% |
| Mean / maximum KL divergence | 0.00100378095 / 0.00759728483 |
| Standard model timing coverage | All four scenarios completed |
| End-to-end geometric mean speedup | 4.03986× on the local GPU |
| Supplemental kernel correctness | 10/10 cases passed |
| Supplemental model coverage | Three scenarios, including a 4,096-token prompt and 256 actual decode calls |

The supplemental synthetic sample matched 264/266 positions (99.24812%), with mean KL 0.00077003120. This is a diagnostic sample, separate from the organizer development accuracy gate.

Competition L4 execution and hidden-test accuracy remain unverified. Two larger supplemental model scenarios—B8/T4096 prefill and B64/context1024/decode32—were omitted on the local 8 GB GPU. Speedups describe the recorded device, software, and shapes. The presentation and backbone report contain the final Linux results; the other five kernel reports retain explicitly labelled historical Windows timings.

## Check and build the submission ZIP

Run these commands from the repository root with Python 3.12 or newer. They do not require CUDA, PyTorch, or the organizer handout:

```bash
# Validate the exact 14-file submission and its recorded hashes:
python scripts/package_submission.py --check

# Validate, then build dist/submission_ready.zip and its SHA-256 sidecar:
python scripts/package_submission.py
```

The archive contains a single `my_submission/` root, with the five runtime source files, requirements, submission README, six PDFs, and presentation. The packager checks the runtime against the Linux-validated hashes. Build products stay in ignored `dist/`; do not add caches, model files, evaluation scores, or compiled libraries to the submission.

## Technical reports

- [Optimized backbone](my_submission/docs/backbone.pdf)
- [Convolution prefill](my_submission/docs/conv1d_prefill.pdf) and [convolution decode](my_submission/docs/conv1d_decode.pdf)
- [GDN prefill](my_submission/docs/gdn_prefill.pdf) and [GDN decode](my_submission/docs/gdn_decode.pdf)
- [Gated RMSNorm](my_submission/docs/gated_rmsnorm.pdf)
- [Final presentation](my_submission/final_presentation.pptx)

## Attribution

The custom CUDA/Triton kernels and backbone orchestration are the submission implementation. The model architecture, checkpoint format, reference pipeline, dimensions, and evaluation interface follow the organizer handout for Qwen3.5-0.8B. Gated DeltaNet mathematics and chunkwise decomposition follow Yang, Kautz and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* (ICLR 2025), and the handout reference.

PyTorch, Triton, and CUDA provide the tensor operations, compiler/runtime, library matrix multiplications, and CUDA graph support. `safetensors` and `huggingface_hub` support the organizer's loading workflow. The organizer framework, third-party sources, and checkpoint are supplied separately.
