# LaLa (VELOCITY-C32)

**An experimental, ultra-lightweight language engine built in Pure Rust with near-zero dependencies, designed to run entirely within CPU cache without relying on brute-force GPU compute.**

> **Status: Experimental / Work in Progress**  
> This project is an active research prototype exploring post-Transformer, CPU-cache-resident architectures. It is not a finished general-purpose assistant and does not possess the broad knowledge or reasoning capabilities of large-scale cloud LLMs.

---

## Overview

Modern large language models typically rely on `O(N^2)` attention mechanisms and growing KV caches that demand massive VRAM and high-end GPUs. **LaLa** (architecture name: **VELOCITY-C32**) takes the opposite approach: fitting both the model weights and recurrent state inside standard CPU L2/L3 caches (e.g., 8 MB) for fast, low-overhead local execution.

Implemented from scratch without external machine learning frameworks (such as PyTorch, Candle, or ONNX Runtime), the CPU build depends **only on `rayon`**.

---

## Architecture: GNN + SSM + LFM + BitNet

VELOCITY-C32 combines four architectural concepts into a single flat-memory Rust pipeline:

1. **Sparse GNN Topology**: Message passing runs over a fixed directed sparse graph (`32 nodes x 4 edges`), avoiding dense all-to-all matrix multiplications.
2. **SSM-Style `O(1)` Persistent State**: Instead of a growing KV cache, context is continuously compressed into a fixed-size `persistent` state buffer (`32 x 64` floats = 8 KB). Memory usage and per-token latency remain constant regardless of sequence length.
3. **LFM-Inspired Dynamic Gating**: Edge gates open and close dynamically based on node-to-node feature similarity, while input-dependent write gates (`write_gate`) regulate residual state updates.
4. **BitNet (1.58-bit Ternary Quantization) & In-Register AVX2 SIMD**: Weights are packed into 2-bit ternary representations (`-1, 0, +1`) and multiplied against `i8`-quantized activations using in-register AVX2 unpacking (`_mm256_shuffle_epi8`, `_mm256_madd_epi16`).

---

## Observed Benchmark (CPU-Only, Single-Thread Inference)

Measured on a 10-year-old desktop processor (**Intel Core i7-6700K, 8 MB L3 Cache**) using a single CPU thread for the core inference pass:

* **Active Parameters**: ~1.95M (~7.8 MB in FP32, fitting entirely within the 8 MB L3 cache)
* **Decode Speed**: ~35.0 to 41.5 tokens/sec
* **Output Stability**: Using a UTF-8-validated ByteBPE tokenizer and residual state gating, the ~2M parameter model generates coherent Japanese dialogue and stops cleanly at EOS without character corruption or infinite repetition loops.

---

## Features (Implemented from Scratch)

* **Near-Zero Dependencies**: Pure Rust `std` + `rayon` for CPU execution (optional `--features cuda` accelerates Adam updates via NVRTC).
* **ByteBPE Tokenizer (`src/tokenizer.rs`)**: Corpus-trained BPE with cached UTF-8 piece validity checks to prevent broken multi-byte characters during sampling.
* **Node Expert Groups (`--node-expert-groups`)**: Partitions the 32 graph nodes into independent weight groups to expand representational capacity without increasing per-token FLOPs.
* **Ternary QAT & Packed Inference (`src/bitnet.rs`)**: Supports Quantization-Aware Training (`--quantization ternary`) and packed ternary state inference (`--inference-packed-ternary`).
* **Response-Only Dialogue Training (`--response-only`)**: Masks user prompt tokens from loss computation so gradients focus strictly on assistant replies and EOS placement.
* **Custom Binary Checkpoints (`.lala`)**: Serializes architecture hyperparameters, BPE merges/vocab, model weights, and Adam optimizer moments into a single file with backward-compatible markers.

---

## Build Instructions

To allow LLVM to emit AVX2 and FMA instructions suited for your host processor, build with `target-cpu=native`:

**Linux / macOS:**
```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

**Windows (PowerShell):**
```powershell
\$env:RUSTFLAGS="-C target-cpu=native"
cargo build --release
```

**Optional CUDA Build (GPU Adam updates):**
```bash
cargo build --release --features cuda
```

---

## Usage Examples

### 1. Chat Inference
```bash
./target/release/lala --backend cpu \
  --load-checkpoint data/lala-practical-chat-v1.lala \
  --prompt "疲れたよお" \
  --chat \
  --tokens 48 \
  --top-k 1
```

### 2. Packed Ternary (BitNet + AVX2) Inference
```bash
./target/release/lala --backend cpu \
  --load-checkpoint data/lala-practical-chat-v1.lala \
  --inference-packed-ternary \
  --prompt "慰めて" \
  --chat \
  --tokens 48 \
  --top-k 20 \
  --temperature 0.7
```

### 3. Training a New Model (Response-Only Mode)
Prepare a UTF-8 text corpus with blank-line-separated documents formatted with `ユーザー:` and `アシスタント:` turns:
```bash
./target/release/lala --backend cpu \
  --train-file data/chat_corpus.txt \
  --response-only \
  --node-expert-groups 4 \
  --quantization ternary \
  --epochs 10 \
  --max-stories 500 \
  --max-bytes-per-story 256 \
  --lr 0.0005 \
  --save-checkpoint data/my_lala_model.lala
```

---

## Repository Structure

* `src/lib.rs`: Core VELOCITY-C32 engine (sparse GNN, dynamic gates, SSM state transitions, BPTT, Adam, checkpoint serialization)
* `src/bitnet.rs`: 2-bit ternary weight packing (`PackedTernaryMatrix`) and AVX2 SIMD dot-product kernels
* `src/tokenizer.rs`: ByteBPE tokenizer training, encoding/decoding, and UTF-8 validity caching
* `src/main.rs`: CLI entry point for training, validation, and interactive/single-turn inference
* `src/cuda.rs`: Optional CUDA / NVRTC kernels for GPU-assisted Adam updates

---

## Current Limitations

* **Work in Progress**: Hyperparameters, quantization scaling, and multi-group training dynamics are still under active experimentation.
* **Limited World Knowledge**: At ~2M–15M parameters, the model cannot memorize broad encyclopedic facts or perform complex multi-step reasoning.
* **Domain & Context Scope**: Best suited for short-turn dialogue, local companion agents, embedded interfaces, and architectural benchmarking rather than open-ended Q&A.
