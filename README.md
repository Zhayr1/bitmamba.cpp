# BitMamba.cpp Library

This library is designed for efficient inference using **BitMamba2** models with **255M** and **1B** parameters. It implements support for quantization and BitNet-optimized architectures.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://img.shields.io/badge/Paper-Zenodo-00649C.svg)](https://doi.org/10.5281/zenodo.18394665)
[![Hugging Face 1B](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-1B%20Model-FFD21E)](https://huggingface.co/Zhayr1/BitMamba-2-1B)
[![Hugging Face 255M](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-255M%20Model-FFD21E)](https://huggingface.co/Zhayr1/BitMamba-2-0.25B)

## Performance

### Desktop CPU (Intel Core i3-12100F, 4 physical cores, `-DBITMAMBA_ISA=native`)

| Model | Decode Speed | Batched Prefill / PPL | Peak Resident RAM (`mmap`) | Disk Size (FP32 / INT8 embed) |
|---|---:|---:|---:|---:|
| **BitMamba-2 255M** | **~510–616 tok/s** | **~2,190 tok/s** | **~60–63 MB** | 247 MB / 100 MB |
| **BitMamba-2 1B** | **~139–140 tok/s** | **~600 tok/s** | **~233–238 MB** | 615 MB / 321 MB |

### Cloud Free Tier (Hugging Face Spaces — CPU Basic, 2 vCPU / 16 GB RAM)

Measured live on HF Spaces' free **CPU Basic** tier (`2 vCPU · 16 GB RAM`) with portable AVX2 build and full sampling (`temp=0.7, penalty=1.1, min_p=0.05, top_p=0.9, top_k=40, max_tokens=200`):

| Model | Decode Speed | Peak Speed | Peak Resident RAM (`mmap`) | Total Time |
|---|---:|---:|---:|---:|
| **BitMamba-2 1B** *(200 tok)* | **43.23 tok/s** | 45.30 tok/s | **243.4 MB** *(230.8 MB loaded)* | 4.63 s |
| **BitMamba-2 255M** *(169 tok)* | **58.52 tok/s** | 68.77 tok/s | **67.0 MB** *(56.3 MB loaded)* | 2.89 s |

**Reference HF Spaces configuration:**
```bash
# Build (portable AVX2 for shared cloud x86 CPUs)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DBITMAMBA_ISA=avx2 && cmake --build build -j

# Runtime environment (matches 2 vCPU container quota to avoid OpenMP oversubscription)
OMP_NUM_THREADS=2 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=ACTIVE \
  ./bitmamba bitmamba_1b.bin "Hola" tokenizer 0.7 1.1 0.05 0.9 40 200 bench
```

### Engine Highlights
- **SIMD-striped 2-bit ternary GEMV/GEMM:** Repacks 2-bit weights at load time into 64-byte-aligned blocks for shuffle-free 4-row unrolled **AVX-VNNI** (`vpdpbusd`), **AVX2** (`vpmaddubsw`), **ARM64 NEON** (`vdotq_s32` dotprod + fallback), and portable scalar C++ execution.
- **Zero-copy `mmap` loader:** Demand-pages the embedding table (`MADV_RANDOM`) and releases packed layer pages after repacking (`MADV_DONTNEED`), cutting peak RAM by **62–76%**. Supports FP32 (`type 0`), FP16 (`type 4`), and per-row INT8 (`type 5`) embeddings.
- **Zero per-token heap allocations:** Reusable 64-byte-aligned `ScratchBuffer`, transposed ring-buffer Conv1D + vectorized AVX2 SiLU/SSM, O(1) repetition penalty stamping, and logit-threshold sampling.
- **Tiled 8-token batched GEMM:** Accelerates prompt prefill, `perplexity`, and `logprob` evaluation while preserving full compatibility with **RYS**, **CPU LoRA**, and the **Python/FastAPI servers**.

## Requirements and compatibility

- **x86-64:** AVX2 + FMA (Intel Haswell / AMD Zen or newer); automatically uses AVX-VNNI / AVX-512-VNNI when available (or controlled via `-DBITMAMBA_ISA`).
- **ARM64:** NEON (Apple Silicon, Raspberry Pi 4/5, Jetson, Graviton, Android), automatically using `SDOT` on ARMv8.2-dotprod CPUs.
- **Other CPUs:** Portable scalar C++ fallback.
- **OS:** Linux, macOS, and Windows (MSVC/CMake).

## Usage Instructions

### 1. Exporting & Shrinking the Model

Use `scripts/export_bin.py` to convert your PyTorch/JAX checkpoints to the optimized C++ binary format (optionally shrinking `embed.weight` to `fp16` or per-row `int8`):

**Arguments:**

- `--version`: Model version to export (`1b` or `250m`).
- `--ckpt_path`: Path to the checkpoint file (`.msgpack`).
- `--output_name`: Output binary filename.
- `--embed-dtype`: `fp32` (default), `fp16`, or `int8`.
- `--repack-embed-bin`: Repack embeddings of an existing `.bin` directly without needing `.msgpack`.

#### Example for 1B version:

```bash
python3 scripts/export_bin.py --version 1b --ckpt_path ./bitmamba_1b.msgpack --output_name bitmamba_1b.bin --embed-dtype fp16

# Or shrink an existing .bin on disk (615 MB -> 321 MB with INT8 embeddings):
python3 scripts/export_bin.py --repack-embed-bin bitmamba_1b.bin --embed-dtype int8 --output_name bitmamba_1b_i8.bin
```

#### Example for 250M version:

```bash
python3 scripts/export_bin.py --version 250m --ckpt_path ./bitmamba_250m.msgpack --output_name bitmamba_250m.bin
```

---

### 2. Compile the C++ Inference Engine

### Option 1: Using CMake (Recommended)

Ensure you have CMake installed (sudo apt install cmake or equivalent).

```bash
cmake -B build
cmake --build build
```

The executable will be located at `build/bitmamba`.

#### Target ISA (`BITMAMBA_ISA`)

The matmul kernel compiles a single-instruction int8 dot-product (`VPDPBUSD`)
when the target supports AVX-VNNI, falling back to an AVX2 `maddubs` path
otherwise. Select the feature level with `-DBITMAMBA_ISA`:

| Value | Flags | Use |
| --- | --- | --- |
| `native` *(default)* | `-march=native` | Build == run machine. Picks up AVX-VNNI automatically on Alder Lake+ / Zen4+. Best local performance. |
| `avx2` | `-march=x86-64-v3` | Portable AVX2+FMA+BMI2 binary (no VNNI). Use when cross-building or shipping one binary to mixed CPUs. |
| `avxvnni` | `+ -mavxvnni` | Force the VNNI kernel on a portable v3 baseline. |
| `avx512` | `+ AVX-512 VNNI` | AVX-512 capable servers. |

```bash
# portable binary that still runs the VNNI kernel where the CPU has it:
cmake -B build -DBITMAMBA_ISA=avxvnni
cmake --build build
```

> Tip: this is single-thread compute that scales with cores. Set
> `OMP_NUM_THREADS` to the number of physical cores on the deployment VM (e.g.
> `OMP_NUM_THREADS=2` on a 2-vCPU instance) to avoid hyperthread oversubscription.

### Option 2: Quick Build (Manual)

If you prefer `g++`:

```bash
g++ -O3 -march=native -fopenmp -Iinclude -Isrc -o bitmamba examples/main.cpp src/*.cpp
```

### 3. Running Inference

#### 3.1 Download Weights (from Hugging Face)

BitMamba-2 1B

```bash
wget https://huggingface.co/Zhayr1/BitMamba-2-1B/resolve/main/bitmamba_cpp/bitmamba_1b.bin
```

BitMamba-2 0.25B

```bash
wget https://huggingface.co/Zhayr1/BitMamba-2-0.25B/resolve/main/bitmamba_cpp/bitmamba_255m.bin
```

Once you have the binary model (`.bin`) and the compiled executable, use the exported binary to run inference.

**Example command:**

```bash
./build/bitmamba <model.bin> "<prompt_tokens>" <mode> <temp> <repeat_penalty> <top_p> <top_k> <max_tokens>
```

#### Practical Example:

##### CMake Build

Tokenizer mode:

```bash
./build/bitmamba bitmamba_1b.bin "Hello, I am" tokenizer 0.7 1.1 0.05 0.9 40 200
```

Raw mode:

```bash
./build/bitmamba bitmamba_1b.bin "15496 11 314 716" raw 0.7 1.1 0.05 0.9 40 200
```

##### Manual Build

Tokenizer mode:

```bash
./bitmamba bitmamba_1b.bin "Hello, I am" tokenizer 0.7 1.1 0.05 0.9 40 200
```

Raw mode:

```bash
./bitmamba bitmamba_1b.bin "15496 11 314 716" raw 0.7 1.1 0.05 0.9 40 200
```

⚠️ IMPORTANT: the tokenizer.bin file must be in the same directory as the bitmamba compiled executable.

_This command runs the `bitmamba_1b.bin` model with a tokenized prompt, temperature 0.7, repetition penalty 1.1, generating 200 tokens._

### 4. Decoding Tokens

If you use raw mode, you can use the `scripts/decoder.py` script to convert token IDs back into text.

**Usage:**

```bash
python scripts/decoder.py "tokens"
```

**Example:**

```bash
python scripts/decoder.py "15496 11 314 716"
```

### TODO

- Future Work: Add ARM/NEON support for Raspberry Pi deployment.

## API Server (Optional)

For OpenAI-compatible API access, a Python FastAPI server is available:

```bash
# Install Python dependencies
cd python
pip install -r requirements.txt

# Start the server
python server.py --model ../bitmamba_1b.bin --host 127.0.0.1 --port 8000
```

The server provides OpenAI-compatible endpoints:
- `/v1/chat/completions` - Chat completions
- `/v1/completions` - Text completions
- `/v1/models` - List models

See [python/README.md](python/README.md) for full documentation.

## Layer Repetition Scanner (RYS — LLM Neuroanatomy)

This implementation is based on the approach described by David Noel in his blog post on [RYS](https://dnhkng.github.io/posts/rys/).

The C++ binary supports virtual layer repetition at zero extra weight-memory cost via the `--repeat-start`, `--repeat-end`, and `--repeat-count` flags. The same physical layer is executed multiple times with independent recurrent state, which can improve reasoning on certain prompts depending on the chosen slice.

Use `scripts/brain_scanner.py` to grid-search the best slice for your model on BoolQ + ARC-Easy:

```bash
python3 scripts/brain_scanner.py \
    --binary ./build/bitmamba \
    --model bitmamba_1b.bin \
    --range-start 0 --range-end 31 --min-span 2 \
    --log brain_scan_1b.csv
```

Then run inference with the chosen slice:

```bash
./build/bitmamba --repeat-start 17 --repeat-end 21 \
    bitmamba_1b.bin "Hello, I am" tokenizer 0.7 1.1 0.05 0.9 40 200
```

`brain_scanner.py` requires the optional dependencies `tiktoken` and `datasets` (already listed in `requirements.txt`).

## Python Inference Evaluation test

Use the `scripts/fast_inference.py` script to evaluate the models:

### Get the weights

Weights for 250M version:

```bash
wget https://huggingface.co/Zhayr1/BitMamba-2-0.25B/resolve/main/jax_weights/bitmamba_255m.msgpack
```

Weights for 1B version:

```bash
wget https://huggingface.co/Zhayr1/BitMamba-2-1B/resolve/main/jax_weights/bit_mamba_1b.msgpack
```

### 250M Version

```bash
python scripts/fast_inference.py --ckpt bitmamba_255m.msgpack --version 250m --eval
```

### 1B Version

```bash
python scripts/fast_inference.py --ckpt bit_mamba_1b.msgpack --version 1b --eval
```
