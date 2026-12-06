# Janus

Standalone Zig `0.17` + Apple Metal streaming inference engine that runs a dense 27.78B hybrid LLM (`Qwen3.8-27B` / `Qwen3.5-27B`, 48 Gated DeltaNet + 16 Full Gated Attention layers) on an 8 GB Apple Silicon MacBook at `1.61–2.75 tok/s` with `2.57 GiB` physical memory footprint and zero swap. Combines `F_NOCACHE` 2-slot NVMe layer streaming, arbitrary-topology hybrid recurrent tree speculation (`<= 6` state stack slots), and lossless bit-exact Metal verification.

[![CI](https://img.shields.io/github/actions/workflow/status/gke0op/janus/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/gke0op/janus/actions/workflows/ci.yml)
[![Zig 0.17.0](https://img.shields.io/badge/zig-0.17.0-f7a41d?style=flat-square)](https://ziglang.org/)
[![Apple Silicon 8 GB](https://img.shields.io/badge/Apple%20Silicon-8%20GB%20Metal-0284c7?style=flat-square)](#how-it-fits-in-8-gb)
[![License: MIT](https://img.shields.io/badge/license-MIT-34d399?style=flat-square)](LICENSE)

<p align="center">
  <img src="docs/janus-m3-8gb.png" alt="Janus v0.1.0 measured M3 8 GB telemetry: 1.61 tok/s 4-domain aggregate, 2.00 tok/s reasoning, 2.75 tok/s warm math, 2,632.6 MiB physical footprint, 0 swaps, 24/24 bit-exact greedy parity" width="100%" />
</p>

## Measured Results (Apple M3, 8.0 GiB Unified RAM)

All measurements below were captured directly on an **Apple M3 (`Mac15,3`), 8.0 GiB Unified RAM, macOS 26.6** running **`Qwen/Qwen3.8-27B`** packed to `q2_attn_q3.jns` (`2.92 bpw`, `9.14 GiB` on disk, `0/64` resident layers) paired with **`Qwen/Qwen3.5-2B`** packed to `q4_had.jns` (`4.51 bpw`, `1.25 GiB` on disk, `24/24` resident layers) at lossless greedy decoding (`temp = 0.0`, `ctx = 2048`).

| Configuration | Prefill (`tok/s`) | TTFT (`ms`) | Decode (`tok/s`) | Tok/Sweep | Peak RSS / Phys Footprint | Swaps | SSD Read (`GB/s` · `GiB/tok`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp` reference (`IQ2_M.gguf`, `9.49 GiB`, mmap) | `0.53–2.01` | `27,385–104,198` | `0.04–0.06` | `1.00` | `2,806 MiB` (`12.4M–16.3M` faults) | swap/thrash | page-fault bound |
| **Janus Dense `B=1`** (`q2_attn_q3.jns`, no draft, 16 tok) | `30.23` | `4,168` (cold) | `0.39` | `1.00` | `640` / `1,218 MiB` | `0` | `3.22 GB/s` · `7.46 GiB/tok` |
| **Janus 4-Domain `spec-bench`** (`452` tok aggregate) | `13.05` | `10,150` (mean cold) | **`1.61`** (`4.13x`) | `7.47` | `1,138` / `2,633 MiB` | `0` | `2.62 GB/s` · `1.06 GiB/tok` |
| **Janus Warm-Snapshot `bench`** (`128` tok, `JNKV0001` restore `251 ms`) | `7.64` (inc) / `19.28` (full) | `5,757` (warm) | **`2.75`** (`7.05x`) | `12.70` | `1,729` / `2,616 MiB` | `0` | `2.76 GB/s` · `0.62 GiB/tok` |

**Per-Domain Breakdown (`janus spec-bench --max-tokens 128`, lossless greedy `temp = 0.0`):**

| Domain | Tokens | Cold TTFT (`ms`) | Decode (`tok/s`) | Tree Accept | Tok/Sweep | Draft (`s`) | Verify (`s`) | NVMe I/O (`s`) | GPU (`s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-Code` (Zig) | `128` | `11,407` | **`1.86`** | `12.5%` | `8.47` | `15.88` | `51.67` | `47.16` | `30.62` |
| `2-Math` (Arithmetic) | `128` | `10,111` | **`1.92`** | `20.2%` | `12.70` | `13.32` | `51.94` | `37.66` | `25.96` |
| `3-Prose` (Open-ended) | `68` | `9,021` | `0.84` | `3.8%` | `3.35` | `10.60` | `69.08` | `64.39` | `41.96` |
| `4-Think` (Reasoning) | `128` | `10,059` | **`2.00`** | `12.0%` | `8.47` | `13.23` | `49.92` | `46.21` | `30.97` |
| **OVERALL** | **`452`** | **`10,150`** | **`1.61`** | **`10.6%`** | **`7.47`** | **`53.03`** | **`222.61`** | **`195.43`** | **`129.49`** |

**Verification:** `janus bench --verify-exact --max-tokens 24 --no-snap` confirmed **`24/24` (100% bit-exact greedy parity)** against unbatched dense `B=1` decode on `Qwen3.8-27B`. Note that `llama.cpp` reference runs used `Qwen3.5-27B-UD-IQ2_M.gguf` (`9.49 GiB`, identical 64-layer `qwen3_5` topology, 4 prompts × 32 tokens, `-ngl 0` and `-ngl 16`) on the same M3 host.

## How It Fits in 8 GB

A 27.78B model exceeds the ~5.3 GiB practical Metal working-set limit of an 8 GB MacBook even below 3 bits per weight. Standard `mmap` loads trigger millions of VM page faults and kernel swap thrashing (`0.04–0.06 tok/s`). Janus avoids OS paging entirely and amortizes NVMe reads across a 64-node verification tree:

1. **Mixed-Precision Hadamard Container (`.jns` / `JNSQ0001`):** Applies Block-64 Fast Walsh-Hadamard rotation before group-32 quantization (`Q2_HAD` on MLP, `Q3_HAD` on Attention/GDN/`lm_head`, `Q4_HAD` on embeddings, `Q8` on GDN decay gates -> `2.92 bpw`, `9.14 GiB` on disk). Token embeddings use O(1) `pread` single-row lookup (`0 MiB` GPU RAM for the 248,320 vocabulary).
2. **Zero-Swap `F_NOCACHE` Ping-Pong NVMe Streaming:** All 64 target layers (`~7.93 GiB` total) stream sequentially through a 2-slot Metal ping-pong staging buffer (`~257 MiB`) via 4-thread `pread` with `F_NOCACHE`, bypassing macOS file-cache bloat while overlapping layer `l + 1` SSD I/O with layer `l` Metal `simdgroup_float8x8` (`BM=64`) MMA compute (`GPU_s < IO_s` across every domain).
3. **Heavy-Light DFS Hybrid Tree Speculation (`<= 6` State Slots):** Branching a 64-node speculation tree over 48 Gated DeltaNet recurrent layers (`144 MiB` total FP32 recurrent state) would naively cost `9.0 GiB`. Janus sorts each tree node's children by ascending subtree size and pops the parent's save slot before recursing into its heaviest child ([`src/tree_spec.zig`](src/tree_spec.zig)), mathematically bounding peak stack depth to `floor(log2(B + 1)) - 1 <= 6` slots (`18 MiB` scratch for any tree up to `B = 128`).
4. **Zero-I/O Rollback & Vocab-Chunked Top-32:** Capturing projected `(qkv, a, b)` per tree node replays winning GDN paths in `~80 ms/sweep` with zero weight re-reads, while chunked on-GPU Top-32 logit reduction shrinks 248K-vocab readback from `127 MiB` to `38 KiB`. `JNKV0001` snapshots persist all 48 GDN states + 48 Conv1D states + 16 KV caches for sub-second system-prompt restore (`250.6 ms`).

| Memory Component (`ctx = 2048`, `B = 64` Tree) | Allocation | Share of 8.0 GiB RAM |
| :--- | ---: | ---: |
| 27B Target Metal (`lm_head` + 2-slot NVMe ping-pong + 48L GDN/16L KV + 6-slot stack + scratch) | `1,416.8 MiB` | `17.3%` |
| 2B Drafter Metal (`Qwen3.5-2B` `q4_had`, `24/24` layers resident) | `1,120.8 MiB` | `13.7%` |
| Host Runtime, BPE Tokenizer, Tree Compiler & I/O Buffers | `~95.0 MiB` | `1.2%` |
| **Total Measured Physical Footprint (`task_vm_info.phys_footprint`)** | **`2,632.6 MiB`** | **`32.1%` (`0` swaps)** |
| Remaining Headroom for macOS & User Applications | `5,559.4 MiB` | `67.9%` |

## Build & Reproduce

Requires an Apple Silicon Mac (macOS, Metal) and **Zig `0.17.0`+**.

```bash
# 1. Clone, build ReleaseSafe binary, and run pure-CPU unit tests
git clone https://github.com/gke0op/janus.git && cd janus
zig build --release=safe && zig build test --release=safe

# 2. Stream-download & pack Qwen3.8-27B + Qwen3.5-2B (deletes raw shards as each packs)
./tools/fetch_and_pack.sh

# 3. Run single-prompt benchmark (with live hardware, memory, and SSD telemetry) or 4-domain suite
./zig-out/bin/janus bench --draft models/qwen35-2b/q4_had.jns --max-tokens 128
./zig-out/bin/janus spec-bench --draft models/qwen35-2b/q4_had.jns --max-tokens 128
```

Additional commands:

```bash
# Verify 100% bit-exact greedy parity against unbatched dense B=1 decode
./zig-out/bin/janus bench --draft models/qwen35-2b/q4_had.jns --max-tokens 24 --verify-exact --no-snap

# Run Apple Silicon Metal GPU-vs-CPU kernel parity tests (tiny synthetic tensors, ~1s)
zig build test-metal --release=safe

# Interactive local REPL or OpenAI-compatible HTTP/SSE server
./zig-out/bin/janus chat --draft models/qwen35-2b/q4_had.jns
./zig-out/bin/janus serve --draft models/qwen35-2b/q4_had.jns --port 8081
```

## Source Layout

- [`src/tree_spec.zig`](src/tree_spec.zig) — Zero-dependency Heavy-Light DFS state-stack compiler (`TreeSpec`, `<= 6` slots for `B <= 128`), induced-subforest wave compiler (`WaveGdnPlan`), and 640-tree property tests.
- [`src/engine.zig`](src/engine.zig) — Streaming `.jns` (`JNSQ0001`) shard packer, `F_NOCACHE` 4-thread Ping-Pong NVMe prefetcher, Metal hybrid GDN+Attention driver, zero-I/O rollback, and `JNKV0001` prefix state snapshots.
- [`shaders/janus_metal.metal`](shaders/janus_metal.metal) — Apple Silicon Metal compute kernels (`simdgroup_float8x8` MMA GEMM, batched MatVec, Gated DeltaNet recurrence + tree stack VM, GQA gated attention, vocab-chunked Top-32).
- [`src/codec.zig`](src/codec.zig) — Block-64 FWHT and group-32 `BF16`/`Q8`/`Q4_HAD`/`Q3_HAD`/`Q2_HAD` codecs + sampler.
- [`src/tokenizer.zig`](src/tokenizer.zig), [`src/safetensors.zig`](src/safetensors.zig), [`src/http_sse.zig`](src/http_sse.zig), [`src/metal.zig`](src/metal.zig), [`src/telemetry.zig`](src/telemetry.zig), [`src/main.zig`](src/main.zig), [`src/tests.zig`](src/tests.zig).

## License

Code is released under the [MIT License](LICENSE). Model weights (`Qwen/Qwen3.8-27B`, `Qwen/Qwen3.5-2B`, and MLX 4-bit conversions) are downloaded separately by the user and remain subject to their upstream Apache-2.0 licenses.
