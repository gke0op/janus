# Janus

Standalone Zig `0.17` + Apple Metal streaming inference engine that runs a dense 27.78B hybrid LLM (`Qwen3.8-27B` / `Qwen3.5-27B`, 48 Gated DeltaNet + 16 Full Gated Attention layers) on an 8 GB Apple Silicon MacBook at **`2.11 tok/s`** 4-domain average (`2.59–2.61 tok/s` Math/Reasoning, `0.97 GiB/tok` NVMe streamed, `5.78 s` cold / `4.18 s` warm TTFT) with **`2.84 GiB`** physical memory footprint and zero swap. Combines `F_NOCACHE` 2-slot NVMe layer streaming, arbitrary-topology hybrid recurrent tree speculation (`<= 6` state stack slots), Dual-Stage native **1-Layer MTP + 2B** drafting (`96.4%` depth-1 tree hit), and lossless bit-exact Metal verification.

[![CI](https://img.shields.io/github/actions/workflow/status/gke0op/janus/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/gke0op/janus/actions/workflows/ci.yml)
[![Zig 0.17.0](https://img.shields.io/badge/zig-0.17.0-f7a41d?style=flat-square)](https://ziglang.org/)
[![Apple Silicon 8 GB](https://img.shields.io/badge/Apple%20Silicon-8%20GB%20Metal-0284c7?style=flat-square)](#how-it-fits-in-8-gb)
[![License: MIT](https://img.shields.io/badge/license-MIT-34d399?style=flat-square)](LICENSE)

<p align="center">
  <img src="docs/janus-m3-8gb.png" alt="Janus v0.2.0 measured M3 8 GB telemetry: 2.11 tok/s 4-domain aggregate, 2.59 tok/s math, 2.61 tok/s reasoning, 4.18s warm TTFT, 2,910 MiB physical footprint, 0 swaps, 24/24 bit-exact greedy parity" width="100%" />
</p>

## Measured Results (Apple M3, 8.0 GiB Unified RAM)

All measurements below were captured directly on an **Apple M3 (`Mac15,3`), 8.0 GiB Unified RAM, macOS 26.6** running **`Qwen/Qwen3.8-27B`** packed to `q2_attn_q3.jns` (`2.92 bpw`, `9.14 GiB` on disk, `0/64` resident layers) at lossless greedy decoding (`temp = 0.0`, `ctx = 2048`).

| Configuration | Prefill (`tok/s`) | TTFT (`ms`) | Decode (`tok/s`) | Tok/Sweep | Peak RSS / Phys Footprint | Swaps | SSD Read (`GB/s` · `GiB/tok`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp` reference (`IQ2_M.gguf`, `9.49 GiB`, mmap) | `0.53–2.01` | `27,385–104,198` | `0.04–0.06` | `1.00` | `2,806 MiB` (`12.4M–16.3M` faults) | swap/thrash | page-fault bound |
| **Janus Dense `B=1`** (`q2_attn_q3.jns`, no draft, 16 tok) | `30.23` | `4,168` (cold) | `0.39` | `1.00` | `640` / `1,218 MiB` | `0` | `3.22 GB/s` · `7.46 GiB/tok` |
| **Janus `v0.1.0`** (`2B q4_had`, 4-domain `452` tok) | `13.05` | `10,150` (mean cold) | `1.61` (`4.13x`) | `6.89` | `1,138` / `2,633 MiB` | `0` | `2.62 GB/s` · `1.06 GiB/tok` |
| **Janus Standalone MTP** (`mtp_q4.jnsm`, `6/64L` res, 4-domain) | `21.24` | `6,237` (mean cold) | `1.57` (`4.03x`) | `5.42` | `1,357` / `2,563 MiB` | `0` | `2.82 GB/s` · `1.44 GiB/tok` |
| **Janus `2B q4_had`** (`B=128` prefill + embed cache, 4-domain) | `22.04` | `6,012` (mean cold) | `1.84` (`4.72x`) | `6.89` | `1,179` / `2,662 MiB` | `0` | `3.22 GB/s` · `1.15 GiB/tok` |
| **Janus `v0.2.0` Hybrid `MTP + 2B`** (4-domain `452` tok) | **`22.90`** | **`5,785`** (mean cold) | **`2.11`** (`5.41x`) | **`8.15`** | `1,089` / `2,910 MiB` | **`0`** | `3.07 GB/s` · **`0.97 GiB/tok`** |
| **Janus `v0.2.0` Warm-Snapshot `bench`** (`128` tok, `184.5 ms` restore) | `12.67` (inc) | **`4,184`** (warm) | **`2.30–2.36`** (`6.05x`) | **`9.77`** | `1,462` / `3,073 MiB` | **`0`** | `2.97 GB/s` · **`0.81 GiB/tok`** |

**Per-Domain Breakdown (`janus spec-bench --draft models/qwen35-2b/q4_had.jns --mtp models/qwen38-27b/mtp_q4.jnsm --max-tokens 128`, lossless greedy `temp = 0.0`):**

| Domain | Tokens | Cold TTFT (`ms`) | Decode (`tok/s`) | Tree Accept | Tok/Sweep | Draft (`s`) | Verify (`s`) | NVMe I/O (`s`) | GPU (`s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-Code` (Zig) | `128` | `8,392` | **`2.22`** | `14.8%` | `9.77` | `13.43` | `43.26` | `39.76` | `25.00` |
| `2-Math` (Arithmetic) | `128` | `3,705` | **`2.59`** | `14.0%` | `9.77` | `12.00` | `36.62` | `34.41` | `24.63` |
| `3-Prose` (Open-ended) | `68` | `3,851` | **`1.18`** | `5.2%` | `4.19` | `9.10` | `47.85` | `44.58` | `31.85` |
| `4-Think` (Reasoning) | `128` | `7,192` | **`2.61`** | `14.0%` | `9.77` | `11.29` | `37.19` | `34.31` | `25.67` |
| **OVERALL** | **`452`** | **`5,785`** | **`2.11`** | **`11.6%`** | **`8.15`** | **`45.83`** | **`164.93`** | **`153.05`** | **`107.14`** |

**Verification:** `janus bench --verify-exact --max-tokens 24 --no-snap` confirmed **`24/24` (100% bit-exact greedy parity)** against unbatched dense `B=1` decode on `Qwen3.8-27B` for Standalone MTP, 2B Drafter, and Hybrid Dual-Stage `MTP + 2B`. Note that `llama.cpp` reference runs used `Qwen3.5-27B-UD-IQ2_M.gguf` (`9.49 GiB`, identical 64-layer `qwen3_5` topology, 4 prompts x 32 tokens, `-ngl 0` and `-ngl 16`) on the same M3 host.

## How It Fits in 8 GB

A 27.78B model exceeds the ~5.3 GiB practical Metal working-set limit of an 8 GB MacBook even below 3 bits per weight. Standard `mmap` loads trigger millions of VM page faults and kernel swap thrashing (`0.04–0.06 tok/s`). Janus avoids OS paging entirely and amortizes NVMe reads across a 64-node verification tree:

1. **Mixed-Precision Hadamard Container (`.jns` / `JNSQ0001` & `.jnsm` / `JNMT0001`):** Applies Block-64 Fast Walsh-Hadamard rotation before group-32 quantization (`Q2_HAD` on MLP, `Q3_HAD` on Attention/GDN/`lm_head`, `Q4_HAD` on embeddings, `Q8` on GDN decay gates -> `2.92 bpw`, `9.14 GiB` on disk). Token embeddings use O(1) `pread` single-row lookup backed by a `5.6 MiB` (`2,048`-entry) packed-row cache (`0 MiB` GPU RAM for the 248,320 vocabulary).
2. **Zero-Swap `F_NOCACHE` Ping-Pong NVMe Streaming + Decoupled `B = 128` Prefill:** All 64 target layers (`~7.93 GiB` total) stream sequentially through a 2-slot Metal ping-pong staging buffer (`~257 MiB`) via 4-thread `pread` with `F_NOCACHE`, bypassing macOS file-cache bloat while overlapping layer `l + 1` SSD I/O with layer `l` Metal `simdgroup_float8x8` (`BM=64`) MMA compute (`GPU_s < IO_s` across every domain). Decoupling prefill batch (`B = 128`) from tree verification (`B = 64`) cuts cold TTFT from `10.15 s` to `5.78 s` (`1.75x` faster).
3. **Dual-Stage Native MTP + 2B Priority Tree Speculation:** `Qwen3.8-27B`'s native 1-layer Full-Attention Multi-Token Prediction head (`mtp_q4.jnsm`, `227.9 MiB` on disk, `240.9 MiB` GPU sharing target's `lm_head` and embeddings) anchors depth-1 (`89.1%` top-1 / `96.4%` tree hit vs `72.3% / 89.2%` for `Qwen3.5-2B` alone) and depth-2 candidates, while 24-layer `Qwen3.5-2B` (`q4_had`, `W <= 16` batched waves) extends deep reasoning spines up to `K = 32`. This lifts aggregate acceptance from `6.89` to **`8.15 tok/sweep`** (`9.77 tok/sweep` on Code/Math/Think) and drops NVMe traffic below `1 GiB/tok` (`0.97 GiB/tok`).
4. **Heavy-Light DFS Hybrid Tree State Stack (`<= 6` Slots) & Zero-I/O Rollback:** Branching a 64-node speculation tree over 48 Gated DeltaNet recurrent layers (`144 MiB` total FP32 recurrent state) would naively cost `9.0 GiB`. Janus sorts each tree node's children by ascending subtree size and pops the parent's save slot before recursing into its heaviest child ([`src/tree_spec.zig`](src/tree_spec.zig)), mathematically bounding peak stack depth to `floor(log2(B + 1)) - 1 <= 6` slots (`18 MiB` scratch for any tree up to `B = 128`). Paired `JNKV0001 + JNMS0001` snapshots persist target GDN/KV and MTP KV state for `184.5 ms` warm prefix restore.

| Memory Component (`ctx = 2048`, `B = 64` Tree, `B = 128` Prefill) | Allocation | Share of 8.0 GiB RAM |
| :--- | ---: | ---: |
| 27B Target Metal (`lm_head` + 2-slot NVMe ping-pong + 48L GDN/16L KV + 6-slot stack + scratch) | `1,453.6 MiB` | `17.7%` |
| 2B Drafter Metal (`Qwen3.5-2B` `q4_had`, `24/24` layers resident) | `1,122.7 MiB` | `13.7%` |
| Native 1-Layer MTP Head (`mtp_q4.jnsm`, shares target `lm_head` & embed lookup) | `240.9 MiB` | `2.9%` |
| Host Runtime, BPE Tokenizer, `5.6 MiB` Embed Cache & Tree Compiler | `~92.8 MiB` | `1.1%` |
| **Total Measured Physical Footprint (`task_vm_info.phys_footprint`)** | **`2,910.0 MiB`** | **`35.5%` (`0` swaps)** |
| Remaining Headroom for macOS & User Applications | `5,282.0 MiB` | `64.5%` |

## Build & Reproduce

Requires an Apple Silicon Mac (macOS, Metal) and **Zig `0.17.0`+**.

```bash
# 1. Clone, build ReleaseFast binary, and run pure-CPU unit tests
git clone https://github.com/gke0op/janus.git && cd janus
zig build -Doptimize=ReleaseFast && zig build test --release=safe

# 2. Stream-download & pack Qwen3.8-27B + native MTP head + Qwen3.5-2B (deletes raw shards as each packs)
./tools/fetch_and_pack.sh

# 3. Run Hybrid Dual-Stage benchmark (with live hardware, memory, and SSD telemetry) or 4-domain suite
./zig-out/bin/janus bench --draft models/qwen35-2b/q4_had.jns --mtp models/qwen38-27b/mtp_q4.jnsm --max-tokens 128
./zig-out/bin/janus spec-bench --draft models/qwen35-2b/q4_had.jns --mtp models/qwen38-27b/mtp_q4.jnsm --max-tokens 128
```

Additional commands:

```bash
# Verify 100% bit-exact greedy parity against unbatched dense B=1 decode
./zig-out/bin/janus bench --draft models/qwen35-2b/q4_had.jns --mtp models/qwen38-27b/mtp_q4.jnsm --max-tokens 24 --verify-exact --no-snap

# Standalone MTP self-drafting (zero external drafter; pins 6/64 target layers resident in 2,563 MiB)
./zig-out/bin/janus spec-bench --mtp models/qwen38-27b/mtp_q4.jnsm --max-tokens 128

# Run Apple Silicon Metal GPU-vs-CPU kernel & MTP/Hybrid parity tests (tiny synthetic tensors, ~1s)
zig build test-metal --release=safe

# Interactive local REPL or OpenAI-compatible HTTP/SSE server
./zig-out/bin/janus chat --draft models/qwen35-2b/q4_had.jns --mtp models/qwen38-27b/mtp_q4.jnsm
./zig-out/bin/janus serve --draft models/qwen35-2b/q4_had.jns --mtp models/qwen38-27b/mtp_q4.jnsm --port 8081
```

## Source Layout

- [`src/tree_spec.zig`](src/tree_spec.zig) — Zero-dependency Heavy-Light DFS state-stack compiler (`TreeSpec`, `<= 6` slots for `B <= 128`), induced-subforest wave compiler (`WaveGdnPlan`, `W <= 16`), and 640-tree property tests.
- [`src/mtp.zig`](src/mtp.zig) — Native 1-layer Full-Attention MTP packer (`JNMT0001`), GPU-resident `MtpHead` (sharing target `lm_head`/embeddings), `JNMS0001` prefix snapshots, `MtpSpeculativeSession`, Dual-Stage `MtpAnchor`, and CPU-vs-GPU parity suite.
- [`src/engine.zig`](src/engine.zig) — Streaming `.jns` (`JNSQ0001`) shard packer, `F_NOCACHE` 4-thread Ping-Pong NVMe prefetcher, Metal hybrid GDN+Attention driver, zero-I/O rollback, and `JNKV0001` prefix state snapshots.
- [`shaders/janus_metal.metal`](shaders/janus_metal.metal) — Apple Silicon Metal compute kernels (`simdgroup_float8x8` MMA GEMM, batched MatVec, Gated DeltaNet recurrence + tree stack VM, GQA gated attention, MTP norm+concat+FWHT, vocab-chunked Top-32).
- [`src/codec.zig`](src/codec.zig) — Block-64 FWHT and group-32 `BF16`/`Q8`/`Q4_HAD`/`Q3_HAD`/`Q2_HAD` codecs + sampler.
- [`src/tokenizer.zig`](src/tokenizer.zig), [`src/safetensors.zig`](src/safetensors.zig), [`src/http_sse.zig`](src/http_sse.zig), [`src/metal.zig`](src/metal.zig), [`src/telemetry.zig`](src/telemetry.zig), [`src/main.zig`](src/main.zig), [`src/tests.zig`](src/tests.zig).

## License

Code is released under the [MIT License](LICENSE). Model weights (`Qwen/Qwen3.8-27B`, `Qwen/Qwen3.5-2B`, and MLX 4-bit conversions) are downloaded separately by the user and remain subject to their upstream Apache-2.0 licenses.
