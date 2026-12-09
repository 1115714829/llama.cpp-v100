# Changelog

[简体中文](CHANGELOG.md) | **English** | [← Home README](README.en.md) | [Benchmark history](docs/v100/benchmarks.en.md)

All measured tables and test conditions of every version are in [Benchmark history](docs/v100/benchmarks.en.md).

## 2.0.3.1 (2026-12-09)

- **Fixed server crashes on long generation and prefix-reused follow-ups**: once a long context or long generation exceeded the speculative draft cache window — and when a follow-up request sharing a prefix restored a context checkpoint (as well as subsequent window rollovers or post-window state saves) — the server hit an assertion and exited; this release fixes the root causes.
- **Fixed a crash when restoring a slot state**: restoring a truncated or corrupted slot state file used to hit an assertion and take the server down; this release rejects such a file with an error and keeps the server alive.
- **Fixed a false startup abort when `--mmproj` is attached**: on hosts where available RAM fell below the ~27.5 GiB lookup table requirement, 2.0.3 misreported Qwen3.8-Flash-Next + `--mmproj` startup as a vision-projector placement failure and aborted; this release logs the exact cause and falls back cleanly, aborting only when the projector itself exceeds a device's free VRAM (README Shortfall #8 updated accordingly).
- **Fixed multimodal failure past 32K context with speculation enabled**: sending high-resolution or consecutive images past 32K context could exhaust the speculative draft sliding-window cache and fail with `failed to process mtmd chunk`; this release reclaims the oldest draft-window slots under pressure while the target model keeps the full context and images intact.
- **Fixed the public repository's automated build failure**: resolved several strict-warning (`-Werror`) build issues so the public CI build passes cleanly.
- **Otherwise identical to 2.0.3**: apart from the fixes above, this release is the same as 2.0.3; the four-scenario figures carry over the 2.0.3 measurements, and these fixes do not change the inference path or the numerical behaviour. Docker image `ghcr.io/1115714829/llama.cpp-v100:2.0.3.1` (multi-arch: x86_64 and IBM Power AC922).

---

## 2.0.3 (2026-12-07)

- **Qwen4-35B-A3B support added**: Qwen4 (35B-A3B) joins this release; its weight file carries an embedded MTP tail, so **no external draft is needed**. On 6 × 16 GB with multi-GPU groups and a 200K context, speculative 200K prefill reaches **10,559.50 tok/s** and decode **101.62 tok/s** (measured on AC922), and all three real-image recognition questions pass.
- **Four-scenario results** (AC922 6 × 16 GB, speculative + multimodal attached, tok/s, prefill / decode):
  - **Qwen4-35B-A3B**: short-prompt rewrite **1278.98 / 326.12**, code generation **250.95 / 156.70**, prose writing **516.12 / 135.88**, 200K long context **10559.50 / 101.62**;
  - **Qwen3.8-Flash-Next**: short-prompt rewrite **832.91 / 244.88**, code generation **189.34 / 147.24**, prose writing **360.88 / 88.16**, 200K **9122.90 / 79.56**;
  - **Qwen3.8-27B (dense, Q8_0 + DFlash2 + vision attached, 6 GPUs)**: short-prompt rewrite **2113.415 / 410.234**, code generation **393.116 / 303.697**, prose writing **729.297 / 136.705**, 200K **2244.202 / 260.318**.
- **x86 four scenarios** (X86-1 6 × 32 GB, unified MTP-6 + bounded lookup 15; borrowed-machine reference, not conclusive): Qwen4-35B-A3B **1070.47 / 506.86**, **193.85 / 137.13**, **441.29 / 113.33**, **10598.58 / 88.46**; Qwen3.8-Flash-Next **845.74 / 377.23**, **167.89 / 164.09**, **354.83 / 110.14**, **8965.98 / 89.57**.
- **Zero regression across three model lines**: for this version against the previous baseline, the four cells (Qwen3.8-Flash-Next 200K prefill/decode with and without vision + MTP, and Qwen3.8-27B 200K / 1M) all land inside the noise band with 95% CIs containing 0, with output and acceptance counts matching shot for shot; Qwen3.8-27B and Qwen3.8-Flash-Next are strictly zero-regression against the previous official release **2.0.2**.
- **Multimodal and multi-GPU acceleration with zero regression**: attaching `--mmproj` gives **48/48** byte-identical output pairs in a same-window A/B run, with every metric inside the noise band.
- **Public source verification**: before release the public source tree was built on both ppc64le and x86_64 (**0 errors**) and passed a T=0 byte-exact check, confirming that the public source's numerical behaviour on real model paths matches the published numbers.
- **Shortfalls reported for release**: on x86, Qwen4-35B-A3B code-generation decode trails Qwen3.8-Flash-Next (**137.13 vs 164.09**); two existing x86 image-recognition behaviours (Qwen4's second question flips stably, Qwen3.8-Flash-Next expands and leaks when fed an image — neither introduced by this release); on AC922, Qwen3.8-Flash-Next large-image recognition OOMs in the 6-card 3+3 setup (identically to the baseline); low-bit KV tiers have no native CUDA kernel; process memory on roomy-RAM hosts is higher than 2.0.2; **the two MoE lines support `-np 1` only when speculative decoding (MTP) is on** — `-np ≥ 2` fails at startup on a sparse-attention shape constraint (measured on Qwen4-35B-A3B); without speculative decoding `-np 2` works (measured on Qwen4-35B-A3B); multi-slot on 27B is unaffected; **Qwen3.8-Flash-Next with `-sm group` + `-np 1` + `--mmproj` fails to start when the vision-projector placement fit finds no room** (reproduced consistently on two AC922 hosts; 228 GB host memory / 216 GB available, so not a VRAM shortage; the figures published for this release come from a run where the fit succeeded, and that configuration is no longer reproducible), while Qwen4-35B-A3B and 27B with the vision module are unaffected.
- **Docker image**: `ghcr.io/1115714829/llama.cpp-v100:2.0.3` (multi-arch: x86_64 and IBM Power AC922).

---

## 2.0.2 (2026-11-26)

Milestone release of the V100 (SM70) pure layer-split and dual-model runtime: **every published benchmark is strictly zero precision loss and achieved out of the box with zero tuning environment variables**, with strictly zero regression against `2.0.1.2` on both dense `27B (DFlash2)` and large MoE `Qwen3.8-Flash-Next (MTP)`.

### Headline Performance (200K Context, Zero Env Vars, Strictly Zero Precision Loss)

- **10K-Class 200K Pure Prefill**: **`9,372 tok/s`** on IBM POWER9 AC922 `6 × 16 GB`, **`9,401 tok/s`** on x86 `6 × 32 GB`, **`11,240 tok/s`** on flagship x86 `8 × 32 GB`, and **`6,664 tok/s`** on x86 `4 × 32 GB`.
- **Full 2 / 4 / 6 / 8 GPU × 16 GB & 32 GB `MTP-3` Matrix**:
  - **Authoritative 16 GB (IBM POWER9 AC922)**: `6 × 16 GB` 200K prefill jumps from `3,402` (`2.0.1.2`) to **`7,411.83 tok/s` (2.18×)**, with `60.57 tok/s` 200K decode and **`118.78 / 111.12 / 64.47 tok/s`** on code editing / code generation / prose; `4 × 16 GB` hits **`4,755.04 / 69.54 tok/s`**; `2 × 16 GB` hits **`2,528.49 / 36.41 tok/s`**.
  - **x86 16 GB (300W)**: `2 / 4 / 6 × 16 GB` reach `681.76 / 22.02`, `1,947.81 / 55.19`, and `4,158.75 / 65.54 tok/s` (code editing `104.43`, bounded lookup `122.36 tok/s`).
  - **x86 32 GB**: `2 / 4 / 6 / 8 × 32 GB` reach `2,318.28 / 65.20`, `5,771.30 / 66.57`, `7,597.04 / 89.53`, and `8,470.63 / 87.43 tok/s`; code editing with bounded lookup reaches **`139.16–166.69 tok/s`**, Chinese QA `89.40–90.24 tok/s`, Chinese code `96.17 tok/s`.
- **Dense `Qwen3.8-27B + DFlash2` Zero Regression**: byte-identical T=0 outputs matching the `2.0.1.2` anchor with prefill and decode within measurement noise; supports YaRN up to **512K–1M (1,048,576)** context and decode-first concurrency.

### Features & Improvements

- **32 GB Minimum Host RAM Support for 111 GB MoE (1–8 GPUs)**: unified automatic 3-tier placement (VRAM → Host RAM → Disk) with host-safety guards, preserving full quant fidelity and context length while preventing host OOM hangs.
- **Zero-Env Out-of-the-Box Speed**: all core compute, pipeline, and speculative optimizations are enabled by default with automatic hardware detection.
- **Modern Low-Bit Formats on Volta**: aligned with upstream llama.cpp to execute **FP8 / NVFP4 / MXFP4 / Q8_0 / Q4_K** using native SM70 hardware capabilities, plus multi-GPU lifecycle stability hardening.
- **Production Sampling & Speculative Prefill Synergy**: accelerated penalty sampling (`presence_penalty` / `repeat_penalty`) and long-context MTP prefill coordination.
- **Offline Built-in WebUI & Concise Release Logging**: 70 prebuilt frontend assets ship in `tools/ui/dist/` for zero-network, Node.js-free builds (including Docker); release logs stay clean by default (`-v` for verbose output).
- **Overhauled Bilingual README & Historical Archive**: refreshed main documentation with key highlights, verified ModelScope download lists, and copy-paste AI deployment guidance; `2.0.1.2` and earlier docs archived intact under `docs/v100/archive/v2.0.1.2/` in that release's repository (git tag `v100-2.0.2`).
- **Multi-Arch Docker Images**: `ghcr.io/1115714829/llama.cpp-v100:2.0.2` (and `:latest`) for `linux/amd64` and `linux/ppc64le` (IBM Power AC922).

## 2.0.1.3 (2026-11-09)

- **MTP speculative decoding reaches production quality on MoE, available at all three block sizes**: decode is 47 % / 49 % / 46 % faster than without speculation at blocks 2048 / 4096 / 8192 (~200K tokens of real code, temperature 0, thinking off, measured on two GPUs of one CPU socket), and **MTP at block 8192 works for the first time in this release** (2.0.1.2 did not recommend it); block 8192 measures 50.0 tok/s with a draft acceptance rate of 0.705.
- **Speculation-base fixes and the MTP accounting recovery**: the draft-side injection graph and the target-side layer-input tap compute buffers enter the fit plan; fit accounts staging per stream; the transposition commit moves out of the graph-capture region; and the MTP draft is no longer accounted as a second stream (recovering about 833 MiB of expert-slot VRAM).
- **The prefill cost of MTP**: −3.7 % / −7.6 % / −1.9 % at 2048 / 4096 / 8192; throughput-oriented workloads can trade off by block size.
- **The 27B dense model shows no regression**: this release's speculation-base fixes were verified item by item on 27B with no regression — the temperature-0 output is byte-identical to the previous release (all 24 runs) — and the configuration and usage are unchanged.
- **Known limitation**: small-host-memory machines (the ~64 GB class) need the disk-tier read-path optimization of a later release before running 200K context; 2 GPUs at 200K currently need about 59–65 GiB of host memory.
- Docker image updated to `ghcr.io/1115714829/llama.cpp-v100:2.0.1.3` (multi-architecture: x86_64 and IBM Power AC922).
- Command-line parameters and defaults are the same as in 2.0.1.2.

Measurements: the three speculative arms and the 27B no-regression check are in the [2.0.1.3 release notes](docs/v100/moe-2.0.1.3.en.md); data of every version is in [Benchmark history — 2.0.1.3](docs/v100/benchmarks.en.md#2013).

## 2.0.1.2 (2026-11-03)

- **Merged upstream llama.cpp v0.7.0** (`620d2225c` of 2026-10-15): the V100-specific work of this project was carried over onto the new upstream version.
- **Optimised for two GPUs on the same CPU socket**: Qwen3.8-Flash-Next runs on two V100-16GB GPUs of the same socket at block sizes 2048 and 4096 (context 262144). With ~200K tokens of real code (209 075 prompt tokens, 1024 output tokens), thinking on + the model card's sampling parameters + the server running with the vision module: prefill 1155.48 / 2151.70 tok/s and decode 43.55 / 41.53 tok/s; per-GPU VRAM peak 14824 / 14856 MiB. Block 8192 is not recommended with MTP and is not listed.
- **Host memory placed across both CPU nodes**: the expert complement is split evenly between the two nodes; on two GPUs of the same socket with context 262144 the host memory peak (process RSS, pinned pages included; MTP on) is 75.08 / 77.00 GiB (blocks 2048 / 4096).
- **Faster decode**: the residency policy for expert data was improved, making decode smoother.
- **Faster prefill**: expert data movement was rearranged so that it does not block compute (a fault only affects that one launch and leaves a trace).
- **Same-session comparison with reference engine (two GPUs on the same socket)**: same machine, measured interleaved in the same time window, speculative decoding on and the vision module loaded on both sides, thinking on, the model card's official sampling parameters, about 200K tokens of real code. Prefill 1155.48 → 1050.80 (block 2048) and 2151.70 → 1902.00 (block 4096), decode 22.941 → 21.898 and 24.075 → 20.710 ms/token, per-GPU VRAM 14824 → 15101 and 14856 → 15089 MiB, host memory 75.08 → 91.11 and 77.00 → 91.22 GiB. Block 8192 is not recommended with MTP and is not listed.
- **Grouped verify attention sizes its KV split by the device SM count**: the split count of grouped verify attention now follows the **device SM count** instead of a hard-coded 80 (V100 always has 80 SMs, so this is **bit-identical and does not change numerics**); 14 `test-backend-ops` cases were added for that path and its edge shapes.
- **Compute kernels**: SM70 compute kernels optimised and adapted to the Q8_0 quantisation format, together with operator fusion. This version includes a Q8_1 summation-order fix (all producer/consumer sites consistent), an IQ1_S decode kernel, fused row and expert scaling, and a shape enablement for V100 small-batch matrix multiplication. Numerical check: for 27B at one request at a time (`-np 1`) the temperature-0 output is byte-identical to 2.0.1.1; Qwen3.8-Flash-Next differs slightly from 2.0.1.1 because of the upstream v0.7.0 merge, with lower perplexity than 2.0.1.1.
- **Fix: decode scratch alignment**: under some expert shapes the scratch of the small-batch decode path was not block-aligned, which could bias a few tokens; it is fixed and a test case added. Its numerical effect is covered by the numerical gate above.
- **1 / 2 / 3 / 6 GPUs all work**: Qwen3.8-Flash-Next starts on 1 / 2 / 3 / 6 V100-16GB GPUs with context 262144. Fixed the uneven placement of the expert complement across host nodes on multi-GPU start-up, which made some 1-GPU and 3-GPU configurations fail to start. The measurements for 1 GPU (block 2048) and 3 GPUs (all three block sizes) are in [Benchmark history — 2.0.1.2](docs/v100/benchmarks.en.md#2012).
- **Using multimodal and thinking modes**: neither capability was covered by the release acceptance since 2.0.0; this version adds the measurements and the usage —
  - **The vision module is a separate official download** of `mmproj-F16.gguf` (27B: 927 607 488 B, in the `Qwen3.8-27B-GGUF` repository; Flash-Next: 904 004 000 B, in the `Qwen3.8-Flash-Next-GGUF` repository — they are not the same file). Start the server with `--mmproj <file>`; without it an image request returns `image input is not supported - hint: if this is unexpected, you may need to provide the mmproj`.
  - **Thinking content is in `reasoning_content`**: add `"chat_template_kwargs": {"enable_thinking": true}` to the request body to enable it, `false` to disable; by default the thinking part is moved out of the answer text into `message.reasoning_content` (the web UI renders it separately), so clients that only read `message.content` do not see it; `--reasoning-format deepseek-legacy` keeps the thinking tags in the answer text and still fills the field, while **`--reasoning-format none` leaves the thinking in the answer text with no separate section**. The server side also has `--reasoning on/off`, `--reasoning-effort`, `--reasoning-budget` and `--reasoning-format`.
  - **Add `--image-min-tokens 1024` for small images** (without it a small picture yields only about 280 image tokens and recognition degrades); a recommendation only — the default is unchanged.
  - **Do not use `-fit off`** (in expert-parallel mode the automatic parameter plan is the expert placement planner — turning it off makes the model fail to load).
  - **Use a single slot (`--parallel 1`) with the vision module** (the sparse-attention indexer carries its own KV cache; multiple slots let the two caches drift).
  - On the 27B line with `-sm tensor` the vision module is not part of the automatic plan — leave about 1.2 GiB per GPU (or reserve it manually with `--fit-target`).
- **Speculative decoding recommended on two GPUs: MTP-3 at block 2048**: with two GPUs of the same socket (0, 1) we recommend MTP speculation (3 drafts per round) with block size 2048 (`-b 2048 -ub 2048 --spec-draft-n-max 3`, draft `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`). For ~200K tokens of real code each output token takes 22.941 ms and the draft acceptance rate is 0.4536; speculation is not recommended at block size 8192; MTP must be enabled explicitly — the defaults are unchanged.
- **Model-file prefetch on multi-NUMA-node machines**: when the server is started with `--numa`, the prefetch of the model file is no longer turned off and the sequential-read advice is no longer overwritten by a random-read advice (the load behaves like it does on a single-node machine); **the default startup is unchanged**. **x86 multi-node machines were not measured before this release** (the measurements in this release cover IBM AC922 only, whose NUMA node numbering is not contiguous, so this path is not taken there); x86 users please check the startup time and the host memory usage themselves after upgrading.
- **27B no-regression conclusion**: zero regression on 4 GPUs (Q8_0 + DFlash2, block 2048, 16K tokens of real code) against 2.0.1.1 — prefill +0.70 %, decode on par, per-GPU peak VRAM 10933 MiB (identical value by value to the reference), peak host memory 12.49 GiB (reference 12.48 GiB, within measurement spread).
- Docker image updated to `ghcr.io/1115714829/llama.cpp-v100:2.0.1.2` (multi-architecture: x86_64 and IBM Power AC922).
- Command-line parameters and defaults are the same as in 2.0.1.1.

Measured: two GPUs on the same socket with MTP at two block sizes, the same-session comparison with the competitor, 1 / 3 GPUs starting, concurrency and multimodal are in [Benchmark history — 2.0.1.2](docs/v100/benchmarks.en.md#2012).

## 2.0.1.1 (2026-10-23)

- **Qwen3.8-Flash-Next supports 2 × V100-16GB**: Qwen3.8-Flash-Next (UD-Q4_K_XL + MTP) can run on 2 × 16 GB GPUs with a context of 262144; for the launch command see [command C on the Qwen3.8-Flash-Next detail page](docs/v100/moe-2.0.0.en.md#c-2--16-gb-gpus-ac922-two-gpus-on-different-cpu-sockets). The previous version could not start on 2 GPUs.
- **Host memory needed on 2 GPUs**: about 63 GiB (context 262144; the smaller `-c`, the less is needed). Two GPUs on different CPU sockets are recommended; two GPUs on the same socket also run, but with very little host memory headroom, and each round is also slightly slower.
- **No regression on 6 GPUs or for 27B**: in a same-session A/B comparison with 2.0.1, the speed changes of 6-GPU Qwen3.8-Flash-Next and of 27B at every prompt length are all within measurement noise, and the temperature-0 output is the same.
- **VRAM**: the per-GPU VRAM peak of 6-GPU Qwen3.8-Flash-Next and of 27B is the same as in 2.0.1.
- **Web UI included in the source**: it is embedded directly into the program at build time, so a fresh clone can be built offline; the whole build needs neither network access nor Node.js. With the previous version, building it yourself required downloading the UI files from Hugging Face, and if they could not be downloaded, the resulting server had no web UI.
- Docker image updated to `ghcr.io/1115714829/llama.cpp-v100:2.0.1.1` (multi-architecture: x86_64 and IBM Power AC922).
- Command-line parameters and defaults are the same as in 2.0.1.
- Docs: the README is trimmed down and a new [AI deployment guide](docs/v100/ai-deploy.en.md) is added; the detail pages keep only usage, and the measured data is collected in [Benchmark history](docs/v100/benchmarks.en.md).

Measured: 2 GPUs (thinking on + the model card's sampling parameters) and the same-session A/B comparison of 6 GPUs against 2.0.1 (temperature 0, thinking off) are in [Benchmark history · 2.0.1.1](docs/v100/benchmarks.en.md#2011).

## 2.0.1 (2026-10-18)

- **Qwen3.8-Flash-Next is faster**: in a same-session A/B comparison with 2.0.0, prefill +48% at ~200K tokens and +38% at ~16K tokens; decode +8% at ~200K tokens, +18% at ~16K tokens and +11% for a short prompt.
- **27B**: prefill +3% and decode +2% at ~200K tokens; short-prompt decode +5%.
- **VRAM**: the VRAM peak of every GPU is no higher than in 2.0.0; Qwen3.8-Flash-Next saves about 30–70 MiB per GPU.
- **Fixes**: 27B temperature-0 output not consistent across restarts on 6 GPUs at long context; the server aborting with DFlash2 / MTP speculative decoding at temperature 0 with several slots (`-np > 1`) (reported by Poqianhu7895, PR #4); extra latency in the first decode round of Qwen3.8-Flash-Next; a startup crash with single-GPU MTP, as well as several out-of-bounds errors and startup crashes in multi-GPU prefill; improved FFmpeg-related diagnostic messages for multimodal (umacro, PR #3).
- **New parameter** `--fit-mmproj on|off` (default `on`, same as the previous behavior): whether to set aside VRAM for the multimodal projector when planning VRAM with `--fit`. The defaults of all other parameters are the same as in 2.0.0.

Measured (temperature 0, thinking off): [Benchmark history · 2.0.1](docs/v100/benchmarks.en.md#201).

## 2.0.0 (2026-10-12)

- **License**: GPL-3.0 from this version on (full text in `LICENSE`); 1.1.1 and earlier were MIT. The MIT license text of upstream llama.cpp is kept as `licenses/LICENSE-llama.cpp`, and ported third-party code keeps its original license (see `licenses/README.md`).
- **New V100 support for Qwen3.8-Flash-Next**: 6 × V100-16GB (recommended) can run a context of 262144 with MTP speculative decoding; 4 × V100-32GB (x86) can run it. Whatever does not fit in VRAM automatically uses host memory, with no need for `--n-cpu-moe` / `-ot`; it cannot start when host memory is not enough. Usage on the [Qwen3.8-Flash-Next detail page](docs/v100/moe-2.0.0.en.md).
- **New parameters**: `--expert-profile` (expert routing profile: keeps frequently used experts in VRAM, which is faster), `--dump-expert-routing` (collects a profile) and the script `scripts/v100-expert-profile.sh`; `--spec-draft-window` (the MTP draft only looks at a number of the most recent positions, default 32768); `--spec-draft-ubatch` (a separate physical batch size for the draft; inherits `-ub` by default, the same behavior as 1.1.1).
- **27B is faster**: in a same-session A/B comparison with 1.1.1, short-prompt decode +13%, prefill at ~16K tokens +9%, decode at ~200K tokens +8%.
- Models with BF16 weights can be loaded on V100 (converted to F16 at load time; finite values outside the FP16 range are clamped to ±65504); multi-GPU prefill with layer split (`--split-mode layer`) is faster.
- **Fixes**: extra time added to every prefill batch when speculative decoding is enabled (Qwen3.8-Flash-Next + MTP is affected; the current 27B configurations are not); immediate startup failure of layer split combined with the DFlash2 draft (already present in 1.1.1); wrong IQ1_S results computed on the CPU on POWER9 (ppc64le) (only affects CPU computation); other stability fixes.
- The docs are reorganized into a home page plus two detail pages ([27B](docs/v100/27b.en.md) and [Qwen3.8-Flash-Next](docs/v100/moe-2.0.0.en.md)); Docker image updated to `ghcr.io/1115714829/llama.cpp-v100:2.0.0`.

Measured: on the same machine, Qwen3.8-Flash-Next's prefill at ~200K tokens is about 13% higher than 27B's, and its decode is about 87% of 27B's; all data in [Benchmark history · 2.0.0](docs/v100/benchmarks.en.md#200).

## 1.1.1 (2026-10-06)

- Merged upstream llama.cpp v0.6.0; all of this project's speculative decoding and server features (DFlash2, multi-slot concurrency, `--prefill-pace`, `-mmdev` for the vision module, etc.) are kept; speed, output and VRAM are the same as in 1.1.0.
- Loading and running support for Qwen3.8-Flash-Next (`qwen4exp` architecture) came in with upstream; V100-specific optimization starts in 2.0.0.
- Docker image updated to `ghcr.io/1115714829/llama.cpp-v100:1.1.1`.
- Parameter documentation added: how `--cache-ram` and `--ctx-checkpoints` relate to host memory usage, the per-request thinking effort `reasoning_effort`, and the `NCCL_P2P_LEVEL=SYS` set automatically on ppc64le.

Measured: [Benchmark history · 1.1.1](docs/v100/benchmarks.en.md#111); the measured tables and launch parameters of each configuration are also in the [27B results archive (1.1.1)](docs/v100/27b-results-1.1.1.en.md).

## 1.1.0 (2026-10-03)

- Docker image: `ghcr.io/1115714829/llama.cpp-v100:1.1.0`, one tag containing both x86_64 and IBM Power AC922 (ppc64le); the entry point is `llama-server`, which is started with `numactl --membind` when `LLAMA_NUMA_MEMBIND` is set; `.devops/v100-ac922-cdi.sh` generates the CDI spec on the AC922.
- Fixed crashes of the 6-GPU multi-slot server at long context (several slots each processing a long prompt of more than 32768 tokens at the same time, e.g. agent sessions with large images).
- Everything else is on par with 1.0.9.

Measured: [Benchmark history · 1.1.0](docs/v100/benchmarks.en.md#110).

## 1.0.9 (2026-10-02)

- Decode about 10% faster in the Q4 configuration (including Q2_K–Q6_K mixed quantization); Q5_K / Q6_K output differs slightly from 1.0.8. From external contributor ATIVX928 (PR #2); test cases were added and an edge case was fixed when merging; one change in the PR that showed no measured gain was not merged.
- Slightly faster decode with a q4_0 KV cache; fixed a crash with q4_1 / q5_1 KV caches on V100.
- The Q8 configuration is the same as in 1.0.8.

Measured: [Benchmark history · 1.0.9](docs/v100/benchmarks.en.md#109).

## 1.0.8 (2026-10-02)

- Faster long-context prefill on 6 GPUs: at a 524288 context, synthetic 209715 tokens +16% and 419430 tokens +24%; about 300 MiB more VRAM per GPU.
- Long-context prefill on 4 GPUs +7.4%; slightly faster decode with speculative decoding.
- The vision module is split across all GPUs used by the main model (2–6 GPUs); VRAM is more balanced across GPUs, and the VRAM peak of the highest GPU drops by about 0.4–0.6 GB.
- Time to first token with multi-slot concurrency is the same or faster.

Measured: [Benchmark history · 1.0.8](docs/v100/benchmarks.en.md#108).

## 1.0.7 (2026-10-01)

- 3-GPU load balancing: 3-GPU Q8 prefill +4%–+9%, decode +3%; the VRAM peak per GPU is about 0.3 GB higher.
- Less VRAM at long context: at a 262144 context the VRAM peak per GPU drops by about 0.46–0.54 GB, with prefill speed unchanged.
- Faster decode in non-thinking mode (presence penalty): time per round −17%.
- Faster processing of small, fragmented batches (including batches of 17–64 tokens in the Q4 configuration).
- 3, 5 and 6 GPUs no longer impose a divisibility requirement on the model's vocabulary size; multi-GPU communication optimized for 5 GPUs.
- Shared KV across slots (`--kv-unified`, with several slots): a new request can reuse a longer prefix from another slot; not enabled by default.
- When the middle of a long session is rewritten, it is no longer recomputed in full.
- Fixed crashes of a few Flash Attention shapes on V100.
- Draft model quantization comparison: F16 has a clearly higher acceptance rate on short tasks, and the three are close at long context; choose F16 when VRAM is sufficient; when it is tight, Q8_0 / Q4_K_M lose very little.

Measured: [Benchmark history · 1.0.7](docs/v100/benchmarks.en.md#107).

## 1.0.6 (2026-09-30)

- Faster prefill on 2, 3, 5 and 6 GPUs (6 GPUs 200K +5.4%, 2-GPU Q4 +8%–10%, 3-GPU Q8 +6%); perplexity unchanged.
- Faster decode in the Q4 configuration (−5%–9% per round); slight output changes, perplexity unchanged.
- Output, speed and VRAM of the 4-GPU Q8 configuration are the same as in 1.0.5.

Measured: [Benchmark history · 1.0.6](docs/v100/benchmarks.en.md#106).

## 1.0.5 (2026-09-30)

- New Q4 configuration (main model UD-Q4_K_M, KV cache q4_0): 2 GPUs can run 262144 (with the Q4_K_M draft), and 3-GPU Q4 can run 524288. From external contributor ATIVX928 (PR #1).
- Comprehensive measurements on 2–6 GPUs (single slot and two concurrent slots).
- Fixed errors and aborts when running on 2 GPUs with `GGML_CUDA_ALLREDUCE=internal` set (from PR #1).
- The 1.0.4 known issue "4-GPU 200K prefill about 0.2% slower" is closed: within measurement error, not a regression.
- The 4-GPU and 6-GPU Q8 configurations produce output token-for-token identical to 1.0.4; speed and VRAM unchanged.

Measured: [Benchmark history · 1.0.5](docs/v100/benchmarks.en.md#105).

## 1.0.4 (2026-09-30)

- New parameter `--prefill-pace P` (default 30): with several slots, while a request is decoding, prompt processing for the other requests takes at most P% of the time, so decoding requests are no longer slowed down by long prompts; 0 or 100 is the same as 1.0.3.
- Faster decode with several slots decoding at the same time (4 GPUs, two slots of 16K each: per slot 45.7 / 58.8 → 81.4 / 111.4 tok/s); less VRAM with several slots, so 4 GPUs with `-np 4` and 6 GPUs with `-c 524288 -np 2` can run.
- DFlash2 with several slots: fixed the draft possibly using another slot's data when several slots are in the same batch.
- Single slot: speed and VRAM the same as 1.0.3, short-prompt output token-for-token identical; long-prompt output may differ slightly, perplexity unchanged.
- Known issue: 4-GPU 200K prefill about 0.2% slower than 1.0.3 (closed in 1.0.5, not a regression).

Measured: [Benchmark history · 1.0.4](docs/v100/benchmarks.en.md#104).

## 1.0.3 (2026-09-28)

- Faster decode on 6 GPUs: time per round down 6%–9%; takes effect on machines where the 6 GPUs can be divided into two groups (3 GPUs each) by NVLink link speed (e.g. the AC922); other topologies are the same as 1.0.2; prefill and VRAM unchanged.
- 4 GPUs are not affected; output token-for-token identical to 1.0.2.

Measured: [Benchmark history · 1.0.3](docs/v100/benchmarks.en.md#103).

## 1.0.2 (2026-09-28)

- Fix: in VRAM-tight configurations (e.g. 6 GPUs at 512K), putting the vision module on the GPU made the very first request run out of VRAM and exit.
- Less VRAM at long context: about 1 GB less per GPU at a 256K context and about 2 GB less at 512K, and the same amount less host memory.
- Multimodal: 4 GPUs at 256K and 6 GPUs at 512K can both put the vision module on the GPU; time to first token for one image drops from 2–4 minutes to about 5 seconds; after an image appears in a conversation, later requests keep long-context speed.
- When requests with different sampling parameters alternate, there are no longer pauses between requests.

Measured: [Benchmark history · 1.0.2](docs/v100/benchmarks.en.md#102).

## 1.0.1 (2026-09-28)

- 6-GPU support (correct splitting even when the number of attention heads is not divisible by the GPU count).
- Automatic builds on GitHub; releases include prebuilt x86_64 Linux binaries.
- New script `scripts/v100-get-models.sh` for downloading the models and converting the draft model.
- Fixes: build errors with some compilers; shared library link failure on x86_64.

Measured: [Benchmark history · 1.0.1](docs/v100/benchmarks.en.md#101).

## 1.0.0 (2026-09-28)

- First release: V100 (SM70)-specific optimization of Qwen3.8-27B (Q8_0) + DFlash2 speculative decoding, 4-GPU tensor parallelism.

Measured: [Benchmark history · 1.0.0](docs/v100/benchmarks.en.md#100).
