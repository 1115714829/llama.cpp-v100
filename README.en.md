# llama.cpp-v100

[简体中文](README.md) | **English**

A modified llama.cpp for NVIDIA V100 (SM70). Current version **2.0.3.1**.

---

> [!IMPORTANT]
> # Every published benchmark is measured with zero precision loss
>
> **Every performance number this project publishes is obtained under a zero-precision-loss policy.**
>
> - No speed is bought with lower quantization, lossy low-precision communication or approximate computation;
> - every operator that is touched passes the full operator test suite;
> - outputs are compared byte for byte at temperature 0, and perplexity (PPL) plus KL divergence (KLD) checks confirm the model output has not quietly changed;
> - speculative decoding is verified through both draft acceptance rate and output consistency.
>
> The speed is real, and the output is still the same model.

> [!NOTE]
> # The scientific fine print on "zero precision loss" and speculative decoding (read this first)
>
> **Zero precision loss does not mean byte-for-byte identity.** Quality equivalence is judged by full-vocabulary KL divergence (KLD) and perplexity (PPL) on the accepted configuration and corpus: the main quality corpus (1,024 positions) has a full-vocabulary mean **KLD = 0.003759 nats**, and the 95% interval of the log-perplexity ratio is **[−0.006898, +0.007625]**, containing 0; the full-vocabulary quality gate passes **97/97**.
>
> **With speculative decoding on vs off, temperature-0 output may occasionally diverge; this is not a precision loss.** The reason:
>
> - With speculation on, one verification step processes `M > 1` candidate tokens and runs a **batched verification GEMM**;
> - with speculation off, one step processes a single token and runs a **GEMV**;
> - the two paths have a **different floating-point reduction order**, so near-tied candidate words can swap order, the argmax flips, and the continuation diverges.
>
> Therefore: **byte-for-byte equality is only used for comparisons along the same numerical path** (for example, "multimodal attached" vs "no vision module"); **speculation-on vs speculation-off comparisons are read by trend and statistics and are not required to be byte-identical**; and no cross-path divergence alone may be used to claim a "precision loss", nor can it replace quality-equivalence verification. Every speed number published here is measured along a single numerical path and shares its source with the quality gate above.

> [!NOTE]
> # Three model lines: dense 27B on DFlash2, Qwen3.8-Flash-Next on MTP, Qwen4-35B-A3B on embedded MTP
>
> - **Qwen3.8-27B (dense) + DFlash2**: keeps the existing DFlash2 path; strictly zero regression against the previous official release **2.0.2** (temperature-0 output matches the existing anchor byte for byte, and both prefill and decode stay inside the noise band).
> - **Qwen3.8-Flash-Next + MTP**: built around MTP speculative decoding and **requires no tuning environment variables** — the code defaults are already the full-performance state, delivering across-the-board speedups over **2.0.2** with zero precision loss.
> - **Qwen4-35B-A3B + embedded MTP**: the 35B-A3B model joins this release; its weight file carries an embedded MTP tail, so **no external draft is needed**. On 6 × 16 GB with multi-GPU groups and a 200K context, speculative 200K prefill reaches **10,559.50 tok/s** and decode **101.62 tok/s** (measured on AC922), and all three real-image recognition questions pass.
> - All three lines share the same runtime, so any change on one line must be regression-tested on the others for speed, VRAM and output.
> - **Multimodal (`--mmproj`) and multi-GPU group acceleration coexist fully**: attaching the vision module lowers no existing score (48/48 output pairs byte-identical in a same-window A/B run, all inside the noise band).

---

## Preface

This project started with one goal: let people run models such as Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B on low-cost V100s. Running 27B on six V100s with a 1M-token context has gone from impossible to possible.

**Special thanks to community members 正博, 蓝莲 and 小王的王Ww for financial sponsorship**, and to everyone in the community who lent test machines and helped with testing. The project would not be where it is without you (see [Acknowledgements](#acknowledgements)).

The project is maintained by one person. Two things are scarcest in keeping up the current pace:

- **Time**: the project keeps growing and has to stay compatible with three model lines — Qwen3.8-27B (dense) and the two MoE lines Qwen3.8-Flash-Next and Qwen4-35B-A3B. Testing and development time has multiplied and now cuts deep into my working hours. One release takes multiple machines running for hours to finish every acceptance check and produce the release data.
- **Tokens**: development, debugging and testing are done mainly with AI assistance, which consumes a lot of tokens. The free tokens are used up, ~~the Claude 20x plan expires at the end of November~~ (**Claude account banned on 2026-11-02 — best wishes to Anthropic's early bankruptcy**). **Now the main driver is Google Gemini ("American Doubao") — huge thanks to Google, Gemini rocks 🐂🍺**

So updates will definitely slow down; please plan accordingly. The project will not stop, and there will be no pause in the short term: many ideas are still waiting, including implementations written from the ground up and items logged for later optimization when time ran short.

**Updates will be slower, but release quality will not be compromised.** Every official release must pass strict acceptance checks (exclusive machine runs, zero environment variables, full operator tests, temperature-0 byte-for-byte & PPL/KLD zero-precision-loss checks, and three-line regression); if any check fails, it does not ship.

**About this code.** On top of a general-purpose inference framework, this project carries a fair amount of in-house engineering design and implementation, much of it worked out step by step for small-scale single-host multi-GPU setups.

If you only want to use it, just run the recommended commands. If you enjoy digging into the internals, you are welcome to read the code, and you are welcome to contact the author directly — happy to lay out the material and talk it through.

When you hit a problem, please open an issue or PR with the **full error message and reproduction steps** — anything reproducible and properly located, we will follow up and merge.

---

## 2.0.3.1 Key capabilities

> [!NOTE]
> ### 2.0.3.1 Patch fix summary (2026-12-09)
> - **No crash on long thinking/generation and prefix-reused follow-ups**: fixed the root cause of assertion crashes after exceeding the speculative draft cache window, and during subsequent prefix-reused context-checkpoint restores, second rollovers, or post-window state saves/restores;
> - **Corrupted slot state files no longer take the server down**: restoring a truncated or corrupted slot state file now cleanly returns HTTP 400 and keeps the server alive;
> - **Fixed false startup abort with `--mmproj` under tight host RAM**: 2.0.3 misreported a host-RAM limit below the lookup table requirement as a vision-projector placement failure and exited; 2.0.3.1 logs the real reason and falls back cleanly, while roomy-RAM hosts start and serve normally under all published multimodal configs (see Shortfall #8; existing vision shortfalls #3 and #4 remain honestly disclosed);
> - **Fixed long-context multimodal image failure**: fixed `failed to process mtmd chunk` when sending high-resolution images or multiple consecutive images past 32K context with speculative decoding enabled (draft cache slot exhaustion under multi-token image positions);
> - **Public CI strict build fixed**: resolved multiple `-Werror` compile failures, with four-scenario scores verified strictly zero-regression against 2.0.3.

> [!TIP]
> ### Five core capabilities
> **⚡ 10K-class 200K long prefill** (6 GPUs: Qwen4-35B-A3B **10,559.50** · Qwen3.8-Flash-Next **9,122.90 tok/s**) ｜ **🎯 100% zero precision loss** (full op suite + byte-exact T=0 + PPL/KLD) ｜ **🧠 Runs the 111 GB Qwen3.8-Flash-Next on as little as 32 GB host RAM** (1–8 GPUs, no quant downgrade, host-safe) ｜ **🖼️ Multimodal and multi-GPU acceleration with zero regression** (attaching `--mmproj` lowers no score) ｜ **🚀 Zero env vars out of the box** (auto hardware adaptation + offline built-in WebUI)

> This project focuses exclusively on the inference runtime and **never creates or modifies quantized model weights**: public GGUF weights are used verbatim while the SM70 kernels, multi-GPU coordination, 3-tier placement, and speculative decoding pipeline are deeply customized for NVIDIA V100.

| Key feature | Headline spec / coverage | What makes it stand out |
|---|---|---|
| **⚡ 10K-class 200K extreme prefill** | Qwen4-35B-A3B **10,559.50 tok/s** and Qwen3.8-Flash-Next **9,122.90 tok/s** with speculation (6 × 16 GB, speculative + multimodal attached); short-prompt rewrite decode **326.12 / 244.88 tok/s** | Prefills a 200K-token codebase in seconds; with speculation on, short-prompt rewrite decode reaches 326.12 tok/s |
| **🧠 32 GB minimum host RAM for a 100+ GB model** | Runs the full **111 GB Qwen3.8-Flash-Next** on **≥ 32 GB RAM** (even on a single 16 GB card, 1–8 GPUs) | **Unified 3-tier placement (VRAM → host RAM → disk)** with **no quant downgrade and no context shrinkage**: everything stays resident in VRAM on large hosts and settles down to host RAM or disk when memory is short, with strict OS headroom guards (never counts swap, never hangs or OOM-kills the host) |
| **🎯 Zero precision loss & zero regression across three lines** | Full operator tests + byte-exact T=0 checks + PPL/KLD | Rejects lossy low-precision inter-GPU reductions or fast-math shortcuts; Qwen3.8-27B (DFlash2) and Qwen3.8-Flash-Next (MTP) are strictly zero-regression vs `2.0.2`, and Qwen4-35B-A3B is the new line added in this release |
| **🖼️ Multimodal + multi-GPU acceleration coexistence** | Images / small-image boost / PDFs (rendered) / videos (`ffmpeg`) + `--mmproj` | The vision encoder runs directly on GPU; attaching the vision module causes **zero regression** in every existing performance score (48/48 output pairs byte-identical in a same-window A/B run, all inside the noise band) |
| **🚀 Out-of-the-box full speed** | **0 tuning env vars** (meaning `GGML_*` / `LLAMA_*`) required for the published numbers | Auto-detects GPU count, VRAM, NVLink/PCIe topology, and host RAM at startup for optimal placement & batch sizing (multi-GPU group default block size **4096**); explicit CLI flags always override. **Note**: `CUDA_VISIBLE_DEVICES`, `numactl --membind` on AC922, `LLAMA_NUMA_MEMBIND` for containers, and `ulimit -l` are mandatory device/platform settings, not tuning variables, and cannot be omitted (see the [AI deployment guide](docs/v100/ai-deploy.md)) |
| **🌌 Extreme context & decode-first concurrency** | **256K** native on Qwen3.8-Flash-Next / Qwen4-35B-A3B; **512K–1M (1,048,576)** via YaRN on dense 27B | Holds full repositories and long-horizon agent histories; `-np N` concurrency includes **decode-first prefill pacing (`--prefill-pace`)** so incoming long prompts never stall active streams; **the two MoE lines support `-np 1` only when speculative decoding (MTP) is on** — `-np ≥ 2` fails at startup on a sparse-attention shape constraint (measured on Qwen4-35B-A3B); without speculative decoding `-np 2` works (measured on Qwen4-35B-A3B); multi-slot on 27B is unaffected |
| **🔥 Dual specialized speculative engines** | **MTP** for Qwen3.8-Flash-Next and Qwen4-35B-A3B; **DFlash2** for dense 27B | Purpose-built per architecture and tuned for production sampling penalties and Chinese/English code & prose — real **2–3×** lossless decode speedups |
| **🖥️ Cross-arch · any GPU count · 16G & 32G** | **Linux x86_64 + Linux ppc64le (POWER9) + Windows x86_64**; **1/2/3/4/5/6/7/8 GPUs**; **16 GB / 32 GB** | One codebase across three platforms and all common V100 counts (handles 3/5/6/7 non-divisor attention-head topologies and unequal-width device groups), shipping with multi-arch Docker / Podman images and x86 prebuilt binaries |
| **🧩 Modern low-bit ecosystem on Volta** | **FP8 / NVFP4 / MXFP4 / Q8_0 / Q4_K** & upstream architectures | Synced with modern upstream llama.cpp formats, executing low-bit weights via native SM70 hardware capabilities (never slow CPU emulation) |
| **🌐 Built-in offline Chinese telemetry WebUI + clean logs + AI guardrails** | Frontend assets ship with the source (**zero network, zero Node.js**) | Replaces the stock UI with a **default-Chinese light/dark interface** featuring real-time same-origin telemetry (**live prefill/decode tok/s & 60s charts, per-message absorption/generation stats, 6-level reasoning control, and per-GPU VRAM/util/temp/power W**); clean release logs by default; copy-paste AI deployment guardrails |

---

## Performance matrix

> [!TIP]
> ### 🚀 Four-scenario measurements: Qwen4-35B-A3B / Qwen3.8-Flash-Next (speculative + multimodal attached, tok/s)
>
> | **IBM AC922 (CPU–GPU NVLink2) · 6 × 16 GB** | **x86_64 (PCIe 3.0) · 6 × 32 GB** |
> |:---:|:---:|
> | Qwen4-35B-A3B **10,559.50** · Qwen3.8-Flash-Next **9,122.90** (200K prefill) | Qwen4-35B-A3B **10,598.58** · Qwen3.8-Flash-Next **8,965.98** (200K prefill) |
>
> *(Full four-scenario comparison below; prefill and decode are always reported together. The AC922 row is the 16 GB authoritative platform, the x86 row is a borrowed-machine reference; their interconnects differ, so absolute numbers must not be subtracted.)*

### Table 1｜AC922 authoritative platform · four scenarios × two models (speculative + multimodal attached)

> Common methodology: 6 × Tesla V100-SXM2-16GB, IBM POWER9 (ppc64le), dual socket, 96 GB RAM; 111 GB `Qwen3.8-Flash-Next` (UD-Q4_K_XL) and `Qwen4-35B-A3B` (UD-Q4_K_XL); `-ctk q8_0 -ctv q8_0`, `-fa on`, `-np 1`, `-b/-ub 4096`; short prompts `-c 204800`, the 200K scenario boots with `-c 262144` and runs 200000 tokens; temperature 0, thinking off; **both models attach their own `--mmproj`**; whole-machine exclusive, cold boot and cold request, median of repeated runs per cell. **Prefill and decode are reported together.**
>
> **How to read this table (important)**: the service boots with a 256K-class context window (the three short scenarios were measured with `-c 204800`; the recommended start command and the 200K scenario both use `-c 262144`). **The three short scenarios are short prompts** — only tens to hundreds of tokens (`code1` 58 tokens, `prose2` 126, `edit1` 683) — so **their prefill rate is only a few hundred tok/s** (there are very few tokens to fill; a small number here is normal and does not mean poor performance), and decode is in the same few-hundred range. **The "200K long-context continuation" row is a single request that adds 200,000 new tokens at once**, so its prefill rate is five figures and decode is about 100 tok/s (every decoded token attends over a 200K-token context). In real use, later turns of the same conversation hit the prefix cache and prefill only the new tokens, so they are faster than the cold-boot cold-request numbers here; the long-prefill path is taken only when a large amount of new content is added at once.

| Scenario | Qwen4-35B-A3B prefill tok/s | Qwen4-35B-A3B decode tok/s | Qwen3.8-Flash-Next prefill tok/s | Qwen3.8-Flash-Next decode tok/s |
|---|---:|---:|---:|---:|
| **Short-prompt rewrite** `edit1` (683 tokens) | **1278.98** | **326.12** | **832.91** | **244.88** |
| **Code generation** `code1` (58 tokens) | **250.95** | **156.70** | **189.34** | **147.24** |
| **Prose writing** `prose2` (126 tokens) | **516.12** | **135.88** | **360.88** | **88.16** |
| **200K long-context continuation** | **10559.50** | **101.62** | **9122.90** | **79.56** |

- **Speculation setup**: Qwen4-35B-A3B uses **embedded MTP-3** (`--spec-type draft-mtp --spec-draft-n-max 3`, no external draft); Qwen3.8-Flash-Next uses **MTP-6 + bounded suffix lookup 15** (`--model-draft <MTP draft> --spec-draft-n-max 6 --spec-lookup-chain 15`).
- **Qwen4-35B-A3B vs the same-window Qwen3.8-Flash-Next**: prefill **+15.75% to +53.56%**, decode **+6.43% to +54.13%** — ahead in all eight cells (smallest margin: code-generation decode 156.70 vs 147.24).
- **Draft acceptance**: short-prompt rewrite 99.0% / 100.0%, code generation 44.2% / 83.1%, prose writing 33.6% / 47.9%, 200K 26.7% / 47.4% (Qwen4 / Flash-Next).
- **Zero-regression gate (this version vs the previous baseline)**: the four Qwen3.8-Flash-Next cells (200K prefill and decode, with and without vision + MTP) all land inside the noise band with 95% CIs containing 0, and output plus acceptance counts match shot for shot.
- **Reading short-prompt prefill**: the three short prompts' "prefill" is the end-to-end latency of one short request (not a throughput figure) and is affected by the cold-request warm-up ramp; 200K long prefill is the comparable throughput metric.

### Table 2｜x86_64 reference platform · four scenarios × two models (unified MTP-6 + bounded lookup 15 + multimodal attached)

> Methodology: X86-1 (x86_64, 8 × V100-SXM2-32GB, 6 cards in two 3+3 groups, 104 cores / 252 GB, PCIe 3.0, CUDA 12.8); the same two models, `-ctk q8_0 -ctv q8_0`, `-fa on`, `-np 1`, `-b/-ub 4096`; short prompts `-c 204800`, the 200K scenario boots with `-c 262144`; temperature 0, thinking off; **both models use MTP-6 + `--spec-lookup-chain 15`** (Qwen4-35B-A3B uses its embedded MTP, no external draft); whole-machine exclusive, median of 3 shots per serve. **Borrowed-machine reference; not a conclusive number and not a substitute for AC922.**

| Scenario | Qwen4-35B-A3B prefill tok/s | Qwen4-35B-A3B decode tok/s | Qwen3.8-Flash-Next prefill tok/s | Qwen3.8-Flash-Next decode tok/s |
|---|---:|---:|---:|---:|
| **Short-prompt rewrite** `edit1` | **1070.47** | **506.86** | **845.74** | **377.23** |
| **Code generation** `code1` | **193.85** | **137.13** | **167.89** | **164.09** |
| **Prose writing** `prose2` | **441.29** | **113.33** | **354.83** | **110.14** |
| **200K long-context continuation** | **10598.58** | **88.46** | **8965.98** | **89.57** |

- **Two wins, two losses — shown as measured**: on x86, Qwen4 leads short-prompt rewrite (+34.4%) and prose writing (+2.9%) decode, and trails code generation (−16.4%) and 200K decode (−1.2%); Qwen4 200K prefill is +18.2%. The direction differs from AC922's "ahead in all eight cells"; **shown side by side, not judged as a regression** (conclusions belong to AC922).
- **The difference vs AC922 is a hardware condition**: on x86 a 32 GB card holds the whole 111 GB model in VRAM (Qwen3.8-Flash-Next per-card peak ≈ 30.9 GiB, steady spread only 2 MiB), while AC922's 16 GB cards must split it (peak ≈ 15.1 GiB, steady spread 1213 MiB).

### Table 3｜Qwen3.8-27B (dense) + DFlash2 · four scenarios in its own column (AC922, speculative + multimodal attached)

> Methodology: `Qwen3.8-27B-Q8_0` (29.05 GB) + KV `q8_0`, 6-GPU true tensor parallelism (`-sm tensor --tensor-split 1,1,1,1,1,1`), DFlash2 `--spec-draft-n-max 7`, `mmproj-F16` attached; `-c 262144` (204800 for short prompts), `-b/-ub 2048`, temperature 0, thinking off; median of 3 shots per cell.

| Scenario | Prefill tok/s | Decode tok/s | Decode ms/tok | Draft acceptance |
|---|---:|---:|---:|---:|
| **Short-prompt rewrite** `edit1` | **2113.415** | **410.234** | 2.4376 | 99.55% |
| **Code generation** `code1` | **393.116** | **303.697** | 3.2928 | 69.48% |
| **Prose writing** `prose2` | **729.297** | **136.705** | 7.3150 | 23.27% |
| **200K long-context continuation** | **2244.202** | **260.318** | 3.8415 | 85.71% |

- The dense 27B line keeps the same tensor-parallel + DFlash2 path (2–6 GPUs, YaRN 524288, multi-slot concurrency, and vision multimodal).
- **Zero-regression gate**: the dense 27B line's 200K / 1M prefill and decode are zero-regression against the 2.0.3 baseline (all eight deltas inside the noise band, 95% CIs containing 0, byte-identical output).
- **Reading note**: the two-server drift for `code1` prefill and `long200k` decode is on the large side (8.05% / 5.61%); per this project's policy **those two cells are reported as numbers only, with no "pass / regression" verdict**.

### Known shortfalls (reported for release, shown as measured)

> The following are known shortfalls of this release, **not exaggerated and not hidden**; except where noted, they are **existing behaviour**, not regressions introduced by this release.

1. **On x86, Qwen4-35B-A3B code-generation decode trails Qwen3.8-Flash-Next (a real gap)**: `code1` decode **137.13 vs 164.09 tok/s**, and all three speculation depths (148.30 / 147.32 / 137.13) are **below** 164.09 — deeper speculation is actually slower. The direction is the opposite of AC922 (where `code1` is 156.70 vs 147.24). It is machine/placement related; conclusions belong to AC922.
2. **On x86, Qwen4-35B-A3B short-prompt rewrite decode trails the other model under the MTP-3 setup — a speculation-configuration gap**: at MTP-3 it is 303.84 vs 377.23; switching to **MTP-6 + bounded lookup 15** gives **506.86, ahead of 377.23** (the setup used in Table 2), at a prefill cost of −10.1% (1070.47 vs 1190.11).
3. **Two existing x86 image-recognition behaviours** (neither introduced by this release; logged as pending, not blocking release):
   - **Qwen4-35B-A3B stably flips the second question**: it stably answers "concentric squares" for the corner-marker shape (the correct answer is concentric rings), 0/5 over five rounds; asked a binary question it answers "round" 3/3, and the previous release's same-caliber build flips the same way ⇒ existing x86 behaviour.
   - **Qwen3.8-Flash-Next expands heavily and occasionally leaks text when fed an image**: output balloons, degrades and repeats until truncated by `max_tokens`, occasionally leaking template markers / tool calls / other products' system-prompt fragments; **the previous release degrades the same way**, with no systematic difference in the distribution over equal-length windows ⇒ existing x86 behaviour.
4. **On AC922, Qwen3.8-Flash-Next large-image recognition is unusable in the 6-card 3+3 setup**: with a large image (~2880 image tokens) the server OOM-crashes during vision encoding / decode, 0/3 questions; **the previous release and this version OOM identically**, with identical device-0 headroom before the request (597 / 335 MiB) ⇒ an existing shortfall and **must not be marked as passing**; small images (~300 image tokens) work, and Qwen4-35B-A3B plus 27B pass the same image test.
5. **Low-bit KV types have no native CUDA kernel**: the sparse-attention CUDA kernels for Qwen3.8-Flash-Next natively support `F16` and `Q8_0` (and mixed combinations); low-bit KV such as `Q4_0` / `Q4_1` / `Q5_0` / `Q5_1` falls back to a CPU path (it runs, but slowly). **No type is forced**, but the low-bit tiers are not natively optimized for SM70.
6. **Process memory on roomy-RAM hosts is higher than 2.0.2**: VmHWM 46.45 vs 12.61 GiB (no speculation) and 53.58 vs 15.83 GiB (speculation) — the ~27.5 GiB lookup table is kept resident in RAM in exchange for long-context speed; 32 GB hosts still fall back to disk automatically.
7. **Peak VRAM is slightly higher and cold startup longer**: per-card peak +2.4% to +4.7%, cold startup about 1.7× (more careful multi-GPU group planning and weight preparation).
8. **Running Qwen3.8-Flash-Next with `--mmproj` under tight available host memory falls back automatically to regular multi-GPU execution**: 2.0.3 misreported an available host-memory limit below the ~27.5 GiB lookup table requirement as a vision-projector placement failure and aborted startup; **fixed in 2.0.3.1** — the server now logs the real reason and falls back cleanly instead of exiting. On hosts with sufficient available RAM, Qwen3.8-Flash-Next, Qwen4-35B-A3B, and Qwen3.8-27B with `--mmproj` all start and serve normally under the published configurations.

---

## This version vs the previous official release 2.0.2

> Compared strictly against this project's own previous official release. The 2.0.3.1 column holds the **same-window measurements** (identical to 2.0.3, same methodology as Table 1); the 2.0.2 column holds that release's published values. The parallelism and speculation configurations evolve with the release (2.0.3 / 2.0.3.1 use `-sm group` + MTP-6 + bounded lookup 15, 2.0.2 uses `-sm layer` + MTP-3), so the percentages are same-platform end-to-end references. **The no-speculation four scenarios and the dense 27B column are in Table 1 / Table 3.**

| Scenario (6 × V100-SXM2-16GB, Q8_0 KV, speculative + multimodal attached) | Previous release 2.0.2 | This version 2.0.3.1 (same window) | Change |
|---|---:|---:|---:|
| 200K prefill | 6,636.99 tok/s | **9,122.90 tok/s** | **+37.46%** |
| 200K decode | 55.05 tok/s | **79.56 tok/s** | **+44.52%** |
| Short-prompt rewrite `edit1` decode | 105.93 tok/s | **244.88 tok/s** | **+131.17%** |
| Code generation `code1` decode | 96.59 tok/s | **147.24 tok/s** | **+52.44%** |
| Prose writing `prose2` decode | 63.59 tok/s | **88.16 tok/s** | **+38.64%** |

**Known trade-offs and notes**:

1. **Short-prompt prefill rate (e.g. 683-token `edit1`) is lower than 2.0.2**: 923.91 vs 1,234.25 tok/s without speculation and 744.55 vs 1,096.43 tok/s with speculation. This is a deliberate trade-off prioritizing decode throughput and VRAM efficiency; **end-to-end request wall-clock time is still clearly faster**.
2. **Process host memory (VmHWM) on roomy-RAM hosts is higher than 2.0.2**: 46.45 vs 12.61 GiB (no spec) and 53.58 vs 15.83 GiB (spec) — keeping the ~27.5 GiB lookup table resident in RAM trades free host memory for long-context speed, while 32 GB hosts still fall back to disk automatically for stability.
3. **Peak VRAM is slightly higher** (+2.4% to +4.7%) and **cold startup takes longer** (about 1.7× due to multi-GPU group planning and weight preparation).
4. **Zero-regression multimodal**: attaching `--mmproj` produces 48/48 byte-identical output pairs and keeps every speed metric inside the noise band relative to running without vision, so vision can remain enabled by default without slowdown.

---

## Deep-customization notice & copy-paste AI deployment guardrails

> [!WARNING]
> **This project is a deeply customized inference engine built specifically for NVIDIA V100 (SM70), not a generic upstream build with tweaked flags.**
>
> - **Out-of-the-box defaults are already full speed**: the recommended launch commands are tuned on exclusive hardware; **launch directly with the default recommended parameters** to reproduce the published performance — do not add extra environment variables or drop required flags.
> - **Multi-GPU group default block size is 4096**: in multi-GPU group mode, omitting `-b` / `-ub` selects the automatic optimum **4096**; explicit flags always override the default.
> - **Install every missing dependency — never cripple the build**: required dependencies such as **NCCL** (both `lib/libnccl.so.2` and `include/nccl.h` for multi-GPU communication), **CUDA 12.x**, **GCC 12+**, **numactl** (mandatory on POWER9), **nvidia-persistenced** (mandatory on POWER9), and **ffmpeg** (for video input) **must be installed and properly configured** to achieve the published results. Disabling NCCL, dropping `CMAKE_CUDA_ARCHITECTURES=70`, or stripping speculative/profile flags to "get it compiling" will severely degrade speed or break execution.

### Copy-paste prompt for your AI assistant (strict anti-improvisation rules)

If you use an AI assistant (Claude Code, Codex, Cursor, OpenCode, DeepSeek, etc.) to deploy this project, **copy and paste the entire block below verbatim** so it follows the exact specifications instead of improvising:

```text
Please deploy llama.cpp-v100 on this server strictly following the rules below. This is a deeply customized NVIDIA V100 (SM70) engine — follow the README recommendations verbatim; do not weaken build flags or apply workarounds:

[STEP 0: Ask me three things first — then start]
1. Which model line? Pick one of three; explain each and give me a recommendation:
   - Qwen3.8-27B (dense) + DFlash2: the easiest and most stable; 6 × 16 GB runs 262144, YaRN up to 1M;
   - Qwen3.8-Flash-Next (MoE) + MTP: 111 GB, 6 × 16 GB is the standard configuration;
   - Qwen4-35B-A3B (MoE) + embedded MTP: new in this release; its weights carry an embedded MTP tail, so no external draft is needed.
   If I do not specify, recommend Qwen3.8-27B by default.
2. Which directory for the models? Default ./models (relative to the repo root); if I give an absolute path, use mine. Before downloading, run df -h and confirm at least 1.5× the model size is free on that directory's disk.
3. Attach vision (--mmproj)? Attach it by default — in this release multimodal and multi-GPU group acceleration coexist with zero regression, so do not skip it out of fear of slowing things down.
Repeat the choices and the reasoning back to me for confirmation before installing or building.

[DOWNLOAD LIST: copy the repositories and filenames exactly; mixing drafts or vision files from different models may prevent startup or miss the published numbers]
1. Qwen3.8-Flash-Next (MoE) + MTP
   Target model (4 shards, ~111 GB total): UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1,2,3,4}-of-00004.gguf
   MTP draft: MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf (~1.9 GB, must be the "shared" one)
   Vision module: mmproj-F16.gguf (~0.9 GB)
   Expert routing profile: flash-next-profile.txt (~370 KB, shipped in this repo's Releases)
   ModelScope: https://modelscope.cn/models/unsloth/Qwen3.8-Flash-Next-GGUF
   Hugging Face: https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF
2. Qwen4-35B-A3B (MoE) + embedded MTP (weights carry an embedded MTP tail; no external draft)
   Target model (2 shards): UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf (24,719,106,144 B) and UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf (11,520,258,240 B)
   Vision module: mmproj-BF16.gguf (902,822,144 B)
   ModelScope (pinned revision 0cf55b45d14d0748b18b60b317acef3f8acf6091): https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF
   Hugging Face (the same files as ModelScope, identical LFS sha256): https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
3. Qwen3.8-27B (dense) + DFlash2
   Target model: Qwen3.8-27B-EfficientThink-SimPO-Q8_0.gguf (~28.6 GB)
   DFlash2 draft: dflash2-qwen38-27b-Q8_0.gguf (~2.1 GB)
   Vision module: mmproj-Qwen3.8-27B-Q8_0.gguf (~0.6 GB)
   ModelScope: https://modelscope.cn/models/Merkyor/Qwen3.8-27B-EfficientThink-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF
   Hugging Face: https://huggingface.co/nerkyor/Qwen3.8-27B-EfficientThink-Uncensored-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF
   (The two repositories have different names, but the three files under Q8_0/ are the same.)

[RULE 1: Inspect hardware first — never guess]
1. Run read-only checks first: nvidia-smi, nvidia-smi topo -m, numactl -H, free -h, df -h, nvcc --version, gcc --version, cmake --version, and locate libnccl.so.2 + nccl.h.
2. Report the detected hardware (arch x86_64/ppc64le, V100 count and 16GB/32GB VRAM, NVLink topology, host RAM and memory-bearing NUMA nodes, free disk space, and missing dependencies) before installing or building.

[RULE 2: Install missing dependencies — never cripple the build]
1. Build strictly with all required CMake flags from the README:
   -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=<real path> -DNCCL_LIBRARY=<real path>
2. If NCCL, GCC 12+, CUDA 12.x, or numactl is missing, install and verify it cleanly. NEVER disable GGML_CUDA_NCCL, GGML_CUDA_FA, or GGML_CUDA_GRAPHS, and NEVER remove CMAKE_CUDA_ARCHITECTURES=70 or replace it with native.
3. The offline WebUI is already bundled in tools/ui/dist/ and embedded automatically during offline compilation. Do NOT run npm install / npm build, do NOT download frontend assets from the internet, and do NOT modify any C++/CUDA source code.

[RULE 3: Use the exact recommended defaults — no unauthorized tweaks]
1. Copy the exact launch command from the README matching my GPU count, VRAM, and model, changing only the actual model/profile paths.
2. All core optimizations are enabled by default. Do NOT invent or export extra GGML_* / LLAMA_* environment variables.
3. The two model lines mean different things by "zero tuning" — do not conflate them: Qwen3.8-27B (dense, --split-mode tensor --tensor-split) means "the recommended command is already tuned, just copy it"; Qwen4-35B-A3B and Qwen3.8-Flash-Next (MoE, -sm group --device-groups 3,3) mean "the automatic parameter planner IS the expert placement planner and is full-speed by default" — it is not "no planning", it is "do not touch the planner".
4. Multi-GPU MoE (Qwen3.8-Flash-Next and Qwen4-35B-A3B) MUST use -sm group + --device-groups W0,W1 + MTP flags (Qwen3.8-Flash-Next additionally takes --expert-profile and --model-draft <shared MTP draft>; Qwen4-35B-A3B uses its embedded MTP with no external draft), and omitting -b/-ub selects the automatic optimum 4096 (explicit flags always override); dense Qwen3.8-27B MUST use -sm tensor + DFlash2 flags.
5. Multimodal (--mmproj) and multi-GPU group acceleration now coexist fully in this version, with zero regression once the vision module is attached; do NOT delete --mmproj on the assumption that it slows inference down.
6. Keep the recommended parallelism mode and parameters where you can: shrinking -c shortens the context, changing -b/-ub trades prefill against decode, removing speculation or profile flags slows decode noticeably, and a lower-bit quant lowers precision and may not match the draft. For downloads, use the exact repositories and filenames listed above so the published numbers are reproducible; other quant tiers, or mixing drafts / vision files from different models, may prevent startup or miss the published numbers.
7. On IBM POWER9 (ppc64le): verify nvidia-persistenced is running (Persistence-M=On) and bind host memory with numactl --membind=<CPU nodes with real RAM, e.g. 0,8> — NEVER bind GPU HBM NUMA nodes (250-255) or empty RAM nodes. On standard x86 servers, omit the membind flags.

[RULE 4: Stop on real errors — never fake success]
1. On any compile error, missing dependency, checksum mismatch, or OOM, show me the exact error log and proper root-cause fix. NEVER silently disable features, lower precision, shrink context, or patch source code to fake a passing deployment.
2. After startup, verify /health returns 200, run a real request and report prefill/decode tok/s, check per-GPU VRAM via nvidia-smi, and confirm the built-in WebUI loads at http://<IP>:<port>. Keep default concise logging (add -v only while troubleshooting).

[ADVANCED PARAMETERS: if I give them, follow them — but state the consequences first]
1. If I explicitly give advanced parameters (split mode, -c, -b/-ub, speculation, quantization tier, --fit-target, numactl nodes, ulimit, etc.), follow what I gave — do NOT refuse and do NOT silently revert to defaults. This project's principle is "explicit user flags always override the defaults".
2. But before you start, state the known consequences item by item:
   - Switching the two MoE lines to --split-mode tensor / --tensor-split: the published numbers are void, and the model may not even start;
   - adding -fit off: in this MoE family's expert-parallel mode the model fails to load outright;
   - removing --expert-profile: usually slower;
   - shrinking -c: shorter context; changing -b/-ub: prefill and decode trade off (on MoE, bigger blocks give faster prefill and slightly slower decode);
   - turning speculation off (dropping --model-draft / --spec-*): decode drops sharply;
   - swapping to a lower-bit quant: precision drops and it may not match the draft;
   - raising --fit-target: less VRAM left for the model, slower decode;
   - binding the wrong numactl --membind node on AC922 (a GPU HBM node 250-255 or an empty RAM node): errors, or page cache spilling into VRAM;
   - insufficient ulimit -l: the server cannot start.
```

---

## Out of the box

**Prebuilt binaries**: [Releases](https://github.com/1115714829/llama.cpp-v100/releases) (x86_64 Linux).
**Build from source**:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=/path/to/nccl/include -DNCCL_LIBRARY=/path/to/nccl/lib/libnccl.so.2
cmake --build build -j --target llama-server llama-quantize
```

### Built-in offline WebUI

The web interface ships with the source tree (`tools/ui/dist/`) and is embedded into `llama-server` at build time: clone the repository and build fully offline — no network download of interface assets and no Node.js (only needed if you change the interface sources). Once the server is up, open `http://<host>:8080` for the web chat; the OpenAI-compatible API is at `/v1/chat/completions`. Release builds keep the log concise; pass `-v` (or `-lv 5`) for detailed logs.

> **On the measurement setup**: the published numbers are taken with `--ignore-eos --no-warmup -lv 4` (`--ignore-eos` lets long prompts run their full budget; `--no-warmup` and `-lv 4` are measurement-only settings; `cache_prompt=false` means only cold starts count as prefill). **The recommended commands below omit these flags** — they are only for reproducing the published numbers and do not affect normal use.

### Qwen4-35B-A3B + embedded MTP

Qwen4 belongs to the same architecture family as Qwen3.8-Flash-Next (its official model card describes it as an earlier preview), and its weight file carries an embedded MTP tail, so **no external draft is needed**. The commands below **require no tuning environment variables** — the defaults are already the full-performance state. Keep the `numactl --membind=<nodes>` part on POWER9; drop it on ordinary x86 servers.

**6 × 16 GB (POWER9 / NVLink)**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 numactl --membind=0,8 ./build/bin/llama-server \
  -m /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 999 \
  -sm group --device-groups 3,3 -c 262144 -b 4096 -ub 4096 -np 1 \
  -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning off \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --mmproj /models/mmproj-BF16.gguf \
  --host 127.0.0.1 --port 8080 --metrics
```

> **No block size needed**: in multi-GPU group mode, omitting `-b` / `-ub` selects the automatic optimum **4096**; it is written out above only to match the published numbers. Pass them explicitly to lock a value; explicit values always override the default.
> **Short-prompt scenarios** (`edit1` / `code1` / `prose2`): change `-c` to `204800`.

**6 × 32 GB (x86 / PCIe 3.0)**: drop the `numactl` part, set `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`, everything else unchanged.

**4 × 32 GB (x86)**: drop the `numactl` part, set `CUDA_VISIBLE_DEVICES=0,1,2,3` and `--device-groups 2,2` (smoke-tested for startup and first token with the tiny model; no performance measurement).

**2 × 16 GB**: set `CUDA_VISIBLE_DEVICES=0,1` and `--device-groups 1,1` (preferably two GPUs of the same CPU socket). Two GPUs do not meet the group-layout eligibility (≥4 physical GPUs), so the group layout is not enabled; for tensor parallelism use `--split-mode tensor --tensor-split 1,1` instead. More host memory is required.

- For decode-heavy chat, add `-b 2048 -ub 2048` explicitly (overriding the default 4096).
- **On x86, to reproduce the Qwen4 numbers in Table 2**: change `--spec-draft-n-max 3` to `--spec-draft-n-max 6` and add `--spec-lookup-chain 15` (the AC922 authoritative row uses embedded MTP-3).
- Without image input you may drop the `--mmproj` line; dropping the `--spec-…` lines disables speculative decoding.
- Per-GPU VRAM being nearly full is normal (the extra VRAM is used for speed); lower `-c` first if VRAM is short.
- To pin an unequal-width device group, use `--device-groups W0,W1` (card counts in program-visible device order, e.g. 5 cards split 2+3 is `--device-groups 2,3`); prefer the automatic setting.

### Qwen3.8-Flash-Next + MTP

The commands below **require no tuning environment variables** — the defaults are already the full-performance state. Keep the `numactl --membind=<nodes>` part on POWER9; drop it on ordinary x86 servers.

**6 × 16 GB (POWER9 / NVLink)**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 numactl --membind=0,8 ./build/bin/llama-server \
  -m /models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf -ngl 999 \
  -sm group --device-groups 3,3 -c 262144 -b 4096 -ub 4096 -np 1 \
  -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning off \
  --expert-profile /models/flash-next-profile.txt \
  --model-draft /models/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf \
  --spec-type draft-mtp --spec-draft-n-max 6 --spec-lookup-chain 15 \
  --mmproj /models/mmproj-F16.gguf \
  --host 127.0.0.1 --port 8080 --metrics
```

> **No block size needed**: in multi-GPU group mode, omitting `-b` / `-ub` selects the automatic optimum **4096**; it is written out above only to match the published numbers.
> **Short-prompt scenarios** (`edit1` / `code1` / `prose2`): change `-c` to `204800`.

**6 × 32 GB (x86 / PCIe 3.0)**: drop the `numactl` part, everything else unchanged.

**4 × 32 GB (x86)**: drop the `numactl` part, set `CUDA_VISIBLE_DEVICES=0,1,2,3` and `--device-groups 2,2` (smoke-tested for startup and first token with the tiny model; no performance measurement).

**8 × 32 GB (x86)**: same, with `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` and `--device-groups 4,4` (smoke-tested for startup and first token with the tiny model; no performance measurement; you may also omit `--device-groups` for auto-detection, which requires no direct link between the two groups). Explicit widths skip the topology check — write them from the real group widths.

**2 × 16 GB**: set `CUDA_VISIBLE_DEVICES=0,1` and `--device-groups 1,1` (preferably two GPUs of the same CPU socket). Two GPUs do not meet the group-layout eligibility (≥4 physical GPUs), so the group layout is not enabled; for tensor parallelism use `--split-mode tensor --tensor-split 1,1` instead. More host memory is required.

- For decode-heavy chat, add `-b 2048 -ub 2048` explicitly (overriding the default 4096).
- Without image input you may drop the `--mmproj` line; dropping `--model-draft` and the `--spec-…` lines disables speculative decoding.
- Per-GPU VRAM being nearly full is normal (the extra VRAM is used for speed); lower `-c` first if VRAM is short.
- To pin an unequal-width device group, use `--device-groups W0,W1` (card counts in program-visible device order, e.g. 5 cards split 2+3 is `--device-groups 2,3`); prefer the automatic setting.

### Qwen3.8-27B (dense) + DFlash2

**6 × 16 GB**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 ./build/bin/llama-server \
  -m /models/Qwen3.8-27B-Q8_0.gguf -ngl 999 \
  -sm tensor --tensor-split 1,1,1,1,1,1 \
  -c 262144 -np 1 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 \
  --model-draft /models/Qwen3.8-27B-DFlash2-F16.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 \
  --mmproj /models/mmproj-F16.gguf \
  --host 127.0.0.1 --port 8080 --metrics
```

Change `CUDA_VISIBLE_DEVICES` and `--tensor-split` (one `1` per GPU) for 2 / 4 / 6 GPUs; on 2 GPUs use the Q4 configuration (main model `Qwen3.8-27B-UD-Q4_K_M.gguf`, `-ctk q4_0 -ctv q4_0`, draft `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`).

### Recommended models & exact download links (use the recommended list to reproduce the published numbers)

> Users in mainland China should prefer **ModelScope** direct links (supports `wget -c` resume; on POWER9 wrap downloads with `numactl --membind=0,8` so page cache does not spill into GPU HBM nodes). Always use matching model, draft, and mmproj files from the verified lists below.

#### 1. Qwen3.8-Flash-Next + MTP

All weight files live in the same unsloth repository ([ModelScope](https://modelscope.cn/models/unsloth/Qwen3.8-Flash-Next-GGUF) ｜ [Hugging Face](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)):

| Role | Exact file path | Size | Notes |
|---|---|---|---|
| Target model (4 shards) | `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1,2,3,4}-of-00004.gguf` | ~111 GB total | Place all 4 shards in one directory; pass shard 1 to `-m` |
| MTP draft (16 GB recommended) | `MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` | ~1.9 GB | **Must use a `shared` draft** paired with the target model |
| MTP draft (32 GB / alternative) | `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | ~2.8 GB | Recommended by unsloth; similar acceptance to Q4_K_M |
| Expert routing profile | `flash-next-profile.txt` | ~370 KB | Shipped in [Releases](https://github.com/1115714829/llama.cpp-v100/releases) to keep hot experts resident in VRAM |
| Vision module (optional) | `mmproj-F16.gguf` | ~0.9 GB | For image / PDF / video input |

```bash
# Download from ModelScope (on POWER9 add numactl --membind=0,8 before wget)
base=https://modelscope.cn/models/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/master
mkdir -p models/UD-Q4_K_XL models/MTP
for f in UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1,2,3,4}-of-00004.gguf \
         MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf; do
  wget -c -O "models/$f" "$base/$f"
done
```

#### 2. Qwen4-35B-A3B + embedded MTP

Repository: [ModelScope](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) (pinned revision `0cf55b45d14d0748b18b60b317acef3f8acf6091`) ｜ [Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (the same files as ModelScope, identical LFS sha256). **The weight file carries an embedded MTP tail, so no external draft is needed.**

| Role | Exact file name | Size | Notes |
|---|---|---|---|
| Target model (2 shards) | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 B | Shard 1; pass it to `-m` |
| Target model (shard 2) | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 B | Shard 2 (contains PLE / Engram) |
| Vision module (optional) | `mmproj-BF16.gguf` | 902,822,144 B | For image / PDF / video input |

```bash
# Download Qwen4-35B-A3B from ModelScope (on POWER9 add numactl --membind=0,8 before wget)
base=https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/0cf55b45d14d0748b18b60b317acef3f8acf6091
mkdir -p models/UD-Q4_K_XL
for f in UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
         UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
         mmproj-BF16.gguf; do
  wget -c -O "models/$f" "$base/$f"
done
# Hugging Face (overseas, the same files as ModelScope): base=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
```

#### 3. Qwen3.8-27B (dense) + DFlash2

- **★ Author's production bundle (recommended — ready-to-use Q8_0 trio, no conversion needed)**
  Repository: [ModelScope (recommended)](https://modelscope.cn/models/Merkyor/Qwen3.8-27B-EfficientThink-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF) ｜ [Hugging Face](https://huggingface.co/nerkyor/Qwen3.8-27B-EfficientThink-Uncensored-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF) (all three files live under `Q8_0/`):

| Role | Exact file name (under `Q8_0/`) | Size | Notes |
|---|---|---|---|
| Target model | `Qwen3.8-27B-EfficientThink-SimPO-Q8_0.gguf` | ~28.6 GB | Author's production 27B (SFT + SimPO) |
| DFlash2 draft | `dflash2-qwen38-27b-Q8_0.gguf` | ~2.1 GB | Matching Q8_0 draft — **ready to use without conversion** |
| Vision module (optional) | `mmproj-Qwen3.8-27B-Q8_0.gguf` | ~0.6 GB | For image / PDF / video input |

```bash
base=https://modelscope.cn/models/Merkyor/Qwen3.8-27B-EfficientThink-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF/resolve/master/Q8_0
mkdir -p models/27b
for f in Qwen3.8-27B-EfficientThink-SimPO-Q8_0.gguf dflash2-qwen38-27b-Q8_0.gguf mmproj-Qwen3.8-27B-Q8_0.gguf; do
  wget -c -O "models/27b/$f" "$base/$f"
done
```

- **Standard base 27B (alternative / 2-GPU Q4 config)**
  - Target & mmproj: [ModelScope `unsloth/Qwen3.8-27B-GGUF`](https://modelscope.cn/models/unsloth/Qwen3.8-27B-GGUF) ｜ [HF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) — `Qwen3.8-27B-Q8_0.gguf` (~29 GB for 4–6 GPUs), `Qwen3.8-27B-UD-Q4_K_M.gguf` (~16.5 GB for 2 × 16 GB), `mmproj-F16.gguf` (~0.9 GB);
  - DFlash2 draft: prefer `dflash2-qwen38-27b-Q8_0.gguf` from the ModelScope bundle above (or check [ModelScope `z-lab/Qwen3.8-27B-DFlash2-GGUF`](https://modelscope.cn/models/z-lab/Qwen3.8-27B-DFlash2-GGUF) ｜ [Hugging Face](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) for Q8_0/Q4_K_M; note some HF draft mirrors may be unavailable, and if you obtain BF16 convert it to F16 with `./build/bin/llama-quantize <in_bf16> <out_f16> F16` since V100 has no native BF16 tensor cores).

### More usage

- **Extended 27B context (512K / 1M YaRN)**:
  - **524288 (512K)**: `-c 524288 --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144 --override-kv qwen35.context_length=int:524288`;
  - **1048576 (1M on 6 × 16 GB)**: `-c 1048576 --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144 --override-kv qwen35.context_length=int:1048576` (the YaRN settings apply to all lengths).
- **Multi-slot concurrency**: `-np N`, with each slot getting `-c` ÷ N; keep `-np 1` when a single agent needs the full long context. **The two MoE lines support `-np 1` only when speculative decoding (MTP) is on** — `-np ≥ 2` fails at startup on a sparse-attention shape constraint (measured on Qwen4-35B-A3B); without speculative decoding `-np 2` works (measured on Qwen4-35B-A3B); use Qwen3.8-27B when you need several slots reliably.
- **Multimodal**: add `--mmproj /models/mmproj-F16.gguf` (the 27B / Flash-Next and Qwen4 mmproj files are not the same one — use each model's own mmproj), and add `--video-ffmpeg-dir <dir>` for video; requests go through the OpenAI-compatible `/v1/chat/completions`.
- **Thinking mode**: add `"chat_template_kwargs": {"enable_thinking": true}` to the request body to enable it and `false` to disable it; thinking content lives in `message.reasoning_content` by default, so clients that only read `message.content` will not see it.
- **Small images**: add `--image-min-tokens 1024`; otherwise a small image produces too few image tokens and recognition degrades.

### Docker

Image `ghcr.io/1115714829/llama.cpp-v100:2.0.3.1` (or `:latest`); one tag covers both x86_64 and POWER9 (ppc64le), and `docker pull` picks the right one for the host architecture. The host needs NVIDIA driver 550 or newer.

```bash
docker run -d --name llama-v100 --gpus all --ipc=host --ulimit memlock=-1 \
  -p 8080:8080 -v <model dir>:/models \
  ghcr.io/1115714829/llama.cpp-v100:2.0.3.1 \
  -m /models/Qwen3.8-27B-Q8_0.gguf -ngl 999 \
  -sm tensor --tensor-split 1,1,1,1 \
  -c 262144 -np 1 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 \
  --model-draft /models/Qwen3.8-27B-DFlash2-F16.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 --port 8080
```

On POWER9 use podman (`sudo dnf install -y podman podman-docker`), generate the GPU description in the source tree following the notes under `.devops/`, and add `--device nvidia.com/gpu=all -e LLAMA_NUMA_MEMBIND=0,8` at runtime. Once the server is up, open `http://<host>:8080` (OpenAI-compatible API at `/v1/chat/completions`).

---

## Automatic hardware adaptation, 32 GB low-RAM support, and three-tier placement

- **Zero-configuration defaults**: at start-up the server detects GPU count, VRAM, interconnect topology, and available host memory, then picks the optimal placement and block size automatically; explicit CLI parameters always override defaults.
- **Unified three-tier placement (runs the 111 GB Qwen3.8-Flash-Next on as little as 32 GB host RAM)**: the model and its experts are placed along "**VRAM → host RAM → disk**" — resident in VRAM when space allows, spilling to host RAM when needed, and landing on disk when memory is still short, always computed on GPU. **No quant downgrade and no context shrinkage**: large-memory servers run at full RAM speed, while servers with as little as **32 GB host RAM** (even with 1–2 × 16 GB V100s) can still bring up the full 100+ GB Qwen3.8-Flash-Next cleanly.
- **Host safety guards**: built-in memory budgeting reserves OS headroom (never counting swap as usable memory) and fails loudly with clear guidance rather than squeezing or OOM-hanging the host.
- **Choosing the block size**: `-b` / `-ub` sets how many prompt tokens each prefill step processes. In multi-GPU group mode, omitting them selects the automatic optimum **4096**; larger blocks give faster prefill at slightly lower decode speed and higher host memory. Use 2048 explicitly for chat and interactive coding, or 4096 for ingesting large codebases or long documents.

---

## Test platforms and the boundary of the conclusions

- **16 GB authoritative platform**: IBM POWER9 AC922, dual socket, 96 GB RAM, 6 × Tesla V100-SXM2-16GB; intra-group NVLink2 and GPU–CPU NVLink2; CUDA 12.4; driver 550.54.15. All 16 GB authoritative numbers of this project come from this platform (`ac922-1`, measured exclusively).
- **x86_64 reference platform (borrowed machine)**: X86-1, x86_64, 8 × Tesla V100-SXM2-32GB (6 cards in two 3+3 groups), 104 cores / 252 GB RAM; PCIe 3.0; CUDA 12.8; NCCL 2.26.2; driver 580.196.07. Reference only — **not a conclusive number and not a substitute for AC922**.
- The same code runs on POWER9 and on x86. Unless a row is explicitly marked "authoritative", numbers from the other platforms are multi-platform reference measurements that show cross-platform behaviour.

---

## Community

| WeChat | QQ group |
|---|---|
| <img src="media/v100-wechat.jpg" width="220" alt="WeChat QR code"> | <img src="media/v100-qq-group.jpg" width="220" alt="QQ group QR code"> |
| Scan to add the author on WeChat; the author will invite you to the WeChat group (WeChat group codes expire, so add the author first) | Scan to join the QQ group directly |

---

## License

This project is licensed under GPL-3.0 from 2.0.0 on (full text in `LICENSE`); 1.1.1 and earlier were MIT. The MIT license text of upstream llama.cpp is kept in `licenses/LICENSE-llama.cpp`; ported third-party code keeps its original license, with origin and license in each file header and in `licenses/README.md`.

This project is **fully open source** (the public source tree is the entire buildable source and contains no closed-source core library); before release the public source tree was built on two platforms and passed a T=0 byte-exact check, confirming that the public source's numerical behaviour on real model paths matches the published numbers.

Historical release notes are in the [changelog](CHANGELOG.en.md) and the full benchmark archive is in [benchmarks](docs/v100/benchmarks.en.md).

---

## Acknowledgements

**Special thanks to community members 正博, 蓝莲 and 小王的王Ww for their financial sponsorship.**

**Thanks to community members [umacro](https://github.com/umacro), 看透, [天语星落](https://github.com/ativx928), [Isaac](https://github.com/isaac-bj), 愚者生 (provided GLM-5.2), 并夕夕 (provided hardware), 协调员 (provided hardware), 东海龙, 孙阳, Kingsman and TangMonk5859.** Without the test machines, compute and tokens they provided, this project would not have come this far this fast.

**Thanks to Reddit user [Objective-Two-3766](https://www.reddit.com/user/Objective-Two-3766/) (provided hardware).**

**Thanks to Reddit user [JOAM_CALI](https://www.reddit.com/user/JOAM_CALI/)** for the replies in the thread and for finding a potential bug for us.

**Development**: the repository author (started the project, provides the hardware and test environment, sets the goals and trade-offs); external contributors [天语星落 (ATIVX928)](https://github.com/ativx928) ([PR #1](https://github.com/1115714829/llama.cpp-v100/pull/1) two-GPU Q4 support, [PR #2](https://github.com/1115714829/llama.cpp-v100/pull/2) small-batch kernels for Q2_K–Q6_K, merged into 1.0.5 / 1.0.9), [umacro](https://github.com/umacro) ([PR #3](https://github.com/1115714829/llama.cpp-v100/pull/3) multimodal FFmpeg diagnostics), [wangxso](https://github.com/wangxso) ([PR #9](https://github.com/1115714829/llama.cpp-v100/pull/9) KV split of grouped verify attention sized by the device SM count, [PR #11](https://github.com/1115714829/llama.cpp-v100/pull/11) D256 prefill KV range split only when it saves waves), [Poqianhu7895](https://github.com/Poqianhu7895) (submitted [PR #4](https://github.com/1115714829/llama.cpp-v100/pull/4) and [PR #14](https://github.com/1115714829/llama.cpp-v100/pull/14), and reported and located two concurrency issues, [#8](https://github.com/1115714829/llama.cpp-v100/pull/8) and [#13](https://github.com/1115714829/llama.cpp-v100/issues/13)), [oneoneeeeee](https://github.com/oneoneeeeee) ([PR #15](https://github.com/1115714829/llama.cpp-v100/pull/15) launch bounds for the q4k-skinny main kernel, absorbed and verified bit-identical on real hardware).

### Acknowledgements (projects and AI assistants)

- **Referenced projects**: the base framework of this project comes from upstream [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml); all other ported third-party implementations keep their original attribution and license in the respective file headers and the `licenses/` directory (including Volta attention kernels, low-bit quantized kernels, weight layouts and speculative decoding methods).
- **AI assistants**: development was done with Gemini 4 Neon, Claude, DeepSeek, GLM, Meituan LongCat, Xiaomi MiMo, MiniMax and MiniMax M4.


## Runtime environment options

These variables normally need no configuration:

- `LLAMA_V100_HOST_CLASS`: uses the shared-host memory reserve by default. Set to `own` only on a dedicated host.
- `LLAMA_V100_ADMISSION_HEADROOM_GIB`: positive override for the host memory reserve in GiB. Keep the default unless necessary; do not lower the reserve on a shared host.
- `LLAMA_V100_MMAP_PREFETCH_MIB`: mapped-file prefetch cap in MiB, defaulting to 1024; 0 disables prefetch.
- `LLAMA_MTP_DRAFT_VOCAB`: MTP draft vocabulary mode (`auto`, `full`, or `bilingual`), also available via `--mtp-draft-vocab`.
