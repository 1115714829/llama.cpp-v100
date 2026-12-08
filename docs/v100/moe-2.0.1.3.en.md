# Qwen3.8-Flash-Next · 2.0.1.3 release notes

[简体中文](moe-2.0.1.3.md) | **English** | [← Home README](../../README.en.md) | [AI deployment guide](ai-deploy.en.md) | [27B dense model](27b.en.md) | [Flash-Next guide](moe-2.0.0.en.md) | [Benchmark history](benchmarks.en.md) | [Changelog](../../CHANGELOG.en.md)

These are the release notes for 2.0.1.3: the improvements over 2.0.1.2, the performance tables, memory footprint and upgrade notes. For day-to-day running (model download, start commands, expert routing profile, deployment), see the [Flash-Next guide](moe-2.0.0.en.md); this page does not repeat it.

> **In one sentence**: MTP speculative decoding on the MoE model is production-ready and available at all three block sizes — decode is 47% / 49% / 46% faster than without speculation at block 2048 / 4096 / 8192, and **MTP at 8192 works for the first time in this release** (2.0.1.2 did not recommend it); 27B shows no regression.

---

## Version positioning

- **Release 2.0.1.3** (compared with 2.0.1.2): speculation-base fixes and the MTP accounting recovery — the draft-side injection graph and the target-side layer-input tap compute buffers enter the fit plan; fit accounts staging per stream; the transposition commit moves out of the graph-capture region; and the MTP draft is no longer accounted as a second stream (recovering about 833 MiB of expert-slot VRAM).
- **Theme**: MTP speculative decoding reaches production quality on MoE, available at all three block sizes (2048 / 4096 / 8192); the 27B dense model shows no regression.
- **Comparison discipline**: every number on this page is a same-machine, same-window, same-caliber measured self-comparison (against the 2.0.1.2-equivalent path); numbers from different calibers are not compared directly (see "Measurement caliber").

---

## Improvements in this release (same machine and window, temperature 0, thinking off, 200K of real code)

| Block | Decode: 2.0.1.2 form → 2.0.1.3 MTP-3 | Decode gain | Prefill: no speculation → MTP-3 (tok/s) | Acceptance rate |
|---|---|---|---|---:|
| 2048 | 38.2 → 56.2 t/s (26.16 → 17.80 ms/token) | **+47%** | 1332 → 1283 (−3.7%) | 0.666 |
| 4096 | 37.4 → 55.8 t/s (26.73 → 17.92 ms/token) | **+49%** | 2440 → 2255 (−7.6%) | 0.701 |
| 8192 | 34.3 → 50.0 t/s (29.10 → 20.02 ms/token) | **+46%** | 2940 → 2884 (−1.9%) | 0.705 |

<sub>Caliber: 2 × V100-16GB (same CPU socket), context 262144, the 200K standard code corpus, temperature 0 (greedy), thinking off, one server per block with the median of 3 consecutive shots; decode tok/s is converted from ms/token, and gains are computed from the values shown. "2.0.1.2 form": at block 8192, 2.0.1.2 did not recommend MTP, so no-speculation was the old form; the 2048 / 4096 control column is the no-speculation path identical to 2.0.1.2 (untouched in this release; its resource plan verified item by item unchanged) measured in the same window — the only form that can be compared across the two versions in the same caliber.</sub>

- **MTP at block 8192 works since this release**: the 2.0.1.2 guide said "not recommended at 8192"; this release measured boot, requests and acceptance (0.705) all normal, with decode 46% faster than the old form's only option.
- **8192 no-speculation side is flat against the old version**: no-speculation prefill measured 2916 tok/s in an earlier window and 2940 tok/s in this release's window (±0.8%, within band); the no-speculation path is untouched.
- **The prefill cost of MTP** (right column): −3.7% / −7.6% / −1.9% at 2048 / 4096 / 8192 — a small prefill cost for nearly half again the decode speed; throughput-oriented workloads can trade off by block size (see [guide · block size](moe-2.0.0.en.md#recommended-start-commands)).
- **Robustness**: the numbers are backed by two independent repeat measurements agreeing within ≤1.2% at all three blocks; 8192 no-speculation prefill holds 2916–2940 tok/s across three measurement windows (±0.8%), so prefill duration is predictable on the same machine and configuration.

> **Relation to the old published numbers**: the 2.0.1.2 figures in [Benchmark history](benchmarks.en.md#2012) (2048-block MTP decode 43.6 t/s etc.) use the **thinking mode + vision module + official sampling** caliber, different from this table (temperature 0, thinking off, text only); the two sets cannot be compared directly.

---

## 27B dense model: no regression

- **Speculation base against the high point**: prefill −0.011% / decode +0.168% / acceptance-rate difference 0 points (0.4810), all within the tolerance band; the temperature-0 token-for-token anchor reproduces on all three shots (identical with earlier versions — this release's engine fixes did not change the 27B numerical path). Two-GPU steady-state reference: 2011.8 tok/s / 7.775 ms/token.
- **Release candidate against the high point (same-window A-B-B, three runs)**: median vs median prefill +0.35% / decode −0.38% / acceptance-rate difference 0 points, all within band; the temperature-0 cross-arm gate: 8 servers, 24 shots, every output's content_sha identical (byte-for-byte equivalent).
- The closing A anchor run was blocked five times by false positives of the test environment's cleanliness check and could not run; same-window closure is supported by "three runs in an adjacent ~45-minute window + the baseline reproducing the high point at −0.07% on the spot", and one closing run can be added to complete the full four-run protocol once the environment is fixed.
- **Final verdict: both the speculation base and the release candidate show no regression on 27B.**

---

## Memory and VRAM footprint (2 × V100-16GB, context 262144, planned values of the 200K measured run)

| Block | Speculation | VRAM usage (2 GPUs total / 32 GB) | Host memory |
|---|---|---:|---:|
| 2048 | MTP-3 | 25.5 GB | 59.2 GiB |
| 4096 | MTP-3 | 26.5 GB | 60.9 GiB |
| 8192 | MTP-3 | 29.0 GB | 64.2 GiB |

- With MTP draft window 32768 and `--spec-draft-ubatch 256`; the effect of the window and the draft batch size is on the [guide page](moe-2.0.0.en.md#mtp-draft-window).
- **The VRAM column is an engine-planned value (derived from the fit plan), not a runtime-measured peak**; host memory is the planned total of the two-GPU pinned expert complement — leave extra headroom for the system and page cache at runtime (see [Host memory, VRAM and startup](moe-2.0.0.en.md#host-memory-vram-and-startup)).
- Without speculation, host memory is about 2.9 / 3.2 / 3.8 GiB lower per block (56.3 / 57.7 / 60.3 GiB) and expert slots are about 1.4–1.9 GiB larger per GPU.

---

## Measurement caliber

- One IBM AC922 standard test machine (exclusive measurement, no parallel jobs) and one 200K standard code corpus; one server per block, median of 3 consecutive shots, requests with `cache_prompt=false` (a full prefill every shot).
- Temperature 0 (greedy), fixed seed, natural stop (max_tokens 1024), thinking off (server `--reasoning off` + `enable_thinking:false` in the request).
- **Self-comparison baseline**: the no-speculation path identical to 2.0.1.2, measured in the same window (untouched in this release; its resource plan verified unchanged); at block 8192, 2.0.1.2 did not recommend MTP, so no-speculation was the old form.
- Tolerance bands (measured in-window): prefill 1.86% / decode 1.715% — no conclusion within the band; beyond the band is a real difference; beyond twice the band is decisive.
- Release-grade verdicts add the temperature-0 token-for-token gate (byte-level comparison of content_sha across same-configuration outputs).

---

## Upgrade notes (from 2.0.1.2)

- **MTP speculation parameters** (made the recommended configuration in this release):
  - draft window `--spec-draft-window 32768` (this release's default; the balance point of speed and acceptance at long context);
  - steps `--spec-draft-n-max 3` (per the official Qwen model card / vLLM recipe, not hand-picked);
  - draft sampling `--spec-draft-sampling greedy`;
  - production sampling follows the model card's non-thinking set: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0`, `presence_penalty=1.5`.
- **Block 8192 with MTP works since this release**: measured 50.0 t/s, acceptance 0.705 (46% faster than without speculation); change `-b` / `-ub` to 8192 in the [guide's](moe-2.0.0.en.md) command C and keep the rest.
- **Start commands and the source build are unchanged** — see the [guide page](moe-2.0.0.en.md) and [Build on the 27B page](27b.en.md#build).
- **Docker**: image `ghcr.io/1115714829/llama.cpp-v100:2.0.1.3`; usage follows the [27B page, Docker section](27b.en.md#docker). `--ulimit memlock=-1` is required and the host needs enough host memory (about 59–65 GiB for 2 GPUs at 200K); Qwen3.8-Flash-Next has not been measured under Docker.

---

## Known limitations

- **MTP has a small prefill cost** (−3.7% / −7.6% / −1.9% at 2048 / 4096 / 8192, see the performance table); throughput-oriented workloads can trade off by block size.
- **Small-host-memory machines (the ~64 GB class) need the disk-tier read-path optimization of a later release before running 200K context**; 2 GPUs at 200K currently need about 59–65 GiB of host memory.
- The 27B release check used a degraded protocol (A-B-B, three runs + adjacent-window closure; the closing anchor run was blocked by an environment-check false positive and can be re-run once the environment is fixed, see above).
- Test coverage: text input, a single slot (`-np 1`), the native 262144 context, 2 and 6 GPUs; other combinations follow the existing limitations on the [guide page](moe-2.0.0.en.md#known-limitations).
