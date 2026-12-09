# Qwen3.8-Flash-Next + MTP

[简体中文](moe-2.0.0.md) | **English** | [← Home README](../../README.en.md) | [AI deployment guide](ai-deploy.en.md) | [27B dense model](27b.en.md) | [Qwen3.8-Flash-Next](moe-2.0.0.en.md) | [Benchmark history](benchmarks.en.md) | [Changelog](../../CHANGELOG.en.md)

This page explains how to run Qwen3.8-Flash-Next on V100: supported configurations, model download, official sampling recommendations, start commands, the expert routing profile, host memory and VRAM, build and Docker, and known limitations. If you have not chosen a configuration yet, decide with the [AI deployment guide](ai-deploy.en.md) first.

> **Supported configurations** (UD-Q4_K_XL main model + MTP draft, context 262144): 6 × V100-16GB is the standard configuration; for 2 × V100-16GB, two GPUs on the same CPU socket are recommended since 2.0.1.2 and need about 75–77 GiB of host memory with MTP on; 1 and 3 GPUs start since 2.0.1.2; 4 × V100-32GB (x86) can run it. Other GPU counts and quantizations will follow.

---

## Overview

- **Model**: for its structure and capabilities see the official model card [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (native context 262144, with a vision encoder); this project only tested text input.
- **Multiple GPUs and host memory**: runs in multi-GPU group mode with `-sm group --device-groups W0,W1` (**do not use `--split-mode tensor` / `--tensor-split`** — that is the 27B form); whatever does not fit in VRAM is automatically placed in host memory and is still computed on the GPU, with no need for `--n-cpu-moe` / `-ot`. The fewer the GPUs, the more host memory is needed (see "[Host memory, VRAM and startup](#host-memory-vram-and-startup)").
- **Hard preconditions for group mode**: at least **4 physical GPUs**, **at least 2 per group**, and the **widths must sum to the GPU count**; auto-detection (omitting `--device-groups`) additionally requires **no direct link between the two groups**. When they are not met, the model does not enable the group layout (it still starts, but the group layout stays inactive); **for 2 GPUs, `--split-mode tensor --tensor-split` is recommended**. The published numbers are the **6-GPU `3,3`** caliber (2 / 4 / 8 GPUs were not re-measured in 2.0.3). **Explicit widths skip the topology check** — they only verify "at least 2 per group and widths sum to the GPU count", and do NOT verify whether the two groups have a direct link; only omitting the widths (auto-detection) requires no direct link. So 4 GPUs `2,2` / 8 GPUs `4,4` must be written from the **real group widths**: a wrong width is not rejected, but it groups across a direct link and the published numbers do not hold.
- **Expert routing profile**: `--expert-profile` keeps frequently used experts in VRAM first, which is faster (see "[Expert routing profile](#expert-routing-profile)").
- **MTP speculative decoding**: `--spec-type draft-mtp` drafts with the model's own MTP layer to raise decode speed; the output is decided by the main model.

---

## Measured results

2.0.3 four-scenario measurements (Qwen3.8-Flash-Next, speculative MTP-6 + bounded lookup 15, `--mmproj` attached, tok/s, prefill / decode):

| Platform | Short-prompt rewrite `edit1` | Code generation `code1` | Prose writing `prose2` | 200K long-context continuation |
|---|---|---|---|---|
| **AC922** (IBM POWER9, 6 × V100-16GB, two 3+3 groups) | **832.91 / 244.88** | **189.34 / 147.24** | **360.88 / 88.16** | **9122.90 / 79.56** |
| **x86_64** (X86-1, 6 × V100-32GB, two 3+3 groups; borrowed-machine reference) | **845.74 / 377.23** | **167.89 / 164.09** | **354.83 / 110.14** | **8965.98 / 89.57** |

- Methodology: `-sm group --device-groups 3,3`, `-c 262144` (`-c 204800` for short prompts), `-b/-ub 4096`, `-ctk q8_0 -ctv q8_0`, `-fa on -np 1`, temperature 0, thinking off, `mmproj-F16` attached; median of repeated runs per cell.
- Ledger source: AC922 measurement; x86 measurement.
- **2 / 4 / 8 GPUs were not re-measured in 2.0.3**; the published numbers are the **6-GPU `3,3`** caliber. The historical 2.0.1.2 numbers (~200K tokens prefill 3402 / decode 122.5, etc.) are in [Benchmark history](benchmarks.en.md#2012).

---

## Model download

**Users in mainland China should download from ModelScope.** All files are in the same unsloth repository:

| Purpose | File | ModelScope | Hugging Face |
|---|---|---|---|
| Target model | the 4 shards `Qwen3.8-Flash-Next-UD-Q4_K_XL-0000N-of-00004.gguf` in the `UD-Q4_K_XL/` directory (~111 GB total) | [unsloth/Qwen3.8-Flash-Next-GGUF](https://modelscope.cn/models/unsloth/Qwen3.8-Flash-Next-GGUF) | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |
| MTP draft (for 6-GPU command A) | `MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` (~1.9 GB) | same as above | same as above |
| MTP draft (for 2-GPU command C) | `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (~2.8 GB) | same as above | same as above |

- Put the 4 shards in one directory and point `-m` at the first shard (`-00001-of-00004`) at startup. The expert routing profile `flash-next-profile.txt` comes with the Release (see "[Expert routing profile](#expert-routing-profile)").
- An MTP draft with `shared` in its file name must be used with the same main model. The two drafts give similar decode speed and acceptance rate, and shared-Q4_K_M uses less VRAM; unsloth recommends shared-Q8_0. The measured comparison of the two is in [Benchmark history](benchmarks.en.md#200).
- `scripts/v100-get-models.sh` only downloads the 27B files; download Qwen3.8-Flash-Next with direct links (resumable; on the AC922, wrap it in `numactl --membind=0,8` so page cache does not land in GPU memory nodes):

```bash
base=https://modelscope.cn/models/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/master
# Hugging Face: base=https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main
mkdir -p models/UD-Q4_K_XL models/MTP
for f in UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1,2,3,4}-of-00004.gguf \
         MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf; do
  wget -c -O models/$f $base/$f
done
# shared-Q8_0 draft for 2-GPU command C:
wget -c -O models/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf $base/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
```

---

## Official sampling recommendations

The official Qwen model card ([Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), Best Practices section; the unsloth GGUF model card says the same) gives two sets of recommended values. Append them to the start command to make them server defaults; sampling parameters in a request take precedence:

| Mode | Official values | llama-server parameters |
|---|---|---|
| Thinking mode (model default) | `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0` | `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0` |
| Non-thinking (Instruct) mode | `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0` | `--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 --repeat-penalty 1.0 --chat-template-kwargs '{"enable_thinking":false}'` |

- The model card notes that `presence_penalty` can be adjusted between 0 and 2 to reduce endless repetition; high values may occasionally cause language mixing and slightly lower quality.
- Thinking switch: to turn thinking off, pass `"chat_template_kwargs": {"enable_thinking": false}` in the request, or set it as a server default with `--chat-template-kwargs`; thinking effort is the request parameter `reasoning_effort`, which the model card lists as `xhigh` (default), `medium` and `low`.
- The model card gives no MTP recommendation. The official [vLLM deployment recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next) drafts 3 tokens per round (same as this page); unsloth's [MTP notes](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/main/MTP/README.md) suggest 2 per round; this project has not tested 2.

---

## Recommended start commands

Commands A–C run the programs built from source directly; for Docker, see commands D and E in the "[Build and Docker](#build-and-docker)" section. What each parameter does and how to choose it is in [AI deployment guide · Parameters](ai-deploy.en.md#4-parameter-reference).

### A. 6 × 16 GB GPUs (AC922), context 262144, with MTP

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 numactl --membind=0,8 ./build/bin/llama-server \
  -m ./models/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf -ngl 999 \
  -sm group --device-groups 3,3 \
  -c 262144 -b 4096 -ub 4096 -np 1 -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning off \
  --expert-profile ./models/flash-next-profile.txt \
  --model-draft ./models/MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf \
  --spec-type draft-mtp --spec-draft-n-max 6 --spec-lookup-chain 15 \
  --mmproj ./models/mmproj-F16.gguf \
  --host 127.0.0.1 --port 8080 --metrics
```

- `numactl --membind=0,8` restricts host memory to the NUMA nodes that have CPUs (the AC922 onlines GPU memory into system memory; without it, page cache may occupy VRAM); check node numbers with `numactl --hardware`; plain x86 servers drop this part.
- Without a profile yet, drop the `--expert-profile` line and it still starts (usually slower); without MTP, drop the `--model-draft` and `--spec-…` lines; to set the default sampling as officially recommended, append one set of parameters from the table in the previous section.

### B. 4 × 32 GB GPUs (x86)

Command A without `numactl --membind=0,8` and with `CUDA_VISIBLE_DEVICES=0,1,2,3`; everything else stays the same. Needs about 27 GiB of host memory.

### C. 2 × 16 GB GPUs (AC922), two GPUs on the same CPU socket

2 GPUs are available since 2.0.1.1; this command is recommended since 2.0.1.2 (the configuration measured in this release). **Measured (ac922-1, tiny)**: explicit `1,1` widths **do start**, but they **do not meet the group-layout eligibility (at least 4 physical GPUs, at least 2 per group), so the group-layout enabled line never appears in the log**; **omitting the widths fails auto-detection** (it reports that the two groups cannot each have 2 GPUs; exit code 1). **For 2 GPUs, tensor parallelism is recommended** (the command below).

```bash
CUDA_VISIBLE_DEVICES=0,1 numactl --membind=0,8 ./build/bin/llama-server \
  -m ./models/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf -ngl 999 \
  --split-mode tensor --tensor-split 1,1 \
  -c 262144 -np 1 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 --jinja \
  --expert-profile ./models/flash-next-profile.txt \
  --model-draft ./models/MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-ubatch 256 \
  --mmproj ./models/mmproj-F16.gguf --image-min-tokens 1024 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --host 127.0.0.1 --port 8080 --metrics
```

- **Choosing GPUs**: use two GPUs on the same CPU socket. On the AC922 each CPU is connected to 3 GPUs (usually GPUs 0–2 belong to one CPU and 3–5 to the other), hence `0,1`; on other machines, check each GPU's NUMA node with `nvidia-smi topo -m`. Two GPUs on different sockets (for example `0,3`) also work.
- **`numactl --membind=0,8`**: list both CPU memory nodes; the expert complement is placed half on each node. It also keeps host memory on the nodes that have CPUs, so allocations and page cache do not land in the GPU memory that the system exposes as memory.
- **Host memory**: about 75–77 GiB with MTP on (context 262144, block 2048 / 4096; the smaller `-c`, the less is needed), with about 36 GiB free on each CPU node, plus headroom for the system; the user running the server needs `ulimit -l unlimited`.
- **Model files**: when running on 2 GPUs, put the model files on a local SSD / NVMe; on a network drive or a mechanical hard disk it is noticeably slower.
- **Draft and concurrency**: the 2-GPU measurements in this release use shared-Q4_K_M; use MTP speculation with `-np 1` for now.
- **Block size**: `-b` / `-ub` 2048 suits decode-heavy chat and coding; 4096 prefills faster and decodes slightly slower; MTP is not recommended at 8192.
- **Vision module**: `--mmproj` takes Flash-Next's `mmproj-F16.gguf` (in the `Qwen3.8-Flash-Next-GGUF` repository, about 0.9 GB; not the same file as 27B's); drop `--mmproj` and `--image-min-tokens` if you do not process images.
- **VRAM**: nearly full VRAM on every GPU is normal; if VRAM is short at startup, lower `-c` first.
- The 2-GPU measurements on this page use thinking mode, the model card's recommended sampling parameters (the `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0` at the end of the command) and the vision module.

**Other GPU counts and VRAM sizes** have not been fully tested. The less VRAM in total, the more host memory is needed and the slower decode gets; if host memory is not enough, the server does not start. Just change `CUDA_VISIBLE_DEVICES`; if VRAM is short, lower `-c` first.

---

## Qwen4-35B-A3B (UD-Q4_K_XL + embedded MTP)

Qwen4 is in the same architecture family as Qwen3.8-Flash-Next and uses the same split mode (`-sm group --device-groups W0,W1`), but its **weights carry an embedded MTP tail, so no external draft is needed**: the command writes only `--spec-type draft-mtp --spec-draft-n-max 3`, never `--model-draft`.

### Model download

| Role | File | Size | ModelScope | Hugging Face |
|---|---|---|---|---|
| Target model (2 shards) | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 B | [unsloth/Qwen4-35B-A3B-GGUF](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) (pinned revision `0cf55b45d14d0748b18b60b317acef3f8acf6091`) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (the same files as ModelScope, identical LFS sha256) |
| Target model (shard 2) | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 B | Same as above | Same as above |
| Vision module (optional) | `mmproj-BF16.gguf` | 902,822,144 B | Same as above | Same as above |

- Put both shards in one directory and pass shard 1 to `-m`; the **weights carry an embedded MTP, so no external draft is needed**.
- **The HF side is the same files as ModelScope** (`unsloth/Qwen4-35B-A3B-GGUF`'s `UD-Q4_K_XL` two shards and `mmproj-BF16.gguf`, with LFS sha256 identical to the measurements on this page).

```bash
# ModelScope (preferred in mainland China)
base=https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/0cf55b45d14d0748b18b60b317acef3f8acf6091
mkdir -p models/UD-Q4_K_XL
for f in UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf mmproj-BF16.gguf; do
  wget -c -O models/$f $base/$f
done
# Hugging Face (overseas, the same files as ModelScope)
# base=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
```

### A. 6 × 16 GB GPUs (AC922), context 262144

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 numactl --membind=0,8 ./build/bin/llama-server \
  -m ./models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 999 \
  -sm group --device-groups 3,3 \
  -c 262144 -b 4096 -ub 4096 -np 1 -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning off \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --mmproj ./models/mmproj-BF16.gguf \
  --host 127.0.0.1 --port 8080 --metrics
```

- Do **not** use `--split-mode tensor` / `--tensor-split` with Qwen4 (that is the 27B form and voids the published numbers, or prevents startup); do **not** add `-fit off` (the model fails to load in this MoE family's expert-parallel mode); do **not** remove `--spec-…` (decode slows noticeably without speculation).
- On x86, drop the `numactl` part; `--device-groups` gives the card counts of each group in program-visible device order (6 GPUs: `3,3`; a 5-GPU 2+3 split: `2,3`).
- The four-scenario numbers are in the [main README](../../README.en.md) and [Benchmark history](benchmarks.en.md).

---

## MTP draft window

Available since 2.0.0. `--spec-draft-window N` (environment variable `LLAMA_ARG_SPEC_DRAFT_WINDOW`): the MTP draft only attends to the most recent N positions. The default is `32768`, `0` means all positions, and a negative value is rejected as an invalid argument at startup.

- The draft only proposes; the output is decided by the main model after verification, so the window does not affect whether the output is correct; while the prompt does not exceed the window, the output is token-for-token identical to a run without the window.
- The smaller the window, the faster the draft and the less VRAM it uses at long context; but the draft cannot see content outside the window, so the acceptance rate may drop slightly at long context.
- Usually there is no need to change it; to let the draft see all positions, write `--spec-draft-window 0`. This parameter only applies to MTP speculative decoding; DFlash2 on 27B does not use it.

```bash
llama-server ... --spec-type draft-mtp -md <draft file> --spec-draft-window 0      # the draft sees all positions
llama-server ... --spec-type draft-mtp -md <draft file> --spec-draft-window 8192   # example value: smaller window
```

---

## --fit-mmproj

New in 2.0.1. `--fit-mmproj on|off` (environment variable `LLAMA_ARG_FIT_MMPROJ`, default `on`): whether to leave VRAM for the multimodal projector (mmproj) when `--fit` plans VRAM automatically; with `off`, you have to leave it yourself with `--fit-target`. Under tensor parallelism (all commands on the 27B detail page) this parameter has no effect.

---

## Expert routing profile

`--expert-profile <file>` tells the program which experts are used most in each layer: frequently used ones stay in VRAM first and the work each GPU gets is also more balanced, so running with a profile is faster.

- **Affects placement only, not the math**: with a profile, the order of the multi-GPU sum changes, so output may differ very slightly from runs without a profile while being numerically equivalent; the same profile gives the same result on every start. With a profile, startup takes a little longer.
- **Collect per model and use case**: a profile records "layer number, expert number", so a new model needs a new profile; it does not depend on the GPU count. Keep the calibration text close to the main use case (for coding, collect with code).
- The file is plain text, one `layer expert count [launches]` per line, generated with the methods below; there is no need to write it by hand.

Getting a profile:

1. **Use the one that comes with the Release directly:** `flash-next-profile.txt` (collected from real requests); download it and pass it to `--expert-profile`.
2. **Generate it from a calibration text** (build `llama-perplexity` first):

   ```bash
   # -f calibration text, -o output profile path, -c context length for sampling; arguments after -- go to llama-perplexity as is
   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 numactl --membind=0,8 bash scripts/v100-expert-profile.sh \
       -m ./models/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
       -f calibration.txt -o ./models/flash-next-profile.txt -c 4096 \
       -- -sm tensor -ngl 999 -ctk q8_0 -ctv q8_0
   ```

   The script merges the statistics of all GPUs, checks whether the profile is complete (exiting with an error if not), and finally prints the distribution of the statistics, which tells you whether the calibration text is representative enough; `--help` shows the full usage.
3. **Generate it from real load**: start `llama-server` with `--dump-expert-routing <file>`, use it normally for a while and then exit normally (killing it midway loses the statistics); each GPU writes one `<file>.dev<GPU number>`; merge them with `cat <file>.dev* > profile.txt` and pass the result to `--expert-profile`.

---

## Host memory, VRAM and startup

- **Host memory**: the host memory needed varies with the GPU count and VRAM: about 42 GiB for 6 × 16 GB, about 75–77 GiB for 2 × 16 GB with MTP on (context 262144), about 27 GiB for 4 × 32 GB; plus headroom for the system, page cache and `--cache-ram`. If host memory is not enough, the server does not start.
- **Pinned memory limit**: the user running the server needs a sufficient locked-memory limit (`ulimit -l`, `unlimited` recommended; add `--ulimit memlock=-1` in Docker), otherwise the server does not start.
- **Machines with multiple CPU sockets**: on the AC922, start with `numactl --membind=0,8`; with 2 GPUs, two GPUs on the same socket are recommended and `--membind` must list both CPU nodes (see command C).
- **VRAM**: after startup, per-GPU VRAM usage close to the available VRAM is normal (the extra VRAM is used for speed) and does not mean VRAM is short; do not share these GPUs with other programs. If VRAM runs out during a long run, raise `-fitt` (default 800 MiB). When VRAM is very tight, you can lower `--spec-draft-ubatch` or run without MTP.
- **Startup time**: all shards have to be read and host memory prepared, which takes a few minutes (measurements in [Benchmark history](benchmarks.en.md#200)).

---

## Build and Docker

Build as on the [27B page](27b.en.md#build); the profile script also needs `llama-perplexity`: `cmake --build build -j --target llama-server llama-quantize llama-perplexity`.

Usage of the Docker image `ghcr.io/1115714829/llama.cpp-v100:2.0.3.1` is on the [27B page, Docker section](27b.en.md#docker); Qwen3.8-Flash-Next has not been measured under Docker. `--ulimit memlock=-1` is required and the host needs enough host memory; put the profile file in the mounted model directory. The image has no `llama-perplexity`, so making a profile from a calibration text has to happen in a source build; `--dump-expert-routing` works inside the container.

- **D. Docker, 6 × V100-16GB, AC922 (podman)**: prepare podman and CDI as in command C on the 27B page, put the arguments of this page's command A from `-m` onward after the image name, change the model and profile paths to `/models/...`, and drop `--host 127.0.0.1`.
- **E. Docker, 4 × V100-32GB, x86**: the same, following command D on the 27B page (`--gpus all`, no `LLAMA_NUMA_MEMBIND`).
- 2 GPUs (command C) has not been measured under Docker.

---

## Known limitations

- Only text input (the official model has a vision encoder), a single slot (`-np 1`) and the native 262144 context were tested.
- Combinations other than 6 × 16 GB, 2 × 16 GB and 4 × 32 GB have not been fully tested; Docker has not been measured.
- If host memory is not enough, the server does not start.

---

## Quick deployment (for AI assistants and beginners)

Moved to the [AI deployment guide](ai-deploy.en.md): checking the hardware, choosing a configuration, each parameter's effect on capability / speed / VRAM, and the common problems with their fixes are all on that page.
