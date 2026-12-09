# llama.cpp-v100

**简体中文** | [English](README.en.md)

面向 NVIDIA V100（SM70）的 llama.cpp 优化版。当前版本 **2.0.3.1**。

---

> [!IMPORTANT]
> # 全部公布跑分均为严格零精度损耗
>
> **本项目的每一个公开性能数字，都在「零精度损耗」口径下取得。**
>
> - 不靠降低量化、有损低精度通信或近似计算把分数换上去；
> - 所有被改动的算子逐个通过全量算子测试；
> - 温度 0 下输出逐字节比对，并做困惑度（PPL）与 KL 散度（KLD）对照，确认模型输出没有被悄悄改变；
> - 投机解码按草稿接受率与输出一致性双重验证。
>
> 速度是真的，输出还是同一个模型。

> [!NOTE]
> # 「零精度损耗」与投机解码的科学口径（先读这一段）
>
> **零精度损耗 ≠ 逐字恒等。** 质量等价按全词表 KL 散度（KLD）与困惑度（PPL）在已验收的配置与语料上判定：主质量语料 1,024 个位置的全词表平均 **KLD = 0.003759 nats**，困惑度对数比 95% 区间 **[−0.006898, +0.007625]** 含 0，全词表质量门 **97/97 通过**。
>
> **开 / 关投机解码时，温度 0 的输出可能偶发分叉，这并不是精度损耗。** 原因如下：
>
> - 开启投机时，一次验证要处理 `M > 1` 个候选 token，走的是**批验证 GEMM**；
> - 关闭投机时，一次只处理 1 个 token，走的是 **GEMV**；
> - 两条路径的**浮点归约次序不同**，分数接近的候选词可能交换排序，argmax 翻转，后续文本因此分叉。
>
> 因此：**逐字节一致只用于同一数值路径的对照**（例如「挂载多模态」与「不挂视觉」的对照）；**开 / 关投机的对照按趋势与统计读，不要求逐字相同**；任何跨路径分叉都不能单独用来判定「有精度损耗」，也不能代替质量等价验证。本项目公布的所有速度数字都在同一数值路径内测得，并与上述质量门同源。

> [!NOTE]
> # 三条模型线定位：稠密 27B 走 DFlash2，Qwen3.8-Flash-Next 走 MTP，Qwen4-35B-A3B 走内嵌 MTP
>
> - **Qwen3.8-27B（稠密）+ DFlash2**：沿用既有 DFlash2 链路，相对上一正式版 **2.0.2** 严格零回退（温度 0 逐字命中既有锚点，预填充与吐字均落在噪声带内）。
> - **Qwen3.8-Flash-Next + MTP**：专攻 MTP 投机解码，**不需要设置任何调优环境变量**，代码默认值即为满血状态；相对上一正式版 **2.0.2** 全面提速且零精度损耗。
> - **Qwen4-35B-A3B + 内嵌 MTP**：35B-A3B 并入本版，权重文件内自带 MTP 尾块，**不需要外部草稿**；6 × 16 GB 多卡分组、200K 上下文，开投机 200K 预填充 **10,559.50 tok/s**、吐字 **101.62 tok/s**（AC922 实测），真实识图三问通过。
> - 三条线共用同一套运行时，任何一条线的改动都必须回归其它线的速度、显存与输出。
> - **多模态（`--mmproj`）与多卡分组加速完全共存**：挂载视觉模块后，现有全部成绩不回落（同窗对照 48/48 对输出逐字节一致，全部落在噪声带内）。

---

## 前言

本项目的初衷，是让大家用低成本的 V100 畅玩 Qwen4-35B-A3B、Qwen3.8-Flash-Next 与 Qwen3.8-27B 这类模型：6 张 V100 跑 27B、上下文做到 1M，从不可能变成了可能。

**特别感谢群友正博、蓝莲、小王的王Ww 的资金赞助**，也感谢提供测试设备、协助测试的群友和网友们，项目能走到今天离不开大家（名单见[致谢](#致谢)）。

项目目前由我个人维护。维持现在的节奏，最稀缺的是两样东西：

- **时间**：项目越来越大，又要同时兼容 Qwen3.8-27B（稠密）与 Qwen3.8-Flash-Next、Qwen4-35B-A3B（两条 MoE 线），测试与研发时间成倍增加，已经严重挤占我的个人工作时间。发一个版本，需要多台机器连续跑十几个小时，才能走完全部验收、拿到发版数据。
- **token**：开发、排查与测试主要靠 AI 协作完成，token 消耗很大。免费的 token 已经用完，~~Claude 的 20 倍套餐 11 月底到期~~（**Claude 喜提封号，2026-11-02，祝福 Anthropic 早日倒闭**）。**现在主力是美国大豆包Gemini,感谢Google 美国大豆包🐂🍺**

所以后续更新一定会慢下来，希望大家提前有个心理预期。项目不会中断，短期内也不会停更：还有很多想法没有实现，包括一些从底层自己写的实现方案，以及因为时间关系登记下来的待优化、待处理项，都会在后面逐步推进。

**更新会变慢，但版本质量不打折。** 每个正式版发布前都要走完严苛验收（独占机器、零环境变量、全量算子测试、温度 0 逐字节与 PPL/KLD 零精度损耗核验、三条模型线回归），任何一项不过就不发版。

**关于这份代码。** 本项目在通用推理框架之上做了不少自研的工程设计与实现，其中相当一部分是作者针对小规模单机多卡场景一步步试出来的。

如果你只是要用，直接按推荐命令跑就行；如果你喜欢研究底层，欢迎深入翻代码，也欢迎直接联系作者，愿意把资料摊开一起聊。

遇到问题请带上**完整的错误信息与复现条件**提交 issue 或 PR——能复现、定位到位的，我们会跟进并合并。

---

## ✨ 2.0.3.1 核心特性总览

> [!NOTE]
> ### 2.0.3.1 补丁修复摘要（2026-12-09）
> - **长思考 / 长生成与多轮同前缀续聊不再崩溃**：彻底修复越过投机草稿缓存上限后，以及随后同前缀续发触发上下文检查点恢复、再次越窗或超窗口存档恢复时的断言崩溃；
> - **状态存档损坏不再拖垮服务**：恢复截断或损坏的槽位存档时安全拒绝并返回 400，服务持续存活；
> - **低主机内存挂载 `--mmproj` 启动误报修复**：修正 2.0.3 在可用主机内存低于查找表需求时误报视觉投影器放置失败并中止启动的问题，改为准确记录原因并自动回退继续启动；内存充裕主机与已公布多模态配置均可正常起服（见短板清单第 8 条；既有识图短板第 3、4 条仍如实保留）；
> - **长上下文看图与连续多图不再报错**：修复超过 32K 上下文后开启投机解码并输入多模态高清图片或连续多图时，草稿缓存槽位不足导致 `failed to process mtmd chunk` 报错的问题；
> - **公开仓库严格编译修复**：消除多处 `-Werror` 编译问题，并已复核四场景与 2.0.3 严格零回退。

> [!TIP]
> ### 五项核心能力
> **⚡ 万级 200K 超长预填充**（6 卡 Qwen4-35B-A3B **10,559.50** · Qwen3.8-Flash-Next **9,122.90 tok/s**） ｜ **🎯 100% 严格零精度损耗**（全算子 + T=0 逐字节 + PPL/KLD） ｜ **🧠 最低 32 GB 内存跑 111 GB Qwen3.8-Flash-Next**（1～8 卡通吃、不砍量化不缩上下文、绝不拖死宿主） ｜ **🖼️ 多模态与多卡加速零回退共存**（挂 `--mmproj` 后全部成绩不降） ｜ **🚀 零环境变量开箱即满血**（硬件自动适配 + 源码自带纯离线 WebUI）

> 本项目只做底层推理运行环境的深度定制，**不制作也不修改量化模型**：公开 GGUF 权重原样使用，改的是面向 NVIDIA V100（SM70）的底层算子、多卡协同、三层放置与投机执行链路。

| 核心特性 | 实测指标 / 支持范围 | 说明 |
|---|---|---|
| **⚡ 万级 200K 极限预填充** | Qwen4-35B-A3B 开投机 **10,559.50 tok/s**、Qwen3.8-Flash-Next **9,122.90 tok/s**（6 × 16 GB，带投机 + 挂多模态）；短题改写吐字 **326.12 / 244.88 tok/s** | 20 万 token 超长代码库可在数秒内完成预填充；开启投机后短题改写吐字 326.12 tok/s |
| **🧠 最低 32 GB 内存跑百 GB 级模型** | **≥ 32 GB 主机内存**即可启动 **111 GB Qwen3.8-Flash-Next**（含单张 16 GB 卡与 1～8 卡） | **统一三层放置（显存 → 主机内存 → 磁盘）**：绝不靠砍量化、降精度或缩上下文凑合！内存够时全部常驻显存，内存不足时依次放到主机内存或磁盘，并自动预留系统安全余量、不靠 swap 掩盖、严防 OOM/卡死拖垮宿主机 |
| **🎯 严格零精度损耗 & 三线零回退** | 全量算子回归 + T=0 逐字节一致 + PPL/KLD 双验证 | 拒绝有损低精度通信与近似计算换假高分；Qwen3.8-27B（DFlash2）与 Qwen3.8-Flash-Next（MTP）相对 `2.0.2` 严格零回退，Qwen4-35B-A3B 为本版并入的新模型线 |
| **🖼️ 多模态与多卡加速共存** | 图片 / 小图增强 / PDF（转图）/ 视频抽帧（`ffmpeg`）+ `--mmproj` | 视觉编码器直接在 GPU 加速运行；挂载视觉模块后**现有全部性能成绩零回退**（同窗对照 48/48 对输出逐字节一致，全部落在噪声带内） |
| **🚀 零环境变量开箱即满血** | **0 个调优环境变量**（指 `GGML_*` / `LLAMA_*`），推荐命令直达公布跑分 | 启动自动识别卡数、显存、NVLink/PCIe 拓扑与可用内存，自动给出最优放置与块大小（多卡分组默认块大小 **4096**）；告别玄学环境变量，高级参数仍支持手动锁定。**注意**：`CUDA_VISIBLE_DEVICES`、AC922 的 `numactl --membind`、容器 `LLAMA_NUMA_MEMBIND`、`ulimit -l` 是必需的设备 / 平台设置，不是调优变量、也不能省（见 [AI 部署指引](docs/v100/ai-deploy.md)） |
| **🌌 超长上下文天花板 & 多路吐字优先** | Qwen3.8-Flash-Next / Qwen4-35B-A3B 原生 **256K**；稠密 27B YaRN 最高 **512K～1M（1,048,576）** | 轻松容纳整仓代码与长程 Agent 记忆；`-np N` 多路并发内置**吐字优先限流调度（`--prefill-pace`）**，后来的超长请求不卡死正在吐字的会话；**MoE 两条线开投机解码（MTP）时只支持 `-np 1`**，`-np ≥ 2` 会在启动期因稀疏注意力的形状约束失败（Qwen4-35B-A3B 已实测）；不开投机时 `-np 2` 可用（Qwen4-35B-A3B 已实测）；27B 多路并发不受影响 |
| **🔥 双投机解码引擎分线专精** | Qwen3.8-Flash-Next 与 Qwen4-35B-A3B 走 **MTP**（+ 可选有界后缀查找）；稠密 27B 走 **DFlash2** | 按模型结构量身选型，针对真实生产采样惩罚与中英文代码/长文场景专项提速，带来 **2～3×** 无损吐字加速 |
| **🖥️ 跨架构 · 全卡数 · 16G/32G 通吃** | **Linux x86_64 + Linux ppc64le（POWER9）+ Windows x86_64**；**1/2/3/4/5/6/7/8 卡**；**16G / 32G** | 一套源码通吃三端与所有常见 V100 卡数（兼容 3/5/6/7 等非整除注意力头数拓扑与不等宽设备组），同步提供多架构 Docker / Podman 镜像与 x86 预编译包 |
| **🧩 紧跟上游现代低比特生态（SM70 硬件原生承载）** | **FP8 / NVFP4 / MXFP4 / Q8_0 / Q4_K** 及上游现代架构 | 同步上游 llama.cpp 现代权重格式与新模型支持，以 Volta（SM70）真实硬件原生算力承载低比特计算（非慢速 CPU 模拟），新模型下载即跑 |
| **🌐 全新内置离线中文监控 WebUI + 清爽日志 + AI 防跑偏指令** | 随源码自带前端资源，零联网零 Node.js 编译内嵌 | 彻底替换官方界面：**默认简体中文 + 日间/夜间双主题一键切换**，内置同源实时状态监控（**实时预填充/吐字速度与 60 秒曲线、单条消息吸收/生成明细、6 档中文思考等级、逐张 GPU 显存/利用率/温度/实时功耗 W**）；默认日志干净不刷屏；独家附 AI 防跑偏部署铁律与魔搭直链 |

---

## 性能矩阵

> [!TIP]
> ### 🚀 四场景实测：Qwen4-35B-A3B / Qwen3.8-Flash-Next（带投机 + 挂多模态，单位 tok/s）
>
> | **IBM AC922（CPU–GPU NVLink2）· 6 × 16 GB** | **x86_64（PCIe 3.0）· 6 × 32 GB** |
> |:---:|:---:|
> | Qwen4-35B-A3B **10,559.50** · Qwen3.8-Flash-Next **9,122.90**（200K 预填充） | Qwen4-35B-A3B **10,598.58** · Qwen3.8-Flash-Next **8,965.98**（200K 预填充） |
>
> *(下表为四场景完整对照，预填充与吐字一律同报；AC922 一行为 16 GB 权威定论平台，x86 一行为借用机参考实测，两者互联方式不同，绝对数不可相减。)*

### 表 1｜AC922 权威定论平台 · 四场景 × 双模型（带投机 + 挂多模态）

> 统一口径：6 × Tesla V100-SXM2-16GB、IBM POWER9（ppc64le）双路 96 GB 内存；111 GB `Qwen3.8-Flash-Next`（UD-Q4_K_XL）与 `Qwen4-35B-A3B`（UD-Q4_K_XL）；`-ctk q8_0 -ctv q8_0`、`-fa on`、`-np 1`、`-b/-ub 4096`；短题 `-c 204800`，200K 场景启动 `-c 262144` 实跑 200000 token；温度 0、关闭思考；**两模型均挂各自 `--mmproj`**；整机独占、冷启动冷请求、每格多次取中位。**预填充与吐字同报。**
>
> **怎么读这张表（重要）**：服务按 256K 量级的上下文窗口启动（短题三格实测 `-c 204800`；推荐启动命令与 200K 场景均为 `-c 262144`）。**短题三格是「短提示」**——提示只有几十到几百 token（写代码 `code1` 58 token、写文章 `prose2` 126 token、短题改写 `edit1` 683 token），所以**预填充速率只有几百 tok/s**（要填的 token 极少，数字小是正常的，不代表性能差），吐字也在几百 tok/s 量级。**「200K 长上下文续写」那一格是「一次性新增 20 万 token」**，所以预填充速率上万、吐字约 100 tok/s（每吐一个字都要在 20 万 token 的上下文上做注意力）。真实使用中，同一会话的后续轮次会命中前缀缓存、只预填充新增部分，因此比表里的冷启动冷请求更快；只有一次性贴进大量新内容时才会走长预填充。

| 场景 | Qwen4-35B-A3B 预填充 tok/s | Qwen4-35B-A3B 吐字 tok/s | Qwen3.8-Flash-Next 预填充 tok/s | Qwen3.8-Flash-Next 吐字 tok/s |
|---|---:|---:|---:|---:|
| **短题改写** `edit1`（683 token） | **1278.98** | **326.12** | **832.91** | **244.88** |
| **写代码** `code1`（58 token） | **250.95** | **156.70** | **189.34** | **147.24** |
| **写文章** `prose2`（126 token） | **516.12** | **135.88** | **360.88** | **88.16** |
| **200K 长上下文续写** | **10559.50** | **101.62** | **9122.90** | **79.56** |

- **投机配置**：Qwen4-35B-A3B 用**内嵌 MTP-3**（`--spec-type draft-mtp --spec-draft-n-max 3`，不挂外部草稿）；Qwen3.8-Flash-Next 用 **MTP-6 + 有界后缀查找 15**（`--model-draft <MTP 草稿> --spec-draft-n-max 6 --spec-lookup-chain 15`）。
- **Qwen4-35B-A3B 相对同窗 Qwen3.8-Flash-Next**：预填充 **+15.75% ～ +53.56%**，吐字 **+6.43% ～ +54.13%**，八格全部高于对方（最小优势为写代码吐字 156.70 vs 147.24）。
- **接受率**：短题改写 99.0% / 100.0%，写代码 44.2% / 83.1%，写文章 33.6% / 47.9%，200K 26.7% / 47.4%（Qwen4 / Flash-Next）。
- **零回退门（本版 vs 上一版基线）**：Qwen3.8-Flash-Next 四格（无投机 / 挂视觉 + MTP 的 200K 预填充与吐字）Δ 全部落在噪声带内、95% CI 含 0，正文与投机接受率逐发一致。
- **短题预填充读法**：三个短题的「预填充」是一次短请求的端到端延迟（不是吞吐量），受冷请求热身斜坡影响；200K 长预填充才是可比的吞吐量指标。

### 表 2｜x86_64 参考平台 · 四场景 × 双模型（统一 MTP-6 + 有界查找 15 + 挂多模态）

> 口径：X86-1（x86_64，8 × V100-SXM2-32GB，实测取 6 卡双分组 3+3，104 核 / 252 GB，PCIe 3.0，CUDA 12.8）；同款两份模型、`-ctk q8_0 -ctv q8_0`、`-fa on`、`-np 1`、`-b/-ub 4096`；短题 `-c 204800`，200K 场景启动 `-c 262144`；温度 0、关闭思考；**两模型统一用 MTP-6 + `--spec-lookup-chain 15`**（Qwen4-35B-A3B 用内嵌 MTP，不挂外部草稿）；整机独占、每服 3 发取中位。**借用机参考实测，不作定论数字、不替代 AC922。**

| 场景 | Qwen4-35B-A3B 预填充 tok/s | Qwen4-35B-A3B 吐字 tok/s | Qwen3.8-Flash-Next 预填充 tok/s | Qwen3.8-Flash-Next 吐字 tok/s |
|---|---:|---:|---:|---:|
| **短题改写** `edit1` | **1070.47** | **506.86** | **845.74** | **377.23** |
| **写代码** `code1` | **193.85** | **137.13** | **167.89** | **164.09** |
| **写文章** `prose2` | **441.29** | **113.33** | **354.83** | **110.14** |
| **200K 长上下文续写** | **10598.58** | **88.46** | **8965.98** | **89.57** |

- **两胜两负，如实并列**：x86 上短题改写（+34.4%）与写文章（+2.9%）吐字 Qwen4 领先，写代码（−16.4%）与 200K 吐字（−1.2%）落后；200K 预填充 Qwen4 +18.2%。方向与 AC922 的「八格全高」不同，**只并列展示、不判回退**（定论归 AC922）。
- **与 AC922 的差异属硬件条件**：x86 单卡 32 GB 使 111 GB 全模型进显存（Qwen3.8-Flash-Next 逐卡峰值约 30.9 GiB、稳态极差仅 2 MiB），AC922 16 GB 需分片（峰值约 15.1 GiB、稳态极差 1213 MiB）。

### 表 3｜Qwen3.8-27B（稠密）+ DFlash2 · 单列四场景（AC922，带投机 + 挂多模态）

> 口径：`Qwen3.8-27B-Q8_0`（29.05 GB）+ KV `q8_0`、6 卡真张量并行（`-sm tensor --tensor-split 1,1,1,1,1,1`）、DFlash2 `--spec-draft-n-max 7`、挂 `mmproj-F16`；`-c 262144`（短题 204800）、`-b/-ub 2048`、温度 0、关闭思考；每格 3 发取中位。

| 场景 | 预填充 tok/s | 吐字 tok/s | 吐字 ms/tok | 接受率 |
|---|---:|---:|---:|---:|
| **短题改写** `edit1` | **2113.415** | **410.234** | 2.4376 | 99.55% |
| **写代码** `code1` | **393.116** | **303.697** | 3.2928 | 69.48% |
| **写文章** `prose2` | **729.297** | **136.705** | 7.3150 | 23.27% |
| **200K 长上下文续写** | **2244.202** | **260.318** | 3.8415 | 85.71% |

- 27B 稠密线保持完全一致的张量并行 + DFlash2 路径（2～6 卡、YaRN 524288、多路并发与视觉多模态）。
- **零回退门**：27B 稠密线 200K / 1M 的预填充与吐字相对 2.0.3 基线零回退（八项 Δ 全部落在噪声带内、95% CI 含 0、正文逐字节一致）。
- **读数提示**：`code1` 预填充与 `long200k` 吐字的两服漂移偏大（8.05% / 5.61%），按本项目口径**这两格只给数、不下「达标 / 回退」结论**。

### 短板清单（发版必摘报，如实并列）

> 以下为本版已知短板，**不夸大、不隐瞒**；除特别注明外均为**既有行为**，不是本版引入的回退。

1. **x86 上 Qwen4-35B-A3B 写代码吐字低于 Qwen3.8-Flash-Next（真实差距）**：`code1` 吐字 **137.13 vs 164.09 tok/s**，且三档投机配置（148.30 / 147.32 / 137.13）**全部低于** 164.09，加深投机反而更慢；方向与 AC922 相反（AC922 `code1` 为 156.70 vs 147.24）。属机器 / 放置相关，定论归 AC922。
2. **x86 上 Qwen4-35B-A3B 短题改写吐字在 MTP-3 口径下低于对方，属投机配置口径差**：MTP-3 时 303.84 vs 377.23；改用 **MTP-6 + 有界查找 15** 后 **506.86 反超 377.23**（即表 2 的口径），但预填充代价 −10.1%（1070.47 vs 1190.11）。
3. **x86 识图两条既有行为**（均非本版引入，进待处理清单、不阻塞发版）：
   - **Qwen4-35B-A3B 第二问稳定翻转**：对角部定位标记形状稳定答「同心正方形」（应为同心圆环），5 轮 0/5；换二选一问法 3/3 答对「圆形」，且上一版同口径构建已同样翻转 ⇒ x86 既有行为。
   - **Qwen3.8-Flash-Next 喂图重度膨胀 + 偶发外泄**：输出极度膨胀、乱码、重复并被 `max_tokens` 截断，间或外泄模板标记 / 工具调用 / 别家产品系统提示片段；**上一版已同样退化**，同等窗口下类型分布无系统性差异 ⇒ x86 既有行为。
4. **AC922 上 Qwen3.8-Flash-Next 大图识图在六卡 3+3 下不可用**：输入大图（约 2880 图像 token）时服务在视觉编码 / 吐字阶段 OOM 崩溃，三问 0/3；**上一版与本版同样 OOM**，两版 device 0 请求前余量一致（597 / 335 MiB）⇒ 既有短板，**不得标通过**；小图（约 300 图像 token）可用，Qwen4-35B-A3B 与 27B 同口径识图通过。
5. **低比特 KV 档无原生 CUDA 核**：Qwen3.8-Flash-Next 的稀疏注意力 CUDA 核当前原生支持 `F16` 与 `Q8_0`（及混合组合）；传 `Q4_0` / `Q4_1` / `Q5_0` / `Q5_1` 等低比特 KV 会落回 CPU 兜底（能跑但慢）。**不强制换档**，但低比特档未做 SM70 原生优化。
6. **内存充裕主机的进程内存高于 2.0.2**：VmHWM 无投机 46.45 vs 12.61 GiB、开投机 53.58 vs 15.83 GiB，系把约 27.5 GiB 查找表常驻内存换取长上下文速度；32 GB 等低内存主机仍会自动降级落盘。
7. **显存峰值略增、冷启动偏长**：逐卡峰值 +2.4% ～ +4.7%，冷启动加载约 1.7×（更细致的多卡分组规划与权重预置）。
8. **低可用主机内存下挂载 `--mmproj` 运行 Qwen3.8-Flash-Next 会自动回退为常规多卡运行**：2.0.3 曾将“主机可用内存低于约 27.5 GiB 查找表需求”误报为“视觉投影器放置失败”并中止启动；**2.0.3.1 已修复**——改为准确记录原因并自动回退继续启动，不再误杀服务。在主机可用内存充裕的机器上，Qwen3.8-Flash-Next、Qwen4-35B-A3B 与 Qwen3.8-27B 挂载 `--mmproj` 均可正常起服并复现已公布配置。

---

## 本版 vs 上一正式版 2.0.2：自比一览

> 仅与本项目自己的上一正式版比较。2.0.3.1 列为**本版同窗实测值**（与 2.0.3 一致，见表 1 口径）；2.0.2 列为上一正式版的公布值。投机与并行配置随版本演进（2.0.3 / 2.0.3.1 为 `-sm group` + MTP-6 + 有界查找 15，2.0.2 为 `-sm layer` + MTP-3），百分比为同平台端到端参考。**无投机四场景与 27B 单列见表 1／表 3。**

| 场景（6 × V100-SXM2-16GB，Q8_0 KV，带投机 + 挂多模态） | 上一正式版 2.0.2 | 本版 2.0.3.1（同窗实测） | 变化 |
|---|---:|---:|---:|
| 200K 预填充 | 6,636.99 tok/s | **9,122.90 tok/s** | **+37.46%** |
| 200K 吐字 | 55.05 tok/s | **79.56 tok/s** | **+44.52%** |
| 短题改写 `edit1` 吐字 | 105.93 tok/s | **244.88 tok/s** | **+131.17%** |
| 写代码 `code1` 吐字 | 96.59 tok/s | **147.24 tok/s** | **+52.44%** |
| 写文章 `prose2` 吐字 | 63.59 tok/s | **88.16 tok/s** | **+38.64%** |

**已知权衡与注意事项**：

1. **短题（如 683-token `edit1`）单项预填充速率低于 2.0.2**：无投机 923.91 vs 1,234.25 tok/s、开投机 744.55 vs 1,096.43 tok/s；这是优先保障高吐字吞吐与显存利用率的已知权衡，**整条请求的端到端总耗时仍显著更快**。
2. **内存充裕主机上的进程内存（VmHWM）高于 2.0.2**：VmHWM 无投机 46.45 vs 12.61 GiB、开投机 53.58 vs 15.83 GiB——这是内存充裕时将大型查找表（约 27.5 GiB）常驻内存换取长上下文速度的策略；32 GB 等低内存主机仍会自动降级落盘以保障稳定运行。
3. **显存峰值略增**（+2.4% ～ +4.7%），**冷启动加载时间较 2.0.2 偏长**（约 1.7×，源于更细致的多卡分组规划与权重预置）。
4. **多模态零回退**：挂上 `--mmproj` 后与不挂视觉在同窗对比中 48/48 对输出逐字节一致、全部成绩落在噪声带内，可放心常驻开启视觉能力。

---

## 深度定制说明与 AI 一键部署防跑偏指引

> [!WARNING]
> **本项目是对 NVIDIA V100（SM70）深度定制的专用推理引擎，不是普通上游模板的简单封装。**
>
> - **默认参数即满血**：推荐命令中的默认配置已经过大量真机独占调校，**直接按推荐参数启动即可跑出上表实测性能**，不要自行堆砌网传环境变量或随意删改核心参数。
> - **多卡分组默认块大小 4096**：多卡分组模式下，`-b` / `-ub` 不传即用自动最优值 **4096**；显式传参永远优先覆盖默认。
> - **缺什么依赖就补什么依赖，绝不“阉割编译”**：例如 **NCCL**（多卡通信必需，须同时具备 `lib/libnccl.so.2` 与 `include/nccl.h`）、**CUDA 12.x**、**GCC 12+**、**numactl**（POWER9 必装）、**nvidia-persistenced**（POWER9 驱动持久化必开）以及 **ffmpeg**（视频多模态）。**缺少依赖必须先完整安装配置好，才能跑出本项目的真实效果**；如果为了省事关掉 NCCL、去掉 SM70 架构参数或删掉投机/画像参数，速度会大幅暴跌，甚至无法启动。

### 一键复制给你的 AI 助手（严格防跑偏部署指令）

如果你打算让自己的 AI 助手（Claude Code / Codex / Cursor / OpenCode / DeepSeek 等）帮你部署，**直接完整复制下面整段代码块发给它**，约束它严守规矩、不要自行发挥：

```text
请严格按照以下硬规矩，帮我在当前服务器部署 llama.cpp-v100。这是一个面向 NVIDIA V100（SM70）深度定制的高性能推理引擎，你必须严格遵守文档建议，不要自行更改参数或降级绕过：

【第 0 步：先问我三件事，问完再动手】
1. 跑哪条模型线？三选一，先讲清各自特点并给出你的推荐：
   - Qwen3.8-27B（稠密）+ DFlash2：最省事最稳，6 卡 16 GB 可跑 262144，YaRN 可到 1M；
   - Qwen3.8-Flash-Next（MoE）+ MTP：111 GB，6 卡 16 GB 是标准配置；
   - Qwen4-35B-A3B（MoE）+ 内嵌 MTP：本版新增，权重内自带 MTP、不需要外部草稿。
   我没指定时，默认推荐 Qwen3.8-27B。
2. 模型存哪个目录？默认 ./models（相对仓库根）；我给了绝对路径就用我的。下载前先 df -h 确认该目录所在盘剩余空间 ≥ 模型大小的 1.5 倍。
3. 要不要挂视觉（--mmproj）？默认挂——本版多模态与多卡分组加速零回退共存，不要因为怕拖慢而省掉。
问完把选择与理由复述给我确认，再开始安装与编译。

【下载清单：照抄仓库与文件名；混用不同模型的草稿 / 视觉文件可能无法启动或达不到公布成绩】
1. Qwen3.8-Flash-Next（MoE）+ MTP
   目标模型（4 分片，合计约 111 GB）：UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1,2,3,4}-of-00004.gguf
   MTP 草稿：MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf（约 1.9 GB，必须带 shared）
   视觉模块：mmproj-F16.gguf（约 0.9 GB）
   专家路由画像：flash-next-profile.txt（约 370 KB，随本仓库 Releases 附带）
   魔搭 ModelScope：https://modelscope.cn/models/unsloth/Qwen3.8-Flash-Next-GGUF
   Hugging Face：https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF
2. Qwen4-35B-A3B（MoE）+ 内嵌 MTP（权重内自带 MTP，不需要外部草稿）
   目标模型（2 分片）：UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf（24,719,106,144 B）与 UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf（11,520,258,240 B）
   视觉模块：mmproj-BF16.gguf（902,822,144 B）
   魔搭 ModelScope（固定修订 0cf55b45d14d0748b18b60b317acef3f8acf6091）：https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF
   Hugging Face（与魔搭同一份文件，LFS sha256 相同）：https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
3. Qwen3.8-27B（稠密）+ DFlash2
   目标模型：Qwen3.8-27B-EfficientThink-SimPO-Q8_0.gguf（约 28.6 GB）
   DFlash2 草稿：dflash2-qwen38-27b-Q8_0.gguf（约 2.1 GB）
   视觉模块：mmproj-Qwen3.8-27B-Q8_0.gguf（约 0.6 GB）
   魔搭 ModelScope：https://modelscope.cn/models/Merkyor/Qwen3.8-27B-EfficientThink-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF
   Hugging Face：https://huggingface.co/nerkyor/Qwen3.8-27B-EfficientThink-Uncensored-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF
   （两边仓库名不同，但 Q8_0/ 目录下的这三个文件相同）

【铁律 1：先摸底硬件，不要跳过检查】
1. 动手前先依次执行只读检查：nvidia-smi、nvidia-smi topo -m、numactl -H、free -h、df -h、nvcc --version、gcc --version、cmake --version，并查找本机是否存在 libnccl.so.2 与 nccl.h。
2. 先把探测到的硬件规格（架构 x86_64/ppc64le、V100 卡数与显存 16G/32G、NVLink 拓扑、主机内存与有内存的 NUMA 节点、空闲磁盘盘符、缺失依赖清单）汇报给我确认，再开始安装与编译。

【铁律 2：缺什么补什么，严禁阉割编译选项】
1. 编译必须严格使用 README 指定的全部核心选项：
   -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=<真实路径> -DNCCL_LIBRARY=<真实路径>
2. 如果缺少 NCCL、GCC 12+、CUDA 12.x 或 numactl，必须把缺失的安装配置齐全并验证可用；不要为了省事把 GGML_CUDA_NCCL 改成 OFF、把 CMAKE_CUDA_ARCHITECTURES=70 删掉或改成 native、或关闭 FlashAttention / CUDA Graphs。
3. 本仓库源码已内置离线 WebUI（tools/ui/dist/），编译时会自动离线嵌入 llama-server，严禁执行 npm install / npm build、严禁尝试从外网重下前端，也严禁修改仓库内的任何 C++/CUDA 源码。

【铁律 3：照抄默认推荐参数；需要改先说明后果】
1. 启动命令必须严格按本仓库 README 中与我硬件（卡数/显存/模型）完全匹配的推荐命令执行，只需替换真实的模型与画像文件路径。
2. 本项目所有核心优化已默认开启，不要添加任何多余的 GGML_* / LLAMA_* 环境变量。
3. 两条模型线的「零调优」含义不同，不要混为一谈：Qwen3.8-27B（稠密，--split-mode tensor --tensor-split）是「推荐命令里的参数已经是调好的状态，照抄即可」；Qwen4-35B-A3B 与 Qwen3.8-Flash-Next（MoE，-sm group --device-groups 3,3）是「自动参数规划就是专家放置规划器、默认开启即满血」，不是「没有规划」，而是「不要碰规划器」。
4. 多卡 MoE（Qwen3.8-Flash-Next 与 Qwen4-35B-A3B）必须用 -sm group + --device-groups W0,W1 + MTP 投机参数（Qwen3.8-Flash-Next 另加 --expert-profile 与 --model-draft <shared MTP 草稿>；Qwen4-35B-A3B 用内嵌 MTP、不挂外部草稿），块大小 -b/-ub 默认 4096（显式传参永远优先覆盖）；稠密 Qwen3.8-27B 必须用 -sm tensor + DFlash2 投机参数。
5. 多模态（--mmproj）与多卡分组加速在本版已完全共存，挂载视觉模块后现有成绩零回退；不要把 --mmproj 当作会拖慢推理的选项而删掉。
6. 建议保持推荐并行策略与推荐参数：改小 -c 会让上下文变短，改 -b/-ub 会让预填充与吐字此消彼长，删掉投机解码或 --expert-profile 会让吐字明显变慢，换成更低比特的量化模型会降低精度、且可能与草稿不匹配。下载模型建议使用上面的精确仓库与文件名，这样能复现公布成绩；用其他量化档，或把草稿 / 视觉文件与主模型混用，可能无法启动或达不到公布成绩。
7. 若本机是 IBM POWER9（ppc64le）：必须确认 nvidia-persistenced 已启动（Persistence-M=On），且启动命令必须带 numactl --membind=<仅有真实主机内存的 CPU 节点，如 0,8>，绝对禁止绑到 GPU 显存节点（250-255）或无内存的空节点！普通 x86 服务器则不要加该 membind 节点号。

【铁律 4：遇错停下报根因，不要绕过】
1. 任何编译报错、依赖缺失、模型校验失败或启动 OOM，必须如实把完整报错原文展示给我并说明根因与正规修法；不要通过关闭功能、降精度、砍上下文或改源码来「假装部署成功」。
2. 启动后必须逐项自检：/health 返回 200、用一条真实请求实测预填充与吐字速度（tok/s）、核对 nvidia-smi 逐卡显存占用与浏览器访问内置 WebUI（http://<IP>:<端口>）正常，默认保持简洁日志（排错时才临时加 -v）。全部验证通过后把最终启动命令、端口与实测速度汇报给我。

【高级参数：我给了就照做，但先把后果讲清楚】
1. 我显式给了高级参数（切分方式、-c、-b/-ub、投机、量化档、--fit-target、numactl 节点、ulimit 等）就按我给的做，不要拒绝、也不要偷偷改回默认——本项目的原则是「用户显式传参永远优先覆盖默认」。
2. 但动手前必须把已知后果逐条讲清楚，再开始：
   - MoE 两条线改成 --split-mode tensor / --tensor-split：公布成绩作废，甚至起不来；
   - 加 -fit off：这一族 MoE（Qwen4-35B-A3B / Qwen3.8-Flash-Next）的专家并行模式下模型直接加载失败；
   - 删 --expert-profile：通常更慢；
   - 改小 -c：上下文变短；改 -b/-ub：预填充与吐字此消彼长（MoE 块越大预填充越快、吐字略慢）；
   - 关投机（去掉 --model-draft / --spec-*）：吐字大幅下降；
   - 换更低比特量化：精度下降，且可能与草稿不匹配；
   - --fit-target 调大：留给模型的显存变少、吐字变慢；
   - AC922 上绑错 numactl --membind 节点（绑到 GPU 显存节点 250-255 或无内存空节点）：报错或页缓存挤占显存；
   - ulimit -l 不足：无法启动。
```

---

## 开箱即用

**预编译程序**：[Releases](https://github.com/1115714829/llama.cpp-v100/releases)（x86_64 Linux）。
**源码编译**：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=/path/to/nccl/include -DNCCL_LIBRARY=/path/to/nccl/lib/libnccl.so.2
cmake --build build -j --target llama-server llama-quantize
```

### 内置离线 WebUI

网页界面随源码自带（`tools/ui/dist/`），编译时直接嵌入 `llama-server`：克隆下来即可完全离线编译，不需要联网下载界面资源，也不需要 Node.js（只有改了界面源码才需要重新构建界面）。服务起来后打开 `http://<主机>:8080` 就能用网页对话，OpenAI 兼容接口在 `/v1/chat/completions`。默认发布版日志简洁不刷屏，排查问题时加 `-v`（或 `-lv 5`）打开详细日志。

> **关于测量口径**：本项目公布数据用 `--ignore-eos --no-warmup -lv 4` 取数（`--ignore-eos` 保证长题跑满预算、`--no-warmup` 与 `-lv 4` 是测量专用口径，`cache_prompt=false` 冷启动才算预填充）。**推荐命令不写这几个参数**，它们只用于复现公布数字的测量，不影响正常使用。

### Qwen4-35B-A3B + 内嵌 MTP

千问4 与 Qwen3.8-Flash-Next 同架构族（官方模型卡说明其为先期预览版），权重文件内自带 MTP 尾块，**不需要外部草稿**。下面命令**不需要设置任何调优环境变量**，默认值即为满血。POWER9 上保留 `numactl --membind=<节点>` 一段，普通 x86 服务器去掉这一段。

**6 × 16 GB（POWER9 / NVLink）**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 numactl --membind=0,8 ./build/bin/llama-server \
  -m /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 999 \
  -sm group --device-groups 3,3 -c 262144 -b 4096 -ub 4096 -np 1 \
  -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning off \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --mmproj /models/mmproj-BF16.gguf \
  --host 127.0.0.1 --port 8080 --metrics
```

> **块大小不用写**：多卡分组模式下 `-b` / `-ub` 不传即用自动最优 **4096**；上面为与公布跑分同口径而显式写出。想自己锁定时再显式传参，显式值永远优先覆盖默认。
> **短题场景**（`edit1` / `code1` / `prose2`）把 `-c` 改为 `204800`。

**6 × 32 GB（x86 / PCIe 3.0）**：去掉 `numactl` 一段，改 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`，其余不变。

**4 × 32 GB（x86）**：去掉 `numactl` 一段，改 `CUDA_VISIBLE_DEVICES=0,1,2,3` 与 `--device-groups 2,2`（已用 tiny 冒烟验证可起服出字，未做性能实测）。

**2 × 16 GB**：改 `CUDA_VISIBLE_DEVICES=0,1` 与 `--device-groups 1,1`（建议同一 CPU 插槽的两张卡）。2 卡不满足分组布局资格（≥4 张物理卡），不会启用分组布局；需要张量并行可改用 `--split-mode tensor --tensor-split 1,1`。需要的主机内存更多。

- 想要吐字更快、以对话为主：显式加 `-b 2048 -ub 2048`（覆盖默认 4096）。
- **x86 平台复现表 2 的 Qwen4 成绩**：把 `--spec-draft-n-max 3` 改为 `--spec-draft-n-max 6` 并加 `--spec-lookup-chain 15`（AC922 权威定论行用内嵌 MTP-3）。
- 不处理图片时可以去掉 `--mmproj` 一行；不带 `--spec-…` 几行即关闭投机解码。
- 每卡显存接近用满是正常的（多出来的显存用来提速）；显存不够先调小 `-c`。
- 需要固定不等宽设备组时用 `--device-groups W0,W1`（按程序可见设备顺序给出各组卡数，例如 5 卡分成 2+3 写 `--device-groups 2,3`）；优先用自动设置。

### Qwen3.8-Flash-Next + MTP

下面命令**不需要设置任何调优环境变量**，默认值即为满血。POWER9 上保留 `numactl --membind=<节点>` 一段，普通 x86 服务器去掉这一段。

**6 × 16 GB（POWER9 / NVLink）**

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

> **块大小不用写**：多卡分组模式下 `-b` / `-ub` 不传即用自动最优 **4096**；上面为与公布跑分同口径而显式写出。
> **短题场景**（`edit1` / `code1` / `prose2`）把 `-c` 改为 `204800`。

**6 × 32 GB（x86 / PCIe 3.0）**：去掉 `numactl` 一段，其余不变。

**4 × 32 GB（x86）**：去掉 `numactl` 一段，改 `CUDA_VISIBLE_DEVICES=0,1,2,3` 与 `--device-groups 2,2`（已用 tiny 冒烟验证可起服出字，未做性能实测）。

**8 × 32 GB（x86）**：同上，改 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` 与 `--device-groups 4,4`（已用 tiny 冒烟验证可起服出字，未做性能实测；也可省略 `--device-groups` 走自动识别，要求两组之间无直连）。显式宽度不做拓扑核查，按真实分组宽度写。

**2 × 16 GB**：改 `CUDA_VISIBLE_DEVICES=0,1` 与 `--device-groups 1,1`（建议同一 CPU 插槽的两张卡）。2 卡不满足分组布局资格（≥4 张物理卡），不会启用分组布局；需要张量并行可改用 `--split-mode tensor --tensor-split 1,1`。需要的主机内存更多。

- 想要吐字更快、以对话为主：显式加 `-b 2048 -ub 2048`（覆盖默认 4096）。
- 不处理图片时可以去掉 `--mmproj` 一行；不带 `--model-draft` 与 `--spec-…` 几行即关闭投机解码。
- 每卡显存接近用满是正常的（多出来的显存用来提速）；显存不够先调小 `-c`。
- 需要固定不等宽设备组时用 `--device-groups W0,W1`（按程序可见设备顺序给出各组卡数，例如 5 卡分成 2+3 写 `--device-groups 2,3`）；优先用自动设置。

### Qwen3.8-27B（稠密）+ DFlash2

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

改 `CUDA_VISIBLE_DEVICES` 与 `--tensor-split`（几张卡写几个 `1`）即可适配 2 / 4 / 6 卡；2 卡请改用 Q4 配置（主模型换成 `Qwen3.8-27B-UD-Q4_K_M.gguf`，`-ctk q4_0 -ctv q4_0`，草稿换 `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`）。

### 推荐模型与精准下载地址（建议使用推荐清单，以复现公布成绩）

> **国内用户强烈建议优先从魔搭（ModelScope）直链下载**（支持 `wget -c` 断点续传；POWER9 上建议用 `numactl --membind=0,8` 包裹下载命令，防止页缓存挤占 GPU 显存节点）。本项目只做推理引擎，不制作也不修改权重，建议按下面清单下载配套模型与草稿；混用不同模型的草稿或视觉模块可能无法启动或达不到公布成绩。

#### 1. Qwen3.8-Flash-Next + MTP 推荐清单

文件全部在 unsloth 同一个仓库里（[魔搭 ModelScope](https://modelscope.cn/models/unsloth/Qwen3.8-Flash-Next-GGUF) ｜ [Hugging Face](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)）：

| 用途 | 精确文件名与路径 | 大小 | 说明 |
|---|---|---|---|
| 目标模型（4 分片） | `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1,2,3,4}-of-00004.gguf` | 合计约 111 GB | 4 个分片放同一目录，启动 `-m` 指第 1 个分片 |
| MTP 草稿（显存更省，推荐 16 GB） | `MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` | 约 1.9 GB | **必须选带 `shared` 字样的草稿**与主模型配套 |
| MTP 草稿（32 GB / 高精度备选） | `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 约 2.8 GB | unsloth 官方推荐，与 Q4_K_M 接受率相近 |
| 专家路由画像 | `flash-next-profile.txt` | 约 370 KB | 随本仓库 [Releases](https://github.com/1115714829/llama.cpp-v100/releases) 附带，用于热专家优先驻留显存 |
| 视觉模块（可选） | `mmproj-F16.gguf` | 约 0.9 GB | 图片 / PDF / 视频多模态输入用 |

```bash
# 一键从魔搭断点续传下载 Qwen3.8-Flash-Next（POWER9 请在 wget 前加 numactl --membind=0,8）
base=https://modelscope.cn/models/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/master
mkdir -p models/UD-Q4_K_XL models/MTP
for f in UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1,2,3,4}-of-00004.gguf \
         MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf; do
  wget -c -O "models/$f" "$base/$f"
done
```

#### 2. Qwen4-35B-A3B + 内嵌 MTP 推荐清单

仓库：[魔搭 ModelScope](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF)（固定修订 `0cf55b45d14d0748b18b60b317acef3f8acf6091`）｜ [Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)（与魔搭同一份文件，LFS sha256 相同）。**权重文件内自带 MTP 尾块，不需要外部草稿。**

| 用途 | 精确文件名 | 大小 | 说明 |
|---|---|---|---|
| 目标模型（2 分片） | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 B | 第 1 片，启动 `-m` 指它 |
| 目标模型（第 2 片） | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 B | 第 2 片（含 PLE / Engram） |
| 视觉模块（可选） | `mmproj-BF16.gguf` | 902,822,144 B | 图片 / PDF / 视频多模态输入用 |

```bash
# 一键从魔搭断点续传下载 Qwen4-35B-A3B（POWER9 请在 wget 前加 numactl --membind=0,8）
base=https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/0cf55b45d14d0748b18b60b317acef3f8acf6091
mkdir -p models/UD-Q4_K_XL
for f in UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
         UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
         mmproj-BF16.gguf; do
  wget -c -O "models/$f" "$base/$f"
done
# Hugging Face（海外，与魔搭同一份文件）：base=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
```

#### 3. Qwen3.8-27B（稠密）+ DFlash2 推荐清单

- **★ 作者正式服务同款推荐（强烈推荐 · 魔搭三件套即下即用，无需转换草稿）**
  仓库：[魔搭 ModelScope（推荐）](https://modelscope.cn/models/Merkyor/Qwen3.8-27B-EfficientThink-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF) ｜ [Hugging Face](https://huggingface.co/nerkyor/Qwen3.8-27B-EfficientThink-Uncensored-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF)（全部在仓库 `Q8_0/` 目录下，**配套 Q8_0 DFlash2 草稿开箱直用，免去 HF 草稿失效或手动转 F16 的麻烦**）：

| 用途 | 精确文件名（仓库 `Q8_0/` 目录下） | 大小 | 说明 |
|---|---|---|---|
| 目标模型 | `Qwen3.8-27B-EfficientThink-SimPO-Q8_0.gguf` | 约 28.6 GB | 作者自用主力 27B（SFT + SimPO 微调） |
| DFlash2 草稿 | `dflash2-qwen38-27b-Q8_0.gguf` | 约 2.1 GB | 配套 Q8_0 草稿，**下载即用无需转换** |
| 视觉模块（可选） | `mmproj-Qwen3.8-27B-Q8_0.gguf` | 约 0.6 GB | 图片 / PDF / 视频多模态输入用 |

```bash
# 一键从魔搭断点续传下载作者同款 27B + DFlash2 Q8_0 三件套
base=https://modelscope.cn/models/Merkyor/Qwen3.8-27B-EfficientThink-K3-Opus5-Grok4.6-GPT5.6Sol-SFT-SimPO-DFlash2-GGUF/resolve/master/Q8_0
mkdir -p models/27b
for f in Qwen3.8-27B-EfficientThink-SimPO-Q8_0.gguf dflash2-qwen38-27b-Q8_0.gguf mmproj-Qwen3.8-27B-Q8_0.gguf; do
  wget -c -O "models/27b/$f" "$base/$f"
done
```

- **标准原版 27B（备选 / 2 卡 Q4 配置）**
  - 主模型与视觉模块：[魔搭 ModelScope `unsloth/Qwen3.8-27B-GGUF`](https://modelscope.cn/models/unsloth/Qwen3.8-27B-GGUF) ｜ [HF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)——4～6 卡用 `Qwen3.8-27B-Q8_0.gguf`（约 29 GB），2 卡 16 GB 用 `Qwen3.8-27B-UD-Q4_K_M.gguf`（约 16.5 GB），视觉模块 `mmproj-F16.gguf`（约 0.9 GB）；
  - DFlash2 草稿：优先使用上面魔搭 `Merkyor` 仓库配套的 `dflash2-qwen38-27b-Q8_0.gguf`（或查魔搭 [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://modelscope.cn/models/z-lab/Qwen3.8-27B-DFlash2-GGUF) ｜ [Hugging Face](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) 的 `Q8_0` / `Q4_K_M`；注：部分海外镜像旧链接可能不可用，若下到 BF16 请先用 `./build/bin/llama-quantize <输入BF16> <输出F16> F16` 转为 F16，因 V100 无原生 BF16 硬件加速）。

### 更多用法

- **27B 超长上下文（512K / 1M YaRN）**：
  - **524288（512K）**：`-c 524288 --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144 --override-kv qwen35.context_length=int:524288`；
  - **1048576（1M，6 × 16 GB 可跑）**：`-c 1048576 --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144 --override-kv qwen35.context_length=int:1048576`（YaRN 设置对所有长度生效）。
- **多路并发**：`-np N`，每路上下文 = `-c` ÷ N；单个 Agent 要开满长上下文时仍用 `-np 1`。**MoE 两条线开投机解码（MTP）时只支持 `-np 1`**，`-np ≥ 2` 会在启动期因稀疏注意力的形状约束失败（Qwen4-35B-A3B 已实测）；不开投机时 `-np 2` 可用（Qwen4-35B-A3B 已实测）；需要稳定的多路并发请用 Qwen3.8-27B。
- **多模态**：加 `--mmproj /models/mmproj-F16.gguf`（27B / Flash-Next 与 Qwen4 的 mmproj 不是同一个文件，建议分别使用各自配套的 mmproj），处理视频再加 `--video-ffmpeg-dir <目录>`；请求走 OpenAI 兼容的 `/v1/chat/completions`。
- **思考模式**：请求体加 `"chat_template_kwargs": {"enable_thinking": true}` 开启、`false` 关闭；思考内容默认在 `message.reasoning_content` 字段，只读 `message.content` 的客户端看不到。
- **小图**：建议加 `--image-min-tokens 1024`，否则小图产生的图像 token 太少、识别变差。

### Docker

镜像 `ghcr.io/1115714829/llama.cpp-v100:2.0.3.1`（也可用 `:latest`），同一标签含 x86_64 与 POWER9（ppc64le），`docker pull` 按机器架构自动选择。宿主机需要 NVIDIA 驱动 550 或更新。

```bash
docker run -d --name llama-v100 --gpus all --ipc=host --ulimit memlock=-1 \
  -p 8080:8080 -v <模型目录>:/models \
  ghcr.io/1115714829/llama.cpp-v100:2.0.3.1 \
  -m /models/Qwen3.8-27B-Q8_0.gguf -ngl 999 \
  -sm tensor --tensor-split 1,1,1,1 \
  -c 262144 -np 1 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 \
  --model-draft /models/Qwen3.8-27B-DFlash2-F16.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 --port 8080
```

POWER9 上用 podman（`sudo dnf install -y podman podman-docker`），在源码目录按 `.devops/` 里的说明生成 GPU 描述，运行时加 `--device nvidia.com/gpu=all -e LLAMA_NUMA_MEMBIND=0,8`。服务起来后访问 `http://<主机>:8080`（OpenAI 兼容接口 `/v1/chat/completions`）。

---

## 硬件自动适配、32 GB 低内存支持与三层放置

- **零配置默认**：启动时自动检测卡数、显存、拓扑与主机可用内存，按当前机器条件自动规划最优放置与块大小；用户显式传参永远优先覆盖默认。
- **统一三层放置（最低支持 32 GB 内存跑 111 GB Qwen3.8-Flash-Next）**：模型与专家按统一规则沿「**显存 → 主机内存 → 磁盘**」放置——够就常驻显存，放不下进主机内存，内存仍不够则落盘，全程始终由 GPU 计算。**无需降量化、无需缩上下文**：大内存机器自动满血常驻，哪怕是仅 **32 GB 主机内存**（或只有 1～2 张 16 GB V100）的小配置机器也能稳健拉起完整百 GB 级 Qwen3.8-Flash-Next。
- **宿主机安全硬防护**：内置统一可用内存账本与系统安全预留（不把 swap 算作可用内存），装不下时提前明确报错并给出建议，绝不硬塞导致宿主机 OOM 假死或把系统盘写爆。
- **块大小怎么选**：`-b` / `-ub` 表示预填充每一步处理的 token 数。多卡分组模式下不传即用自动最优 **4096**；块越大预填充越快、吐字略慢、主机内存占用略高。日常对话写代码可显式降到 2048，一次吞吐整仓代码或超长文档建议 4096。

---

## 测试平台与定论边界

- **16 GB 权威定论平台**：IBM POWER9 AC922 双路 96 GB 内存，6 × Tesla V100-SXM2-16GB；分组内 NVLink2、GPU–CPU NVLink2；CUDA 12.4；驱动 550.54.15。本项目的 16 GB 定论数据一律出自该平台（`ac922-1`，独占实测）。
- **x86_64 参考平台（借用机）**：X86-1，x86_64，8 × Tesla V100-SXM2-32GB（实测取 6 卡双分组 3+3），104 核 / 252 GB 内存；PCIe 3.0；CUDA 12.8；NCCL 2.26.2；驱动 580.196.07。仅作并列展示，**不作定论数字、不替代 AC922**。
- 同一套代码在 POWER9 与 x86 上运行。除特别标注「权威定论」的行以外，其余平台的数字均为参考实测，用于展示跨平台表现。

---

## 交流群

| 微信 | QQ 群 |
|---|---|
| <img src="media/v100-wechat.jpg" width="220" alt="微信二维码"> | <img src="media/v100-qq-group.jpg" width="220" alt="QQ 群二维码"> |
| 扫码加作者微信，由作者拉你进微信群（微信群二维码会过期，所以先加好友） | 扫码直接加入 QQ 群 |

---

## 许可

本项目自 2.0.0 起采用 GPL-3.0 许可（全文见 `LICENSE`）；1.1.1 及更早版本为 MIT。上游 llama.cpp 的 MIT 许可文本保留在 `licenses/LICENSE-llama.cpp`，移植的第三方代码保留各自原许可，出处与许可见各文件头与 `licenses/README.md`。

本项目为**完整开源**（公开源码树即全部可编译源码，不含闭源核心库）；发布前对公开源码树做过双平台编译与 T=0 逐字验证，确认公开源码在真实模型路径上的数值行为与公布跑分一致。

历史版本说明见[更新日志](CHANGELOG.md)，历次实测数据见[历次实测数据](docs/v100/benchmarks.md)。

---

## 致谢

**特别感谢群友正博、蓝莲、小王的王Ww 的资金赞助。**

**感谢群友 [umacro](https://github.com/umacro)、看透、[天语星落](https://github.com/ativx928)、[Isaac](https://github.com/isaac-bj)、愚者生（GLM-5.2 提供）、并夕夕（设备提供）、协调员（设备提供）、东海龙、孙阳、Kingsman、TangMonk5859。** 没有他们提供的测试机设备、算力与 token，本项目不会这么快实现。

**感谢 Reddit 网友 [Objective-Two-3766](https://www.reddit.com/user/Objective-Two-3766/)（设备提供）。**

**感谢 Reddit 网友 [JOAM_CALI](https://www.reddit.com/user/JOAM_CALI/)** 在帖子中的回复，以及帮我们找到了一个潜在 bug。

**参与开发**：仓库作者（发起项目，提供硬件与测试环境，确定目标与取舍）；外部贡献者 [天语星落（ATIVX928）](https://github.com/ativx928)（[PR #1](https://github.com/1115714829/llama.cpp-v100/pull/1) 双卡 Q4 支持、[PR #2](https://github.com/1115714829/llama.cpp-v100/pull/2) Q2_K～Q6_K 小批量内核扩展，已并入 1.0.5 / 1.0.9）、[umacro](https://github.com/umacro)（[PR #3](https://github.com/1115714829/llama.cpp-v100/pull/3) 多模态 FFmpeg 诊断）、[wangxso](https://github.com/wangxso)（[PR #9](https://github.com/1115714829/llama.cpp-v100/pull/9) 按设备 SM 数确定分组验证注意力的 KV 切分数、[PR #11](https://github.com/1115714829/llama.cpp-v100/pull/11) D256 预填充 KV 范围按需切分）、[Poqianhu7895](https://github.com/Poqianhu7895)（提交了 [PR #4](https://github.com/1115714829/llama.cpp-v100/pull/4)、[PR #14](https://github.com/1115714829/llama.cpp-v100/pull/14)，并报告和定位了 [#8](https://github.com/1115714829/llama.cpp-v100/pull/8)、[#13](https://github.com/1115714829/llama.cpp-v100/issues/13) 两处并发问题）、[oneoneeeeee](https://github.com/oneoneeeeee)（[PR #15](https://github.com/1115714829/llama.cpp-v100/pull/15) q4k-skinny 主核 launch bounds，已吸收并经真机实测逐位等价）。

### 致谢（项目与 AI 助手）

- **参考与借鉴的项目**：本项目的基础框架来自上游 [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [ggml](https://github.com/ggml-org/ggml)；其余移植的第三方实现均在各自文件头与 `licenses/` 目录中保留原始出处与许可（含 Volta 注意力内核、低比特量化内核、权重布局与投机解码方法等）。
- **AI 助手**：开发过程由 Gemini 4 Neon、Claude、DeepSeek、GLM、美团 LongCat、小米 MiMo、MiniMax、MiniMax M4 协作完成。


## 运行环境选项

通常无需设置以下变量：

- `LLAMA_V100_HOST_CLASS`：默认按共享主机预留内存。仅在专用主机上可设为 `own`。
- `LLAMA_V100_ADMISSION_HEADROOM_GIB`：正数，覆盖主机内存预留量（GiB）。建议保留默认值，不要在共享主机上降低预留。
- `LLAMA_V100_MMAP_PREFETCH_MIB`：映射文件预取上限（MiB），默认 1024；0 表示不预取。
- `LLAMA_MTP_DRAFT_VOCAB`：MTP 草稿词表模式（`auto`、`full` 或 `bilingual`），也可通过 `--mtp-draft-vocab` 设置。
