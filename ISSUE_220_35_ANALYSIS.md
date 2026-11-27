# GPUWorks Issue #220 & Issue #35 推理模板问题分类与修复路径分析

> **基线版本**：GPUWorks `v26.12.0`（对照公开仓库 `master` @ `b2ed7c93d` / Issue #35 @ `8c3fcc589`）  
> **关联 Issue**：
> - [Issue #220: [Bug] 推理模板与当前运行时镜像不兼容，示例请求也不符合部分模型契约](https://github.com/flitai-io/gpuworks/issues/220)
> - [Issue #35: [Issue] 优化 NVIDIA 推理模板中仍强制关闭 CUDA Graph 的档位](https://github.com/flitai-io/gpuworks/issues/35)

---

## 一、 按 GPU 品牌与推理引擎分类罗列（含修复方式判定）

判定标准说明：
- **可直接修改模板/配置解决（静态修复）**：属于跨平台参数串台、镜像名与 `--omni` 标志明显错配、已知 CLI 废弃参数清理/环境变量移除、或在模板/API 示例生成逻辑中补齐必填字段（如 `prompt`），无需依赖特定加速卡实机探索即可确定改法（或仅需常规冒烟回归）。
- **需要实机验证（动态调优/算子与运行时排障）**：涉及引擎升级后的显存/Mamba Cache 容量重算、远程模型代码/补丁 sha256 重锚定、昇腾/PPU 底层算子报错（`Conv2D`、`NoneType.view`、AWQ TP 对齐）、多阶段 `vllm-omni` YAML 拆分以及 Issue #35 中 21 个 NVIDIA 规格去掉 `--enforce-eager` / `--disable-cuda-graph` 后的 CUDA Graph 捕获稳定性验证。

---

### 1. NVIDIA 平台 (`gpus.vendor: nvidia`)

#### 1.1 `vLLM-Omni`（`engine: vllm` + `--omni`）
| 模型 (`model_id`) | 规格 (`spec.name`) | 问题现象 / 报错信息 | 处置分类 | 初步分析与修复路径 |
| :--- | :--- | :--- | :--- | :--- |
| `mistralai/voxtral-4b-tts-2603`<br>`openmoss-team/moss-soundeffect`<br>`openmoss-team/moss-tts`<br>`bosonai/higgs-audio-v3-tts-4b`<br>`qwen/qwen3-tts-12hz-0.6b-base`<br>`qwen/qwen3-tts-12hz-1.7b-voicedesign` | `bf16-vllm-nvidia-general` 等 NVIDIA omni 档 | 钉死旧镜像 `cuda13.0-vllm-omni0.30.0-r4` 可跑；换为最新 `cuda13.0-vllm-omni0.34.0-r1` 后，平台注入或模板携带的公共参数（`--tensor-parallel-size`、`--enforce-eager`、`--hf-overrides`）被拒绝：<br>`Pipeline has stage-specific flags targeting multiple stages` | **需实机验证**（配合启动器/模板重构） | `vllm-omni 0.34.0` 收紧了多 Stage（Thinker/Talker/Codec/Diffusion）参数作用域，禁止顶层 CLI 直接传入多阶段歧义参数。若保持 `0.30.0` 钉死则无需改；若升级 `0.34.0`，需将 stage 级参数下沉至 `--deploy-config` YAML 或调整平台对 `--omni` 模式的公共参数注入逻辑，并在实机验证各 Stage 启动与音频输出。 |

#### 1.2 `vLLM`（`engine: vllm`）
| 模型 (`model_id`) | 规格 (`spec.name`) | 问题现象 / 报错信息 | 处置分类 | 初步分析与修复路径 |
| :--- | :--- | :--- | :--- | :--- |
| `opendatalab/mineru2.5-2509-1.2b` | `fp16-vllm-nvidia` | 模板设置了 `env.VLLM_USE_V2_MODEL_RUNNER: '0'`（原钉死 `vllm0.31.0`）。升级至 `vllm0.34.0` 后报错：<br>`VLLM_USE_V2_MODEL_RUNNER=0 is no longer supported: Model Runner V1 has been removed.` | **可直接改模板配置 + 实机验证插件** | 删除 `VLLM_USE_V2_MODEL_RUNNER: '0'` 是确定的模板修改；但该规格挂载了自定义 `mineru-logits.tar.gz`（`VllmV1NoRepeatNGramLogitsProcessor`），需在实机 `vllm 0.34` (Model Runner V2) 下验证该自定义 logits processor 接口是否仍兼容。 |
| `qwen/qwen3.5-9b`<br>`qwen/qwen3.5-397b-a17b` | `bf16-vllm-nvidia-general` / `int4` 档 | 未限制 `--max-num-seqs`。在 `vllm 0.34` 上启动即退出：<br>9B: `max_num_seqs (256) exceeds available Mamba cache blocks (86)`<br>397B: `max_num_seqs (1024) exceeds available Mamba cache blocks (527)` | **需实机验证**（显存/并发边界测定） | Qwen3.5 为 `linear_attention` + `full_attention` 混合架构，vLLM 0.34 强化了 Mamba 状态块与最大并发序列数的启动期硬校验。需在模板 `args` 中显式下调 `--max-num-seqs`（如设为 `<=64` 或 `<=256`），需结合目标卡型显存实机确认最优安全上限。 |
| `mistralai/voxtral-mini-4b-realtime-2602` | `bf16-vllm-nvidia-general` | 换成 `vllm 0.34` 后引擎/预启动脚本拒绝模型自带代码或源码的 sha256 | **需实机验证**（补丁重适配） | 该规格包含 `pre_start_script: voxtral_realtime_patch.py`，其内部对 vLLM `0.23.0` / `0.30.0` 源码做了 sha256 強校验以原地热修补流式音频尾音丢失问题。升级到 `0.34.0` 必须核对上游是否已原生修复该缺陷，或基于 `0.34.0` 源码重新制作并哈希锚定补丁后实机验证 `/v1/realtime`。 |
| `opengvlab/internvl3_5-8b` | `bf16-vllm-nvidia-general`（及同模其他 vLLM 档） | 升级 `vllm 0.34` 后启动报错：<br>`Cannot auto-fit max_model_len` | **需实机验证** | 模型默认 `max_position_embeddings: 40960` 较大，新版本 vLLM 在给定单卡显存下无法自动推导或容纳完整上下文。需在模板中显式指定合理的 `--max-model-len`（如 `16384` 或 `32768`）并实机确认显存水位。 |
| `google/translategemma-27b-it`<br>`google/translategemma-4b-it` | `bf16-small-4b-vllm-nvidia-general` 等（含 PPU 档） | 服务已 `running`，但按模板示例请求调用返回 400：<br>`'dict object' has no attribute ''` | **可直接修改模板/示例配置** | TranslateGemma 的 Jinja chat template 对输入 message 结构或额外模板变量（如源语言/目标语言字段或 content 格式）有特定契约要求。需修正模板参数（如 `--chat-template`）或修正 `openai.chat` 示例请求 payload。 |
| **Issue #35 涉及的 18 个 NVIDIA vLLM 规格**：<br>`baidu/ernie-4.5-300b-a47b-pt`<br>`jinaai/jina-reranker-m0`<br>`minimaxai/minimax-h3` (6个档)<br>`mistralai/devstral-small-2-24b`<br>`mistralai/ministral-3-14b / 8b`<br>`mistralai/mistral-small-4-119b`<br>`openmoss-team/moss-*` (3个档)<br>`tencent-hunyuan/hy-mt2-1.8b`<br>`tencent/hunyuanocr` (2个档) | 见 Issue #35 列表 | 模板中仍硬编码 `--enforce-eager` 强制关闭 CUDA Graph，导致解码吞吐低于同引擎 Graph 模式 | **需实机验证** | 不能盲目静态删参数：必须在当前最新 NVIDIA runner 上逐个实机拉起并跑通推理；能稳定捕获并重放 CUDA Graph 的直接移除 `--enforce-eager`；确实因模型结构/算子不支持而捕获失败的，保留参数并按 `performance_tradeoffs` 规范写明失败原因与引擎版本。 |

#### 1.3 `SGLang`（`engine: sglang`）
| 模型 (`model_id`) | 规格 (`spec.name`) | 问题现象 / 报错信息 | 处置分类 | 初步分析与修复路径 |
| :--- | :--- | :--- | :--- | :--- |
| `wan-ai/wan2.1-t2v-1.3b-diffusers` | `bf16-sglang-nvidia-general`（及 Ascend 档） | 服务已 `running`，按模板视频接口示例请求调用返回 400：<br>`Invalid request body: prompt Field required` | **可直接修改模板/示例配置** | `model.yaml` 的 `api.operations[].inputs` 中定义了 `seconds`、`size`、`fps`、`num_frames` 等，但未声明必填的 `prompt`（或示例生成器在 `openai.video.generate` multipart 模式下漏填了 `prompt`）。直接在模板/示例生成逻辑中补齐 `prompt` 字段即可。 |
| **Issue #35 涉及的 3 个 NVIDIA SGLang 规格**：<br>`inclusionai/llada2.1-flash`<br>`inclusionai/llada2.1-mini`<br>`poolside/laguna-s-2.1` | `bf16-sglang-nvidia-general`<br>`int4-sglang-nvidia-general` | 模板中仍硬编码 `--disable-cuda-graph` 强制关闭图捕获 | **需实机验证** | 在当前最新 SGLang NVIDIA runner 上实机测试图捕获；通过则移除 `--disable-cuda-graph`，失败则补充 `performance_tradeoffs` 注释说明原因及引擎版本。 |

---

### 2. 阿里 PPU 平台 (`gpus.vendor: ppu`)

#### 2.1 `vLLM` / `vLLM-Omni`（`engine: vllm`）
| 模型 (`model_id`) | 规格 (`spec.name`) | 问题现象 / 报错信息 | 处置分类 | 初步分析与修复路径 |
| :--- | :--- | :--- | :--- | :--- |
| `mistralai/voxtral-4b-tts-2603`<br>`bosonai/higgs-audio-v3-tts-4b`<br>`stabilityai/stable-diffusion-3.5-medium`<br>`wan-ai/wan2.2-t2v-a14b-diffusers` | `bf16-vllm-ppu-b81be46c`<br>`bf16-vllm-ppu-7556c17e`<br>`bf16-vllm-ppu-b940f670`<br>`bf16-vllm-ppu-5be7df96` | 规格 `args` 带了 `--omni`（及 `--deploy-config /usr/.../vllm_omni/deploy/*.yaml`），但 `image` 配的是普通 vLLM 镜像 `hggc13.0-vllm0.23.0-r2`（换成 `hggc13.0-vllm0.34.0-r1` 同样报错）：<br>`--omni flag requires a valid instance of vllm-omni` | **可直接修改模板配置**（若已有 PPU vllm-omni 镜像）<br>或 **需构建/验证新镜像** | 属于典型的**模板自身镜像与参数错配**。普通 `vllm` 镜像未安装 `vllm-omni`。需将这 4 个规格的 `image` 修正为包含 `vllm-omni` 的 PPU runner 镜像（若当前仓库尚无 `hggc13.0-vllm-omni` 镜像，则需先构建对应镜像或下架该错误 PPU 规格）。 |
| `mistralai/voxtral-mini-4b-realtime-2602` | `bf16-vllm-ppu-2769294d` | 服务已 `running`，但按模板探测/示例请求调用返回 `Not Found` (404) | **需实机验证** | 该规格钉死的是 `hggc13.0-vllm0.23.0-r2`，且注释注明未挂载 realtime patch。需在 PPU 实机确认 `hggc13.0-vllm0.23.0-r2`（或 `0.34.0`）中 `/v1/realtime` 路由是否真实注册、是否需要升级镜像并适配补丁。 |
| `google/translategemma-27b-it`<br>`google/translategemma-4b-it` | `bf16-vllm-ppu-*` | 服务已 `running`，示例请求报 400：`'dict object' has no attribute ''` | **可直接修改模板/示例配置** | 与 NVIDIA 档相同，属于 TranslateGemma chat template 变量契约与示例请求不匹配，统一修正示例 payload 或模板参数即可。 |
| `ath-maas/ovis2.5-9b`<br>（及 `ovis2.5-9b-ppu`） | `bf16-vllm-ppu-d73b2283` | 视觉模型示例请求若未带 inline `image_url` 会违反契约 | **可直接修改模板/示例配置** | 见下方海光 `ovis2.5` 说明，为 `input_modalities: [text, image]` 的视觉模型在示例请求中补齐 inline `image_url`。 |

#### 2.2 `SGLang`（`engine: sglang`）
| 模型 (`model_id`) | 规格 (`spec.name`) | 问题现象 / 报错信息 | 处置分类 | 初步分析与修复路径 |
| :--- | :--- | :--- | :--- | :--- |
| `qwen/qwen3-0.6b` | `fp8-sglang-ppu-e5be0803` | PPU 规格的 `args` 错误写入了 `--device npu` 和 `--attention-backend ascend`，启动直接报错：<br>`torch_npu is required when run on npu device` | **可直接修改模板配置** | 典型的**跨平台复制粘贴串台**（把昇腾 Ascend NPU 参数抄到了阿里 PPU 规格里）。直接从 `qwen/qwen3-0.6b` 的 `fp8-sglang-ppu-e5be0803` 中删除 `--device npu` 和 `--attention-backend ascend` 即可解决。 |
| `qwen/qwen3-4b` | `fp8-sglang-ppu-no-piecewise-96b30dc1` | 规格钉死 `hggc13.0-sglang0.5.13-r3` 且带了 `--disable-piecewise-cuda-graph`。换用最新 `sglang 0.5.23` 后报错：<br>`sglang serve: error: unrecognized arguments: --disable-piecewise-cuda-graph` | **可直接改模板参数 + 实机验证稳定性** | SGLang `0.5.23` 已移除 `--disable-piecewise-cuda-graph` 参数。升级 runner 时需从模板中移除该废弃 flag（或替换为新版本对应的编译/图控制参数），并在 PPU 实机上验证 FP8 模型在新版 SGLang 下不关闭 piecewise graph 能否正常启动推理。 |

---

### 3. 华为昇腾平台 (`gpus.vendor: ascend`，Ascend 910B / 910C)

#### 3.1 `vLLM`（`engine: vllm`）
| 模型 (`model_id`) | 规格 (`spec.name`) | 问题现象 / 报错信息 | 处置分类 | 初步分析与修复路径 |
| :--- | :--- | :--- | :--- | :--- |
| `qwen/qwen3-asr-1.7b` | `bf16-vllm-ascend-2b6b20ba`<br>`bf16-vllm-ascend-a3-2b6b20ba` | 升级至最新 Ascend vLLM runner 后启动/运行报错：<br>`Conv2D` 内部 `RuntimeError` | **需实机验证**（算子/精度/后端排障） | 属于昇腾 CANN / `torch_npu` 在新版 `vllm-ascend` 下处理音频编码器 `Conv2D` 算子时的底层兼容性问题（可能涉及输入 layout、dtype 或 ACLGraph 捕获不兼容）。需在 910B/910C 实机定位算子栈报错并验证 workaround（如 `--enforce-eager` 或特定环境变量）。 |
| `opengvlab/internvl3_5-8b` | `bf16-vllm-ascend-3bc5d13c` 等 | 最新 vLLM runner 下 `Cannot auto-fit max_model_len` | **需实机验证** | 同 NVIDIA 档，需结合 910B (32GB/64GB) 实机显存显式设置 `--max-model-len`。 |

#### 3.2 `SGLang`（`engine: sglang`）
| 模型 (`model_id`) | 规格 (`spec.name`) | 问题现象 / 报错信息 | 处置分类 | 初步分析与修复路径 |
| :--- | :--- | :--- | :--- | :--- |
| `openbmb/minicpm-v-4_5` | `int4-sglang-ascend-8fe71b3c` 等 | INT4 AWQ 权重在 Ascend SGLang 下报**量化权重与 tensor parallel (TP) 不对齐** | **需实机验证 / 结合 Placement 修正** | 对比 `model.yaml` 可见：910C 档（`int4-sglang-ascend-a3-8fe71b3c`）已在 Starlark placement 中限制 `if gpu.count != 1: return reject(...)` 且加了 `--json-model-override-args` 跳过 `vpm/resampler` 量化；而 910B 档（`int4-sglang-ascend-8fe71b3c`）未限制 `gpu.count == 1` 且缺少 `--json-model-override-args`，多卡 TP 时 AWQ group_size/head 切分不整除。需将 910C 的单卡限制与 override 参数同步到 910B 档并实机复核。 |
| `openbmb/minicpm3-4b` | `bf16-sglang-ascend-25156446`<br>`bf16-sglang-ascend-a3-25156446` | 升级最新 Ascend SGLang runner 后报错：<br>`AttributeError: 'NoneType' object has no attribute 'view'` | **需实机验证** | MiniCPM3 采用 MLA (`kv_lora_rank`, `qk_rope_head_dim`) 结构，新版 SGLang Ascend attention backend 在初始化或前向时某张量未正确构造（为 `None`）。需在 Ascend 实机排查 SGLang 新版 MLA + Ascend 后端代码路径或回退钉死 `sglang0.5.18-r2`。 |
| `wan-ai/wan2.1-t2v-1.3b-diffusers` | `bf16-sglang-ascend-6f557629`<br>`bf16-sglang-ascend-a3-6f557629` | 服务已 `running`，按视频接口示例请求调用报 `Invalid request body: prompt Field required` | **可直接修改模板/示例配置** | 同 NVIDIA 档，补齐视频生成接口示例中的必填 `prompt` 字段。 |

---

### 4. 海光平台 (`gpus.vendor: hygon`，K100_AI / BW)

#### 4.1 `Callable` 自定义运行时（`engine: callable` / `vision_remote_adapter`）
| 模型 (`model_id`) | 规格 (`spec.name`) | 问题现象 / 报错信息 | 处置分类 | 初步分析与修复路径 |
| :--- | :--- | :--- | :--- | :--- |
| `ath-maas/ovis2.5-2b`<br>`ath-maas/ovis2.5-9b` | `bf16-callable-hygon-5b05949a`<br>`bf16-callable-hygon-b39912db` | 服务已 `running`，按模板示例请求发送纯文本 chat 请求时返回 400：<br>`ValueError: vision request requires one inline image_url` | **可直接修改模板/示例配置** | 根因已定位：`test/runtime-wrapper-assets/vision_remote_adapter.py` 第 33 行硬性要求请求必须包含至少一张内联图片（`vision request requires one inline image_url`），而 `openai.chat` 默认示例请求只发了纯文本。直接修改示例生成逻辑（当模型含 `image` 模态或使用 `vision_remote_adapter` 时默认附带示例 `image_url`）或放宽 adapter 纯文本限制即可。 |

---

## 二、 汇总统计：静态改配置 vs 实机验证

### 1. 可直接修改模板/代码配置解决（共 5 类 / 11 个模型系列）
1. **PPU 串台 NPU 参数**：`qwen/qwen3-0.6b` (`fp8-sglang-ppu-e5be0803`) —— 直接删除 `--device npu` 与 `--attention-backend ascend`。
2. **PPU `--omni` 配错普通 vLLM 镜像**：`voxtral-4b-tts-2603`、`higgs-audio-v3-tts-4b`、`stable-diffusion-3.5-medium`、`wan2.2-t2v-a14b-diffusers` 的 PPU 档 —— 将镜像改为 `vllm-omni` 镜像。
3. **示例请求缺失 `prompt`**：`wan-ai/wan2.1-t2v-1.3b-diffusers` —— 在 `openai.video.generate` 的 `inputs` / 示例生成中补齐 `prompt`。
4. **视觉模型示例请求缺失 `image_url`**：`ath-maas/ovis2.5-2b`、`ath-maas/ovis2.5-9b` —— 为视觉 chat 示例补齐 inline `image_url`。
5. **TranslateGemma 示例请求与 Chat Template 不匹配**：`google/translategemma-27b-it`、`google/translategemma-4b-it` —— 修正示例请求结构或 chat template 参数。

*(注：`qwen/qwen3-4b` 删除 `--disable-piecewise-cuda-graph`、`opendatalab/mineru2.5` 删除 `VLLM_USE_V2_MODEL_RUNNER=0`、`openbmb/minicpm-v-4_5` 同步 910C 的 TP=1 与 `json-model-override-args` 到 910B 档，其**配置修改本身是明确的**，但改后需在对应新 runner 上做一次实机回归确认。)*

### 2. 必须依赖实机验证（共 7 类 / 30+ 个规格）
1. **NVIDIA `vllm-omni 0.34.0` 多阶段参数重构**（6 个 TTS/音频模型）：需实机验证 `--deploy-config` Stage YAML 拆分后的多阶段协同。
2. **Qwen3.5 Mamba Cache Blocks 与 `max_num_seqs` 边界测定**（`qwen3.5-9b`、`qwen3.5-397b-a17b`）：需在 vLLM 0.34 实机测定不同显存规格下的最大安全 `max_num_seqs`。
3. **InternVL3.5 上下文自动推导失败**（`opengvlab/internvl3_5-8b`）：需实机验证显式 `--max-model-len` 的显存水位。
4. **Voxtral Realtime 补丁重锚定与 PPU 404 排查**（`mistralai/voxtral-mini-4b-realtime-2602`）：需针对 vLLM 0.34 重新校准 `voxtral_realtime_patch.py` 的源码 sha256 并在 NVIDIA/PPU 实机验证 `/v1/realtime`。
5. **昇腾底层算子与框架适配报错**（`minicpm3-4b` 的 `NoneType.view`、`qwen3-asr-1.7b` 的 `Conv2D RuntimeError`）：需在 Ascend 910B/910C 实机做算子级排障。
6. **Issue #35 中 21 个 NVIDIA 规格的 CUDA Graph 开启验证**（18 个 vLLM `--enforce-eager` + 3 个 SGLang `--disable-cuda-graph`）：需逐一在最新 NVIDIA runner 上实机压测图捕获稳定性与吞吐收益。

---

## 三、 结合 Issue #220 与 Issue #35 的核心总结：推理模板的动态演进机制

除开明显的静态低级错配（如 PPU 抄了 `--device npu`、`--omni` 配了普通 vLLM 镜像、示例请求漏字段），**Issue #220 与 Issue #35 揭示的核心矛盾完全一致：静态僵化的推理模板配置，无法自动匹配持续演进的 Runner 镜像、推理引擎（vLLM / SGLang / vLLM-Omni）与底层硬件算子栈（CUDA / CANN / HGGC / DTK）。**

具体体现在以下三个演进维度：

1. **CLI 参数与运行时架构的代际演进（正向淘汰旧开关）**
   - 引擎升级会移除过渡期开关或收紧参数契约：例如 vLLM 0.34 彻底移除 Model Runner V1（使 `VLLM_USE_V2_MODEL_RUNNER=0` 报错）、SGLang 0.5.23 移除 `--disable-piecewise-cuda-graph`、vLLM-Omni 0.34 禁止用顶层全局参数笼统覆盖多 Stage 配置。模板若只改镜像 tag 而不联动迁移参数结构，必然在启动期直接崩溃。
2. **显存管理与调度器校验的精细化（暴露历史隐性超配）**
   - 随着引擎对混合架构（如 Qwen3.5 的 Mamba Linear Attention + Full Attention）和长上下文（如 InternVL3.5 40K 上下文）的显存预分配检查趋严，旧版引擎能“带病启动”或宽松放行的默认 `max_num_seqs` / `max_model_len`，在新版引擎中会被精准拦截（如 `exceeds available Mamba cache blocks`）。模板参数必须随引擎调度算法的演进而重新标定容量边界。
3. **底层算子与图编译能力的成熟（消除历史 Workaround / 释放性能红利）**
   - **Issue #35 是最典型的正向演进案例**：早期模型刚做 Day-0 接入时，由于当时版本的 vLLM/SGLang 或算子库在图捕获（CUDA Graph / ACLGraph / Piecewise Graph）上存在 Bug，模板维护者不得不加上 `--enforce-eager` 或 `--disable-cuda-graph` 作为临时保活手段（Workaround）。
   - 当后续 Runner、引擎和算子库升级修复了图捕获问题后，如果模板不随之动态复验并清理这些历史遗留的负向开关，系统虽然“能跑”，却长期丧失了图模式带来的显著解码吞吐提升；反之，某些新 Runner 引入的底层算子回归（如 #220 中 Ascend 上的 `Conv2D` / `MiniCPM3` 报错，或 `voxtral` 源码补丁 sha256 失效），也需要模板与 Runner 建立版本绑定的准入回归机制。

**一句话总结**：  
推理模板不是一次性交付的静态文本，而是**“模型权重 + 引擎版本 + 硬件算子栈 + 接口契约”四元组的版本快照**；必须建立与 Runner 升级联动的自动化探针与回归门禁（如结合 InferRSI 的 `task-version-alignment`、契约探针与 A/B 性能复验），在 Runner 升级时同步完成**“废弃参数迁移、容量边界重标定、历史 Workaround（如强制 Eager）清理、以及 API 契约复验”**的动态闭环。
