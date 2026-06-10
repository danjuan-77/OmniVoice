## Why

OmniVoice 仓库当前仅有源码、`pyproject.toml` 与 `uv.lock`,本机尚无 `.venv`,无法直接开展实验。**当前目标聚焦推理**:在 2×NVIDIA H20(各 ~96GB,driver 535.161.08 / 最高支持 CUDA 12.4)+ TencentOS Server 4.0 + uv 0.11.7 环境下,搭建一套可复现的**推理运行环境**(CLI + Gradio demo),规避注意力后端、未声明依赖等已知坑,为后续实验提供稳定基线。评估 / 训练微调环境留待后续按需扩展。

## What Changes

- 基于 `uv.lock` 用 `uv sync --python 3.12` 精确还原**推理核心环境**(torch 2.8.0+cu128、transformers≥5.3.0、gradio、soundfile、librosa、pydub、tqdm 等),**不安装 flash-attn**(模型注意力走 transformers SDPA;`_supports_flash_attn_2` 仅为类标志位,无真实 import)。`uv sync` 默认只装 core deps,恰为推理所需,不引入 eval/training extras。
- **联网经内网代理**:本机外网默认不可达,所有联网命令(sync/下载/推理)显式带 `star-proxy.oa.com:3128`,`no_proxy` 放行腾讯云镜像与内网域(非交互 shell 不读 zshrc)。torch cu128 经代理走 `download.pytorch.org`,**无需改 pyproject 索引**。
- `tqdm` 已在 `uv.lock`,随 `uv sync` 自动装入(批量推理 `infer_batch.py` 直接 import);如需加固可选 `uv add tqdm`。
- **模型下载经代理直连 HuggingFace 原站**(环境已有 `HF_TOKEN`,不设 `HF_ENDPOINT`):经 `from_pretrained`/`snapshot_download` 拉取 `k2-fsa/OmniVoice` 与 `eustlb/higgs-audio-v2-tokenizer`。
- 配置推理运行参数:Gradio demo 端口改用对外开放的 `8080`(默认 7860 不可达)、按需 `--no-asr` 省显存。
- 提供推理环境**冒烟验证**:torch CUDA 可用性(设备数=2)、`omnivoice` 导入、CLI 入口(`omnivoice-infer`/`-batch`/`-demo`)的 help、模型可下载加载并生成有效音频。
- 不修改任何业务源码;所有改动限于环境、依赖与运行参数。

## Capabilities

### New Capabilities
- `experiment-environment`: 定义 OmniVoice **推理运行环境**的可复现搭建契约——推理核心依赖还原(不装 flash-attn)、隐式依赖加固、直连原站的模型下载、推理运行参数(端口/ASR开关/注意力后端),以及验证环境就绪的分层冒烟检查项。评估 / 训练线作为明确的非目标,留待后续扩展。

### Modified Capabilities
<!-- 无:本仓库 openspec/specs/ 当前为空,本变更不修改既有 spec 级行为。 -->

## Impact

- **依赖/包管理**:新增 `.venv`(`uv sync --python 3.12` 生成,仅 core deps,`tqdm` 随 lock 装入);可选 `uv add tqdm` 加固。
- **网络**:所有联网命令显式带 `star-proxy.oa.com:3128`(`no_proxy` 放行腾讯云镜像与 `.oa.com`/`.woa.com`);`HF_TOKEN` 已在环境、**不设 `HF_ENDPOINT`**(经代理直连原站)。
- **系统依赖**:`ffmpeg` 已就绪(librosa/pydub 解码非 wav 参考音频用);`git-lfs` 缺失但以 `snapshot_download` 走 HTTP API 规避;`sox`/`flac` 经核实不需要。
- **运行配置**:demo 端口 7860→8080;Python 钉 3.12。
- **不影响**:`omnivoice/` 源码、模型算法、既有 `pyproject` 已声明依赖的版本约束(不擅自升降级)。
- **模型资产**:首次运行经原站下载 `k2-fsa/OmniVoice`、`eustlb/higgs-audio-v2-tokenizer`(已并行后台拉取)。
- **超出本次范围(后续按需)**:评估线(`--extra eval` + `cn2an` + FLEURS 隔离 venv)、训练微调线(accelerate DDP / 可选 deepspeed)——已完成依赖探测,需要时再扩展。
