# AGENTS.md — OmniVoice 项目协作指南

> 本文件为 AI 助手(Claude / Codex / Cursor 等)与协作者提供项目背景、本机环境约定与使用方法。
> 它描述"**每次都要遵守的常驻规则**";单次变更的提案/设计/任务见 `openspec/`。

## 项目简介

**OmniVoice**(k2-fsa)是多语言零样本 TTS 模型,基于扩散语言模型架构,支持 600+ 语言。
- 版本 `0.1.5`,`requires-python >=3.10`,Apache-2.0。
- 能力:声音克隆(voice cloning)、声音设计(voice design,按性别/年龄/音高/口音描述)、自动音色(auto voice)、非语言符号(`[laughter]` 等)、发音校正(拼音/CMU)。
- 上游:https://github.com/k2-fsa/OmniVoice ,模型 `k2-fsa/OmniVoice`。

### 代码结构
```
omnivoice/
  cli/        三个入口: infer.py / infer_batch.py / demo.py
  models/     核心模型 omnivoice.py(扩散 LM)
  data/       webdataset 数据流水线(训练用)
  training/   accelerate DDP 训练 / OmniTrainer
  eval/       评估: wer / mos / speaker_similarity
  scripts/    数据准备: extract_audio_tokens 等
  utils/      音频 I/O、文本分块、设备探测
examples/     训练/评估/微调示例脚本与 config
docs/         languages.md / tips.md / training.md 等
openspec/     变更管理(propose → apply → archive)
examples_infer_min.py   最简推理示例(本机已验证可跑)
```

## 本机环境(已配置并验证)

| 项 | 值 |
|---|---|
| 硬件 | 2×NVIDIA H20(算力 9.0 Hopper,各 ~96GB) |
| GPU driver | 535.161.08(最高支持 CUDA 12.4) |
| OS | TencentOS Server 4.0 x86_64,内存 2.2TB |
| Python | **3.12.13**(项目环境钉 3.12;3.13/3.14 太新) |
| 环境管理 | **uv**(`.venv` 已建,基于 `uv.lock`) |
| torch | **2.8.0+cu128**(自带 CUDA runtime,在 driver 535 上实测可用) |
| flash-attn | **不安装**(纯标志位无真实 import,推理走 transformers SDPA) |

### ⚠️ 网络:必须走内网代理
本机在腾讯内网,**外网(huggingface.co / pytorch.org / pypi.org)默认不可达**,仅腾讯云镜像 `mirrors.cloud.tencent.com` 直连。
- 代理:`http://star-proxy.oa.com:3128`,`no_proxy` 放行腾讯云镜像与 `.oa.com`/`.woa.com`。
- 代理与 `HF_HOME`/`HF_TOKEN`/`UV_*` 已同时写入 **`~/.zshenv`**(对所有 zsh 调用生效,含非交互 shell)和 `~/.zshrc`(交互式)。
- **因此交互式终端与非交互脚本都已自动带 proxy,无需手动 export。** 真实文件在 `/apdcephfs_gy6/share_303407316/kevintutu/myconfig/{.zshenv,.zshrc}`。

### 模型存放
HuggingFace 统一缓存:`HF_HOME=/apdcephfs_gy6/share_303407316/kevintutu/models/huggingface`(已配)。
已下载两种形态:
- HF 缓存(blobs+snapshots):`models/huggingface/hub/models--k2-fsa--OmniVoice` 等
- 普通目录(实体文件):`models/OmniVoice/`、`models/higgs-audio-v2-tokenizer/`

## 怎么用

### 安装/还原环境
```bash
uv sync --python 3.12     # 基于 uv.lock 还原(proxy 已自动生效)
```

### 推理(三种方式,均已验证)
```bash
# ① 命令行一行(最快)
uv run omnivoice-infer --model k2-fsa/OmniVoice --text "你好世界" --output out.wav

# ② Python 脚本
uv run python examples_infer_min.py

# ③ 也可用本地实体目录,免缓存机制
uv run omnivoice-infer --model /apdcephfs_gy6/share_303407316/kevintutu/models/OmniVoice \
    --text "你好" --output out.wav
```
声音克隆:`model.generate(text="...", ref_audio="ref.wav", ref_text="参考文字")`。

### Gradio Web Demo
```bash
# 端口必须用 8080(本机仅 80/8080/8081 对外开放,默认 7860 访问不到)
uv run omnivoice-demo --ip 0.0.0.0 --port 8080 --no-asr   # --no-asr 省显存(不需自动转写时)
```

### 离线运行
模型已缓存,可加 `HF_HUB_OFFLINE=1` 强制离线,避免联网校验拖慢。

## 协作约定

- 沟通用**中文**,简洁直接。
- 依赖管理用 `uv sync` / `uv add`,**禁止** `uv pip install` 装项目依赖;不擅自升降级 `pyproject` 已声明的版本。
- 不修改 `omnivoice/` 业务源码与模型算法,除非任务明确要求。
- 联网命令默认已带 proxy(`.zshenv`);若在不读 zsh 配置的环境,需手动 export 那三个 proxy 变量。
- 变更走 OpenSpec:`/opsx:propose` → `/opsx:apply` → `openspec archive`。
- 不提交/推送代码、不泄露 `.env` / token;高风险删除操作先确认、走受控脚本。

## 后续可扩展(依赖已探测,本次未装)

- **评估线**:`uv sync --extra eval`(jiwer/s3prl/funasr 等);粤语补 `uv add cn2an`;`run_eval.sh` 卡数 8→2;须在源码根运行。
- **FLEURS**:`omnilingual_asr` 与 transformers 冲突,须独立 venv。
- **训练微调**:accelerate DDP 多卡(`--gpu_ids 0,1 --num_processes 2`,bf16);flex_attention 在 H20 若 triton 报错则切 `train_config_finetune_sdpa.json`;ZeRO-2 才 `uv add deepspeed`。

详见 `openspec/changes/setup-experiment-env/design.md`。
