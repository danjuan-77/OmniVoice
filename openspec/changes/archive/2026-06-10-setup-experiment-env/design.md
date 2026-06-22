## Context

OmniVoice 是 k2-fsa 的多语言零样本 TTS(扩散语言模型,600+ 语言)。仓库已含 `pyproject.toml`(声明 torch 2.8.0+cu128、transformers≥5.3.0、gradio 等核心依赖,及 `eval` extras)与精确的 `uv.lock`,但本机尚无 `.venv`。**本变更聚焦推理环境**。

**当前环境(已探测,无需复查)**:
- 硬件:2×NVIDIA H20(算力 9.0 / Hopper,各 ~96GB),driver 535.161.08(最高支持 CUDA 12.4),OS TencentOS Server 4.0 x86_64,内存 2.2TB。
- 工具链:uv 0.11.7、系统 Python 3.10.5、腾讯云 PyPI 镜像(`UV_DEFAULT_INDEX` 已设)、`HF_TOKEN` 已在环境、`UV_LINK_MODE=copy`。
- 系统库:`ffmpeg` 已装;`git-lfs`/`sox`/`flac` 缺失(均不影响推理)。
- Python 版本:实验环境钉 **3.12**(`uv sync --python 3.12`;uv 默认会选 3.13,但按规范 3.13/3.14 太新,3.12 wheel 齐全稳定;pyproject `requires-python>=3.10` 兼容)。

**网络环境(关键,已实测)**:
本机在腾讯内网,**外网(huggingface.co / download.pytorch.org / pypi.org)默认不可达**,仅腾讯云镜像 `mirrors.cloud.tencent.com` 可直连。出公网须经代理 **`http://star-proxy.oa.com:3128`**(用户 zshrc 已配),配套 `no_proxy` 放行腾讯云镜像与 `.oa.com`/`.woa.com` 内网域。实测经此代理:`huggingface.co` HTTP 200(HF API 可取 `k2-fsa/OmniVoice`)、`download.pytorch.org` 可达、`pypi.org` 200。**非交互 Bash 不自动加载 zshrc,故每个联网命令须显式导出该 proxy**——这是先前 sync/下载失败的真因(非方案问题)。

**CUDA 兼容性说明(关键,回应"系统 CUDA 12.4 vs torch cu128"疑虑)**:
torch wheel **自带整套 CUDA runtime(cudart/cuDNN/cuBLAS)**,不使用系统 `/usr/local/cuda`,故系统 CUDA 版本无关。唯一硬约束是 NVIDIA driver:靠 CUDA *minor version compatibility*,同属 CUDA 12.x 的 cu128 程序只需 driver ≥ 525.60.13 即可运行;本机 driver 535.161.08 远高于此,且 H20(sm_90)正是 535 系列出厂支持的 Hopper 卡,cu128 原生支持。因此 `nvidia-smi` 显示的 "CUDA Version: 12.4"(driver 能力上限,非已装 runtime)与 torch cu128 **不冲突**,无需升级系统 CUDA。

**约束**:本机对外仅开放 80/8080/8081 端口;联网命令须显式带 star-proxy(no_proxy 放行腾讯云);遵循全局规范——用 `uv sync`/`uv add` 管理依赖、禁止 `uv pip install` 装项目依赖、不擅自升降级既有依赖、Python 钉 3.12。

## Goals / Non-Goals

**Goals:**
- 用 `uv sync` 基于 `uv.lock` 精确、可复现地还原**推理核心环境**,**不装 flash-attn**。
- 覆盖推理两种用法:CLI(`omnivoice-infer`/`-batch`)与 Gradio demo。
- 显式加固隐式依赖 `tqdm`。
- 模型权重**直连 HuggingFace 原站**下载(`HF_TOKEN` 已在环境)。
- 固化推理运行参数(端口、ASR 开关)。
- 提供分层冒烟验证,先验证不依赖网络的本地项,再验证下载/推理链路。

**Non-Goals:**
- **本变更不配置评估线与训练微调线**(依赖已探测,留待后续按需扩展;见文末附录)。
- 不修改 `omnivoice/` 业务源码与模型算法。
- 不擅自升降级 `pyproject` 已声明依赖的版本约束。
- 不安装 flash-attn(H20 上纯标志位,无真实 import;强装易编译失败)。
- 不设 `HF_ENDPOINT` 镜像(直连原站)。
- 不在本变更内执行完整推理跑批(仅搭建 + 冒烟验证一句生成)。

## Decisions

### D1:推理核心环境用 `uv sync --python 3.12`(锁文件还原),经代理走 pytorch.org 原源
`uv sync` 默认只装 `[project.dependencies]`(core),恰为推理所需,不引入 eval/training extras。`uv.lock` 已锁定全部传递依赖(`tqdm`/`huggingface_hub`/`triton` 等),一次性精确还原。torch/torchaudio 仍按 pyproject 的 `pytorch-cuda` 索引从 `download.pytorch.org` 拉 `2.8.0+cu128`——经 star-proxy 该源可达(dry-run 已验证解析出 `torch==2.8.0+cu128`),**无需改 pyproject 或换腾讯云 torch 源**。钉 `--python 3.12`(否则 uv 默认选 3.13)。**备选**:改 pyproject 索引到腾讯云 / pip install——均放弃,代理方案零侵入且可复现。

### D2:不安装 flash-attn,注意力走 SDPA
探测确认 `omnivoice/models/omnivoice.py` 的 `_supports_flash_attn_2=True` 仅类标志位,**无真实 `import flash_attn`**;推理默认走 transformers SDPA。`flex_attention` 仅训练 packing 路径触发,推理永不涉及。**备选**:源码编译 flash-attn——放弃(用户已决策跳过,推理无收益)。

### D3:显式加固 `tqdm`
`omnivoice/cli/infer_batch.py` 直接 `import tqdm`,虽经 transformers/gradio 传递依赖已在 `uv.lock`,仍 `uv add tqdm` 显式声明,防上游裁剪传递依赖导致批量推理断裂。只增不改既有约束。

### D4:模型下载经 star-proxy 直连 HuggingFace 原站
环境已有 `HF_TOKEN`,**不设 `HF_ENDPOINT`**(原站经代理可达,HF API 实测可取 `k2-fsa/OmniVoice`),`from_pretrained`/`snapshot_download` 经 star-proxy 直连原站。首次拉取 `k2-fsa/OmniVoice`;若 checkpoint 内无 `audio_tokenizer/` 子目录,会二次下载 `eustlb/higgs-audio-v2-tokenizer`(已并行后台预拉)。**备选**:hf-mirror 镜像——本机经代理后原站已通,无需镜像;且 hf-mirror 在内网同样不可直达。

### D5:推理运行参数
- Gradio demo 用 `--port 8080`(对外开放;默认 7860 不可达);`--no-asr` 按需关闭 Whisper(省 ~1.6GB 下载与显存,仅 ref_text 缺省时才需 ASR)。
- 推理走 fp16(`dtype=torch.float16`,CLI 默认),`device_map="cuda:0"`。

### D6:分层冒烟验证(离线项优先)
L1 离线:`torch.cuda.is_available()` + 设备数=2、`import omnivoice`、三个 CLI `--help`。L2 联网:`omnivoice-infer` auto-voice 跑一句生成 wav(顺带验证原站下载链路)。**理由**:L1 不依赖网络,能快速隔离"环境装坏"与"网络/下载"两类问题。

## Risks / Trade-offs

- [系统 CUDA 12.4 与 torch cu128 看似不匹配] → 见 Context 兼容性说明:torch 自带 runtime,只认 driver,535 driver 完全够;无需任何处理。
- [原站下载慢或偶发超时] → `HF_TOKEN` 已配可提速/提配额;已并行后台预拉两个 repo;失败可重跑(`snapshot_download` 断点续传)。
- [隐藏的 tokenizer 二次下载] → 后台已同时拉 `eustlb/higgs-audio-v2-tokenizer`,首次推理不再卡。
- [tqdm 仅靠传递依赖] → `uv add tqdm` 显式加固;huggingface_hub 经 transformers 稳定传递,暂不显式加。
- [Gradio demo 默认端口 7860 不对外] → 固定 `--port 8080`,不动业务逻辑。
- [demo 默认加载 Whisper 占显存] → 不需转写时加 `--no-asr`。
- [mp3/m4a 参考音频解码] → `ffmpeg` 已装,librosa 回退路径可用;纯 wav/flac 走 libsndfile 不受影响。
- [git-lfs 缺失] → 全部经 `snapshot_download`(HTTP API),不走 git clone,无需 git-lfs。

## Migration Plan

0. (前提)每个联网命令显式导出 star-proxy 三件套(`http_proxy`/`https_proxy`/`no_proxy`),因非交互 shell 不读 zshrc。
1. (并行)后台 `uv sync --python 3.12` 还原推理核心环境 + 后台经代理直连原站下载模型/tokenizer。
2. L1 离线冒烟(不依赖下载,环境装好即可验;`tqdm` 已在 lock,无需额外 `uv add`)。
3. 下载完成后 L2 联网冒烟:`omnivoice-infer` 生成一句、校验 24kHz wav;可选起 demo on 8080。
回滚:删除 `.venv` 重新 `uv sync` 即可;本变更不改 pyproject 既有约束(torch 经代理走原源,无需改索引)。

## 附录:后续扩展(本变更非目标,依赖已探测)

需要时再按下述扩展,**不在本次实施范围**:
- **评估线**:`uv sync --extra eval`(jiwer/s3prl/funasr/zhconv/zhon/unidecode);粤语补 `uv add cn2an`;`run_eval.sh` 卡数 8→2;评估脚本须在源码根运行(`docs/lang_id_name_map.tsv` 硬编码相对路径);注意 s3prl 在 py3.10 会拉 numpy 2.x。
- **FLEURS**:`omnilingual_asr` 与 transformers 冲突,须独立 `.venv_fleurs`,不写入主 lock。
- **训练微调线**:accelerate DDP 多卡(`--gpu_ids 0,1 --num_processes 2`,bf16);默认 `flex_attention` 在 H20 若 triton 编译报错则切 `train_config_finetune_sdpa.json`;启用 ZeRO-2 才 `uv add deepspeed`;监控才 `uv add tensorboard`。

## Open Questions

- 原站下载速度是否满足需求?若过慢,是否回退到 hf-mirror 镜像?(L2 验证时观察)
- 是否需要 voice cloning / voice design 的额外冒烟(本次仅验 auto voice)?
