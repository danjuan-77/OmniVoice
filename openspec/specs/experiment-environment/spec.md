# experiment-environment Specification

## Purpose

定义 OmniVoice **推理运行环境**的可复现搭建契约:在 2×NVIDIA H20(driver 535.161.08,最高支持 CUDA 12.4)+ TencentOS Server 4.0 + uv 0.11.7 下,基于 `uv.lock` 精确还原推理核心依赖(不装 flash-attn),经内网 star-proxy 联网与直连原站下载模型权重,并以分层冒烟验证确认环境就绪。评估线与训练微调线为明确的非目标,留待后续按需扩展。

## Requirements

### Requirement: 推理核心环境还原
系统 SHALL 基于仓库 `uv.lock` 用 `uv sync --python 3.12` 在项目 `.venv` 中精确还原推理核心依赖(torch 2.8.0+cu128、torchaudio 2.8.0+cu128、transformers≥5.3.0、accelerate、gradio、soundfile、librosa、pydub、numpy、tqdm),且 SHALL NOT 安装 flash-attn。`uv sync` 默认只装 core deps,SHALL NOT 引入 eval/training 可选依赖组。torch/torchaudio SHALL 经 star-proxy 从 `download.pytorch.org` 拉取 cu128 wheel(无需改 pyproject 索引)。

#### Scenario: uv sync 成功还原推理核心环境
- **WHEN** 在导出 star-proxy 后于项目根执行 `uv sync --python 3.12`
- **THEN** 在 Python 3.12 的 `.venv` 中按 `uv.lock` 装好 torch 2.8.0+cu128/torchaudio/transformers/gradio/tqdm 等核心包,过程无报错,且未安装 eval extras(jiwer/s3prl/funasr 等)

#### Scenario: 不安装 flash-attn
- **WHEN** 环境还原完成
- **THEN** `flash_attn` 未被安装,且 `import omnivoice` 及模型加载不因缺少 flash-attn 而报错(注意力走 transformers SDPA)

#### Scenario: GPU 与 CUDA 就绪(cu128 在 driver 535 上可用)
- **WHEN** 在 `.venv` 中执行 `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"`
- **THEN** 输出 `True 2`(两张 H20 均可见),torch cu128 自带 runtime 在 driver 535.161.08 上正常工作,无需系统 CUDA 匹配

### Requirement: 联网经内网代理
系统 SHALL 在所有联网命令(uv sync、模型下载、CLI 推理)中显式导出 star-proxy 代理(`http_proxy`/`https_proxy=http://star-proxy.oa.com:3128`),并以 `no_proxy` 放行 `mirrors.cloud.tencent.com` 及 `.oa.com`/`.woa.com` 内网域,因非交互 shell 不加载用户 zshrc。

#### Scenario: 经代理可达外网、腾讯云走直连
- **WHEN** 导出 star-proxy 三件套后访问 `huggingface.co`/`download.pytorch.org` 与 `mirrors.cloud.tencent.com`
- **THEN** 外网域经代理可达(HF API 可取模型信息),腾讯云镜像经 no_proxy 直连,二者均不超时

### Requirement: 隐式依赖覆盖
系统 SHALL 确保批量推理直接 import 的 `tqdm` 已随 `uv sync` 装入(已在 `uv.lock`);如需额外加固可显式 `uv add tqdm`(可选,只增不改既有约束)。

#### Scenario: tqdm 可用
- **WHEN** `uv sync` 完成后执行 `uv run python -c "import tqdm; print(tqdm.__version__)"`
- **THEN** 成功输出版本号(无需手动安装)

### Requirement: 模型权重经代理直连原站下载
系统 SHALL 在不设置 `HF_ENDPOINT` 的情况下,经 star-proxy 用环境已有的 `HF_TOKEN` 直连 HuggingFace 原站,经 `from_pretrained`/`snapshot_download` 下载 `k2-fsa/OmniVoice` 及其依赖的 `eustlb/higgs-audio-v2-tokenizer`。

#### Scenario: 经代理完成下载
- **WHEN** 导出 star-proxy 后首次加载模型(或后台预下载)
- **THEN** 经代理直连原站,`k2-fsa/OmniVoice` 与 `eustlb/higgs-audio-v2-tokenizer` 完整下载到本地 HF 缓存,无缺文件

### Requirement: 推理运行参数
系统 SHALL 配置与本机网络/硬件匹配的推理运行参数,确保 Gradio 服务可对外访问、显存按需节省。

#### Scenario: Gradio demo 使用对外端口
- **WHEN** 启动 `omnivoice-demo`
- **THEN** 使用 `--port 8080`(对外开放端口),可经 `主机IP:8080` 访问,而非默认不可达的 7860

#### Scenario: 按需关闭 ASR 省显存
- **WHEN** 不需要对参考音频自动转写(已提供 ref_text 或用 auto/design 模式)
- **THEN** 以 `--no-asr` 启动 demo,不加载 Whisper,节省下载与显存

### Requirement: 推理环境就绪冒烟验证
系统 SHALL 提供分层冒烟验证,先验证不依赖网络的本地项(L1),再验证下载/推理链路(L2)。

#### Scenario: L1 离线验证通过
- **WHEN** 环境还原后执行离线检查
- **THEN** `torch.cuda.is_available()` 为真且设备数为 2、`import omnivoice` 成功、`omnivoice-infer`/`omnivoice-infer-batch`/`omnivoice-demo` 三个 CLI 的 `--help` 均正常输出

#### Scenario: L2 推理验证通过
- **WHEN** 模型下载完成后执行 `omnivoice-infer --model k2-fsa/OmniVoice --text "这是一句测试。" --output out.wav`(auto voice)
- **THEN** 模型加载成功并生成有效的 24kHz `out.wav` 音频文件
