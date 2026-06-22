## 0. 联网前提(每个联网命令必带)

- [x] 0.1 导出 star-proxy 三件套:`export http_proxy=http://star-proxy.oa.com:3128 https_proxy=http://star-proxy.oa.com:3128`,`no_proxy` 放行 `mirrors.cloud.tencent.com,.oa.com,.woa.com,localhost,127.0.0.1`(非交互 shell 不读 zshrc)
- [x] 0.2 验证:经代理 `huggingface.co`(API 可取模型)/`download.pytorch.org` 可达、腾讯云镜像走 no_proxy 直连

## 1. 推理核心环境还原

- [x] 1.1 `uv sync --python 3.12`(带 proxy)基于 `uv.lock` 还原推理核心环境到 `.venv`(101 包,torch 2.8.0+cu128 经代理走 pytorch.org,不装 flash-attn,不引入 eval/training extras)
- [x] 1.2 确认 `tqdm` 已随 sync 装入(已在 uv.lock,无需额外 uv add);numba 脚本文件曾因 cephfs 竞态报错,重跑 sync 已幂等收尾(rc=0)

## 2. 模型权重下载(经代理直连原站)

- [x] 2.1 经代理下载主模型:`hf download k2-fsa/OmniVoice`(3.1G,rc=0)
- [x] 2.2 经代理下载 tokenizer:`hf download eustlb/higgs-audio-v2-tokenizer`(769M,rc=0)
- [x] 2.3 HF 缓存中两个 repo 文件完整(`~/.cache/huggingface/hub/`)

## 3. L1 离线冒烟验证

- [x] 3.1 `torch 2.8.0+cu128, cuda avail True, device count 2, NVIDIA H20` ✅(cu128 在 driver 535 上可用,坐实无冲突)
- [x] 3.2 `import omnivoice` 成功(pydub 的 SyntaxWarning 为上游无害告警)
- [x] 3.3 `omnivoice-infer`/`omnivoice-infer-batch`/`omnivoice-demo` 三个 CLI `--help` 均 ✅

## 4. L2 推理验证

- [x] 4.1 `omnivoice-infer --model k2-fsa/OmniVoice --text "..." --output /tmp/omnivoice_smoke.wav`(auto voice)rc=0,本地缓存加载 + 2s 生成
- [x] 4.2 输出校验:`/tmp/omnivoice_smoke.wav` 有效,**24000Hz / 3.40s / 单声道** ✅
- [x] 4.3 启动 demo:`omnivoice-demo --ip 0.0.0.0 --port 8080 --no-asr` 实测在 `http://0.0.0.0:8080` 起服务(HTTP 200);验证后已关闭释放显存

## 5. 模型迁移到统一目录 `/apdcephfs_gy6/share_303407316/kevintutu/models`

- [x] 5.1 搬 HF 缓存:`cp -a ~/.cache/huggingface/hub` → `models/huggingface/hub`(3.8G,保留 blobs+snapshots 软链结构)
- [x] 5.2 导出普通目录(实体文件):`hf download --local-dir` → `models/OmniVoice`(3.1G)、`models/higgs-audio-v2-tokenizer`(769M)
- [x] 5.3 设 `HF_HOME=models/huggingface` + `HF_HUB_OFFLINE=1` 离线推理验证新缓存自洽(rc=0,24kHz 音频)
- [x] 5.4 受控删除旧缓存 `/root/.cache/huggingface/hub`(删前已核对新位置三份齐全、blobs 为实体)
- [x] 5.5 `HF_HOME` 写入 `~/.zshrc` 真实文件(`myconfig/.zshrc` 第 60 行,token 区);交互式 shell 验证生效 + 离线推理通过

## 6. 最终核对

- [x] 6.1 汇总记录:proxy 用法、Python 3.12、torch 2.8.0+cu128、模型统一目录、HF_HOME 持久化、运行参数(端口 8080 / `--no-asr`)、CUDA 兼容性结论
- [x] 6.2 推理环境就绪,可进入后续实验(评估/训练线依赖已探测,见 design 附录,按需扩展)
