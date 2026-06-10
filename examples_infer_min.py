#!/usr/bin/env python
"""OmniVoice 最简推理示例。运行: .venv/bin/python examples_infer_min.py"""
import soundfile as sf
import torch
from omnivoice import OmniVoice

# 1. 加载模型(HF_HOME 已配好,自动从统一缓存读;也可换成本地路径 models/OmniVoice)
model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)

# 2. 生成(auto voice,无需参考音频)
audio = model.generate(text="这是最简单的推理示例。")

# 3. 保存(OmniVoice 输出 24kHz)
sf.write("out.wav", audio[0], 24000)
print("已生成 out.wav")
