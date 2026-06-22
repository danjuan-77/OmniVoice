#!/usr/bin/env python
"""OmniVoice 按层控制的 token 解耦推理工具。

核心能力: 从一段"骨架音频"提取 8 层 RVQ token, 只保留指定的若干层作为
target 初始化, 其余层 MASK, 在另一段"音色音频"的条件下补全生成。
用于探查每层 codebook 编码了什么 (口音/音色/内容/韵律), 或做音色-内容重组。

实现: 复用模型内部组件 (audio_tokenizer 编解码、_preprocess_all、
_prepare_inference_inputs、_predict_tokens_with_scoring), 复刻
_generate_iterative 的迭代解码循环, 仅改两点:
  (1) target 用骨架音频的指定层预填, 其余 MASK;
  (2) schedule 只统计真正 MASK 的格子 (预填层被永久跳过)。
不修改业务源码。

用法示例:
  # 单次: 保留骨架的第 0,2,3 层, 其余由音色音频补全
  python decouple_layers.py \
      --timbre assets/mandarin.wav --timbre_text "春天来了..." \
      --skeleton assets/sichuan.wav \
      --text "为什么我的眼里常含泪水..." \
      --keep 0,2,3 --out assets/result.wav

  # 批量对比: 多组层组合一次跑完 (名字:层,层 用 | 分隔; 空=全MASK)
  python decouple_layers.py \
      --timbre assets/mandarin.wav --timbre_text "春天来了..." \
      --skeleton assets/sichuan.wav --text "为什么..." \
      --batch "none:|L0:0|L7:7|low:0,1,2,3|high:4,5,6,7|all:0,1,2,3,4,5,6,7" \
      --outdir assets/decouple

参考音频文本 (--timbre_text) 建议显式提供, 否则需联网下载 Whisper 自动转写。
"""
import argparse
import math
import os
import numpy as np
import soundfile as sf
import torch

from omnivoice import OmniVoice, OmniVoiceGenerationConfig
from omnivoice.models.omnivoice import _get_time_steps, _gumbel_sample


# --------------------------------------------------------------------------
# 工具函数
# --------------------------------------------------------------------------
def encode_wav(model, path):
    """复刻 model 内部的音频编码: wav 路径 -> (C, T) 离散 token。"""
    tok = model.audio_tokenizer
    wav, _ = sf.read(path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    hop = tok.config.hop_length
    clip = wav.shape[-1] % hop
    if clip:
        wav = wav[:-clip]
    t = torch.from_numpy(wav).to(tok.device).unsqueeze(0)  # (1, L)
    codes = tok.encode(t.unsqueeze(0) if t.ndim == 2 else t).audio_codes.squeeze(0)
    return codes  # (C, T)


def parse_keep(spec):
    """'0,2,3' -> [0,2,3];  '' / None -> []"""
    if spec is None:
        return []
    spec = str(spec).strip()
    if spec == "":
        return []
    return sorted(set(int(x) for x in spec.split(",") if x.strip() != ""))


@torch.no_grad()
def generate_with_layers(
    model, gen_config, *, timbre_audio, timbre_text, text,
    skeleton_tokens, keep_layers, lang="zh", return_tokens=False,
):
    """在 timbre 音色条件下生成; target 的 keep_layers 层用 skeleton 预填, 其余 MASK。

    Args:
        timbre_audio: 音色来源音频路径 (作 ref_audio)。
        timbre_text:  该音频的转录 (None 则模型自动 ASR, 需联网)。
        text:         目标合成文本。
        skeleton_tokens: 骨架音频的 (C, T) token, 决定输出长度与被保留层。
        keep_layers:  要保留的层索引列表, 如 [0,2,3]; [] 表示全 MASK (纯克隆)。
        return_tokens: True 则同时返回生成的 (C, T) token (供分析)。
    Returns:
        audio (np.ndarray) 或 (audio, tokens)。
    """
    cfg = model.config
    C = cfg.num_audio_codebook
    MASK = cfg.audio_mask_id
    dev = model.device

    keep_layers = sorted(set(int(li) for li in keep_layers))
    for li in keep_layers:
        assert 0 <= li < C, f"层索引 {li} 超出范围 [0,{C})"

    # 1) 处理音色 prompt
    full_task = model._preprocess_all(
        text=text, language=lang, ref_text=timbre_text, ref_audio=timbre_audio,
        voice_clone_prompt=None, instruct=None,
        preprocess_prompt=gen_config.preprocess_prompt, speed=None, duration=None,
    )
    ref_audio_tokens = full_task.ref_audio_tokens[0]
    ref_text_resolved = full_task.ref_texts[0]
    ref_rms = full_task.ref_rms[0]

    # 2) target 长度 = 骨架长度
    T = skeleton_tokens.size(-1)

    # 3) 构造 target: 指定层 = 骨架 token, 其余 = MASK
    target = torch.full((1, C, T), MASK, dtype=torch.long, device=dev)
    for li in keep_layers:
        target[0, li, :] = skeleton_tokens[li, :].to(dev)

    # 4) 借 _prepare_inference_inputs 拼 style+text+ref 前缀, 再替换 target 段
    base = model._prepare_inference_inputs(
        text=text, num_target_tokens=T, ref_text=ref_text_resolved,
        ref_audio_tokens=ref_audio_tokens, lang=lang, instruct=None,
        denoise=gen_config.denoise,
    )
    cond_input_ids = base["input_ids"].clone()
    cond_audio_mask = base["audio_mask"].clone()
    total = cond_input_ids.size(2)
    cond_input_ids[:, :, total - T:] = target

    # 5) CFG batch (cond + uncond)
    c_len, u_len, max_c = total, T, total
    batch_input_ids = torch.full((2, C, max_c), MASK, dtype=torch.long, device=dev)
    batch_audio_mask = torch.zeros((2, max_c), dtype=torch.bool, device=dev)
    batch_attn = torch.zeros((2, 1, max_c, max_c), dtype=torch.bool, device=dev)
    batch_input_ids[0, :, :c_len] = cond_input_ids[0]
    batch_audio_mask[0, :c_len] = cond_audio_mask[0]
    batch_attn[0, :, :c_len, :c_len] = True
    batch_input_ids[1, :, :u_len] = cond_input_ids[0, :, -u_len:]
    batch_audio_mask[1, :u_len] = cond_audio_mask[0, -u_len:]
    batch_attn[1, :, :u_len, :u_len] = True
    if max_c > u_len:
        diag = torch.arange(u_len, max_c, device=dev)
        batch_attn[1, :, diag, diag] = True

    # 6) 工作 token
    tokens = target.clone()

    # 7) schedule: 只数真正 MASK 的格子
    timesteps = _get_time_steps(0.0, 1.0, gen_config.num_step, gen_config.t_shift).tolist()
    total_mask = int((tokens == MASK).sum().item())
    rem, schedule = total_mask, []
    for step in range(gen_config.num_step):
        num = rem if step == gen_config.num_step - 1 else min(
            math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])), rem)
        schedule.append(int(num))
        rem -= int(num)

    layer_ids = torch.arange(C, device=dev).view(1, -1, 1)

    # 8) 迭代解码
    for step in range(gen_config.num_step):
        logits = model(input_ids=batch_input_ids, audio_mask=batch_audio_mask,
                       attention_mask=batch_attn).logits.to(torch.float32)
        k = schedule[step]
        if k <= 0:
            continue
        c_logits = logits[0:1, :, c_len - T:c_len, :]
        u_logits = logits[1:2, :, :T, :]
        pred, scores = model._predict_tokens_with_scoring(c_logits, u_logits, gen_config)
        scores = scores - (layer_ids * gen_config.layer_penalty_factor)
        if gen_config.position_temperature > 0.0:
            scores = _gumbel_sample(scores, gen_config.position_temperature)
        sample = tokens[0:1, :, :T]
        scores.masked_fill_(sample != MASK, -float("inf"))
        _, topk = torch.topk(scores.flatten(), k)
        flat = sample.flatten()
        flat[topk] = pred.flatten()[topk]
        sample.copy_(flat.view_as(sample))
        tokens[0:1, :, :T] = sample
        batch_input_ids[0:1, :, c_len - T:c_len] = sample
        batch_input_ids[1:2, :, :T] = sample

    # 9) 解码
    audio = model._decode_and_post_process(tokens[0], ref_rms, gen_config)
    audio = np.asarray(audio).squeeze()
    if return_tokens:
        return audio, tokens[0].cpu()
    return audio


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="OmniVoice 按层控制的 token 解耦推理")
    ap.add_argument("--timbre", default="assets/mandarin.wav", help="音色来源音频")
    ap.add_argument("--timbre_text", default=None, help="音色音频的转录(None则自动ASR,需联网)")
    ap.add_argument("--skeleton", default="assets/sichuan.wav", help="骨架 token 来源音频")
    ap.add_argument("--text", required=True, help="目标合成文本")
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--keep", default=None, help="保留的层索引,逗号分隔,如 '0,2,3';空=全MASK")
    ap.add_argument("--out", default="assets/result.wav", help="单次模式输出路径")
    ap.add_argument("--batch", default=None,
                    help="批量模式: '名字:层,层|名字:层' 用|分隔多组,如 'none:|L0:0|low:0,1,2,3'")
    ap.add_argument("--outdir", default="assets/decouple", help="批量模式输出目录")
    ap.add_argument("--num_step", type=int, default=32)
    ap.add_argument("--guidance_scale", type=float, default=2.0)
    ap.add_argument("--postprocess", action="store_true",
                    help="开启后处理(去静音/淡入淡出); 默认关闭以保证逐帧等长")
    ap.add_argument("--analyze", action="store_true",
                    help="批量模式下打印各版生成 token 与骨架的逐层重合率")
    args = ap.parse_args()

    print("[load] OmniVoice ...")
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    model.eval()
    torch.set_grad_enabled(False)
    gen_config = OmniVoiceGenerationConfig(
        num_step=args.num_step, guidance_scale=args.guidance_scale,
        postprocess_output=args.postprocess,
    )

    print(f"[encode] 骨架 token <- {args.skeleton}")
    skel = encode_wav(model, args.skeleton)
    T = skel.size(-1)
    print(f"  codes = {tuple(skel.shape)}  ({T / model.audio_tokenizer.config.frame_rate:.2f}s)")

    if args.batch:
        os.makedirs(args.outdir, exist_ok=True)
        groups = []
        for part in args.batch.split("|"):
            if ":" not in part:
                name, keep_spec = part, ""
            else:
                name, keep_spec = part.split(":", 1)
            groups.append((name.strip(), parse_keep(keep_spec)))

        rows = []
        for name, keep in groups:
            out = os.path.join(args.outdir, f"{name}.wav")
            print(f"\n[gen] {name}: keep={keep}")
            audio, tok = generate_with_layers(
                model, gen_config, timbre_audio=args.timbre, timbre_text=args.timbre_text,
                text=args.text, skeleton_tokens=skel, keep_layers=keep, lang=args.lang,
                return_tokens=True,
            )
            sf.write(out, audio, model.sampling_rate)
            dur = len(audio) / model.sampling_rate
            ov = [(tok[i] == skel[i].cpu()).float().mean().item() for i in range(model.config.num_audio_codebook)]
            rows.append((name, keep, dur, ov))
            print(f"  -> {out}  {dur:.2f}s")

        if args.analyze:
            C = model.config.num_audio_codebook
            print("\n===== 生成 token 与骨架逐层重合率 =====")
            print(f'{"实验":<10}{"保留层":<16}{"时长":<7}' + "".join(f"L{i}   " for i in range(C)))
            for name, keep, dur, ov in rows:
                print(f'{name:<10}{str(keep):<16}{dur:<7.2f}' + "".join(f"{o:.2f} " for o in ov))
    else:
        keep = parse_keep(args.keep)
        print(f"[gen] keep={keep} -> {args.out}")
        audio = generate_with_layers(
            model, gen_config, timbre_audio=args.timbre, timbre_text=args.timbre_text,
            text=args.text, skeleton_tokens=skel, keep_layers=keep, lang=args.lang,
        )
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        sf.write(args.out, audio, model.sampling_rate)
        info = sf.info(args.out)
        print(f"[done] {args.out}  {info.samplerate}Hz {info.duration:.2f}s")

    print("DONE")


if __name__ == "__main__":
    main()
