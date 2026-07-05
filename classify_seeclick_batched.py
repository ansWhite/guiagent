# -*- coding: utf-8 -*-
"""
SeeClick训练池行列分类 —— 打包版本，一张图一次性问多条指令。

之前的逐条版本(classify_seeclick_for_sft.py)每条指令单独传一次图，
意味着同一张图(平均11.3条指令)要重复跑11.3次图像编码，浪费严重。
本版本改成：同一张图的所有指令打包进一个prompt，模型一次性按顺序回答多个坐标。

[重要提醒] 这种"一次问多个目标"的用法，本地模型的输出稳定性和准确率
是否会比逐条单独问下降，目前没有验证过。建议先用小规模(--max_images)
跑一遍，和逐条版本的历史结果(如果有)做对比，确认质量没有明显下降，
再决定是否用打包版本跑全量。

打包大小(每次问几个指令)用 --batch_size 控制，不建议设太大——
prompt太长、要求模型同时追踪太多目标，容易导致后面的目标质量下降或输出格式混乱。

用法：
    python classify_seeclick_batched.py --model_type qwen3vl --gpu 0 --batch_size 5
"""

import json
import argparse
import re
import time
from pathlib import Path
from collections import defaultdict

from PIL import Image
import torch
from transformers import AutoProcessor

from coord_utils import parse_point, is_correct, normalize_single

cli_parser = argparse.ArgumentParser()
cli_parser.add_argument('--model_type', type=str, required=True, choices=['qwen3vl', 'qwen3_5'])
cli_parser.add_argument('--gpu', type=int, default=0)
cli_parser.add_argument('--max_images', type=int, default=-1,
                         help='最多处理多少张图(不是多少条指令)，-1表示全部(1万张)')
cli_parser.add_argument('--batch_size', type=int, default=5,
                         help='每张图一次最多打包多少条指令一起问，过大可能降低后面目标的准确率')
cli_args = cli_parser.parse_args()

if cli_args.model_type == 'qwen3vl':
    MODEL_PATH = "/home/lenovo/.cache/huggingface/hub/Qwen3-VL-8B-Instruct"
else:
    MODEL_PATH = "/home/lenovo/.cache/huggingface/hub/Qwen3.5-9B"

SEECLICK_ROOT = "/home/lenovo/cyx/data/sft_train_data/seeclick_web"
OUTPUT_PATH = f"analysis_results/seeclick_axis_classification_batched_{cli_args.model_type}.json"

# 打包版prompt：要求模型按顺序、逐条回答每个目标的坐标
BATCH_PROMPT_TEMPLATE = (
    'In this UI screenshot, locate each of the following {n} elements.\n\n'
    'Targets:\n{target_list}\n\n'
    'For each target, output its normalized [0,1] coordinate '
    '(top-left is (0,0), bottom-right is (1,1)).\n\n'
    'Output your answer in EXACTLY this format, one line per target, '
    'in the same order as listed above, with no extra text:\n'
    'Target 1: click(point=(<x>, <y>))\n'
    'Target 2: click(point=(<x>, <y>))\n'
    '...(continue for all {n} targets)'
)


def classify_axis_failure(pred, bbox):
    if pred is None:
        return "parse_fail"
    px, py = pred
    x1, y1, x2, y2 = bbox
    x_ok = x1 <= px <= x2
    y_ok = y1 <= py <= y2
    if x_ok and y_ok:
        return "both_correct"
    if y_ok and not x_ok:
        return "row_correct_col_wrong"
    if x_ok and not y_ok:
        return "col_correct_row_wrong"
    return "both_wrong"


def load_model():
    print(f"加载模型 [{cli_args.model_type}]：{MODEL_PATH}")
    if cli_args.model_type == 'qwen3vl':
        from transformers import Qwen3VLForConditionalGeneration as ModelClass
    else:
        from transformers import AutoModelForImageTextToText as ModelClass
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    model = ModelClass.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map=f"cuda:{cli_args.gpu}"
    )
    model.eval()
    return model, processor


def predict_batch(model, processor, image_path, instructions):
    """一张图，一次性问多条指令，返回模型的完整原始输出文本"""
    image = Image.open(image_path).convert("RGB")
    target_list = "\n".join(f'{i+1}. "{instr}"' for i, instr in enumerate(instructions))
    prompt_text = BATCH_PROMPT_TEMPLATE.format(n=len(instructions), target_list=target_list)

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]

    if cli_args.model_type == 'qwen3_5':
        try:
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = processor(text=text, images=image, return_tensors="pt").to(model.device)
    # 多目标输出需要更多token空间，按打包数量动态调整
    max_tokens = 64 * len(instructions) + 32
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return processor.batch_decode(
        output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0]


def parse_batch_response(response, n_targets):
    """
    从打包响应里按"Target N: click(point=(x, y))"的格式逐条解析坐标。
    返回长度为n_targets的列表，解析失败的位置填None。
    """
    results = [None] * n_targets
    pattern = re.compile(r'Target\s*(\d+)\s*:\s*click\(point=\(([0-9.]+),\s*([0-9.]+)\)\)')
    for m in pattern.finditer(response):
        idx = int(m.group(1)) - 1
        if 0 <= idx < n_targets:
            x, y = float(m.group(2)), float(m.group(3))
            results[idx] = (normalize_single(x), normalize_single(y))
    return results


def load_seeclick_images(max_images):
    with open(Path(SEECLICK_ROOT) / "seeclick_web_10k_annotations.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    images = []
    for item in data:
        img_path = Path(SEECLICK_ROOT) / "images" / item["img_filename"]
        if not img_path.exists():
            found = list(Path(SEECLICK_ROOT, "images").rglob(item["img_filename"]))
            if not found:
                continue
            img_path = found[0]

        elements = item.get("elements", [])
        if not elements:
            continue

        images.append({
            "img_filename": item["img_filename"],
            "img_path": str(img_path),
            "elements": elements,
        })

    if max_images > 0:
        images = images[:max_images]
    return images


def main():
    images = load_seeclick_images(cli_args.max_images)
    total_instructions = sum(len(img["elements"]) for img in images)
    print(f"共加载 {len(images)} 张图, {total_instructions} 条指令, "
          f"每批最多打包 {cli_args.batch_size} 条\n")

    model, processor = load_model()

    out_path = Path(OUTPUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    done_keys = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        done_keys = {(r["img_filename"], r["instruction"]) for r in results}
        print(f"检测到已有进度，已完成 {len(results)} 条，跳过继续")

    start_time = time.time()
    n_newly_run = 0
    n_parse_fail_in_batch = 0

    # 打印间隔根据总图片数动态调整，避免小样本测试时(如--max_images 20)永远等不到任何中间进度输出
    print_every = max(1, min(100, len(images) // 5))

    for img_idx, img_item in enumerate(images):
        elements = img_item["elements"]
        # 跳过这张图里已经全部处理过的元素
        remaining = [e for e in elements if (img_item["img_filename"], e["instruction"]) not in done_keys]
        if not remaining:
            continue

        # 按batch_size切分这张图剩余的指令
        for batch_start in range(0, len(remaining), cli_args.batch_size):
            batch = remaining[batch_start:batch_start + cli_args.batch_size]
            instructions = [e["instruction"] for e in batch]

            try:
                response = predict_batch(model, processor, img_item["img_path"], instructions)
                preds = parse_batch_response(response, len(batch))
            except Exception as e:
                print(f"  [图{img_idx+1}] 出错，跳过这个batch: {e}")
                continue

            for e, pred in zip(batch, preds):
                if pred is None:
                    n_parse_fail_in_batch += 1
                correct = is_correct(pred, e["bbox"])
                axis_type = classify_axis_failure(pred, e["bbox"])

                results.append({
                    "img_filename": img_item["img_filename"],
                    "instruction": e["instruction"],
                    "bbox": e["bbox"],
                    "data_type": e.get("data_type"),
                    "pred": pred,
                    "correct": correct,
                    "axis_failure_type": axis_type,
                    "batch_size_used": len(batch),
                    "raw_batch_response": response,  # 保留原始响应，方便人工抽查打包质量
                })
                n_newly_run += 1

        if (img_idx + 1) % print_every == 0:
            elapsed = time.time() - start_time
            rate = n_newly_run / elapsed if elapsed > 0 else 0
            print(f"[图{img_idx+1}/{len(images)}] 已新跑{n_newly_run}条指令，"
                  f"速率={rate:.2f}条/秒，batch内解析失败={n_parse_fail_in_batch}")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start_time
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    if n_newly_run > 0:
        avg_sec = elapsed / n_newly_run
        print(f"\n{'='*60}")
        print(f"本次新跑了 {n_newly_run} 条指令，耗时 {elapsed:.1f} 秒，"
              f"平均每条 {avg_sec:.3f} 秒")
        full_seconds = avg_sec * 113142
        print(f"按此速度外推到SeeClick全量(约113142条): 约 {full_seconds/3600:.1f} 小时")
        print(f"（对比逐条版本：如果之前跑过，可以对照看打包后的提速比例）")
        print(f"{'='*60}")

    total = len(results)
    by_type = defaultdict(int)
    for r in results:
        by_type[r["axis_failure_type"]] += 1

    print(f"\n{'='*60}")
    print(f"SeeClick(打包版)训练池分类汇总（模型: {cli_args.model_type}，共{total}条）")
    print(f"{'='*60}")
    for t, count in by_type.items():
        print(f"  {t}: {count} ({count/total:.1%})" if total else "")

    n_single_axis = by_type.get("row_correct_col_wrong", 0) + by_type.get("col_correct_row_wrong", 0)
    n_both_wrong = by_type.get("both_wrong", 0)
    n_correct = by_type.get("both_correct", 0)
    n_parse_fail_total = by_type.get("parse_fail", 0)

    print(f"\n单轴锚定类样本数: {n_single_axis} ({n_single_axis/total:.1%})" if total else "")
    print(f"两轴都错样本数: {n_both_wrong} ({n_both_wrong/total:.1%})" if total else "")
    print(f"本来就答对样本数: {n_correct} ({n_correct/total:.1%})" if total else "")
    print(f"解析失败样本数: {n_parse_fail_total} ({n_parse_fail_total/total:.1%})" if total else "")

    print(f"\n[质量检查提示] 解析失败率如果明显偏高(比如>5%)，"
          f"说明打包格式不够稳定，可能需要减小--batch_size重新跑，"
          f"或者人工抽查raw_batch_response字段看具体哪里出了问题")

    print(f"\n详细结果已保存到 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()