# -*- coding: utf-8 -*-
"""
之前讨论过、一直没写的一步：
在SeeClick训练数据池(不是held-out测试集)上，让学生模型(Qwen3-VL/Qwen3.5)
跑一遍baseline预测，按行列分类失败模式，挑出"单轴锚定"类样本，
作为后续SFT标注时优先生成解释的对象——而不是随机挑训练样本。

逻辑依据：
- 之前用spatial_reasoning_self_correct.py在ScreenSpot-Pro上验证过，
  推理链prompt对单轴锚定类失败的修正率(17-26%)明显高于both_wrong类(7-8%)，
  说明这类失败更可能通过"教会模型正确的空间推理方式"来解决。
- 因此SFT训练数据如果优先覆盖单轴锚定类样本，训练信号会更精准地针对
  你研究的核心问题，而不是泛泛地教grounding。

用法：
    python classify_seeclick_for_sft.py --model_type qwen3vl --gpu 0
"""

import json
import argparse
import time
from pathlib import Path
from collections import defaultdict

from PIL import Image
import torch
from transformers import AutoProcessor

from coord_utils import parse_point, is_correct

cli_parser = argparse.ArgumentParser()
cli_parser.add_argument('--model_type', type=str, required=True, choices=['qwen3vl', 'qwen3_5'])
cli_parser.add_argument('--gpu', type=int, default=0)
cli_parser.add_argument('--max_samples', type=int, default=-1,
                         help='最多跑多少条SeeClick样本，-1表示全部(1万条)')
cli_args = cli_parser.parse_args()

if cli_args.model_type == 'qwen3vl':
    MODEL_PATH = "/home/lenovo/.cache/huggingface/hub/Qwen3-VL-8B-Instruct"
else:
    MODEL_PATH = "/home/lenovo/.cache/huggingface/hub/Qwen3.5-9B"

SEECLICK_ROOT = "/home/lenovo/cyx/data/sft_train_data/seeclick_web"
OUTPUT_PATH = f"analysis_results/seeclick_axis_classification_{cli_args.model_type}.json"

PROMPT_TEMPLATE = (
    'In this UI screenshot, find the element corresponding to "{instruction}".\n\n'
    'Output ONLY the click point as: click(point=(<x>, <y>))\n'
    'where x and y are normalized coordinates in [0,1], '
    'top-left is (0,0), bottom-right is (1,1).\n'
    'Do not output any explanation, just the click point.'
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


def predict(model, processor, image_path, instruction):
    image = Image.open(image_path).convert("RGB")
    prompt_text = PROMPT_TEMPLATE.format(instruction=instruction)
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
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    return processor.batch_decode(
        output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0]


def load_seeclick_pool(max_samples):
    with open(Path(SEECLICK_ROOT) / "seeclick_web_10k_annotations.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for item in data:
        img_path = Path(SEECLICK_ROOT) / "images" / item["img_filename"]
        if not img_path.exists():
            found = list(Path(SEECLICK_ROOT, "images").rglob(item["img_filename"]))
            if not found:
                continue
            img_path = found[0]

        for e in item.get("elements", []):
            samples.append({
                "img_filename": item["img_filename"],
                "img_path": str(img_path),
                "instruction": e["instruction"],
                "bbox": e["bbox"],
                "data_type": e.get("data_type"),
            })

    if max_samples > 0:
        samples = samples[:max_samples]
    return samples


def main():
    samples = load_seeclick_pool(cli_args.max_samples)
    print(f"共加载 {len(samples)} 条SeeClick样本(元素级)，开始跑baseline预测...\n")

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

    n_newly_run = 0
    start_time = time.time()

    for i, sample in enumerate(samples):
        key = (sample["img_filename"], sample["instruction"])
        if key in done_keys:
            continue

        print(f"[{i+1}/{len(samples)}] {sample['instruction'][:40]!r}")

        try:
            response = predict(model, processor, sample["img_path"], sample["instruction"])
            pred = parse_point(response)
            correct = is_correct(pred, sample["bbox"])
            axis_type = classify_axis_failure(pred, sample["bbox"])
        except Exception as e:
            print(f"  出错，跳过: {e}")
            continue

        n_newly_run += 1

        results.append({
            **sample,
            "response": response,
            "pred": pred,
            "correct": correct,
            "axis_failure_type": axis_type,
        })

        if (i + 1) % 50 == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  已增量保存 {len(results)} 条")

    elapsed = time.time() - start_time
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    if n_newly_run > 0:
        avg_sec_per_sample = elapsed / n_newly_run
        print(f"\n{'='*60}")
        print(f"本次新跑了 {n_newly_run} 条，耗时 {elapsed:.1f} 秒，"
              f"平均每条 {avg_sec_per_sample:.2f} 秒")
        full_seconds = avg_sec_per_sample * 113142  # SeeClick全量元素数
        print(f"按此速度外推到SeeClick全量(约113142条): "
              f"约 {full_seconds/3600:.1f} 小时")
        print(f"{'='*60}")

    # ---------- 汇总：哪些类型的样本该优先做SFT标注 ----------
    total = len(results)
    by_type = defaultdict(int)
    for r in results:
        by_type[r["axis_failure_type"]] += 1

    print(f"\n{'='*60}")
    print(f"SeeClick训练池分类汇总（模型: {cli_args.model_type}，共{total}条）")
    print(f"{'='*60}")
    for t, count in by_type.items():
        print(f"  {t}: {count} ({count/total:.1%})")

    n_single_axis = by_type.get("row_correct_col_wrong", 0) + by_type.get("col_correct_row_wrong", 0)
    n_both_wrong = by_type.get("both_wrong", 0)
    n_correct = by_type.get("both_correct", 0)

    print(f"\n建议SFT标注优先级：")
    print(f"  单轴锚定类(row/col_wrong)样本数: {n_single_axis} —— 优先标注，推理链对这类最有效")
    print(f"  两轴都错(both_wrong)样本数: {n_both_wrong} —— 可适度纳入，但权重应低于单轴锚定类")
    print(f"  本来就答对(both_correct)样本数: {n_correct} —— 学生模型已掌握，边际价值低，"
          f"可少量纳入保持分布完整性，不必作为重点")

    print(f"\n详细结果已保存到 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()