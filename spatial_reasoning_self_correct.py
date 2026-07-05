# -*- coding: utf-8 -*-
"""
验证目的：
对Qwen3-VL自己在ScreenSpot/ScreenSpot-Pro上失败的样本，
分三类（行对列错/列对行错/两轴都错）各抽10条，
加入空间推理链prompt后让Qwen3-VL重新预测，
对比修正前后的命中率，看纯prompt引导对Qwen3-VL这个能力级别是否有效。

不涉及外部API，复用本地已验证的"手动processor传图"方式，
避免重复踩 tokenize=True 导致的看错图/空输出的坑。

python spatial_reasoning_self_correct.py --model_type qwen3vl
python spatial_reasoning_self_correct.py --model_type qwen3_5
"""

import json
import random
import re
from pathlib import Path
from PIL import Image
 
import torch
from transformers import AutoProcessor
 
import argparse
 
from coord_utils import parse_point, is_correct as in_bbox, strip_think  # v2: 统一坐标解析
 
cli_parser = argparse.ArgumentParser()
cli_parser.add_argument('--model_type', type=str, default='qwen3vl', choices=['qwen3vl', 'qwen3_5'])
cli_parser.add_argument('--gpu', type=int, default=0, help='指定使用哪张GPU卡(默认0)')
cli_args = cli_parser.parse_args()
 
# ---------- 配置 ----------
if cli_args.model_type == 'qwen3vl':
    MODEL_PATH = "/home/lenovo/.cache/huggingface/hub/Qwen3-VL-8B-Instruct"  # 按实际路径改
    DETAIL_JSON_PATH = "pro_results/pro_detail_qwen3vl_fixed.json"
else:
    MODEL_PATH = "/home/lenovo/.cache/huggingface/hub/Qwen3.5-9B"  # 按实际路径改
    DETAIL_JSON_PATH = "pro_results/pro_detail_qwen3_5_fixed.json"
 
IMAGE_ROOT = "/home/lenovo/cyx/data/ScreenSpot-Pro/images"  # 按实际数据集改
OUTPUT_PATH = f"analysis_results/spatial_reasoning_self_correct_FULL_{cli_args.model_type}.json"
SEED = 42
N_PER_CATEGORY = None  # None表示不限制，每个桶全部纳入（全量跑）
 
# _fixed.json 里实际的字段名（来自 generate_fixed_detail.py 的输出）
PRED_FIELD = "pred_fixed"
CORRECT_FIELD = "correct_fixed"
 
SPATIAL_REASONING_PROMPT_TEMPLATE = (
    'In this UI screenshot, find the element corresponding to "{instruction}".\n\n'
    'Before giving the final coordinate, reason step by step:\n'
    '1. What type of element is the target? (button / icon / text label / toggle switch / '
    'checkbox / input field / menu item / etc.)\n'
    '2. Where does this type of element typically sit within the UI layout? For example:\n'
    '   - A toggle switch is usually positioned at the right end of its row, '
    'to the right of its text label, not at the label\'s own position.\n'
    '   - Toolbar icons are arranged in a dense row/column grid; you must confirm BOTH '
    'the row and the column, not just one axis, to avoid matching a similar-looking icon '
    'in the wrong row or column.\n'
    '   - Close/minimize/settings-type buttons are usually in a corner of a window, '
    'panel, or toolbar.\n'
    '3. Are there any spatial landmarks in the image that help locate it? '
    '(adjacent text, aligned controls, the boundary of the region it belongs to)\n'
    '4. Combine the above to determine the final coordinate.\n\n'
    'Output your answer in EXACTLY this format, with no extra text:\n'
    'Reasoning: [2-3 sentences describing your reasoning]\n'
    'click(point=(<x>, <y>))\n\n'
    'where x and y are normalized coordinates in [0,1], '
    'top-left is (0,0), bottom-right is (1,1).'
)
 
# 必须和 screenspot_pro_eval_fixed.py 里生成728/705条失败样本时用的 PROMPT_TEMPLATE 完全一致，
# 否则 baseline 重测就不是干净的对照组——会把"prompt表述差异"和"推理链是否有效"两个变量混在一起，
# 让 fixed_by_reasoning 的统计结果失真。
BASELINE_PROMPT_TEMPLATE = (
    'In this UI screenshot, find the element corresponding to "{instruction}".\n\n'
    'Output ONLY the click point as: click(point=(<x>, <y>))\n'
    'where x and y are normalized coordinates in [0,1], '
    'top-left is (0,0), bottom-right is (1,1).\n'
    'Do not output any explanation, just the click point.'
)
 
 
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
 
 
def predict(model, processor, image_path, instruction, use_spatial_reasoning):
    """
    手动传图方式，避免一体化tokenize接口的看错图bug。
    """
    image = Image.open(image_path).convert("RGB")
 
    prompt_text = (
        SPATIAL_REASONING_PROMPT_TEMPLATE if use_spatial_reasoning else BASELINE_PROMPT_TEMPLATE
    ).format(instruction=instruction)
 
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
 
    # 关键：tokenize=False 先拿文本模板，再手动传图，避免一体化接口的坑
    if cli_args.model_type == 'qwen3_5':
        try:
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    else:
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    inputs = processor(text=text, images=image, return_tensors="pt").to(model.device)
 
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
 
    output_text = processor.batch_decode(
        output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0]
 
    if cli_args.model_type == 'qwen3_5':
        output_text = strip_think(output_text)  # v2: 来自coord_utils
 
    return output_text
 
 
def classify_axis_failure(pred_xy, gt_bbox):
    if pred_xy is None:
        return "parse_fail"
    px, py = pred_xy
    x1, y1, x2, y2 = gt_bbox
    x_ok = x1 <= px <= x2
    y_ok = y1 <= py <= y2
    if x_ok and y_ok:
        return "both_correct"
    if y_ok and not x_ok:
        return "row_correct_col_wrong"
    if x_ok and not y_ok:
        return "col_correct_row_wrong"
    return "both_wrong"
 
 
def stratified_sample(detail_data, n_per_category=N_PER_CATEGORY, seed=SEED):
    """
    detail_data: list of dict，每条至少包含
        img, instruction, bbox(已归一化[x1,y1,x2,y2]), pred_fixed(已归一化), correct_fixed(bool)
    pred_fixed 已经是统一坐标系下的修复后的值（来自 generate_fixed_detail.py）。
 
    n_per_category=None 时表示全量纳入该桶内所有失败样本（不做抽样）。
    """
    random.seed(seed)
    buckets = {"row_correct_col_wrong": [], "col_correct_row_wrong": [], "both_wrong": []}
 
    for item in detail_data:
        if item.get(CORRECT_FIELD):
            continue
        cat = classify_axis_failure(item.get(PRED_FIELD), item["bbox"])
        if cat in buckets:
            buckets[cat].append(item)
 
    sampled = []
    for cat, items in buckets.items():
        if n_per_category is None:
            picked = items  # 全量纳入，不抽样
        else:
            k = min(n_per_category, len(items))
            if k < n_per_category:
                print(f"警告：{cat} 类别仅有 {len(items)} 条失败样本，不足 {n_per_category} 条，全部纳入")
            picked = random.sample(items, k)
        for p in picked:
            p["_failure_category"] = cat
        sampled.extend(picked)
 
    return sampled
 
 
def main():
    with open(DETAIL_JSON_PATH, "r", encoding="utf-8") as f:
        detail_data = json.load(f)
 
    sampled = stratified_sample(detail_data)
    print(f"共抽样 {len(sampled)} 条失败样本进行验证（全量模式：N_PER_CATEGORY={N_PER_CATEGORY}）")
 
    # 断点续存：如果输出文件已存在，加载已完成的结果，跳过重复样本
    done_imgs_instructions = set()
    results = []
    out_path = Path(OUTPUT_PATH)
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        done_imgs_instructions = {(r["img"], r["instruction"]) for r in results}
        print(f"检测到已有进度文件，已完成 {len(results)} 条，将跳过这些样本继续")
 
    model, processor = load_model()
 
    out_path.parent.mkdir(parents=True, exist_ok=True)
 
    for i, item in enumerate(sampled):
        key = (item.get("img"), item["instruction"])
        if key in done_imgs_instructions:
            continue
 
        image_path = str(Path(IMAGE_ROOT) / item["img"])
        instruction = item["instruction"]
        gt_bbox = item["bbox"]
 
        print(f"[{i+1}/{len(sampled)}] img={item.get('img')} category={item['_failure_category']}")
 
        try:
            raw_baseline = predict(model, processor, image_path, instruction, use_spatial_reasoning=False)
            coords_baseline = parse_point(raw_baseline)
            correct_baseline = in_bbox(coords_baseline, gt_bbox)
 
            raw_reasoning = predict(model, processor, image_path, instruction, use_spatial_reasoning=True)
            coords_reasoning = parse_point(raw_reasoning)
            correct_reasoning = in_bbox(coords_reasoning, gt_bbox)
        except Exception as e:
            print(f"  样本出错，跳过并记录: {e}")
            continue
 
        results.append(
            {
                "img": item.get("img"),
                "instruction": instruction,
                "failure_category": item["_failure_category"],
                "bbox": gt_bbox,
                "original_pred": item.get(PRED_FIELD),
                "baseline_repredict_raw": raw_baseline,
                "baseline_repredict_xy": coords_baseline,
                "baseline_repredict_correct": correct_baseline,
                "reasoning_raw": raw_reasoning,
                "reasoning_xy": coords_reasoning,
                "reasoning_correct": correct_reasoning,
                "fixed_by_reasoning": (not correct_baseline) and correct_reasoning,
                "broken_by_reasoning": correct_baseline and (not correct_reasoning),
            }
        )
 
        # 每20条增量写盘一次，避免中途中断丢失全部进度
        if (i + 1) % 20 == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  已增量保存 {len(results)} 条结果")
 
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
 
    # ---------- 汇总统计 ----------
    by_cat = {}
    for r in results:
        cat = r["failure_category"]
        by_cat.setdefault(cat, {"total": 0, "baseline_correct": 0, "reasoning_correct": 0, "fixed": 0, "broken": 0})
        by_cat[cat]["total"] += 1
        by_cat[cat]["baseline_correct"] += int(r["baseline_repredict_correct"])
        by_cat[cat]["reasoning_correct"] += int(r["reasoning_correct"])
        by_cat[cat]["fixed"] += int(r["fixed_by_reasoning"])
        by_cat[cat]["broken"] += int(r["broken_by_reasoning"])
 
    print("\n=== 汇总 ===")
    for cat, stat in by_cat.items():
        print(
            f"{cat}: n={stat['total']} | "
            f"baseline重测命中={stat['baseline_correct']} | "
            f"推理链命中={stat['reasoning_correct']} | "
            f"被修正={stat['fixed']} | 被推理链带偏={stat['broken']}"
        )
 
    print(f"\n详细结果已保存到 {OUTPUT_PATH}")
 
 
if __name__ == "__main__":
    main()