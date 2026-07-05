# -*- coding: utf-8 -*-
"""
在GroundCUA的spatial_data_filtered.json(已剔除和ScreenSpot-Pro重叠的Blender/PyCharm/VSCode)上，
跑学生模型(Qwen3-VL/Qwen3.5)的baseline预测，按行列分类失败模式。

这是classify_seeclick_for_sft.py的GroundCUA版本，逻辑完全一致，只换了数据源。

[已修正] 最初版本用容差(tolerance)近似判断单点坐标是否"接近"，这个数字是凭空猜的、
没有依据。后来发现 data/<platform>/<id>.json 这份原始标注里实际包含完整的bbox数据
(不只是spatial_data.json里的单点cordinate)，所以改为：
用 spatial_data.json 里的 cordinate 点，去 data/ 目录对应的bbox列表里查找
"哪个元素的bbox包含这个点"，从而拿到精确的bbox范围，
判定逻辑和ScreenSpot-Pro完全一致(点是否落在bbox内)，不再需要任何容差猜测。

目的：验证GroundCUA这批"原生空间关系指令"(如"在XX右边")数据，
相对SeeClick(92%本来就答对，单轴锚定类样本稀少)是否更有训练价值——
预期这批数据的失败率/单轴锚定占比应该明显更高，因为指令本身就在考验空间关系理解。

数据格式(已用真实数据核实)：
    spatial_data.json: {"id": "<图片哈希>", "platform": "<应用名>",
                         "cordinate": [x_px, y_px], "instruction": "..."}
    data/<platform>/<id>.json: [{"image_path": ..., "bbox": [x1,y1,x2,y2],
                                  "text": ..., "category": ..., "id": "<元素级UUID>"}, ...]
    坐标都是像素绝对值，需要用图片真实宽高归一化。
    图片路径: images/<platform>/<id>.png

用法：
    python classify_groundcua_for_sft.py --model_type qwen3vl --gpu 0 --max_samples -1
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
                         help='最多跑多少条GroundCUA样本，-1表示全部(约95247条)')
cli_args = cli_parser.parse_args()

if cli_args.model_type == 'qwen3vl':
    MODEL_PATH = "/home/lenovo/.cache/huggingface/hub/Qwen3-VL-8B-Instruct"
else:
    MODEL_PATH = "/home/lenovo/.cache/huggingface/hub/Qwen3.5-9B"

GROUNDCUA_ROOT = "/home/lenovo/cyx/data/sft_train_data/groundcua"
SPATIAL_DATA_PATH = f"{GROUNDCUA_ROOT}/instruction_tuning_extracted/groundcua_data/spatial_data_filtered.json"
IMAGES_ROOT = f"{GROUNDCUA_ROOT}/images"
OUTPUT_PATH = f"analysis_results/groundcua_axis_classification_{cli_args.model_type}.json"

PROMPT_TEMPLATE = (
    'In this UI screenshot, find the element corresponding to "{instruction}".\n\n'
    'Output ONLY the click point as: click(point=(<x>, <y>))\n'
    'where x and y are normalized coordinates in [0,1], '
    'top-left is (0,0), bottom-right is (1,1).\n'
    'Do not output any explanation, just the click point.'
)


DATA_BBOX_ROOT = f"{GROUNDCUA_ROOT}/data"  # 原始bbox标注，结构: data/<platform>/<id>.json -> [{bbox, text, id}, ...]


def find_matching_bbox(platform, image_id, target_point_px):
    """
    从 data/<platform>/<image_id>.json 这个元素列表里，
    找出bbox包含 target_point_px 这个点的那个元素，返回其bbox。
    如果有多个bbox都包含这个点(理论上不该发生，但实际数据可能有重叠标注)，
    返回面积最小的那个(更精确的、更可能是真正目标的标注)。
    """
    bbox_file = Path(DATA_BBOX_ROOT) / platform / f"{image_id}.json"
    if not bbox_file.exists():
        return None

    with open(bbox_file, "r", encoding="utf-8") as f:
        elements = json.load(f)

    px, py = target_point_px
    candidates = []
    for elem in elements:
        x1, y1, x2, y2 = elem["bbox"]
        if x1 <= px <= x2 and y1 <= py <= y2:
            area = (x2 - x1) * (y2 - y1)
            candidates.append((area, elem["bbox"]))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]  # 面积最小的那个bbox


def classify_axis_failure(pred, bbox_norm):
    """
    现在用真实bbox判断，和ScreenSpot-Pro系列完全相同的逻辑，
    不再需要容差猜测。
    """
    if pred is None:
        return "parse_fail"
    px, py = pred
    x1, y1, x2, y2 = bbox_norm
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


def load_groundcua_pool(max_samples):
    with open(SPATIAL_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for item in data:
        img_path = Path(IMAGES_ROOT) / item["platform"] / f"{item['id']}.png"
        samples.append({
            "id": item["id"],
            "platform": item["platform"],
            "img_path": str(img_path),
            "instruction": item["instruction"],
            "coordinate_px": item["cordinate"],  # 原始字段名拼写如此，保留以便溯源
        })

    if max_samples > 0:
        samples = samples[:max_samples]
    return samples


def main():
    samples = load_groundcua_pool(cli_args.max_samples)
    print(f"共加载 {len(samples)} 条GroundCUA样本，开始跑baseline预测...\n")

    model, processor = load_model()

    out_path = Path(OUTPUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    done_keys = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        done_keys = {(r["id"], r["instruction"]) for r in results}
        print(f"检测到已有进度，已完成 {len(results)} 条，跳过继续")

    start_time = time.time()
    n_newly_run = 0
    n_missing_image = 0
    n_no_bbox_match = 0

    for i, sample in enumerate(samples):
        key = (sample["id"], sample["instruction"])
        if key in done_keys:
            continue

        if not Path(sample["img_path"]).exists():
            n_missing_image += 1
            continue  # 图片可能还没下载完(下载脚本仍在后台跑)，跳过这条，下次重跑会自动补上

        if (i + 1) % 200 == 0:
            elapsed = time.time() - start_time
            rate = n_newly_run / elapsed if elapsed > 0 and n_newly_run > 0 else 0
            print(f"[{i+1}/{len(samples)}] 已新跑{n_newly_run}条，速率={rate:.2f}条/秒，"
                  f"图片缺失跳过={n_missing_image}")

        try:
            response = predict(model, processor, sample["img_path"], sample["instruction"])
            pred = parse_point(response)

            with Image.open(sample["img_path"]) as im:
                img_w, img_h = im.size

            # 用真实bbox数据替代容差猜测：从data/目录找出包含目标点的那个元素的bbox
            bbox_px = find_matching_bbox(sample["platform"], sample["id"], sample["coordinate_px"])
            if bbox_px is None:
                # 找不到匹配的bbox(可能是data/bbox标注还没下载完整，或者这个id确实没有对应记录)
                n_no_bbox_match += 1
                continue

            x1, y1, x2, y2 = bbox_px
            bbox_norm = [x1 / img_w, y1 / img_h, x2 / img_w, y2 / img_h]

            correct = is_correct(pred, bbox_norm)
            axis_type = classify_axis_failure(pred, bbox_norm)
        except Exception as e:
            print(f"  出错，跳过: {e}")
            continue

        n_newly_run += 1

        results.append({
            "id": sample["id"],
            "platform": sample["platform"],
            "instruction": sample["instruction"],
            "bbox_norm": bbox_norm,
            "response": response,
            "pred": pred,
            "correct": correct,
            "axis_failure_type": axis_type,
        })

        if (i + 1) % 50 == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    if n_missing_image:
        print(f"\n警告：{n_missing_image} 条样本因图片缺失被跳过(图片下载可能还没完成)，"
              f"图片下载完成后重新运行本脚本会自动补上这些样本")

    if n_no_bbox_match:
        print(f"\n警告：{n_no_bbox_match} 条样本在data/目录里找不到对应的bbox标注，"
              f"可能是data/目录下载不完整(之前429限流中断过)，"
              f"需要确认这部分应用文件夹是否完整，必要时补充下载")

    total = len(results)
    by_type = defaultdict(int)
    for r in results:
        by_type[r["axis_failure_type"]] += 1

    print(f"\n{'='*60}")
    print(f"GroundCUA分类汇总（模型: {cli_args.model_type}，共{total}条）")
    print(f"{'='*60}")
    n_correct = sum(1 for r in results if r["correct"])
    print(f"baseline准确率: {n_correct}/{total} = {n_correct/total:.1%}" if total else "无数据")
    for t, count in by_type.items():
        print(f"  {t}: {count} ({count/total:.1%})" if total else "")

    n_single_axis = by_type.get("row_correct_col_wrong", 0) + by_type.get("col_correct_row_wrong", 0)
    n_both_wrong = by_type.get("both_wrong", 0)

    print(f"\n单轴锚定类样本数: {n_single_axis} ({n_single_axis/total:.1%})" if total else "")
    print(f"两轴都错样本数: {n_both_wrong} ({n_both_wrong/total:.1%})" if total else "")
    print(f"\n对比SeeClick同口径结果(50条小样本): 单轴锚定仅2%，本来就答对92%")
    print(f"如果上面这组数字明显更高/更均衡，说明GroundCUA确实是更有训练价值的数据源")

    print(f"\n详细结果已保存到 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()